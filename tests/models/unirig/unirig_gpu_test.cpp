// GPU checks of the UniRig port against the CPU reference of the original code
// (tools/unirig/ref/run_ref.py, dumps in one directory) and whole rigging runs with timings.
// Built on request, run only when the GPU is free.
//
//   unirig_gpu_test parity <weights dir> <ref dir>     Michelangelo, OPT (teacher forcing + greedy),
//                                                       voxel skin, PTv3 / skin network, reskin
//   unirig_gpu_test rig <weights dir> <in.glb> <out.glb> [seed] [articulationxl|vroid] [greedy]
// Written with AI assistance (Claude Code), 2026-12-20.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

#include "src/models/hi3d/hip_ops.hpp"
#include "src/models/unirig/net.hpp"
#include "src/models/unirig/pipeline.hpp"
#include "src/models/unirig/prep.hpp"
#include "src/models/unirig/skeleton.hpp"

namespace u = gufo::unirig;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}
double Seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// .npy reader for <f4 / <i4 / <i8 (C order) as double.
std::vector<double> Npy(const fs::path& p, std::vector<std::size_t>* shape = nullptr) {
    std::ifstream in(p, std::ios::binary);
    std::vector<double> out;
    if (!in) {
        Expect(false, "cannot read " + p.string());
        return out;
    }
    char magic[8];
    in.read(magic, 8);
    std::uint16_t len = 0;
    in.read(reinterpret_cast<char*>(&len), 2);
    std::string h(len, ' ');
    in.read(h.data(), len);
    const bool f4 = h.find("<f4") != std::string::npos, i4 = h.find("<i4") != std::string::npos,
               i8 = h.find("<i8") != std::string::npos;
    std::vector<std::size_t> s;
    const auto a = h.find('('), b = h.find(')');
    std::string dims = h.substr(a + 1, b - a - 1);
    std::size_t count = 1, pos = 0;
    while (pos < dims.size()) {
        while (pos < dims.size() && (dims[pos] == ' ' || dims[pos] == ',')) ++pos;
        if (pos >= dims.size()) break;
        std::size_t e = pos;
        while (e < dims.size() && dims[e] >= '0' && dims[e] <= '9') ++e;
        s.push_back(std::stoull(dims.substr(pos, e - pos)));
        count *= s.back();
        pos = e;
    }
    out.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (f4) {
            float v;
            in.read(reinterpret_cast<char*>(&v), 4);
            out[i] = v;
        } else if (i4) {
            std::int32_t v;
            in.read(reinterpret_cast<char*>(&v), 4);
            out[i] = v;
        } else if (i8) {
            std::int64_t v;
            in.read(reinterpret_cast<char*>(&v), 8);
            out[i] = double(v);
        }
    }
    if (!(f4 || i4 || i8)) Expect(false, "unsupported dtype in " + p.string());
    if (shape) *shape = s;
    return out;
}
std::vector<float> F(const std::vector<double>& v) { return std::vector<float>(v.begin(), v.end()); }
std::vector<u::Vec3> V3(const std::vector<double>& v) {
    std::vector<u::Vec3> o(v.size() / 3);
    for (std::size_t i = 0; i < o.size(); ++i) o[i] = {float(v[3 * i]), float(v[3 * i + 1]), float(v[3 * i + 2])};
    return o;
}

void Compare(const std::string& what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    if (got.size() != ref.size()) {
        Expect(false, what + ": size " + std::to_string(got.size()) + " vs " + std::to_string(ref.size()));
        return;
    }
    double num = 0, den = 0, mx = 0, rmx = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        mx = std::max(mx, std::fabs(d));
        rmx = std::max(rmx, std::fabs(ref[i]));
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    std::cout << std::setprecision(4) << "  " << what << ": rel. L2 " << rel << ", max |diff| " << mx << " (max |ref| " << rmx
              << ")\n";
    Expect(rel < tol, what + " above tolerance " + std::to_string(tol));
}

class MemWatch {
public:
    MemWatch() {
        std::size_t f = 0, t = 0;
        (void)hipMemGetInfo(&f, &t);
        base_ = t - f;
        peak_ = base_;
        th_ = std::thread([this] {
            while (!stop_) {
                std::size_t f2 = 0, t2 = 0;
                if (hipMemGetInfo(&f2, &t2) == hipSuccess) peak_ = std::max<std::size_t>(peak_, t2 - f2);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
    }
    ~MemWatch() {
        stop_ = true;
        th_.join();
    }
    double peak_gb() const { return double(peak_.load()) / (1u << 30); }
    double base_gb() const { return double(base_) / (1u << 30); }

private:
    std::size_t base_ = 0;
    std::atomic<std::size_t> peak_{0};
    std::atomic<bool> stop_{false};
    std::thread th_;
};

double host_peak_gb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return double(pmc.PeakWorkingSetSize) / (1u << 30);
#endif
    return 0;
}

// ------------------------------------------------------------------------------------------------
int Parity(const fs::path& wdir, const fs::path& ref) {
    std::string err;
    // ---- skeleton
    {
        std::cout << "skeleton network\n";
        auto t0 = std::chrono::steady_clock::now();
        auto net = u::CreateSkeletonNet(wdir / "unirig_skeleton.safetensors", &err);
        if (!net) {
            std::cerr << err << '\n';
            return 2;
        }
        std::cout << "  load " << Seconds(t0) << " s, " << net->device_bytes() / 1e9 << " GB\n";
        const auto P = V3(Npy(ref / "ar_points.npy")), N = V3(Npy(ref / "ar_normals.npy"));
        std::vector<float> cond;
        t0 = std::chrono::steady_clock::now();
        Expect(net->Encode(P, N, &cond, &err), err);
        std::cout << "  encode " << Seconds(t0) << " s\n";
        Compare("Michelangelo condition [1024, 1024]", cond, Npy(ref / "ar_cond.npy"), 1e-3);
        // teacher forcing on the reference greedy sequence
        const auto ids_d = Npy(ref / "ar_tokens_greedy.npy");
        std::vector<int> ids(ids_d.begin(), ids_d.end());
        std::vector<std::size_t> ls;
        const auto tf = Npy(ref / "ar_tf_logits_greedy.npy", &ls);
        {
            auto dec = net->Decoder("articulationxl");
            std::vector<float> lg, all;
            Expect(dec->Prefill(&lg, &err), err);
            all.insert(all.end(), lg.begin(), lg.end());
            for (std::size_t i = 2; i + 1 < ids.size(); ++i) {
                Expect(dec->Step({0}, {ids[i]}, &lg, &err), err);
                all.insert(all.end(), lg.begin(), lg.end());
            }
            Compare("OPT logits, teacher forcing [" + std::to_string(ls[0]) + ", 267]", all, tf, 1e-3);
            int agree = 0;
            for (std::size_t r = 0; r < ls[0]; ++r) {
                const auto* a = all.data() + r * 267;
                const auto* b = tf.data() + r * 267;
                agree += int(std::max_element(a, a + 267) - a) == int(std::max_element(b, b + 267) - b);
            }
            std::cout << "  argmax agreement " << agree << " / " << ls[0] << '\n';
        }
        {
            auto dec = net->Decoder("articulationxl");
            u::DecodeOptions o;
            o.greedy = true;
            std::vector<int> got;
            t0 = std::chrono::steady_clock::now();
            Expect(u::decode_tokens(*dec, o, &got, &err), err);
            std::cout << "  greedy decode " << got.size() << " tokens in " << Seconds(t0) << " s, reference " << ids.size()
                      << (got == ids ? " (identical)" : " (DIFFERENT)") << '\n';
            Expect(got == ids, "greedy token sequence differs from the reference");
        }
        {
            auto dec = net->Decoder("articulationxl");
            u::DecodeOptions o;
            o.seed = 7;
            std::vector<int> got;
            t0 = std::chrono::steady_clock::now();
            Expect(u::decode_tokens(*dec, o, &got, &err), err);
            u::Skeleton sk;
            const bool ok = u::detokenize(got, &sk, &err);
            Expect(ok, "beam sample detokenize: " + err);
            std::cout << "  beam sampling (15 beams) " << got.size() << " tokens, " << sk.joints.size() << " bones in "
                      << Seconds(t0) << " s\n";
        }
    }
    gufo::hi3d::gpu::trim_cache();
    // ---- voxel skin (CPU) on the reference mesh / joints
    const auto mv = V3(Npy(ref / "mesh_vertices.npy"));
    const auto mf_d = Npy(ref / "mesh_faces.npy");
    u::PreparedMesh m;
    m.vertices = mv;
    m.faces.resize(mf_d.size() / 3);
    for (std::size_t i = 0; i < m.faces.size(); ++i)
        m.faces[i] = {std::int32_t(mf_d[3 * i]), std::int32_t(mf_d[3 * i + 1]), std::int32_t(mf_d[3 * i + 2])};
    m.vertex_normals = V3(Npy(ref / "mesh_vnormals.npy"));
    m.face_normals = V3(Npy(ref / "mesh_fnormals.npy"));
    const auto joints = V3(Npy(ref / "skin_joints.npy"));
    const auto par_d = Npy(ref / "skin_parents.npy");
    const std::vector<int> parents(par_d.begin(), par_d.end());
    const int J = int(joints.size());
    {
        std::cout << "voxel skin (CPU)\n";
        auto t0 = std::chrono::steady_clock::now();
        const auto cells = u::voxelize_inside(m.vertices, m.faces, 196);
        std::vector<std::size_t> gs;
        Npy(ref / "skin_grid_coords.npy", &gs);
        std::cout << "  inside cells " << cells.size() << " (reference " << gs[0] << ")\n";
        Expect(cells.size() == gs[0], "voxel count differs");
        std::vector<float> vs;
        std::size_t nvox = 0;
        u::VoxelSkinOptions vo;
        Expect(u::voxel_skin(m, joints, vo, &vs, &nvox, &err), err);
        std::cout << "  voxel_skin " << Seconds(t0) << " s\n";
        Compare("voxel_skin on the mesh [V, J]", vs, Npy(ref / "skin_voxel_skin_mesh.npy"), 1e-3);
    }
    // ---- skin network on the reference samples
    {
        std::cout << "skin network\n";
        auto t0 = std::chrono::steady_clock::now();
        auto net = u::CreateSkinNet(wdir / "unirig_skin.safetensors", &err);
        if (!net) {
            std::cerr << err << '\n';
            return 2;
        }
        std::cout << "  load " << Seconds(t0) << " s, " << net->device_bytes() / 1e9 << " GB\n";
        const auto P = V3(Npy(ref / "skin_points.npy")), N = V3(Npy(ref / "skin_normals.npy"));
        const auto vs = F(Npy(ref / "skin_voxel_skin.npy"));
        std::vector<float> skin;
        u::SkinTaps taps;
        MemWatch mem;
        t0 = std::chrono::steady_clock::now();
        Expect(net->Predict(P, N, vs, joints, &skin, &taps, &err), err);
        std::cout << "  predict " << Seconds(t0) << " s, GPU peak " << mem.peak_gb() << " GB (base " << mem.base_gb() << ")\n";
        Compare("PTv3 features [N, 384]", taps.ptv3, Npy(ref / "skin_ptv3.npy"), 2e-3);
        Compare("feat_map [N, 768]", taps.feat_map, Npy(ref / "skin_feat_map.npy"), 2e-3);
        Compare("global latents [1024, 768]", taps.global, Npy(ref / "skin_global.npy"), 1e-3);
        Compare("bone features [J, 768]", taps.bone, Npy(ref / "skin_bone.npy"), 1e-3);
        Compare("mesh-bone attention [N, 768]", taps.mesh_attn, Npy(ref / "skin_mesh_attn.npy"), 2e-3);
        // voxel mask as in the pipeline
        const std::size_t n = P.size();
        std::vector<float> mask = vs;
        for (int i = 0; i < J; ++i)
            if (parents[i] >= 0)
                for (std::size_t v = 0; v < n; ++v) mask[v * J + parents[i]] += mask[v * J + i];
        for (std::size_t v = 0; v < n; ++v) {
            double s = 0;
            for (int j = 0; j < J; ++j) {
                const double mk = mask[v * J + j];
                skin[v * J + j] = float(skin[v * J + j] * mk * mk * mk);
                s += skin[v * J + j];
            }
            for (int j = 0; j < J; ++j) skin[v * J + j] = float(skin[v * J + j] / s);
        }
        const auto ref_pred = Npy(ref / "skin_pred.npy");
        Compare("skin weights on the samples [N, J]", skin, ref_pred, 5e-3);
        double mx = 0;
        for (std::size_t i = 0; i < skin.size(); ++i) mx = std::max(mx, std::fabs(skin[i] - ref_pred[i]));
        std::cout << "  max |skin diff| " << mx << '\n';
        t0 = std::chrono::steady_clock::now();
        const auto rs = u::reskin(P, F(ref_pred), m, parents, J);
        std::cout << "  reskin " << Seconds(t0) << " s\n";
        Compare("reskin on the mesh vertices (from the reference samples) [V, J]", rs, Npy(ref / "skin_reskin.npy"), 1e-4);
    }
    std::cout << (failures ? "FAILED: " : "OK: ") << failures << " failure(s)\n";
    return failures ? 1 : 0;
}

int Rig(const fs::path& wdir, const fs::path& in, const fs::path& outp, std::uint64_t seed, const std::string& cls,
        bool greedy) {
    std::string err;
    MemWatch mem;
    auto t0 = std::chrono::steady_clock::now();
    auto a = u::CreateSkeletonNet(wdir / "unirig_skeleton.safetensors", &err);
    auto b = a ? u::CreateSkinNet(wdir / "unirig_skin.safetensors", &err) : nullptr;
    if (!a || !b) {
        std::cerr << err << '\n';
        return 2;
    }
    const double load = Seconds(t0);
    std::ifstream f(in, std::ios::binary);
    const std::vector<std::uint8_t> glb((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    u::RigOptions o;
    o.seed = seed;
    o.cls = cls;
    o.greedy = greedy;
    u::RigResult r;
    t0 = std::chrono::steady_clock::now();
    if (!u::rig_glb(*a, *b, glb, o, &r, &err)) {
        std::cerr << "rig failed: " << err << '\n';
        return 1;
    }
    const double total = Seconds(t0);
    std::ofstream(outp, std::ios::binary).write(reinterpret_cast<const char*>(r.glb.data()), std::streamsize(r.glb.size()));
    std::cout << "rigged " << in.string() << " -> " << outp.string() << "\n";
    std::cout << "  vertices " << r.vertices << " (welded " << r.welded_vertices << "), faces " << r.faces << ", inside voxels "
              << r.voxels << "\n";
    std::cout << "  tokens " << r.tokens.size() << ", bones " << r.skeleton.joints.size() << ", class '" << r.skeleton.cls << "'\n";
    std::cout << "  load " << load << " s; job " << total << " s: prepare " << r.seconds_prepare << ", encode " << r.seconds_encode
              << ", tokens " << r.seconds_tokens << ", voxel skin " << r.seconds_voxel << ", skin net " << r.seconds_skin
              << ", reskin " << r.seconds_reskin << ", export " << r.seconds_export << "\n";
    std::cout << "  GPU peak " << mem.peak_gb() << " GB (base before load " << mem.base_gb() << " GB), host peak working set "
              << host_peak_gb() << " GB\n";
    for (std::size_t j = 0; j < r.skeleton.joints.size(); ++j)
        std::cout << "    " << j << " " << r.skeleton.names[j] << " parent " << r.skeleton.parents[j] << " at (" << r.skeleton.joints[j][0]
                  << ", " << r.skeleton.joints[j][1] << ", " << r.skeleton.joints[j][2] << ")\n";
    for (const auto& w : r.warnings) std::cout << "  warning: " << w << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "parity" && argc >= 4) return Parity(argv[2], argv[3]);
    if (mode == "rig" && argc >= 5)
        return Rig(argv[2], argv[3], argv[4], argc > 5 ? std::stoull(argv[5]) : 42, argc > 6 ? argv[6] : "articulationxl",
                   argc > 7 && std::string(argv[7]) == "greedy");
    std::cerr << "usage: unirig_gpu_test parity <weights dir> <ref dir>\n"
                 "       unirig_gpu_test rig <weights dir> <in.glb> <out.glb> [seed] [articulationxl|vroid] [greedy]\n";
    return 2;
}
