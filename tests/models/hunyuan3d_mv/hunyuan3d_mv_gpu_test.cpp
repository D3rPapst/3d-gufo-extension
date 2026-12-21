// Hunyuan3D-2mv GPU checks (HIP build, run in a GPU pause; not registered with ctest).
//   hunyuan3d_mv_gpu_test tiny
//       HIP (BF16) against the tiny PyTorch dumps in data/ (DINOv2 SwiGLU + view embedding, DiT normal
//       and turbo), as the CPU test does in FP32.
//   hunyuan3d_mv_gpu_test real FILE [--cpu]
//       Real converted file: DINOv2-giant on one 518 px view and the DiT at full size (3072 latents,
//       4 x 1370 image tokens), zero-padded fused attention against the plain path, timings.
//       --cpu adds the DiT at 256 latents + 300 image tokens against the FP32 CPU reference (minutes).
//   hunyuan3d_mv_gpu_test generate FILE OUT_DIR front=A.png [left=B.png back=C.png right=D.png]
//                         [steps=N] [seed=S] [guidance=G] [resolution=R]
//       Whole pipeline -> OUT_DIR/<variant>-s<seed>.glb, -preview.png (3 views), -turntable.png (8 views,
//       yaw 0..315 in 45 degree steps, 256 px each, for the blind comparison page) and -timings.json.
// AI-assisted (Claude Code), 2026-12-21.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <gufo/ext/image.hpp>

#include "src/models/gufo3d/tensor_file.hpp"
#include "src/models/hunyuan3d_mv/hip.hpp"
#include "src/models/hunyuan3d_mv/model.hpp"
#include "src/models/hunyuan3d_mv/pipeline.hpp"
#include "src/models/triposg/mesh_preview.hpp"
#include "src/models/triposg/npy.hpp"

#ifndef HY3DMV_TEST_DATA
#error "HY3DMV_TEST_DATA must name tests/models/hunyuan3d_mv/data"
#endif

namespace mv = gufo::hunyuan3d_mv;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

int failures = 0;

void Expect(bool c, const std::string& what) {
    std::cout << (c ? "  ok    " : "  FAIL  ") << what << '\n' << std::flush;
    if (!c) ++failures;
}

double RelL2(const std::vector<float>& a, const std::vector<float>& r) {
    if (a.size() != r.size()) return 1e9;
    double n = 0, d = 0;
    for (std::size_t i = 0; i < r.size(); ++i) {
        n += (static_cast<double>(a[i]) - r[i]) * (static_cast<double>(a[i]) - r[i]);
        d += static_cast<double>(r[i]) * r[i];
    }
    return std::sqrt(n / (d > 0 ? d : 1e-30));
}

double Seconds(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::vector<float> Load(const fs::path& path, std::vector<std::size_t>* shape = nullptr) {
    std::vector<float> d;
    std::vector<std::size_t> s;
    std::string e;
    if (!gufo::triposg::npy::read_f32(path, &d, &s, &e)) Expect(false, e);
    if (shape) *shape = s;
    return d;
}

int Tiny() {
    const fs::path data(HY3DMV_TEST_DATA);
    for (const std::string variant : {"normal", "turbo"}) {
        const fs::path file = data / ("dit_" + variant + ".safetensors");
        mv::FileInfo info;
        std::string e;
        if (!mv::read_file_info(file, &info, &e)) { Expect(false, e); continue; }
        auto nets = mv::NetworksHip::Create(file, info, &e);
        if (!nets) { Expect(false, e); continue; }
        if (variant == "normal") {
            const auto pixels = Load(data / "dino_pixels.npy"), ref = Load(data / "dino_tokens.npy");
            const auto ids_f = Load(data / "dino_views.npy");
            std::vector<int> ids;
            for (float f : ids_f) ids.push_back(static_cast<int>(f));
            const int S = info.dino.image_size();
            std::vector<float> all;
            for (std::size_t v = 0; v < ids.size(); ++v) {
                std::vector<float> tokens;
                if (!nets->EncodeView(pixels.data() + v * 3 * S * S, &tokens, &e)) { Expect(false, e); return 1; }
                all.insert(all.end(), tokens.begin(), tokens.end());
            }
            mv::add_view_embedding(&all, ids, info.dino.tokens(), info.dino.width);
            const double rel = RelL2(all, ref);
            Expect(rel < 0.02, "HIP DINOv2 + view embedding vs PyTorch: rel " + std::to_string(rel));
        }
        std::vector<std::size_t> xs, cs;
        const auto x = Load(data / "dit_x.npy", &xs), cond = Load(data / "dit_cond.npy", &cs), t = Load(data / "dit_t.npy");
        const auto ref = Load(data / ("dit_v_" + variant + ".npy"));
        std::vector<float> v;
        if (!nets->SetCondition(cond, static_cast<int>(cs[0]), &e) ||
            !nets->Forward(x.data(), static_cast<int>(xs[0]), false, t[0], 5.f, &v, &e)) {
            Expect(false, e);
            continue;
        }
        const double rel = RelL2(v, ref);
        Expect(rel < 0.03, "HIP DiT " + variant + " vs PyTorch: rel " + std::to_string(rel));
    }
    return failures ? 1 : 0;
}

std::vector<float> Randn(std::size_t n, unsigned seed, float scale) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.f, scale);
    std::vector<float> v(n);
    for (auto& e : v) e = d(g);
    return v;
}

int Real(const fs::path& file, bool cpu) {
    mv::FileInfo info;
    std::string e;
    if (!mv::read_file_info(file, &info, &e)) { Expect(false, e); return 1; }
    std::cout << "variant " << info.variant << ", DINO " << info.dino.layers << "x" << info.dino.width << ", DiT "
              << info.dit.depth << "+" << info.dit.single << " blocks, VAE layers " << info.vae_layers << '\n';
    auto nets = mv::NetworksHip::Create(file, info, &e);
    if (!nets) { Expect(false, e); return 1; }
    const int S = info.dino.image_size(), T = info.dino.tokens();
    // DINO on a smooth synthetic image, padded vs plain attention.
    std::vector<float> pixels(static_cast<std::size_t>(3) * S * S);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < S; ++y)
            for (int x = 0; x < S; ++x)
                pixels[(static_cast<std::size_t>(c) * S + y) * S + x] =
                    std::sin(0.02f * x * (c + 1)) + std::cos(0.015f * y) - 0.3f * c;
    std::vector<float> tok_pad, tok_plain;
    auto t0 = Clock::now();
    if (!nets->EncodeView(pixels.data(), &tok_pad, &e)) { Expect(false, e); return 1; }
    const double first = Seconds(t0);
    t0 = Clock::now();
    if (!nets->EncodeView(pixels.data(), &tok_pad, &e)) { Expect(false, e); return 1; }
    std::cout << "  DINO one view: first " << first << " s (with upload), then " << Seconds(t0) << " s\n";
    nets->set_pad_heads(false);
    if (!nets->EncodeView(pixels.data(), &tok_plain, &e)) { Expect(false, e); return 1; }
    nets->set_pad_heads(true);
    double rel = RelL2(tok_pad, tok_plain);
    Expect(rel < 0.02, "DINO padded fused attention vs plain: rel " + std::to_string(rel));
    // DiT at full size.
    const int N = mv::Config::latent_tokens, C = 4 * T;
    const auto x = Randn(static_cast<std::size_t>(N) * info.dit.in_channels, 1, 1.f);
    std::vector<float> cond;
    for (int v = 0; v < 4; ++v) cond.insert(cond.end(), tok_pad.begin(), tok_pad.end());
    mv::add_view_embedding(&cond, {0, 1, 2, 3}, T, info.dino.width);
    std::vector<float> v_pad, v_plain;
    if (!nets->SetCondition(cond, C, &e)) { Expect(false, e); return 1; }
    t0 = Clock::now();
    if (!nets->Forward(x.data(), N, false, 0.5f, 5.f, &v_pad, &e)) { Expect(false, e); return 1; }
    const double dfirst = Seconds(t0);
    t0 = Clock::now();
    if (!nets->Forward(x.data(), N, false, 0.5f, 5.f, &v_pad, &e)) { Expect(false, e); return 1; }
    std::cout << "  DiT 3072 + " << C << " tokens: first " << dfirst << " s, then " << Seconds(t0) << " s per call\n";
    nets->set_pad_heads(false);
    t0 = Clock::now();
    if (!nets->Forward(x.data(), N, false, 0.5f, 5.f, &v_plain, &e)) { Expect(false, e); return 1; }
    std::cout << "  DiT plain attention: " << Seconds(t0) << " s per call\n";
    nets->set_pad_heads(true);
    rel = RelL2(v_pad, v_plain);
    Expect(rel < 0.03, "DiT padded fused attention vs plain: rel " + std::to_string(rel));
    std::cout << "  GPU weights " << nets->weight_bytes() / (1u << 20) << " MiB\n";
    if (cpu) {
        gufo::models::gufo3d::TensorFile f;
        if (!f.Open(file, &e)) { Expect(false, e); return 1; }
        const int n = 256, c = 300;
        const auto xs = Randn(static_cast<std::size_t>(n) * info.dit.in_channels, 2, 1.f);
        const std::vector<float> cs(cond.begin(), cond.begin() + static_cast<std::ptrdiff_t>(c) * info.dino.width);
        std::vector<float> vg, vc;
        if (!nets->SetCondition(cs, c, &e) || !nets->Forward(xs.data(), n, false, 0.3f, 5.f, &vg, &e)) { Expect(false, e); return 1; }
        t0 = Clock::now();
        if (!mv::dit_forward_cpu(f, info.dit, xs.data(), n, cs.data(), c, 0.3f, 5.f, &vc, &e)) { Expect(false, e); return 1; }
        rel = RelL2(vg, vc);
        Expect(rel < 0.05, "DiT HIP vs FP32 CPU (256 + 300 tokens, " + std::to_string(Seconds(t0)) + " s CPU): rel " +
                               std::to_string(rel));
    }
    return failures ? 1 : 0;
}

int Generate(const fs::path& file, const fs::path& out, int argc, char** argv) {
    std::vector<std::vector<std::uint8_t>> pixels;
    std::vector<mv::View> views;
    mv::GenerateOptions o;
    o.steps = 0;
    o.guidance = 5.f;
    o.seed = 12345;
    o.resolution = 512;
    o.preview = true;
    o.keep_mesh = true;   // for the turntable strip
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        const auto eq = a.find('=');
        if (eq == std::string::npos) { Expect(false, "bad argument " + a); return 2; }
        const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
        if (k == "steps") { o.steps = std::atoi(v.c_str()); continue; }
        if (k == "seed") { o.seed = std::strtoull(v.c_str(), nullptr, 10); continue; }
        if (k == "guidance") { o.guidance = std::strtof(v.c_str(), nullptr); continue; }
        if (k == "resolution") { o.resolution = std::atoi(v.c_str()); continue; }
        const int id = mv::view_index(k);
        if (id < 0) { Expect(false, "unknown view tag " + k); return 2; }
        std::ifstream in(fs::path(v), std::ios::binary);
        std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        try {
            auto img = gufo::core::DecodeImageRgba(std::span<const std::uint8_t>(bytes));
            pixels.push_back(std::move(img.rgba));
            views.push_back({nullptr, static_cast<int>(img.width), static_cast<int>(img.height), id});
        } catch (const std::exception& ex) {
            Expect(false, v + ": " + ex.what());
            return 2;
        }
    }
    for (std::size_t i = 0; i < views.size(); ++i) views[i].rgba = pixels[i].data();
    std::string e;
    auto t0 = Clock::now();
    auto pipe = mv::Pipeline::Load(file, &e);
    if (!pipe) { Expect(false, e); return 1; }
    if (o.steps == 0) o.steps = pipe->info().turbo() ? mv::Config::default_steps_turbo : mv::Config::default_steps_normal;
    mv::GenerateResult r;
    int last = -1;
    const auto progress = [&](const std::string& phase, int done, int total) {
        const int pct = total > 0 ? 100 * done / total : 0;
        if (pct / 10 != last / 10) std::cout << "  " << phase << " " << pct << " %\n" << std::flush;
        last = pct;
    };
    if (!pipe->Generate(views, o, progress, nullptr, &r, &e)) { Expect(false, e); return 1; }
    const double total = Seconds(t0);
    fs::create_directories(out);
    const std::string stem = pipe->info().variant + "-s" + std::to_string(o.seed);
    std::ofstream(out / (stem + ".glb"), std::ios::binary).write(reinterpret_cast<const char*>(r.glb.data()),
                                                                 static_cast<std::streamsize>(r.glb.size()));
    if (!r.preview_png.empty())
        std::ofstream(out / (stem + "-preview.png"), std::ios::binary)
            .write(reinterpret_cast<const char*>(r.preview_png.data()), static_cast<std::streamsize>(r.preview_png.size()));
    {  // turntable strip: 8 views around the vertical axis
        gufo::triposg::Mesh mesh;
        for (std::size_t k = 0; k + 2 < r.mesh.positions.size(); k += 3)
            mesh.vertices.push_back({r.mesh.positions[k], r.mesh.positions[k + 1], r.mesh.positions[k + 2]});
        for (std::size_t k = 0; k + 2 < r.mesh.indices.size(); k += 3)
            mesh.faces.push_back({r.mesh.indices[k], r.mesh.indices[k + 1], r.mesh.indices[k + 2]});
        gufo::triposg::PreviewOptions po;
        po.size = 256;
        po.yaw_degrees = {0.f, 45.f, 90.f, 135.f, 180.f, 225.f, 270.f, 315.f};
        po.pitch_degrees = 15.f;
        int w = 0, h = 0;
        const auto rgb = gufo::triposg::render_preview(mesh, po, &w, &h);
        std::string pe;
        if (!gufo::triposg::write_png_rgb(out / (stem + "-turntable.png"), rgb.data(), w, h, &pe)) Expect(false, pe);
    }
    char json[1024];
    std::snprintf(json, sizeof json,
                  "{\"variant\":\"%s\",\"views\":%zu,\"steps\":%d,\"seed\":%llu,\"model_calls\":%d,\"encode\":%.2f,"
                  "\"denoise\":%.2f,\"decode\":%.2f,\"mesh\":%.2f,\"total_with_load\":%.2f,\"faces\":%zu,\"closed\":%s,"
                  "\"bbox_min\":[%.4f,%.4f,%.4f],\"bbox_max\":[%.4f,%.4f,%.4f]}\n",
                  pipe->info().variant.c_str(), views.size(), o.steps, static_cast<unsigned long long>(o.seed),
                  pipe->last_stats().model_calls, r.seconds_encode, r.seconds_denoise, r.seconds_decode, r.seconds_mesh,
                  total, r.faces, r.closed ? "true" : "false", r.bbox_min[0], r.bbox_min[1], r.bbox_min[2], r.bbox_max[0],
                  r.bbox_max[1], r.bbox_max[2]);
    std::ofstream(out / (stem + "-timings.json")) << json;
    std::cout << json;
    Expect(r.faces > 1000 && r.closed, "mesh with faces, closed");
    return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "tiny";
    if (mode == "tiny") return Tiny();
    if (mode == "real" && argc > 2) return Real(argv[2], argc > 3 && std::string(argv[3]) == "--cpu");
    if (mode == "generate" && argc > 4) return Generate(argv[2], argv[3], argc - 4, argv + 4);
    std::cerr << "usage: hunyuan3d_mv_gpu_test tiny | real FILE [--cpu] | generate FILE OUT_DIR front=PNG [left=..] "
                 "[back=..] [right=..] [steps=N] [seed=S] [guidance=G] [resolution=R]\n";
    return 2;
}
