// GPU checks of Direct3D-V3 against the PyTorch probe (tools/direct3d_v3/referenz/run_probe.py,
// FP32 on the GPU, --dump) and whole runs with timings. Built on request, run in a GPU pause.
//
//   D3V3_WEIGHTS_DIR   wushuang98/Direct3D-V3-1.1 snapshot
//   D3V3_DINO_DIR      facebook/dinov3-vith16plus-pretrain-lvd1689m snapshot (default: searched)
//   D3V3_DUMP_DIR      probe dump directory (stages dino, forward)
//   D3V3_IMAGE_RGBA    raw RGBA: int32 width, int32 height, then w * h * 4 bytes (stage run)
//   D3V3_MESH_GLB      coarse mesh (stage run)
//   D3V3_OUT           output GLB (stage run); D3V3_RES (1024), D3V3_SEED (2026), D3V3_MAX_TOKENS,
//                      D3V3_STEPS, D3V3_TARGET_FACES (4000000), D3V3_BF16_TIME (1)
//
//   direct3d_v3_gpu_test dino forward run
// Written with AI assistance (Claude Code), 2026-12-13.
#include <hip/hip_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "src/models/direct3d_v3/dino.hpp"
#include "src/models/direct3d_v3/dit.hpp"
#include "src/models/direct3d_v3/pipeline.hpp"
#include "src/models/direct3d_v3/preprocess.hpp"
#include "src/models/direct3d_v3/runner.hpp"
#include "src/models/hi3d/hip_ops.hpp"
#include "src/models/trellis2/glb_writer.hpp"
#include "src/models/trellis2/mesh_post.hpp"
#include "src/models/trellis2/npy.hpp"

namespace d = gufo::direct3d_v3;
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
std::string Env(const char* k, const std::string& def = "") {
    const char* v = std::getenv(k);
    return v ? std::string(v) : def;
}
std::vector<float> Npy(const fs::path& p, std::vector<std::size_t>* shape = nullptr) {
    std::vector<float> v;
    std::vector<std::size_t> s;
    std::string e;
    if (!gufo::trellis2::npy::read_f32(p, &v, &s, &e)) Expect(false, e);
    if (shape) *shape = s;
    return v;
}
// relative L2 error and max abs difference
void Compare(const std::string& what, const std::vector<float>& got, const std::vector<float>& ref, double tol) {
    if (got.size() != ref.size()) {
        Expect(false, what + ": size " + std::to_string(got.size()) + " vs " + std::to_string(ref.size()));
        return;
    }
    double num = 0, den = 0, mx = 0, ref_max = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double dd = static_cast<double>(got[i]) - ref[i];
        num += dd * dd;
        den += static_cast<double>(ref[i]) * ref[i];
        mx = std::max(mx, std::fabs(dd));
        ref_max = std::max(ref_max, std::fabs(static_cast<double>(ref[i])));
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    std::cout << std::setprecision(3) << "  " << what << ": rel. L2 " << rel << ", max |diff| " << mx << " (max |ref| " << ref_max << ")\n";
    Expect(rel < tol, what + " above tolerance " + std::to_string(tol));
}
std::vector<d::PatchCoord> Coords(const std::vector<float>& f) {
    std::vector<d::PatchCoord> c(f.size() / 3);
    for (std::size_t i = 0; i < c.size(); ++i)
        c[i] = {static_cast<std::int32_t>(f[3 * i]), static_cast<std::int32_t>(f[3 * i + 1]), static_cast<std::int32_t>(f[3 * i + 2])};
    return c;
}

// Peak device memory in use while a stage runs (hipMemGetInfo polled every 50 ms).
class MemWatch {
public:
    MemWatch() {
        std::size_t free_b = 0, total = 0;
        (void)hipMemGetInfo(&free_b, &total);
        total_ = total;
        base_ = total - free_b;
        peak_ = base_;
        thread_ = std::thread([this] {
            while (!stop_) {
                std::size_t f = 0, t = 0;
                if (hipMemGetInfo(&f, &t) == hipSuccess) peak_ = std::max<std::size_t>(peak_, t - f);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
    }
    ~MemWatch() {
        stop_ = true;
        thread_.join();
    }
    double peak_gb() const { return static_cast<double>(peak_.load()) / (1u << 30); }
    double base_gb() const { return static_cast<double>(base_) / (1u << 30); }
    void reset() { peak_ = base_; }

private:
    std::size_t total_ = 0, base_ = 0;
    std::atomic<std::size_t> peak_{0};
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

class TestBackend final : public d::Backend {
public:
    TestBackend(fs::path dir, fs::path dino) : dir_(std::move(dir)), dino_dir_(std::move(dino)) {}
    bool Encode(const std::vector<float>& pixels, int size, std::vector<float>* f, int* tokens, std::string* e) override {
        if (!dino_) dino_ = d::DinoHip::Create(dino_dir_, e);
        return dino_ && dino_->Encode(pixels, size, f, tokens, e);
    }
    bool PrepareStage(const d::StageConfig& s, std::string* e) override {
        dit_.reset();
        gufo::hi3d::gpu::trim_cache();
        dit_ = d::DitHip::Create(dir_ / ("shape_transformers_" + std::to_string(s.resolution)) / "model.safetensors", s, e);
        return dit_ != nullptr;
    }
    bool SetCondition(const std::vector<float>& f, int t, std::string* e) override { return dit_->SetCondition(f, t, e); }
    bool SetCoords(const std::vector<d::PatchCoord>& c, std::string* e) override { return dit_->SetCoords(c, e); }
    bool Predict(const std::vector<float>& x, float t, bool neg, std::vector<float>* o, std::string* e) override {
        return dit_->Predict(x, t, neg, o, nullptr, e);
    }

private:
    fs::path dir_, dino_dir_;
    std::unique_ptr<d::DinoHip> dino_;
    std::unique_ptr<d::DitHip> dit_;
};

fs::path DinoDir(const fs::path& weights) {
    const std::string e = Env("D3V3_DINO_DIR");
    return e.empty() ? d::find_image_encoder(weights) : fs::path(e);
}

void StageDino(const fs::path& weights, const fs::path& dump) {
    std::cout << "[dino] DINOv3 ViT-H+ at 512 against the probe\n";
    std::string e;
    auto t0 = std::chrono::steady_clock::now();
    auto dino = d::DinoHip::Create(DinoDir(weights), &e);
    if (!dino) {
        Expect(false, "DinoHip: " + e);
        return;
    }
    std::cout << "  loaded " << (dino->device_bytes() >> 20) << " MiB in " << Seconds(t0) << " s\n";
    std::vector<std::size_t> sh;
    auto pixels = Npy(dump / "pixels_stage.npy", &sh);   // resized, before the encoder's Normalize
    if (sh.size() != 3) return;
    static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f}, kStd[3] = {0.229f, 0.224f, 0.225f};
    const std::size_t plane = sh[1] * sh[2];
    for (std::size_t i = 0; i < pixels.size(); ++i) pixels[i] = (pixels[i] - kMean[i / plane]) / kStd[i / plane];
    std::vector<float> f;
    int tokens = 0;
    t0 = std::chrono::steady_clock::now();
    Expect(dino->Encode(pixels, static_cast<int>(sh[1]), &f, &tokens, &e), "Encode: " + e);
    std::cout << "  encode " << Seconds(t0) << " s, " << tokens << " tokens\n";
    Compare("features [T, 5120]", f, Npy(dump / "context_512.npy"), 2e-3);
}

void StageForward(const fs::path& weights, const fs::path& dump) {
    std::cout << "[forward] shape_transformers_512, one call on the probe's token subset (t = 0.2)\n";
    std::string e;
    d::StageConfig st;
    if (!d::LoadStageConfig(weights / "shape_transformers_512" / "config.json", &st, nullptr, &e)) {
        Expect(false, e);
        return;
    }
    auto t0 = std::chrono::steady_clock::now();
    auto dit = d::DitHip::Create(weights / "shape_transformers_512" / "model.safetensors", st, &e);
    if (!dit) {
        Expect(false, "DitHip: " + e);
        return;
    }
    std::cout << "  loaded " << (dit->device_bytes() >> 20) << " MiB in " << Seconds(t0) << " s\n";
    std::vector<std::size_t> sh;
    const auto ctx = Npy(dump / "context_512.npy", &sh);
    Expect(dit->SetCondition(ctx, static_cast<int>(sh[0]), &e), "SetCondition: " + e);
    const auto coords = Coords(Npy(dump / "sub_coords.npy"));
    Expect(dit->SetCoords(coords, &e), "SetCoords: " + e);
    const auto x = Npy(dump / "sub_x.npy");
    for (const char* tag : {"cond", "unc"}) {
        d::DitTrace tr;
        std::vector<float> out;
        t0 = std::chrono::steady_clock::now();
        Expect(dit->Predict(x, 0.2f, std::string(tag) == "unc", &out, &tr, &e), std::string("Predict: ") + e);
        std::cout << " " << tag << " (" << coords.size() << " tokens, " << Seconds(t0) << " s)\n";
        const std::string p = std::string("sub_") + tag + "_";
        Compare("t embedding", tr.temb, Npy(dump / (p + "temb.npy")), 1e-3);
        Compare("x embedder", tr.embed, Npy(dump / (p + "embed.npy")), 2e-3);
        Compare("block 0", tr.block0, Npy(dump / (p + "block0.npy")), 5e-3);
        Compare("block 11", tr.block_mid, Npy(dump / (p + "block11.npy")), 1e-2);
        Compare("block 21", tr.block_last, Npy(dump / (p + "block21.npy")), 2e-2);
        Compare("decoder input", tr.dec_in, Npy(dump / (p + "dec_in.npy")), 1e-5);
        Compare("decoder block 0", tr.dec_rb0, Npy(dump / (p + "dec_rb0.npy")), 2e-2);
        Compare("x0 out", out, Npy(dump / (p + "out.npy")), 2e-2);
    }
}

void StageRun(const fs::path& weights) {
    const std::string img = Env("D3V3_IMAGE_RGBA"), mesh = Env("D3V3_MESH_GLB"), outp = Env("D3V3_OUT");
    if (img.empty() || mesh.empty() || outp.empty()) {
        Expect(false, "run needs D3V3_IMAGE_RGBA, D3V3_MESH_GLB, D3V3_OUT");
        return;
    }
    std::ifstream in(img, std::ios::binary);
    std::vector<std::uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::int32_t wh[2] = {0, 0};
    if (raw.size() >= 8) std::memcpy(wh, raw.data(), 8);
    std::vector<std::uint8_t> rgba(raw.begin() + 8, raw.end());
    if (rgba.size() != static_cast<std::size_t>(wh[0]) * wh[1] * 4) {
        Expect(false, "bad RGBA file");
        return;
    }
    std::ifstream gin(mesh, std::ios::binary);
    std::vector<std::uint8_t> glb((std::istreambuf_iterator<char>(gin)), std::istreambuf_iterator<char>());
    d::Mesh coarse;
    std::string e;
    if (!gufo::trellis2::read_glb(glb, &coarse, &e)) {
        Expect(false, "read_glb: " + e);
        return;
    }
    d::GenerateOptions o;
    o.resolution = std::stoi(Env("D3V3_RES", "1024"));
    o.seed = std::stoull(Env("D3V3_SEED", "2026"));
    o.max_tokens = std::stoi(Env("D3V3_MAX_TOKENS", std::to_string(d::kMaxTokens)));
    o.steps = std::stoi(Env("D3V3_STEPS", "0"));
    o.target_faces = std::stoi(Env("D3V3_TARGET_FACES", std::to_string(d::kDefaultTargetFaces)));
    o.bf16_time = Env("D3V3_BF16_TIME", "1") == "1";
    o.fit_into_input_box = Env("D3V3_FIT_BOX", "1") == "1";
    o.progress = [](const std::string& phase, int done, int total) {
        static std::string last;
        if (phase != last) {
            std::cout << "  " << phase << " (" << done * 100 / std::max(total, 1) << " %)\n" << std::flush;
            last = phase;
        }
    };
    std::vector<d::StageConfig> stages;
    for (int r : d::installed_stages(weights)) {
        d::StageConfig s;
        if (d::LoadStageConfig(weights / ("shape_transformers_" + std::to_string(r)) / "config.json", &s, nullptr, &e))
            stages.push_back(s);
    }
    std::cout << "[run] " << coarse.faces.size() << " coarse faces, resolution " << o.resolution << ", seed " << o.seed
              << ", max_tokens " << o.max_tokens << "\n";
    TestBackend backend(weights, DinoDir(weights));
    MemWatch mem;
    d::GenerateResult g;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = d::generate(backend, coarse, rgba.data(), wh[0], wh[1], stages, o, &g, &e);
    const double total = Seconds(t0);
    Expect(ok, "generate: " + e);
    if (!ok) return;
    std::string we;
    Expect(gufo::trellis2::write_glb_file(outp, g.mesh, &we), "write: " + we);
    const auto ms = gufo::trellis2::mesh_stats(g.mesh);
    std::cout << "  result: " << g.mesh.faces.size() << " faces (" << g.faces_before_simplify << " before simplification), closed "
              << (ms.closed ? "yes" : "no") << ", open edges " << ms.open_edges << ", flipped " << g.flipped << "\n";
    std::cout << "  total " << total << " s, simplify " << g.seconds_simplify << " s, GPU memory in use: base "
              << mem.base_gb() << " GB, peak " << mem.peak_gb() << " GB\n";
    std::ofstream js(fs::path(outp).replace_extension(".json"));
    js << "{\"resolution\":" << o.resolution << ",\"seed\":" << o.seed << ",\"total_s\":" << total
       << ",\"simplify_s\":" << g.seconds_simplify << ",\"faces\":" << g.mesh.faces.size()
       << ",\"faces_before_simplify\":" << g.faces_before_simplify << ",\"closed\":" << (ms.closed ? "true" : "false")
       << ",\"open_edges\":" << ms.open_edges << ",\"gpu_base_gb\":" << mem.base_gb() << ",\"gpu_peak_gb\":" << mem.peak_gb()
       << ",\"stages\":[";
    for (std::size_t i = 0; i < g.stages.size(); ++i) {
        const auto& s = g.stages[i];
        std::cout << "  stage " << s.resolution << ": " << s.tokens << " tokens (fit " << s.fit_attempts << "x, scale "
                  << s.fit_scale << ", " << s.seconds_fit << " s), load " << s.seconds_load << " s, encode "
                  << s.seconds_encode << " s, sampling " << s.seconds_sample << " s (" << s.model_calls << " calls), mesh "
                  << s.seconds_mesh << " s, " << s.faces << " faces, " << s.holes_filled << " holes filled\n";
        js << (i ? "," : "") << "{\"res\":" << s.resolution << ",\"tokens\":" << s.tokens << ",\"fit_s\":" << s.seconds_fit
           << ",\"load_s\":" << s.seconds_load << ",\"encode_s\":" << s.seconds_encode << ",\"sample_s\":" << s.seconds_sample
           << ",\"calls\":" << s.model_calls << ",\"mesh_s\":" << s.seconds_mesh << ",\"faces\":" << s.faces
           << ",\"holes_filled\":" << s.holes_filled << "}";
    }
    js << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path weights = Env("D3V3_WEIGHTS_DIR");
    const fs::path dump = Env("D3V3_DUMP_DIR");
    std::set<std::string> stages;
    for (int i = 1; i < argc; ++i) stages.insert(argv[i]);
    if (stages.empty()) stages = {"dino", "forward"};
    if (weights.empty()) {
        std::cerr << "set D3V3_WEIGHTS_DIR\n";
        return 2;
    }
    if (stages.count("dino")) StageDino(weights, dump);
    gufo::hi3d::gpu::trim_cache();
    if (stages.count("forward")) StageForward(weights, dump);
    gufo::hi3d::gpu::trim_cache();
    if (stages.count("run")) StageRun(weights);
    if (failures == 0) std::cout << "direct3d_v3_gpu_test: all passed\n";
    return failures == 0 ? 0 : 1;
}
