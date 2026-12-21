// Hunyuan3D-2mv: CPU checks against the tiny PyTorch reference in data/ (written by
// tools/hunyuan3d_mv/make_reference.py from the official hy3dgen modules: Hunyuan3DDiT normal and
// guidance-distilled, DinoImageEncoderMV with a SwiGLU Dinov2Model, both schedulers), through the
// converter (dit_*.safetensors are convert_to_gufo.py output).
// AI-assisted (Claude Code), 2026-12-21.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/gufo3d/tensor_file.hpp"
#include "src/models/hunyuan3d_mv/config.hpp"
#include "src/models/hunyuan3d_mv/model.hpp"
#include "src/models/hunyuan3d_mv/pipeline.hpp"
#include "src/models/hunyuan3d/config.hpp"
#include "src/models/triposg/npy.hpp"
#include "src/models/triposg/vae.hpp"

#ifndef HY3DMV_TEST_DATA
#error "HY3DMV_TEST_DATA must name tests/models/hunyuan3d_mv/data"
#endif

namespace mv = gufo::hunyuan3d_mv;
namespace fs = std::filesystem;

namespace {

int failures = 0;
const fs::path kData = fs::path(HY3DMV_TEST_DATA);

void Expect(bool c, const std::string& what) {
    std::cout << (c ? "  ok    " : "  FAIL  ") << what << '\n' << std::flush;
    if (!c) ++failures;
}

std::vector<float> Load(const std::string& name, std::vector<std::size_t>* shape = nullptr) {
    std::vector<float> d;
    std::vector<std::size_t> s;
    std::string e;
    if (!gufo::triposg::npy::read_f32(kData / name, &d, &s, &e)) {
        std::cout << "  FAIL  " << e << '\n';
        ++failures;
    }
    if (shape) *shape = s;
    return d;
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

void Schedules() {
    for (int n : {2, 5, 8, 50}) {
        const auto ref = Load("sched_flow_" + std::to_string(n) + ".npy");
        const auto got = mv::flow_sigmas(n);
        double mx = got.size() == ref.size() ? 0 : 1;
        for (std::size_t i = 0; i < ref.size() && i < got.size(); ++i) mx = std::max(mx, std::fabs(double(got[i]) - ref[i]));
        Expect(mx == 0, "flow sigmas " + std::to_string(n) + " bit-exact");
    }
    for (int n : {1, 2, 5, 8, 50}) {
        const auto ref = Load("sched_cons_" + std::to_string(n) + ".npy");
        const auto got = mv::consistency_sigmas(n);
        double mx = got.size() == ref.size() ? 0 : 1;
        for (std::size_t i = 0; i < ref.size() && i < got.size(); ++i) mx = std::max(mx, std::fabs(double(got[i]) - ref[i]));
        Expect(mx == 0, "consistency sigmas " + std::to_string(n) + " bit-exact (max diff " + std::to_string(mx) + ")");
    }
}

void Views() {
    Expect(mv::view_index("front") == 0 && mv::view_index("left") == 1 && mv::view_index("back") == 2 &&
               mv::view_index("right") == 3 && mv::view_index("top") == -1,
           "view tags front/left/back/right = 0..3");
    std::vector<int> order;
    std::string e;
    Expect(mv::sort_views({3, 0, 2}, &order, &e) && order == std::vector<int>({1, 2, 0}), "sort_views right, front, back");
    Expect(!mv::sort_views({0, 0}, &order, &e) && e.find("front view is given twice") != std::string::npos, "sort_views duplicate");
    Expect(!mv::sort_views({}, &order, &e) && !mv::sort_views({0, 1, 2, 3, 1}, &order, &e) && !mv::sort_views({4}, &order, &e),
           "sort_views empty / too many / bad id");
    const auto e0 = mv::view_embedding(0, 8), e3 = mv::view_embedding(3, 8);
    Expect(e0[0] == 0.f && e0[4] == 1.f && std::fabs(e3[0] - std::sin(3.0)) < 1e-7, "view embedding sin | cos");
}

void FileInfo(const std::string& variant, mv::FileInfo* info) {
    std::string e;
    const bool ok = mv::read_file_info(kData / ("dit_" + variant + ".safetensors"), info, &e);
    Expect(ok, "read_file_info " + variant + (ok ? "" : ": " + e));
    if (!ok) return;
    Expect(info->variant == variant && info->turbo() == (variant == "turbo") && info->dit.guidance_embed == info->turbo(),
           variant + ": variant, scheduler, guidance embedder");
    Expect(info->dit.width == 32 && info->dit.heads == 2 && info->dit.depth == 2 && info->dit.single == 2 &&
               info->dit.mlp == 128 && info->dit.in_channels == 8 && info->dit.context == 32,
           variant + ": DiT shape from the tensors");
    Expect(info->dino.width == 32 && info->dino.heads == 2 && info->dino.layers == 2 && info->dino.mlp == 88 &&
               info->dino.grid == 2 && info->vae_layers == 0,
           variant + ": DINO shape from the tensors");
}

void Dino(const mv::FileInfo& info) {
    gufo::models::gufo3d::TensorFile f;
    std::string e;
    if (!f.Open(kData / "dit_normal.safetensors", &e)) { Expect(false, e); return; }
    std::vector<std::size_t> ps;
    const auto pixels = Load("dino_pixels.npy", &ps);
    const auto ref = Load("dino_tokens.npy");
    const auto ids_f = Load("dino_views.npy");
    std::vector<int> ids;
    for (float v : ids_f) ids.push_back(static_cast<int>(v));
    const int T = info.dino.tokens(), W = info.dino.width, S = info.dino.image_size();
    std::vector<float> all;
    for (std::size_t v = 0; v < ids.size(); ++v) {
        std::vector<float> tokens;
        if (!mv::dino_encode_cpu(f, info.dino, pixels.data() + v * 3 * S * S, &tokens, &e)) { Expect(false, e); return; }
        all.insert(all.end(), tokens.begin(), tokens.end());
    }
    mv::add_view_embedding(&all, ids, T, W);
    const double rel = RelL2(all, ref);
    Expect(rel < 1e-5, "DINOv2 SwiGLU + view embedding (views 0, 2, 3) vs DinoImageEncoderMV: rel " + std::to_string(rel));
}

void Dit(const std::string& variant, const mv::FileInfo& info) {
    gufo::models::gufo3d::TensorFile f;
    std::string e;
    if (!f.Open(kData / ("dit_" + variant + ".safetensors"), &e)) { Expect(false, e); return; }
    std::vector<std::size_t> xs, cs;
    const auto x = Load("dit_x.npy", &xs), cond = Load("dit_cond.npy", &cs), t = Load("dit_t.npy");
    const auto ref = Load("dit_v_" + variant + ".npy");
    std::vector<float> v;
    if (!mv::dit_forward_cpu(f, info.dit, x.data(), static_cast<int>(xs[0]), cond.data(), static_cast<int>(cs[0]), t[0], 5.f,
                             &v, &e)) {
        Expect(false, e);
        return;
    }
    const double rel = RelL2(v, ref);
    Expect(rel < 1e-4, "Hunyuan3DDiT " + variant + " vs PyTorch: rel " + std::to_string(rel));
}

// Optional (env HY3DMV_WEIGHTS = a converted real file): shapes from the tensors and the VAE decoder
// weights in the layout of src/models/triposg/vae (Hunyuan3D-2.1 shape). Header and two blocks only.
void RealFile() {
    const char* path = std::getenv("HY3DMV_WEIGHTS");
    if (!path || !*path) {
        std::cout << "  skip  real file (HY3DMV_WEIGHTS not set)\n";
        return;
    }
    mv::FileInfo info;
    std::string e;
    if (!mv::read_file_info(path, &info, &e)) { Expect(false, e); return; }
    Expect(info.dino.width == 1536 && info.dino.heads == 24 && info.dino.layers == 40 && info.dino.mlp == 4096 &&
               info.dino.grid == 37 && info.dit.width == 1024 && info.dit.heads == 16 && info.dit.depth == 16 &&
               info.dit.single == 32 && info.dit.context == 1536 && info.vae_layers == 16,
           "real file " + info.variant + ": DINOv2-giant 40 x 1536, DiT 16 + 32 x 1024, VAE 16 layers");
    gufo::triposg::VaeHostWeights vae;
    if (!gufo::triposg::VaeHostWeights::FromFile(path, &vae, &e, gufo::hunyuan3d::vae_shape())) { Expect(false, e); return; }
    gufo::triposg::VaeBlockWeights b0, b15;
    const bool ok = vae.load_block(0, &b0, &e) && vae.load_block(15, &b15, &e);
    Expect(ok && b0.nq_w.size() == 64 && b15.ff1_w.size() == 4096u * 1024u && vae.query.proj_query_w.size() == 1024u * 51u,
           "real file: VAE decoder blocks load with the Hunyuan3D-2.1 layout" + (ok ? std::string() : ": " + e));
}

}  // namespace

int main() {
    std::cout << "hunyuan3d_mv_cpu_test (data " << kData.string() << ")\n";
    Schedules();
    Views();
    mv::FileInfo normal, turbo;
    FileInfo("normal", &normal);
    FileInfo("turbo", &turbo);
    if (failures == 0) {
        Dino(normal);
        Dit("normal", normal);
        Dit("turbo", turbo);
    }
    RealFile();
    std::cout << (failures ? "FAILED: " + std::to_string(failures) : std::string("all passed")) << '\n';
    return failures ? 1 : 0;
}
