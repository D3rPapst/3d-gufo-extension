// CPU unit tests for src/models/direct3d_v3 without weights: stage configs (defaults and the
// released config.json layout), torch.linspace / BF16 rounding, window partitions, the 3-axis
// RoPE table, voxelisation into 8^3 patches (sphere: every patch near the surface, symmetric),
// sparse marching cubes on an analytic sphere SDF (closed, right volume), hole filling (a box with
// a missing side; the edge limit), image preparation (crop, grey composite, BGR, white padding,
// PIL bilinear, torch bicubic antialias) and the cascade with a fake backend (model calls, CFG
// interval, BF16 time, result in the coarse mesh's box).
// Written with AI assistance (Claude Code), 2026-12-13.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "src/models/direct3d_v3/config.hpp"
#include "src/models/direct3d_v3/geometry.hpp"
#include "src/models/direct3d_v3/pipeline.hpp"
#include "src/models/direct3d_v3/preprocess.hpp"
#include "src/models/trellis2/mesh_post.hpp"

namespace d = gufo::direct3d_v3;

namespace {
int failures = 0;
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}
constexpr double kPi = 3.14159265358979323846;

// UV sphere of radius r around the origin (closed, outward winding).
d::Mesh Sphere(float r, int rings = 48, int segs = 96) {
    d::Mesh m;
    m.vertices.push_back({0, r, 0});
    for (int i = 1; i < rings; ++i) {
        const double th = kPi * i / rings;
        for (int j = 0; j < segs; ++j) {
            const double ph = 2 * kPi * j / segs;
            m.vertices.push_back({static_cast<float>(r * std::sin(th) * std::cos(ph)), static_cast<float>(r * std::cos(th)),
                                  static_cast<float>(r * std::sin(th) * std::sin(ph))});
        }
    }
    m.vertices.push_back({0, -r, 0});
    const auto idx = [&](int ring, int seg) { return static_cast<std::uint32_t>(1 + (ring - 1) * segs + (seg % segs)); };
    const auto bottom = static_cast<std::uint32_t>(m.vertices.size() - 1);
    for (int j = 0; j < segs; ++j) m.faces.push_back({0, idx(1, j + 1), idx(1, j)});
    for (int i = 1; i < rings - 1; ++i)
        for (int j = 0; j < segs; ++j) {
            m.faces.push_back({idx(i, j), idx(i, j + 1), idx(i + 1, j)});
            m.faces.push_back({idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)});
        }
    for (int j = 0; j < segs; ++j) m.faces.push_back({bottom, idx(rings - 1, j), idx(rings - 1, j + 1)});
    return m;
}

d::Mesh Box(bool open_top) {
    d::Mesh m;
    for (int i = 0; i < 8; ++i)
        m.vertices.push_back({(i & 1) ? 0.2f : -0.2f, (i & 2) ? 0.2f : -0.2f, (i & 4) ? 0.2f : -0.2f});
    const std::uint32_t q[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    for (int s = 0; s < 6; ++s) {
        if (open_top && s == 3) continue;
        m.faces.push_back({q[s][0], q[s][1], q[s][2]});
        m.faces.push_back({q[s][0], q[s][2], q[s][3]});
    }
    return m;
}

// SDF of a sphere in the model's units: distance in samples / 2, clamped to [-1, 1].
std::vector<float> SphereSdf(const std::vector<d::PatchCoord>& coords, int res, double radius_samples) {
    std::vector<float> s(coords.size() * 512);
    const double c = (res - 1) / 2.0;
    for (std::size_t n = 0; n < coords.size(); ++n)
        for (int l = 0; l < 512; ++l) {
            const double x = coords[n].x * 8 + l / 64 - c, y = coords[n].y * 8 + (l / 8) % 8 - c, z = coords[n].z * 8 + l % 8 - c;
            const double v = (std::sqrt(x * x + y * y + z * z) - radius_samples) / 2.0;
            s[n * 512 + static_cast<std::size_t>(l)] = static_cast<float>(std::clamp(v, -1.0, 1.0));
        }
    return s;
}

void TestConfig() {
    const d::StageConfig s = d::DefaultStage(1024);
    Expect(s.window == 64 && s.shift == 32 && s.image_size == 1024 && s.mc_threshold == 0.f, "1024 defaults");
    const d::StageConfig a = d::DefaultStage(512);
    Expect(a.window == 32 && a.shift == 16 && std::fabs(a.mc_threshold - 0.1f) < 1e-7f, "512 defaults");
    const auto file = std::filesystem::temp_directory_path() / "direct3d_v3_cfg_test.json";
    {
        std::ofstream o(file);
        o << R"({"resolution": 1536, "mc_threshold": 0.0, "image_size": 1536, "denoiser": {"in_channels": 1,
            "hidden_size": 1536, "context_dim": 5120, "depth": 22, "num_heads": 16, "patch_size": 8,
            "decoder_hidden_size": 4, "num_decoder_blocks": 2, "qk_norm": true, "qkv_bias": false,
            "window_size": 96, "shift_window": 48, "time_factor": 1000.0}, "sampling": {"clamp_range": [-1.0, 1.0],
            "steps": 15, "guidance_scale": 4.0, "cfg_interval": [0.1, 0.9]}})";
    }
    d::StageConfig c;
    d::DitShape sh;
    std::string err;
    Expect(d::LoadStageConfig(file, &c, &sh, &err), "released config parses: " + err);
    Expect(c.resolution == 1536 && c.window == 96 && c.shift == 48 && c.steps == 15 && c.guidance == 4.f &&
               std::fabs(c.cfg_low - 0.1f) < 1e-7f && std::fabs(c.cfg_high - 0.9f) < 1e-7f,
           "1536 config values");
    {
        std::ofstream o(file);
        o << R"({"resolution": 512, "denoiser": {"hidden_size": 1024}, "sampling": {}})";
    }
    Expect(!d::LoadStageConfig(file, &c, &sh, &err), "a different denoiser is refused");
    std::filesystem::remove(file);
}

void TestSchedule() {
    const auto ts = d::torch_linspace01(15);
    Expect(ts.size() == 16 && ts[0] == 0.f && ts[15] == 1.f, "linspace ends");
    Expect(std::fabs(ts[1] - 1.f / 15.f) < 1e-7f && std::fabs(ts[14] - 14.f / 15.f) < 1e-6f, "linspace values");
    int cfg = 0;
    for (int i = 0; i < 15; ++i) cfg += (ts[static_cast<std::size_t>(i)] < 0.9f && ts[static_cast<std::size_t>(i)] > 0.1f) ? 1 : 0;
    Expect(cfg == 12, "12 of 15 steps inside the CFG interval");
    Expect(d::round_bf16(1.f / 15.f) == 0.06689453125f, "BF16 rounding of 1/15");
    Expect(d::round_bf16(0.5f) == 0.5f, "BF16 keeps 0.5");
}

void TestPartitionRope() {
    std::vector<d::PatchCoord> c;
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z)
                if ((x + y + z) % 3 == 0) c.push_back({x, y, z});
    for (int shift : {0, 2}) {
        const auto p = d::window_partition(c, 4, shift);
        std::set<std::int32_t> seen(p.order.begin(), p.order.end());
        Expect(seen.size() == c.size(), "order is a permutation");
        std::size_t sum = 0;
        for (std::size_t w = 0; w < p.starts.size(); ++w) {
            sum += static_cast<std::size_t>(p.lengths[w]);
            const auto& a = c[static_cast<std::size_t>(p.order[static_cast<std::size_t>(p.starts[w])])];
            for (int k = 0; k < p.lengths[w]; ++k) {
                const auto& b = c[static_cast<std::size_t>(p.order[static_cast<std::size_t>(p.starts[w] + k)])];
                Expect((a.x + shift) / 4 == (b.x + shift) / 4 && (a.y + shift) / 4 == (b.y + shift) / 4 &&
                           (a.z + shift) / 4 == (b.z + shift) / 4,
                       "one window per run");
            }
        }
        Expect(sum == c.size(), "window lengths cover all tokens");
        Expect(p.starts.size() == (shift == 0 ? 8u : 27u), "window count");
    }
    const auto a = d::rope_angles({{1, 2, 3}}, 96);
    Expect(a.size() == 48, "48 pairs");
    Expect(a[0] == 1.f && a[16] == 2.f && a[32] == 3.f, "first frequency is 1 per axis");
    Expect(std::fabs(a[1] - std::pow(10000.f, -1.f / 16.f)) < 1e-6f && std::fabs(a[47] - 3.f * std::pow(10000.f, -15.f / 16.f)) < 1e-7f,
           "frequencies 10000^(-i/16)");
}

void TestVoxelizeAndMc() {
    // Sphere of radius 0.4 in the voxel frame at 128 samples.
    const int res = 128;
    const d::Mesh sphere = Sphere(0.4f);
    const auto coords = d::voxelize_patches(sphere, res, 8);
    Expect(!coords.empty(), "sphere gives patches");
    const double c = (res - 1) / 2.0, rs = 0.4 * (res - 1);
    bool near = true;
    for (const auto& p : coords) {
        double dmin = 1e9, dmax = 0;
        for (int corner = 0; corner < 8; ++corner) {
            const double x = p.x * 8 + ((corner & 1) ? 8 : 0) - c, y = p.y * 8 + ((corner & 2) ? 8 : 0) - c,
                         z = p.z * 8 + ((corner & 4) ? 8 : 0) - c;
            const double r = std::sqrt(x * x + y * y + z * z);
            dmin = std::min(dmin, r);
            dmax = std::max(dmax, r);
        }
        near = near && dmin <= rs + 2 && dmax >= rs - 2;
    }
    Expect(near, "every patch touches the sphere's surface band");
    std::size_t mirrored = 0;
    std::set<std::tuple<int, int, int>> set;
    for (const auto& p : coords) set.insert({p.x, p.y, p.z});
    for (const auto& p : coords) mirrored += set.count({15 - p.x, p.y, p.z});
    Expect(mirrored + 4 >= coords.size(), "roughly mirror symmetric");
    // Fit loop: the token cap shrinks the mesh.
    d::FitResult fit;
    std::string err;
    Expect(d::fit_patches(Sphere(1.f), 128, 8, 400, &fit, &err) && fit.coords.size() <= 400 && fit.scale < 1.f,
           "max_tokens shrinks the fit: " + err);
    // Marching cubes on the analytic SDF of the sphere.
    const auto sdf = SphereSdf(coords, res, rs);
    d::Mesh m;
    d::McStats st;
    Expect(d::sparse_marching_cubes(coords, sdf.data(), res, 8, 0.f, &m, &st, &err), "sparse MC: " + err);
    const auto hs = d::fill_holes(&m, d::kHoleMaxEdge);
    const auto ms = gufo::trellis2::mesh_stats(m);
    const double vol = 4.0 / 3.0 * kPi * 0.4 * 0.4 * 0.4;
    Expect(ms.closed, "sphere mesh closed (open edges " + std::to_string(ms.open_edges) + ")");
    Expect(std::fabs(std::fabs(ms.volume) - vol) / vol < 0.02, "sphere volume within 2 % (" + std::to_string(ms.volume) + ")");
    Expect(hs.filled == 0, "nothing to fill on a closed sphere");
    Expect(std::fabs(ms.bbox_max[0] - 0.4f) < 0.01f && std::fabs(ms.bbox_min[1] + 0.4f) < 0.01f, "sphere bbox");
}

void TestFillHoles() {
    d::Mesh m = Box(true);
    auto hs = d::fill_holes(&m, 1.f);
    Expect(hs.filled == 1 && hs.added_faces == 2, "open box: one loop, two triangles");
    Expect(gufo::trellis2::mesh_stats(m).closed, "box closed after filling");
    d::Mesh small = Box(true);
    hs = d::fill_holes(&small, 0.3f);   // the hole's sides are 0.4 long
    Expect(hs.filled == 0 && !gufo::trellis2::mesh_stats(small).closed, "edge limit leaves larger holes open");
}

void TestPreprocess() {
    // 6 x 4 image, a 2 x 3 opaque red block with one half-transparent pixel.
    const int w = 6, h = 4;
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(w) * h * 4, 0);
    auto px = [&](int x, int y) { return rgba.data() + (static_cast<std::size_t>(y) * w + x) * 4; };
    for (int y = 1; y <= 3; ++y)
        for (int x = 2; x <= 3; ++x) {
            px(x, y)[0] = 200;
            px(x, y)[1] = 10;
            px(x, y)[2] = 20;
            px(x, y)[3] = 255;
        }
    px(3, 3)[3] = 128;
    std::vector<std::uint8_t> out;
    std::string err;
    Expect(d::prepare_image(rgba.data(), w, h, &out, &err), "prepare_image: " + err);
    Expect(out.size() == static_cast<std::size_t>(d::kPrepareSize) * d::kPrepareSize * 3, "1536 square");
    // The 2 x 3 crop padded to 3 x 3 (left 0, so the white column is the last), upscaled x 512:
    // square cell (i, j) is centred near output 512 i + 255.
    const auto at = [&](int x, int y, int c) { return static_cast<int>(out[(static_cast<std::size_t>(y) * d::kPrepareSize + x) * 3 + c]); };
    const auto near = [](int a, int b) { return std::abs(a - b) <= 2; };
    Expect(near(at(1279, 255, 0), 255) && near(at(1279, 255, 1), 255) && near(at(1279, 255, 2), 255), "right padding white");
    Expect(near(at(255, 255, 0), 20) && near(at(255, 255, 1), 10) && near(at(255, 255, 2), 200), "block in BGR");
    // (127 * (1 - a) + v * a) truncated, a = 128 / 255
    const double a = 128.0 / 255.0;
    const int expect_b = static_cast<int>(static_cast<std::uint8_t>(127.0 * (1 - a) + 20.0 * a));
    Expect(near(at(767, 1279, 0), expect_b), "grey composite of the half-transparent pixel");
    // Identity sizes.
    std::vector<std::uint8_t> img(5 * 7 * 3);
    for (std::size_t i = 0; i < img.size(); ++i) img[i] = static_cast<std::uint8_t>(i * 37 % 251);
    Expect(d::resize_pil_bilinear(img.data(), 3, 5, 7, 5, 7) == img, "PIL bilinear at the same size is the identity");
    std::vector<float> plane(64 * 64, 0.5f);
    const auto r = d::resize_bicubic_aa(plane.data(), 64, 64, 16, 16);
    bool flat = true;
    for (float v : r) flat = flat && std::fabs(v - 0.5f) < 1e-6f;
    Expect(flat && r.size() == 256, "bicubic AA keeps a flat image");
    const auto sp = d::stage_pixels(out, d::kPrepareSize, 512);
    Expect(sp.size() == 3u * 512 * 512, "stage pixels size");
    Expect(std::fabs(sp[85 * 512 + 426] - (1.f - 0.485f) / 0.229f) < 0.02f, "white padding normalised with the first mean / std");
}

class FakeBackend final : public d::Backend {
public:
    int predicts = 0, negatives = 0, encodes = 0;
    std::vector<float> times;
    std::vector<d::PatchCoord> coords;
    int res = 0;
    bool Encode(const std::vector<float>& pixels, int size, std::vector<float>* f, int* tokens, std::string*) override {
        ++encodes;
        if (pixels.size() != 3u * size * size) return false;
        *tokens = 5;
        f->assign(5u * 5120, 0.f);
        return true;
    }
    bool PrepareStage(const d::StageConfig& s, std::string*) override {
        res = s.resolution;
        return true;
    }
    bool SetCondition(const std::vector<float>&, int, std::string*) override { return true; }
    bool SetCoords(const std::vector<d::PatchCoord>& c, std::string*) override {
        coords = c;
        // The fit may have shrunk the mesh (max_tokens): the sphere goes through the patch centres.
        const double centre = (res - 1) / 2.0;
        radius = 0;
        for (const auto& p : c) {
            const double x = p.x * 8 + 3.5 - centre, y = p.y * 8 + 3.5 - centre, z = p.z * 8 + 3.5 - centre;
            radius += std::sqrt(x * x + y * y + z * z);
        }
        radius /= std::max<std::size_t>(1, c.size());
        return true;
    }
    double radius = 0;
    bool Predict(const std::vector<float>& x, float t, bool negative, std::vector<float>* x0, std::string*) override {
        ++predicts;
        negatives += negative ? 1 : 0;
        if (!negative) times.push_back(t);
        if (x.size() != coords.size() * 512) return false;
        *x0 = SphereSdf(coords, res, radius);
        return true;
    }
};

void TestPipeline() {
    FakeBackend fake;
    d::GenerateOptions o;
    o.resolution = 1024;
    o.max_tokens = 4000;
    o.target_faces = 20000;
    const d::Mesh coarse = [] {
        d::Mesh m = Sphere(1.f, 24, 48);
        for (auto& v : m.vertices) {
            v.x = v.x * 2.f + 5.f;
            v.y = v.y * 2.f;
            v.z = v.z * 2.f;
        }
        return m;
    }();
    std::vector<std::uint8_t> rgba(16 * 16 * 4, 255);
    d::GenerateResult g;
    std::string err;
    const bool ok = d::generate(fake, coarse, rgba.data(), 16, 16, {d::DefaultStage(512), d::DefaultStage(1024)}, o, &g, &err);
    Expect(ok, "fake cascade runs: " + err);
    if (!ok) return;
    Expect(g.stages.size() == 2 && fake.encodes == 2, "two stages, encoded per stage");
    Expect(fake.predicts == 2 * 27 && fake.negatives == 2 * 12, "15 + 12 model calls per stage");
    Expect(fake.times.size() == 30 && fake.times[1] == d::round_bf16(1.f / 15.f), "BF16 time handed to the model");
    Expect(g.stages[1].tokens <= 4000, "token cap");
    const auto ms = gufo::trellis2::mesh_stats(g.mesh);
    Expect(g.mesh.faces.size() <= 20000, "simplified to the target");
    Expect(std::fabs(ms.bbox_min[0] - 3.f) < 0.05f && std::fabs(ms.bbox_max[0] - 7.f) < 0.05f, "result in the coarse box");
    Expect(ms.volume > 0, "outward winding");
}

}  // namespace

// Degenerate request images: thin cutouts in both directions, one pixel, empty and full alpha
// planes, cutouts that are very long in one direction, the resizes with an empty source or target.
void TestPreprocessDegenerate() {
    auto image = [](int w, int h, int x0, int y0, int x1, int y1) {
        std::vector<std::uint8_t> px(static_cast<std::size_t>(w) * h * 4, 0);
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) {
                std::uint8_t* p = px.data() + (static_cast<std::size_t>(y) * w + x) * 4;
                p[0] = 200; p[1] = 10; p[2] = 20; p[3] = 255;
            }
        return px;
    };
    const std::size_t full_size = static_cast<std::size_t>(d::kPrepareSize) * d::kPrepareSize * 3;
    std::vector<std::uint8_t> out;
    std::string err;
    for (const auto& c : {std::array<int, 6>{1000, 1000, 0, 500, 1000, 502}, std::array<int, 6>{1000, 1000, 500, 0, 502, 1000},
                          std::array<int, 6>{1000, 1000, 0, 500, 1000, 501}, std::array<int, 6>{1000, 1000, 500, 0, 501, 1000},
                          std::array<int, 6>{64, 64, 30, 30, 31, 31}, std::array<int, 6>{64, 48, 0, 0, 0, 0},
                          std::array<int, 6>{64, 48, 0, 0, 64, 48}, std::array<int, 6>{1, 1, 0, 0, 1, 1}}) {
        const auto img = image(c[0], c[1], c[2], c[3], c[4], c[5]);
        out.clear();
        err.clear();
        const bool ok = d::prepare_image(img.data(), c[0], c[1], &out, &err);
        Expect(ok && out.size() == full_size,
               "prepare_image " + std::to_string(c[0]) + " x " + std::to_string(c[1]) + ", visible " + std::to_string(c[4] - c[2]) + " x " +
                   std::to_string(c[5] - c[3]) + " " + err);
    }
    // A cutout of 20000 x 4 would be padded to 20000 x 20000 pixels (1.2 GB).
    const auto wide = image(20000, 4, 0, 0, 20000, 4);
    err.clear();
    const bool wide_ok = d::prepare_image(wide.data(), 20000, 4, &out, &err);
    Expect(!wide_ok && err.find("too large") != std::string::npos, "20000 x 4 rejected: " + err);
    const auto tall = image(4, 20000, 0, 0, 4, 20000);
    Expect(!d::prepare_image(tall.data(), 4, 20000, &out, &err) && err.find("too large") != std::string::npos, "4 x 20000 rejected");
    Expect(!d::prepare_image(nullptr, 4, 4, &out, &err) && !d::prepare_image(tall.data(), 0, 4, &out, &err) &&
               !d::prepare_image(tall.data(), 4, -1, &out, &err) && !d::prepare_image(tall.data(), 4, 4, nullptr, &err),
           "null image, null result and non-positive sizes rejected");
    const std::vector<std::uint8_t> src(50 * 2 * 3, 90);
    Expect(d::resize_pil_bilinear(src.data(), 3, 50, 2, 40, 0).empty() && d::resize_pil_bilinear(src.data(), 3, 50, 2, 0, 40).empty() &&
               d::resize_pil_bilinear(src.data(), 3, 0, 2, 4, 4).empty() && d::resize_pil_bilinear(src.data(), 3, 50, 0, 4, 4).empty() &&
               d::resize_pil_bilinear(src.data(), 0, 50, 2, 4, 4).empty() && d::resize_pil_bilinear(nullptr, 3, 50, 2, 4, 4).empty(),
           "bilinear resize with an empty source or target is empty");
    const std::vector<float> plane(50 * 2, 0.5f);
    Expect(d::resize_bicubic_aa(plane.data(), 50, 2, 40, 0).empty() && d::resize_bicubic_aa(plane.data(), 50, 2, 0, 40).empty() &&
               d::resize_bicubic_aa(plane.data(), 0, 2, 4, 4).empty() && d::resize_bicubic_aa(plane.data(), 50, 0, 4, 4).empty() &&
               d::resize_bicubic_aa(nullptr, 50, 2, 4, 4).empty(),
           "bicubic AA resize with an empty source or target is empty");
    bool same = true;
    for (const auto& r : {d::resize_pil_bilinear(src.data(), 3, 50, 2, 40, 1), d::resize_pil_bilinear(src.data(), 3, 2, 50, 1, 40),
                          d::resize_pil_bilinear(src.data(), 3, 1, 1, 7, 9)}) {
        same = same && !r.empty();
        for (std::uint8_t v : r) same = same && v == 90;
    }
    Expect(same, "bilinear resize to one row / one column keeps a constant image");
}

int main() {
    TestPreprocessDegenerate();
    TestConfig();
    TestSchedule();
    TestPartitionRope();
    TestVoxelizeAndMc();
    TestFillHoles();
    TestPreprocess();
    TestPipeline();
    if (failures == 0) std::cout << "direct3d_v3_cpu_test: all passed\n";
    return failures == 0 ? 0 : 1;
}
