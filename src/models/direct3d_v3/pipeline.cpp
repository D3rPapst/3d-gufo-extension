// Direct3D-V3: cascade (see pipeline.hpp).
// Written with AI assistance (Claude Code), 2026-12-13.
#include "src/models/direct3d_v3/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

#include "src/models/direct3d_v3/preprocess.hpp"
#include "src/core/numeric/torch_random.hpp"
#include "src/models/trellis2/mesh_post.hpp"

namespace gufo::direct3d_v3 {
namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool cancelled(const GenerateOptions& o) { return o.cancel && o.cancel->load(); }

// Share of the job per stage (rough GPU estimates: the 1024 stage has ~5x the tokens of the
// 512 one, the 1536 stage ~2.5x those of 1024) and inside a stage.
struct Plan {
    std::vector<double> weight;   // per stage, sums to 0.97 (export / simplification last 3 %)
    explicit Plan(int stages) {
        static constexpr double w1[1] = {0.97};
        static constexpr double w2[2] = {0.15, 0.82};
        static constexpr double w3[3] = {0.05, 0.25, 0.67};
        const double* w = stages == 1 ? w1 : stages == 2 ? w2 : w3;
        weight.assign(w, w + stages);
    }
    int PerMille(int stage, double inside) const {
        double done = 0;
        for (int i = 0; i < stage; ++i) done += weight[static_cast<std::size_t>(i)];
        done += weight[static_cast<std::size_t>(stage)] * std::clamp(inside, 0.0, 1.0);
        return static_cast<int>(1000.0 * done);
    }
};
// Inside a stage: fit 3 %, load 7 %, encode 5 %, sampling 75 %, mesh 10 %.
constexpr double kFit = 0.03, kLoad = 0.10, kEncode = 0.15, kSample = 0.90;

}  // namespace

std::vector<float> torch_linspace01(int steps) {
    const int n = steps + 1;
    std::vector<float> v(static_cast<std::size_t>(n));
    if (n == 1) {
        v[0] = 0.f;
        return v;
    }
    const float step = (1.f - 0.f) / static_cast<float>(n - 1);
    const int halfway = n / 2;
    for (int i = 0; i < n; ++i)
        v[static_cast<std::size_t>(i)] = i < halfway ? 0.f + step * static_cast<float>(i)
                                                     : 1.f - step * static_cast<float>(n - i - 1);
    return v;
}

float round_bf16(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    if ((b & 0x7f800000u) == 0x7f800000u) return v;
    b += 0x7fffu + ((b >> 16) & 1u);
    b &= 0xffff0000u;
    float r;
    std::memcpy(&r, &b, 4);
    return r;
}

bool generate(Backend& backend, const Mesh& coarse, const std::uint8_t* rgba, int width, int height,
              const std::vector<StageConfig>& stages, const GenerateOptions& o, GenerateResult* out,
              std::string* error) {
    std::vector<StageConfig> run;
    for (const StageConfig& s : stages)
        if (s.resolution <= o.resolution) run.push_back(s);
    std::sort(run.begin(), run.end(), [](const StageConfig& a, const StageConfig& b) { return a.resolution < b.resolution; });
    if (run.empty() || run.back().resolution != o.resolution) {
        if (error) *error = "Direct3D-V3: no stage config for resolution " + std::to_string(o.resolution);
        return false;
    }
    if (o.max_tokens < 1) {
        if (error) *error = "Direct3D-V3: max_tokens must be positive";
        return false;
    }
    const Plan plan(static_cast<int>(run.size()));
    auto report = [&](const std::string& phase, int stage, double inside) {
        if (o.progress) o.progress(phase, plan.PerMille(stage, inside), 1000);
    };
    std::vector<std::uint8_t> prepared;
    if (!prepare_image(rgba, width, height, &prepared, error)) return false;

    numeric::TorchCpuGenerator gen(o.seed);
    Mesh mesh = coarse;
    out->stages.clear();
    for (std::size_t si = 0; si < run.size(); ++si) {
        const StageConfig& st = run[si];
        const int stage = static_cast<int>(si);
        const std::string tag = " " + std::to_string(si + 1) + "/" + std::to_string(run.size());
        StageStats ss;
        ss.resolution = st.resolution;
        DitShape shape;
        double t0 = now();
        report("fit" + tag, stage, 0.0);
        FitResult fit;
        if (!fit_patches(mesh, st.resolution, shape.patch, o.max_tokens, &fit, error)) return false;
        ss.tokens = fit.coords.size();
        ss.fit_attempts = fit.attempts;
        ss.fit_scale = fit.scale;
        ss.seconds_fit = now() - t0;
        if (cancelled(o)) return false;

        t0 = now();
        report("load" + tag, stage, kFit);
        if (!backend.PrepareStage(st, error)) return false;
        ss.seconds_load = now() - t0;

        t0 = now();
        report("encode" + tag, stage, kLoad);
        std::vector<float> features;
        int cond_tokens = 0;
        if (!backend.Encode(stage_pixels(prepared, kPrepareSize, st.image_size), st.image_size, &features, &cond_tokens,
                            error))
            return false;
        if (!backend.SetCondition(features, cond_tokens, error)) return false;
        features.clear();
        features.shrink_to_fit();
        if (!backend.SetCoords(fit.coords, error)) return false;
        ss.seconds_encode = now() - t0;
        if (cancelled(o)) return false;

        t0 = now();
        const int steps = o.steps > 0 ? o.steps : st.steps;
        const float guidance = o.guidance >= 0.f ? o.guidance : st.guidance;
        ss.steps = steps;
        const std::size_t count = fit.coords.size() * static_cast<std::size_t>(shape.patch_voxels());
        std::vector<float> latents = gen.randn(count), x0, x0u;
        const std::vector<float> ts = torch_linspace01(steps);
        for (int i = 0; i < steps; ++i) {
            report("denoise" + tag, stage, kEncode + (kSample - kEncode) * i / steps);
            const float t = ts[static_cast<std::size_t>(i)], tn = ts[static_cast<std::size_t>(i + 1)];
            const float tm = o.bf16_time ? round_bf16(t) : t;
            if (!backend.Predict(latents, tm, false, &x0, error)) return false;
            ++ss.model_calls;
            const bool inside = t < st.cfg_high && (st.cfg_low == 0.f || t > st.cfg_low);
            if (guidance > 1.f && inside) {
                if (cancelled(o)) return false;
                if (!backend.Predict(latents, tm, true, &x0u, error)) return false;
                ++ss.model_calls;
                for (std::size_t k = 0; k < count; ++k) x0[k] = x0u[k] + guidance * (x0[k] - x0u[k]);
            }
            for (float& v : x0) v = std::clamp(v, st.clamp_lo, st.clamp_hi);
            const std::vector<float> noise = gen.randn(count);
            for (std::size_t k = 0; k < count; ++k) latents[k] = x0[k] * tn + (1.f - tn) * noise[k];
            if (cancelled(o)) return false;
        }
        x0.clear();
        x0u.clear();
        ss.seconds_sample = now() - t0;

        t0 = now();
        report("mesh" + tag, stage, kSample);
        Mesh next;
        McStats mc;
        if (!sparse_marching_cubes(fit.coords, latents.data(), st.resolution, shape.patch, st.mc_threshold, &next, &mc,
                                   error))
            return false;
        latents.clear();
        latents.shrink_to_fit();
        const HoleStats hs = direct3d_v3::fill_holes(&next, kHoleMaxEdge);
        ss.holes_filled = hs.filled;
        ss.removed_faces = hs.removed_faces;
        ss.faces = next.faces.size();
        mesh = std::move(next);
        ss.seconds_mesh = now() - t0;
        out->stages.push_back(ss);
        if (cancelled(o)) return false;
    }
    const double t0 = now();
    report("postprocess", static_cast<int>(run.size()) - 1, 1.0);
    out->faces_before_simplify = mesh.faces.size();
    if (o.target_faces > 0 && mesh.faces.size() > static_cast<std::size_t>(o.target_faces))
        mesh = trellis2::decimate_mesh(mesh, static_cast<std::size_t>(o.target_faces));
    const auto stats = trellis2::mesh_stats(mesh);
    out->flipped = stats.volume < 0;
    if (out->flipped)
        for (auto& f : mesh.faces) std::swap(f[1], f[2]);
    if (o.fit_into_input_box && !coarse.vertices.empty()) {
        float lo[3], hi[3], clo[3], chi[3];
        for (int a = 0; a < 3; ++a) {
            lo[a] = clo[a] = std::numeric_limits<float>::infinity();
            hi[a] = chi[a] = -std::numeric_limits<float>::infinity();
        }
        auto grow = [](const Mesh& m, float* l, float* h) {
            for (const auto& v : m.vertices) {
                const float p[3] = {v.x, v.y, v.z};
                for (int a = 0; a < 3; ++a) {
                    l[a] = std::min(l[a], p[a]);
                    h[a] = std::max(h[a], p[a]);
                }
            }
        };
        grow(mesh, lo, hi);
        grow(coarse, clo, chi);
        const float side = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
        const float cside = std::max({chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]});
        if (side > 0.f && cside > 0.f) {
            const float k = cside / side;
            for (auto& v : mesh.vertices) {
                v.x = (v.x - (lo[0] + hi[0]) * 0.5f) * k + (clo[0] + chi[0]) * 0.5f;
                v.y = (v.y - (lo[1] + hi[1]) * 0.5f) * k + (clo[1] + chi[1]) * 0.5f;
                v.z = (v.z - (lo[2] + hi[2]) * 0.5f) * k + (clo[2] + chi[2]) * 0.5f;
            }
        }
    }
    out->seconds_simplify = now() - t0;
    out->mesh = std::move(mesh);
    return true;
}

}  // namespace gufo::direct3d_v3
