// Hunyuan3D-2mv shape (tencent/Hunyuan3D-2mv, hunyuan3d-dit-v2-mv and -turbo; Tencent Hunyuan 3D
// 2.0 Community License): multi-view image -> 3D shape. Architecture constants from the
// config.yaml files and hy3dgen/shapegen of Tencent/Hunyuan3D-2 (read 2026-12-21):
//   * conditioning: DINOv2-giant (40 layers, width 1536, 24 heads, SwiGLU FFN 4096) at 518 px per
//     view, 1370 tokens each, plus a fixed 1-D sin|cos view embedding of the view index
//     (front 0, left 1, back 2, right 3); the views are sorted by index and concatenated, so the
//     DiT sees 1370 x views image tokens. Zero tokens are the negative.
//   * DiT (Hunyuan3DDiT, Flux-like): latent_in 64 -> 1024, cond_in 1536 -> 1024, time (and for the
//     turbo variant guidance) MLP embedders on 256-wide cos|sin sinusoids of 1000 t; 16 double
//     stream blocks (separate image / latent weights, joint attention), 32 single stream blocks
//     (parallel attention + GELU-tanh MLP), adaLN modulation from SiLU(vec), QK RMSNorm per head,
//     no positional encoding; 3072 latent tokens.
//   * sampling: normal = FlowMatchEulerDiscreteScheduler with sigma = linspace(0, 1, steps) then 1,
//     CFG (default 5); turbo = ConsistencyFlowMatchEulerDiscreteScheduler (pcm 100) and guidance
//     as an input of the DiT, no CFG. x <- x + (sigma_{i+1} - sigma_i) v, t = sigma.
//   * VAE decoder: the Hunyuan3D-2.1 decoder layout (src/models/triposg/vae with hunyuan3d's
//     vae_shape()), scale_factor 0.9990943, 3072 latents.
// AI-assisted (Claude Code), 2026-12-21.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::hunyuan3d_mv {

inline constexpr int kMaxViews = 4;
inline constexpr std::array<std::string_view, kMaxViews> kViewTags = {"front", "left", "back", "right"};

// View index of a tag (front 0, left 1, back 2, right 3), -1 for anything else.
inline int view_index(std::string_view tag) {
    for (int i = 0; i < kMaxViews; ++i)
        if (kViewTags[static_cast<std::size_t>(i)] == tag) return i;
    return -1;
}

struct DinoShape {
    int width = 1536;
    int heads = 24;
    int layers = 40;
    int mlp = 4096;          // SwiGLU hidden width (gate and up each)
    int patch = 14;
    int grid = 37;           // patches per side at 518 px
    float eps = 1e-6f;
    int head_dim() const { return width / heads; }
    int tokens() const { return 1 + grid * grid; }
    int image_size() const { return grid * patch; }
    int patch_values() const { return 3 * patch * patch; }
};

struct DitShape {
    int width = 1024;
    int heads = 16;
    int depth = 16;          // double stream blocks
    int single = 32;         // single stream blocks
    int mlp = 4096;
    int in_channels = 64;
    int context = 1536;
    bool guidance_embed = false;
    float eps = 1e-6f;       // LayerNorm (no affine) and QK RMSNorm
    int head_dim() const { return width / heads; }
};

struct Config {
    static constexpr int processor_size = 512;     // MVImageProcessorV2 size
    static constexpr float border_ratio = 0.15f;
    static constexpr int latent_tokens = 3072;
    static constexpr int latent_channels = 64;
    static constexpr float scale_factor = 0.9990943042622529f;
    static constexpr int train_timesteps = 1000;
    static constexpr int pcm_timesteps = 100;
    static constexpr int default_steps_normal = 50;
    static constexpr int default_steps_turbo = 5;
    static constexpr float default_guidance = 5.f;
    static constexpr float bounds = 1.01f;
    static constexpr float floater_ratio = 0.005f;
};

// 1-D sin | cos embedding of the view index (get_1d_sincos_pos_embed_from_grid in float64,
// stored as float32): out[j] = sin(view * w_j), out[dim/2 + j] = cos(view * w_j),
// w_j = 1 / 10000^(j / (dim / 2)).
inline std::vector<float> view_embedding(int view, int dim) {
    const int half = dim / 2;
    std::vector<float> out(static_cast<std::size_t>(dim));
    for (int j = 0; j < half; ++j) {
        const double omega = 1.0 / std::pow(10000.0, static_cast<double>(j) / static_cast<double>(half));
        const double a = static_cast<double>(view) * omega;
        out[static_cast<std::size_t>(j)] = static_cast<float>(std::sin(a));
        out[static_cast<std::size_t>(half + j)] = static_cast<float>(std::cos(a));
    }
    return out;
}

// Hunyuan3DDiT calls timestep_embedding(t, 256, self.time_factor): the third positional argument is
// max_period, so the frequencies use 1000 (not 10000) and t is still scaled by the default
// time_factor 1000: [cos(1000 t f_j), sin(1000 t f_j)], f_j = exp(-ln(1000) j / 128), float32.
inline std::vector<float> time_embedding(float t, int dim = 256) {
    const int half = dim / 2;
    std::vector<float> out(static_cast<std::size_t>(dim));
    const float tt = 1000.f * t;
    const float log_period = static_cast<float>(std::log(1000.0));
    for (int j = 0; j < half; ++j) {
        const float f = std::exp(-log_period * static_cast<float>(j) / static_cast<float>(half));
        const float a = tt * f;
        out[static_cast<std::size_t>(j)] = std::cos(a);
        out[static_cast<std::size_t>(half + j)] = std::sin(a);
    }
    return out;
}

// Sigmas of the normal variant: linspace(0, 1, steps) (float64 -> float32), then 1.
inline std::vector<float> flow_sigmas(int steps) {
    std::vector<float> s;
    for (int i = 0; i < steps; ++i)
        s.push_back(steps == 1 ? 0.f
                               : i == steps - 1 ? 1.f
                                                : static_cast<float>(static_cast<double>(i) * (1.0 / static_cast<double>(steps - 1))));
    s.push_back(1.f);
    return s;
}

// Sigmas of the turbo variant (ConsistencyFlowMatchEulerDiscreteScheduler, 1000 train steps,
// pcm 100): the table linspace(0, 1, 1000)[e], e = [0, 9, 19, ..., 989]; inference picks
// floor(linspace(0, pcm, steps, endpoint=False)), then 1.
inline std::vector<float> consistency_sigmas(int steps, int pcm = Config::pcm_timesteps,
                                             int train = Config::train_timesteps) {
    const int ratio = train / pcm;
    std::vector<float> s;
    for (int i = 0; i < steps; ++i) {
        const int k = static_cast<int>(std::floor(static_cast<double>(i) * (static_cast<double>(pcm) / steps)));
        const int e = k == 0 ? 0 : static_cast<int>(std::lround(static_cast<double>(k * ratio))) - 1;
        s.push_back(static_cast<float>(static_cast<double>(e) / static_cast<double>(train - 1)));
    }
    s.push_back(1.f);
    return s;
}

// Whole-job progress (runner whole_job_progress): estimated seconds per stage. Numbers are
// estimates from FLOP counts until the first GPU run (2.5e13 FLOP per DiT call with 4 views).
struct ProgressWeights {
    enum Stage { kEncode = 0, kDenoise, kDecode, kMesh, kExport };
    double seconds[5] = {};
    ProgressWeights(int model_calls, int views, int resolution, bool preview) {
        const double r = resolution >= 512 ? 1.0 : resolution >= 384 ? 0.5625 : 0.25;
        seconds[kEncode] = 1.0 + 0.8 * views;
        seconds[kDenoise] = (model_calls > 0 ? model_calls : 1) * (0.6 + 0.45 * views);
        seconds[kDecode] = resolution >= 512 ? 35 : resolution >= 384 ? 47 : 15;
        seconds[kMesh] = 5 * r;
        seconds[kExport] = preview ? 2 : 0.5;
    }
    int PerMille(Stage stage, double fraction) const {
        double total = 0, done = 0;
        for (int i = 0; i < 5; ++i) {
            total += seconds[i];
            if (i < stage) done += seconds[i];
        }
        done += seconds[stage] * (fraction < 0 ? 0 : fraction > 1 ? 1 : fraction);
        return static_cast<int>(1000.0 * done / total);
    }
};

}  // namespace gufo::hunyuan3d_mv
