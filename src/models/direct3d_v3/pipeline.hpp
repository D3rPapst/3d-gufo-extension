// Direct3D-V3: the cascade of direct3d/pipeline.py (Direct3DV3Pipeline.__call__ /
// _generate_stage) on top of a backend (GPU: runner.cpp; the CPU tests plug in a fake one):
//
//   prepared = prepare_image(RGBA)                       (no background removal, no Qwen normal map)
//   mesh     = coarse mesh (an aligned GLB, e.g. a Hunyuan3D-2.1 result; VecShape is not ported)
//   one torch.randn generator (CPU semantics, seed) across all stages
//   per stage 512 <= res <= resolution:
//     coords   = fit_patches(mesh, res, 8, max_tokens)
//     features = DINOv3(stage_pixels(prepared, image_size))
//     x        = randn([n, 512]); t_i = linspace(0, 1, steps + 1)
//     step i   x0 = model(x, t_i, features) [CFG: x0_u + g (x0_c - x0_u) when low < t_i < high],
//              clamp to [-1, 1], x = x0 t_{i+1} + (1 - t_{i+1}) randn
//     mesh     = sparse marching cubes (stage threshold) + hole filling (edge <= 0.30)
//   final: simplify to target_faces, then (gufo) scale uniformly into the coarse mesh's bounding
//   box so the result lands where the input was (the original returns the unit-cube frame).
// The original samples the noise with a CUDA generator; here it is torch's CPU generator
// (bit-identical to torch.randn(..., generator=torch.Generator("cpu").manual_seed(seed))), so
// the same seed gives another (equally valid) sample than the CUDA reference.
// Written with AI assistance (Claude Code), 2026-12-13.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "src/models/direct3d_v3/config.hpp"
#include "src/models/direct3d_v3/geometry.hpp"

namespace gufo::direct3d_v3 {

class Backend {
public:
    virtual ~Backend() = default;
    // DINOv3 features of the normalised pixels [3, size, size] -> [tokens, 5120].
    virtual bool Encode(const std::vector<float>& pixels, int size, std::vector<float>* features, int* tokens,
                        std::string* error) = 0;
    // Make the transformer of this stage current (the GPU backend frees the previous one first).
    virtual bool PrepareStage(const StageConfig& stage, std::string* error) = 0;
    virtual bool SetCondition(const std::vector<float>& features, int tokens, std::string* error) = 0;
    virtual bool SetCoords(const std::vector<PatchCoord>& coords, std::string* error) = 0;
    virtual bool Predict(const std::vector<float>& x, float t, bool negative, std::vector<float>* x0,
                         std::string* error) = 0;
};

struct GenerateOptions {
    int resolution = 1024;          // last stage: 512 | 1024 | 1536
    int steps = 0;                  // 0 = each stage's config (15)
    float guidance = -1.f;          // < 0 = each stage's config (4)
    std::uint64_t seed = 2026;
    int max_tokens = kMaxTokens;
    int target_faces = kDefaultTargetFaces;   // 0 = keep every face
    bool bf16_time = true;          // the reference casts t to the BF16 condition dtype
    bool fit_into_input_box = true;
    // phase label and share of the whole job in per mille
    std::function<void(const std::string& phase, int done, int total)> progress;
    const std::atomic<bool>* cancel = nullptr;
};

struct StageStats {
    int resolution = 0, steps = 0, model_calls = 0, fit_attempts = 0;
    std::size_t tokens = 0, faces = 0, holes_filled = 0, removed_faces = 0;
    float fit_scale = 1.f;
    double seconds_fit = 0, seconds_encode = 0, seconds_load = 0, seconds_sample = 0, seconds_mesh = 0;
};

struct GenerateResult {
    Mesh mesh;
    std::vector<StageStats> stages;
    std::size_t faces_before_simplify = 0;
    double seconds_simplify = 0;
    bool flipped = false;   // winding turned so the signed volume is positive
};

// torch.linspace(0, 1, steps + 1) in float32 (both halves as torch computes them).
std::vector<float> torch_linspace01(int steps);
// float -> nearest-even BF16 -> float
float round_bf16(float v);

bool generate(Backend& backend, const Mesh& coarse, const std::uint8_t* rgba, int width, int height,
              const std::vector<StageConfig>& stages, const GenerateOptions& options, GenerateResult* out,
              std::string* error);

}  // namespace gufo::direct3d_v3
