// Direct3D-V3: image encoder DINOv3 ViT-H+/16 (facebook/dinov3-vith16plus-pretrain-lvd1689m, HF
// DINOv3ViTModel, DINOv3 License) as used by direct3d/models/image_encoder.py: the outputs of
// blocks 4, 8, 16 and 32, each through the model's final LayerNorm, concatenated -> [T, 5120]
// (T = 1 CLS + 4 registers + (size / 16)^2 patches).
//
// Same layout as TRELLIS.2's ViT-L port (trellis2/dinov3*.cpp: patch rows, 2-D RoPE on the patch
// tokens with theta 100, LayerScale), generalised: width 1280, 20 heads, 32 layers and a SwiGLU
// MLP (down(silu(gate(x)) * up(x))). The weights are read from the HF safetensors directly
// (q / k / v and gate / up fused on load, k has no bias). GPU path on the general HIP blocks (src/core/hip), FP32
// weights (the encoder runs once per stage).
// Written with AI assistance (Claude Code), 2026-12-13.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "src/models/direct3d_v3/config.hpp"

namespace gufo::direct3d_v3 {

// The model.safetensors of the DINOv3 snapshot directory (or the file itself).
std::filesystem::path dino_weights_file(const std::filesystem::path& dir_or_file);

#if GUFO_DIRECT3D_V3_HIP
class DinoHip {
public:
    ~DinoHip();
    static std::unique_ptr<DinoHip> Create(const std::filesystem::path& file, std::string* error);
    // pixels: [3, size, size] normalised (stage_pixels); features: [T, 4 * 1280].
    bool Encode(const std::vector<float>& pixels, int size, std::vector<float>* features, int* tokens,
                std::string* error);
    std::size_t device_bytes() const;

private:
    struct Impl;
    explicit DinoHip(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace gufo::direct3d_v3
