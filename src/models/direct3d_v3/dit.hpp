// Direct3D-V3: SparseDiT (direct3d/models/sparse_dit.py, decoder.py, sparse_atten.py) on HIP.
//
//   t_emb   = mlp(sinusoid(1000 t, 1536) [sin | cos]) (GELU), c = SiLU(t_emb)
//   s       = x_embedder(x)                                  x: [n, 512] SDF patch samples
//   22 blocks (AdaLN-zero, 6 x 1536 per block from c):
//     blocks > 11: s = skip_norm(skip_linear([skip, s])) with the output of block 21 - l (LIFO)
//     s += gate_msa * out(split-window self-attention(modulate(LN1(s))))
//         (q, k, v without bias; RoPE over the (x, y, z) patch coordinates before the per-head RMS
//         norms; heads 0-7 attend inside the regular windows, heads 8-15 inside the shifted ones)
//     s += out(cross-attention(LN2(s), DINOv3 features))   (zero condition: out.bias)
//     s += gate_mlp * fc2(GELU(fc1(modulate(LN3(s)))))
//   decoder (pixel attention, 2 blocks, 4 channels per voxel, modulated per voxel by s):
//     v = input_proj(x) [n, 512, 4]; per block: compact = compact_proj((1 + scale) LN(v) + shift),
//     split-window attention on compact (1536 wide), v += gate * compact_unproj(...), then a
//     4 -> 16 -> 4 GELU MLP per voxel; out = clamp(linear(LN(v)), -1, 1)   (x0 prediction)
//
// GPU numerics like Hi3D's DiT: weights F16 (the file is F32, the reference runs BF16
// autocast), activations F32, GEMMs F16 x F16 with F32 accumulation, attention as the fused
// head-96 F16 kernel per window. The modulation of the decoder (1536 -> 12 288 per token) is
// computed in chunks of tokens like the original.
// Written with AI assistance (Claude Code), 2026-12-13.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "src/models/direct3d_v3/config.hpp"
#include "src/models/direct3d_v3/geometry.hpp"

namespace gufo::direct3d_v3 {

// Intermediate values of one forward (tests against the PyTorch probe).
struct DitTrace {
    std::vector<float> temb, embed, block0, block_mid, block_last, hidden, dec_in, dec_rb0;
};

#if GUFO_DIRECT3D_V3_HIP
class DitHip {
public:
    ~DitHip();
    static std::unique_ptr<DitHip> Create(const std::filesystem::path& file, const StageConfig& stage,
                                          std::string* error);
    // Image features [tokens, 5120]: K / V of every block's cross-attention are cached.
    bool SetCondition(const std::vector<float>& features, int tokens, std::string* error);
    // Patch coordinates of this stage: window partitions and RoPE tables (once per stage).
    bool SetCoords(const std::vector<PatchCoord>& coords, std::string* error);
    // x0 prediction [n, 512] for x [n, 512] at t (0 = noise, 1 = data); negative = zero condition.
    bool Predict(const std::vector<float>& x, float t, bool negative, std::vector<float>* out, DitTrace* trace,
                 std::string* error);
    std::size_t device_bytes() const;
    const StageConfig& stage() const;

private:
    struct Impl;
    explicit DitHip(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace gufo::direct3d_v3
