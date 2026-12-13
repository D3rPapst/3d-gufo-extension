// Direct3D-V3: the few HIP kernels the model needs beyond Hi3D's building blocks
// (src/models/hi3d/hip_ops.hpp: device arrays, F16 GEMMs, LayerNorm, modulation, fused head-96
// attention). All run on the default stream and throw std::runtime_error on a HIP error.
// Written with AI assistance (Claude Code), 2026-12-13.
#pragma once

#include <cstddef>
#include <cstdint>

namespace gufo::direct3d_v3::gpu {

// Per head of rows [n, stride]: optional RoPE on interleaved pairs (2p, 2p + 1) with
// angles [n, d / 2], then F.rms_norm over the head (weight [d], eps). Columns [offset,
// offset + heads * d) of every row.
void rope_rms_heads(float* x, int n, int stride, int offset, int heads, int d, const float* angles,
                    const float* weight, float eps);

// DINOv3: rotate-half RoPE on q and k (columns [0, W) and [W, 2W) of rows [T, 3W]) of the
// patch tokens (rows first..T-1), angles [T - first, d / 2]: pair (j, j + d / 2).
void dino_rope(float* qkv, int tokens, int first, int width, int heads, int d, const float* angles);

// out[r, :] = silu(gate[r, :]) * up[r, :]; gate / up interleaved as [gate | up] rows of 2 * cols.
void swiglu(const float* gu, int rows, int cols, float* out);

// dst[i, 0:w] = src[order[i], off:off + w] (src row stride ss, dst stride w).
void gather_columns(const float* src, int ss, int off, int w, const std::int32_t* order, int n, float* dst);
// dst[order[i], off:off + w] = src[i, 0:w] (dst row stride ds).
void scatter_columns(const float* src, int w, const std::int32_t* order, int n, float* dst, int ds, int off);

// x[i] = clamp(x[i], lo, hi)
void clamp(float* x, std::size_t n, float lo, float hi);
// x = a * x + b * y (element-wise; the sampler's renoising and the CFG mix)
void axpby(float* x, const float* y, std::size_t n, float a, float b);

// Pixel-attention decoder, per voxel (channels c = 4, voxels per token v = 512):
// voxels[t, v, c] = sdf[t, v] * w[c] + b[c]
void decoder_input(const float* sdf, int tokens, int voxels, int channels, const float* w, const float* b, float* out);
// compact[t, v * c + k] = (1 + scale) * LN(x[t, v, :]; nw, nb) + shift, with mod[t, v, 6, c]
// (shift = chunk 0, scale = chunk 1).
void decoder_premix(const float* x, const float* mod, int tokens, int voxels, int channels, const float* nw,
                    const float* nb, float eps, float* compact);
// residual = x + gate * u (u [t, v * c]); x = residual + mlp_gate * fc2(gelu(fc1((1 + scale) * LN(residual; nw, nb)
// + shift))); gate / shift / scale / mlp_gate = chunks 2..5 of mod. fc1 [hidden, c] + b1, fc2 [c, hidden] + b2.
void decoder_postmix(float* x, const float* u, const float* mod, int tokens, int voxels, int channels, const float* nw,
                     const float* nb, float eps, const float* fc1, const float* b1, int hidden, const float* fc2,
                     const float* b2);
// out[t, v] = clamp(dot(LN(x[t, v, :]) (no affine), w) + b, lo, hi)
void decoder_output(const float* x, int tokens, int voxels, int channels, float eps, const float* w, float b, float lo,
                    float hi, float* out);

}  // namespace gufo::direct3d_v3::gpu
