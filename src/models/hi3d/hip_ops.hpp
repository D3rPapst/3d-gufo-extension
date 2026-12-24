// Hi3D: the HIP operators that are specific to the Hi3D networks (GPU path, gfx1151). The
// general building blocks they run on (device arrays, GEMMs, LayerNorm, attention, allocator)
// are src/core/hip/ops.hpp, namespace gufo::hipops.
//   * sparse 3^3 conv = gather (im2col in row blocks) + GEMM on the TRELLIS.2 neighbour
//     table [N, 27] (built on the host by trellis2::build_neighbour_table, uploaded),
//   * PointGroupNorm,
//   * RoPE + per-head RMS norm on the fused qkv rows of the DiT,
//   * row gather / scatter mean of the PTv3 decoder's pooling, L2 row normalisation.
// Errors throw std::runtime_error inside this layer; the model classes catch them.
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <cstddef>
#include <cstdint>

#include "src/core/hip/ops.hpp"

namespace gufo::hi3d::gpu {

// Sparse 3^3 conv: l.in = 27 * ci.
void sparse_conv3(hipops::Context& c, const float* x, int n, int ci, const std::int32_t* neighbours, const hipops::Linear& l, float* y);

void group_norm_points(const float* x, std::size_t n, int c, int groups, const float* w, const float* b, float eps, float* y);
// fine[i] = coarse[index[i]]
void gather_rows(const float* src, int cols, const std::int32_t* index, int rows, float* dst);
// coarse[index[i]] += fine[i]; then divided by count (scatter mean with counts on the host)
void scatter_mean(const float* fine, int cols, const std::int32_t* index, int rows, const float* inv_count, int coarse_rows,
                  float* coarse);
// Hi3D DiT: q and k parts of qkv rows [n, 3W]: RoPE (cos / sin [n, D/2]) then
// F.normalize * gamma * sqrt(D) per head.
void rope_rms(float* qkv, int n, int width, int heads, const float* cs, const float* sn, const float* q_gamma,
              const float* k_gamma);
// L2-normalise rows in place.
void l2_normalize_rows(float* x, int rows, int cols);

}  // namespace gufo::hi3d::gpu
