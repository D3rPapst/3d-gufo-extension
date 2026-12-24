// Hi3D: the HIP operators specific to the Hi3D networks (see hip_ops.hpp), on the general
// building blocks of src/core/hip/ops.hpp.
// AI-assisted (Claude Code), 2026-11-29.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/hi3d/hip_ops.hpp"

namespace gufo::hi3d::gpu {

using hipops::Array;
using hipops::Context;
using hipops::F32;
using hipops::Linear;
using hipops::ProfileScope;
using hipops::fill;
using hipops::synchronize;

namespace {

constexpr int kThreads = 256;

void check(hipError_t s, const char* what) {
    if (s != hipSuccess) throw std::runtime_error(std::string("Hi3D HIP ") + what + ": " + hipGetErrorString(s));
}
unsigned blocks_for(std::size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }
void launched(const char* what) { check(hipGetLastError(), what); }

__global__ void GatherRowsKernel(const float* src, int cols, const std::int32_t* index, std::size_t n, float* dst) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const std::size_t r = i / cols;
        dst[i] = src[static_cast<std::size_t>(index[r]) * cols + i % cols];
    }
}
__global__ void ScatterAddKernel(const float* fine, int cols, const std::int32_t* index, std::size_t n, float* coarse) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const std::size_t r = i / cols;
        atomicAdd(&coarse[static_cast<std::size_t>(index[r]) * cols + i % cols], fine[i]);
    }
}
__global__ void ScaleRowsKernel(float* x, const float* inv, std::size_t n, int cols) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= inv[i / cols];
}

// im2col for one row block: col[r, t*ci + c] = x[nbr[(r0 + r)*27 + t], c] or 0.
template <class T>
__global__ void GatherKernel(const float* x, const std::int32_t* nbr, int r0, int rows, int ci, T* col) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t k = static_cast<std::size_t>(27) * ci;
    if (i >= static_cast<std::size_t>(rows) * k) return;
    const std::size_t r = i / k;
    const int t = static_cast<int>((i % k) / ci), c = static_cast<int>(i % ci);
    const std::int32_t src = nbr[(static_cast<std::size_t>(r0) + r) * 27 + t];
    const float v = src < 0 ? 0.f : x[static_cast<std::size_t>(src) * ci + c];
    if constexpr (sizeof(T) == 2) col[i] = __float2half(v);
    else col[i] = v;
}

__device__ float block_sum(float v, float* shared) {
    shared[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) shared[threadIdx.x] += shared[threadIdx.x + s];
        __syncthreads();
    }
    const float r = shared[0];
    __syncthreads();
    return r;
}

__global__ void GroupStatsKernel(const float* x, std::size_t n, int c, int groups, double* sums) {
    __shared__ float s[32], q[32];
    if (threadIdx.x < 32) {
        s[threadIdx.x] = 0.f;
        q[threadIdx.x] = 0.f;
    }
    __syncthreads();
    const int cp = c / groups;
    const std::size_t total = n * c;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const float v = x[i];
        const int g = static_cast<int>(i % c) / cp;
        atomicAdd(&s[g], v);
        atomicAdd(&q[g], v * v);
    }
    __syncthreads();
    if (static_cast<int>(threadIdx.x) < groups) {
        atomicAdd(&sums[threadIdx.x], static_cast<double>(s[threadIdx.x]));
        atomicAdd(&sums[32 + threadIdx.x], static_cast<double>(q[threadIdx.x]));
    }
}
__global__ void GroupApplyKernel(const float* x, std::size_t n, int c, int cp, const float* mean, const float* inv,
                                 const float* w, const float* b, float* y) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * c) return;
    const int ch = static_cast<int>(i % c), g = ch / cp;
    y[i] = (x[i] - mean[g]) * inv[g] * w[ch] + b[ch];
}

// One block per (row, head): q and k parts get RoPE then the RMS norm.
__global__ void RopeRmsKernel(float* qkv, int width, int heads, const float* cs, const float* sn, const float* qg,
                              const float* kg) {
    const int row = blockIdx.x, h = blockIdx.y, part = blockIdx.z;   // part 0 = q, 1 = k
    const int d = width / heads, pairs = d / 2;
    float* v = qkv + static_cast<std::size_t>(row) * 3 * width + static_cast<std::size_t>(part) * width +
               static_cast<std::size_t>(h) * d;
    __shared__ float buf[128];
    __shared__ float shared[64];
    const float* c = cs + static_cast<std::size_t>(row) * pairs;
    const float* s = sn + static_cast<std::size_t>(row) * pairs;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const float a = v[2 * p], b = v[2 * p + 1];
        buf[2 * p] = a * c[p] - b * s[p];
        buf[2 * p + 1] = a * s[p] + b * c[p];
    }
    __syncthreads();
    float q = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) q += buf[i] * buf[i];
    const float norm = sqrtf(block_sum(q, shared));
    const float inv = 1.f / fmaxf(norm, 1e-12f) * sqrtf(static_cast<float>(d));
    const float* g = (part == 0 ? qg : kg) + static_cast<std::size_t>(h) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) v[i] = buf[i] * inv * g[i];
}

__global__ void L2RowsKernel(float* x, int cols) {
    __shared__ float shared[kThreads];
    float* row = x + static_cast<std::size_t>(blockIdx.x) * cols;
    float q = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) q += row[c] * row[c];
    const float inv = 1.f / fmaxf(sqrtf(block_sum(q, shared)), 1e-12f);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) row[c] *= inv;
}

}  // namespace

void sparse_conv3(Context& c, const float* x, int n, int ci, const std::int32_t* nbr, const Linear& l, float* y) {
    if (n == 0) return;
    if (l.in != 27 * ci) throw std::runtime_error("Hi3D conv: weight is not [27*ci, co]");
    ProfileScope prof("sparse conv 3^3 (gather + GEMM)");
    // Each row block: bias broadcast, then the GEMM added on top (hipops::linear / linear_half
    // without accumulate), the same operations as one bias broadcast over all rows before.
    const std::size_t rows = c.gather_rows(l.in);
    for (std::size_t r0 = 0; r0 < static_cast<std::size_t>(n); r0 += rows) {
        const int r = static_cast<int>(std::min(rows, static_cast<std::size_t>(n) - r0));
        const std::size_t cnt = static_cast<std::size_t>(r) * l.in;
        if (l.half) {
            c.half_scratch().reserve(cnt);
            auto* col = reinterpret_cast<__half*>(c.half_scratch().data());
            GatherKernel<__half><<<blocks_for(cnt), kThreads>>>(x, nbr, static_cast<int>(r0), r, ci, col);
            launched("gather f16");
            hipops::linear_half(c, c.half_scratch().data(), r, l, y + r0 * l.out, false);
        } else {
            c.f32_scratch().reserve(cnt);
            float* col = c.f32_scratch().data();
            GatherKernel<float><<<blocks_for(cnt), kThreads>>>(x, nbr, static_cast<int>(r0), r, ci, col);
            launched("gather f32");
            hipops::linear(c, col, r, l, y + r0 * l.out, false);
        }
    }
}

void group_norm_points(const float* x, std::size_t n, int c, int groups, const float* w, const float* b, float eps,
                       float* y) {
    ProfileScope prof("group norm");
    Array<double> sums(64);
    std::vector<double> zero(64, 0.0);
    sums.upload(zero);
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(4096, blocks_for(n * c)));
    GroupStatsKernel<<<std::max(1u, grid), kThreads>>>(x, n, c, groups, sums.data());
    launched("group stats");
    const std::vector<double> h = sums.download();
    const int cp = c / groups;
    const double count = static_cast<double>(n) * cp + eps;
    std::vector<float> mean(static_cast<std::size_t>(groups)), inv(static_cast<std::size_t>(groups));
    for (int g = 0; g < groups; ++g) {
        const double m = h[static_cast<std::size_t>(g)] / count;
        const double var = h[32 + static_cast<std::size_t>(g)] / count - m * m;
        mean[static_cast<std::size_t>(g)] = static_cast<float>(m);
        inv[static_cast<std::size_t>(g)] = static_cast<float>(1.0 / std::sqrt(std::max(var, 0.0) + eps));
    }
    F32 dm, di;
    dm.upload(mean);
    di.upload(inv);
    GroupApplyKernel<<<blocks_for(n * c), kThreads>>>(x, n, c, cp, dm.data(), di.data(), w, b, y);
    launched("group apply");
    synchronize();   // dm / di go out of scope
}

void gather_rows(const float* src, int cols, const std::int32_t* index, int rows, float* dst) {
    ProfileScope prof("copy / gather / scatter");
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    if (n) GatherRowsKernel<<<blocks_for(n), kThreads>>>(src, cols, index, n, dst);
    launched("gather rows");
}
void scatter_mean(const float* fine, int cols, const std::int32_t* index, int rows, const float* inv_count, int coarse_rows,
                  float* coarse) {
    ProfileScope prof("copy / gather / scatter");
    const std::size_t nc = static_cast<std::size_t>(coarse_rows) * cols, nf = static_cast<std::size_t>(rows) * cols;
    fill(coarse, 0.f, nc);
    if (nf) ScatterAddKernel<<<blocks_for(nf), kThreads>>>(fine, cols, index, nf, coarse);
    launched("scatter add");
    if (nc) ScaleRowsKernel<<<blocks_for(nc), kThreads>>>(coarse, inv_count, nc, cols);
    launched("scale rows");
}
void rope_rms(float* qkv, int n, int width, int heads, const float* cs, const float* sn, const float* qg, const float* kg) {
    ProfileScope prof("rope + rms norm");
    if (n == 0) return;
    if (width / heads > 128) throw std::runtime_error("Hi3D rope_rms: head dim > 128");
    RopeRmsKernel<<<dim3(static_cast<unsigned>(n), static_cast<unsigned>(heads), 2), 64>>>(qkv, width, heads, cs, sn, qg, kg);
    launched("rope rms");
}
void l2_normalize_rows(float* x, int rows, int cols) {
    ProfileScope prof("l2 rows");
    if (rows) L2RowsKernel<<<rows, kThreads>>>(x, cols);
    launched("l2 rows");
}

}  // namespace gufo::hi3d::gpu
