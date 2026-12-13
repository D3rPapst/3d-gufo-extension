// Direct3D-V3: HIP kernels (see ops.hpp).
// Written with AI assistance (Claude Code), 2026-12-13.
#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "src/models/direct3d_v3/ops.hpp"

namespace gufo::direct3d_v3::gpu {
namespace {

constexpr int kThreads = 256;
unsigned blocks_for(std::size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }
void launched(const char* what) {
    const hipError_t s = hipGetLastError();
    if (s != hipSuccess) throw std::runtime_error(std::string("Direct3D-V3 HIP ") + what + ": " + hipGetErrorString(s));
}

// One thread per (row, head).
__global__ void RopeRmsKernel(float* x, int n, int stride, int offset, int heads, int d, const float* angles,
                              const float* weight, float eps) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::size_t>(n) * heads) return;
    const std::size_t row = i / heads;
    const int h = static_cast<int>(i % heads);
    float* v = x + row * stride + offset + static_cast<std::size_t>(h) * d;
    if (angles) {
        const float* a = angles + row * (d / 2);
        for (int p = 0; p < d / 2; ++p) {
            float s, c;
            sincosf(a[p], &s, &c);
            const float re = v[2 * p], im = v[2 * p + 1];
            v[2 * p] = re * c - im * s;
            v[2 * p + 1] = re * s + im * c;
        }
    }
    float q = 0.f;
    for (int k = 0; k < d; ++k) q += v[k] * v[k];
    const float inv = rsqrtf(q / static_cast<float>(d) + eps);
    for (int k = 0; k < d; ++k) v[k] = v[k] * inv * weight[k];
}

__global__ void DinoRopeKernel(float* qkv, int rows, int first, int width, int heads, int d, const float* angles) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int half = d / 2;
    if (i >= static_cast<std::size_t>(rows) * heads * 2 * half) return;
    const int j = static_cast<int>(i % half);
    const std::size_t rest = i / half;
    const int which = static_cast<int>(rest % 2);   // q or k
    const std::size_t rh = rest / 2;
    const int h = static_cast<int>(rh % heads);
    const std::size_t r = rh / heads;
    float* v = qkv + (r + first) * (3 * static_cast<std::size_t>(width)) + static_cast<std::size_t>(which) * width +
               static_cast<std::size_t>(h) * d;
    float s, c;
    sincosf(angles[r * half + j], &s, &c);
    const float x1 = v[j], x2 = v[j + half];
    v[j] = x1 * c - x2 * s;
    v[j + half] = x2 * c + x1 * s;
}

__global__ void SwigluKernel(const float* gu, std::size_t rows, int cols, float* out) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const std::size_t r = i / cols, c = i % cols;
    const float g = gu[r * 2 * cols + c], u = gu[r * 2 * cols + cols + c];
    out[i] = g / (1.f + expf(-g)) * u;
}

__global__ void GatherColumnsKernel(const float* src, int ss, int off, int w, const std::int32_t* order, std::size_t n,
                                    float* dst) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * w) return;
    const std::size_t r = i / w, c = i % w;
    dst[i] = src[static_cast<std::size_t>(order[r]) * ss + off + c];
}

__global__ void ScatterColumnsKernel(const float* src, int w, const std::int32_t* order, std::size_t n, float* dst,
                                     int ds, int off) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * w) return;
    const std::size_t r = i / w, c = i % w;
    dst[static_cast<std::size_t>(order[r]) * ds + off + c] = src[i];
}

__global__ void ClampKernel(float* x, std::size_t n, float lo, float hi) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fminf(fmaxf(x[i], lo), hi);
}

__global__ void AxpbyKernel(float* x, const float* y, std::size_t n, float a, float b) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = a * x[i] + b * y[i];
}

constexpr int kMaxChannels = 8;
constexpr int kMaxHidden = 32;

__device__ void ln_small(const float* x, int c, float eps, float* y) {
    float m = 0.f;
    for (int k = 0; k < c; ++k) m += x[k];
    m /= static_cast<float>(c);
    float q = 0.f;
    for (int k = 0; k < c; ++k) {
        const float d = x[k] - m;
        q += d * d;
    }
    const float inv = rsqrtf(q / static_cast<float>(c) + eps);
    for (int k = 0; k < c; ++k) y[k] = (x[k] - m) * inv;
}

__global__ void DecoderInputKernel(const float* sdf, std::size_t n, int channels, const float* w, const float* b,
                                   float* out) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = sdf[i];
    for (int c = 0; c < channels; ++c) out[i * channels + c] = s * w[c] + b[c];
}

// One thread per (token, voxel).
__global__ void DecoderPremixKernel(const float* x, const float* mod, std::size_t n, int channels, const float* nw,
                                    const float* nb, float eps, float* compact) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float h[kMaxChannels];
    ln_small(x + i * channels, channels, eps, h);
    const float* m = mod + i * 6 * channels;   // [6, c] of this voxel
    for (int c = 0; c < channels; ++c) {
        const float v = h[c] * nw[c] + nb[c];
        compact[i * channels + c] = (1.f + m[channels + c]) * v + m[c];
    }
}

__global__ void DecoderPostmixKernel(float* x, const float* u, const float* mod, std::size_t n, int channels,
                                     const float* nw, const float* nb, float eps, const float* fc1, const float* b1,
                                     int hidden, const float* fc2, const float* b2) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* m = mod + i * 6 * channels;
    const float* gate = m + 2 * channels;
    const float* shift = m + 3 * channels;
    const float* scale = m + 4 * channels;
    const float* mlp_gate = m + 5 * channels;
    float r[kMaxChannels], h[kMaxChannels], a[kMaxHidden];
    for (int c = 0; c < channels; ++c) r[c] = x[i * channels + c] + gate[c] * u[i * channels + c];
    ln_small(r, channels, eps, h);
    for (int c = 0; c < channels; ++c) h[c] = (1.f + scale[c]) * (h[c] * nw[c] + nb[c]) + shift[c];
    for (int j = 0; j < hidden; ++j) {
        float s = b1[j];
        for (int c = 0; c < channels; ++c) s += fc1[j * channels + c] * h[c];
        a[j] = 0.5f * s * (1.f + erff(s * 0.70710678118654752f));
    }
    for (int c = 0; c < channels; ++c) {
        float s = b2[c];
        for (int j = 0; j < hidden; ++j) s += fc2[c * hidden + j] * a[j];
        x[i * channels + c] = r[c] + mlp_gate[c] * s;
    }
}

__global__ void DecoderOutputKernel(const float* x, std::size_t n, int channels, float eps, const float* w, float b,
                                    float lo, float hi, float* out) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float h[kMaxChannels];
    ln_small(x + i * channels, channels, eps, h);
    float s = b;
    for (int c = 0; c < channels; ++c) s += w[c] * h[c];
    out[i] = fminf(fmaxf(s, lo), hi);
}

}  // namespace

void rope_rms_heads(float* x, int n, int stride, int offset, int heads, int d, const float* angles, const float* weight,
                    float eps) {
    if (n == 0) return;
    const std::size_t total = static_cast<std::size_t>(n) * heads;
    RopeRmsKernel<<<blocks_for(total), kThreads>>>(x, n, stride, offset, heads, d, angles, weight, eps);
    launched("rope rms");
}

void dino_rope(float* qkv, int tokens, int first, int width, int heads, int d, const float* angles) {
    const int rows = tokens - first;
    if (rows <= 0) return;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * d;   // 2 (q, k) * d / 2
    DinoRopeKernel<<<blocks_for(total), kThreads>>>(qkv, rows, first, width, heads, d, angles);
    launched("dino rope");
}

void swiglu(const float* gu, int rows, int cols, float* out) {
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    if (n == 0) return;
    SwigluKernel<<<blocks_for(n), kThreads>>>(gu, static_cast<std::size_t>(rows), cols, out);
    launched("swiglu");
}

void gather_columns(const float* src, int ss, int off, int w, const std::int32_t* order, int n, float* dst) {
    const std::size_t total = static_cast<std::size_t>(n) * w;
    if (total == 0) return;
    GatherColumnsKernel<<<blocks_for(total), kThreads>>>(src, ss, off, w, order, static_cast<std::size_t>(n), dst);
    launched("gather columns");
}

void scatter_columns(const float* src, int w, const std::int32_t* order, int n, float* dst, int ds, int off) {
    const std::size_t total = static_cast<std::size_t>(n) * w;
    if (total == 0) return;
    ScatterColumnsKernel<<<blocks_for(total), kThreads>>>(src, w, order, static_cast<std::size_t>(n), dst, ds, off);
    launched("scatter columns");
}

void clamp(float* x, std::size_t n, float lo, float hi) {
    if (n == 0) return;
    ClampKernel<<<blocks_for(n), kThreads>>>(x, n, lo, hi);
    launched("clamp");
}

void axpby(float* x, const float* y, std::size_t n, float a, float b) {
    if (n == 0) return;
    AxpbyKernel<<<blocks_for(n), kThreads>>>(x, y, n, a, b);
    launched("axpby");
}

void decoder_input(const float* sdf, int tokens, int voxels, int channels, const float* w, const float* b, float* out) {
    const std::size_t n = static_cast<std::size_t>(tokens) * voxels;
    if (n == 0) return;
    DecoderInputKernel<<<blocks_for(n), kThreads>>>(sdf, n, channels, w, b, out);
    launched("decoder input");
}

void decoder_premix(const float* x, const float* mod, int tokens, int voxels, int channels, const float* nw,
                    const float* nb, float eps, float* compact) {
    const std::size_t n = static_cast<std::size_t>(tokens) * voxels;
    if (n == 0) return;
    if (channels > kMaxChannels) throw std::runtime_error("Direct3D-V3 decoder: too many channels");
    DecoderPremixKernel<<<blocks_for(n), kThreads>>>(x, mod, n, channels, nw, nb, eps, compact);
    launched("decoder premix");
}

void decoder_postmix(float* x, const float* u, const float* mod, int tokens, int voxels, int channels, const float* nw,
                     const float* nb, float eps, const float* fc1, const float* b1, int hidden, const float* fc2,
                     const float* b2) {
    const std::size_t n = static_cast<std::size_t>(tokens) * voxels;
    if (n == 0) return;
    if (channels > kMaxChannels || hidden > kMaxHidden) throw std::runtime_error("Direct3D-V3 decoder: too wide");
    DecoderPostmixKernel<<<blocks_for(n), kThreads>>>(x, u, mod, n, channels, nw, nb, eps, fc1, b1, hidden, fc2, b2);
    launched("decoder postmix");
}

void decoder_output(const float* x, int tokens, int voxels, int channels, float eps, const float* w, float b, float lo,
                    float hi, float* out) {
    const std::size_t n = static_cast<std::size_t>(tokens) * voxels;
    if (n == 0) return;
    DecoderOutputKernel<<<blocks_for(n), kThreads>>>(x, n, channels, eps, w, b, lo, hi, out);
    launched("decoder output");
}

}  // namespace gufo::direct3d_v3::gpu
