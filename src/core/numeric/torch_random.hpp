// A generator that reproduces PyTorch's CPU random stream, so native pipelines start from the
// same noise as their PyTorch references. General helper of this package (MIT); it ports no
// model code. (Until 0.3.0 it was part of src/models/hi3d/scheduler.hpp.)
// AI-assisted (Claude Code), 2026-11-29; moved 2026-12-24.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace gufo::numeric {

// torch.Generator("cpu").manual_seed(seed) and torch.randn(count) on it, float32 (count >= 16
// path of at::native normal_fill: uniforms from mt19937 (24-bit floats), Box-Muller on
// blocks of 16, the tail block recomputed from fresh uniforms over the last 16 entries).
// The generator state carries over between calls, like a torch.Generator that a pipeline
// keeps across several randn calls.
class TorchCpuGenerator {
public:
    explicit TorchCpuGenerator(std::uint64_t seed) : gen_(static_cast<std::uint32_t>(seed)) {}
    std::vector<float> randn(std::size_t count) {
        std::vector<float> d(count);
        if (count < 16) {
            // torch uses a different (double) path below 16 values; the callers never ask for
            // that. One block of 16 keeps the function total.
            std::vector<float> block(16);
            for (auto& v : block) v = uniform();
            box_muller16(block.data());
            std::copy(block.begin(), block.begin() + static_cast<std::ptrdiff_t>(count), d.begin());
            return d;
        }
        for (std::size_t i = 0; i < count; ++i) d[i] = uniform();
        for (std::size_t i = 0; i + 16 <= count; i += 16) box_muller16(d.data() + i);
        if (count % 16 != 0) {
            float* tail = d.data() + count - 16;
            for (int i = 0; i < 16; ++i) tail[i] = uniform();
            box_muller16(tail);
        }
        return d;
    }

private:
    float uniform() {
        const std::uint32_t r = gen_();
        return static_cast<float>(r & ((1u << 24) - 1)) * static_cast<float>(1.0 / 16777216.0);
    }
    static void box_muller16(float* p) {
        for (int j = 0; j < 8; ++j) {
            const float u1 = 1.f - p[j];
            const float u2 = p[j + 8];
            const float radius = std::sqrt(-2.f * std::log(u1));
            const float theta = 2.f * static_cast<float>(3.14159265358979323846) * u2;
            p[j] = radius * std::cos(theta);
            p[j + 8] = radius * std::sin(theta);
        }
    }
    std::mt19937 gen_;
};

inline std::vector<float> torch_randn(std::size_t count, std::uint64_t seed) { return TorchCpuGenerator(seed).randn(count); }

}  // namespace gufo::numeric
