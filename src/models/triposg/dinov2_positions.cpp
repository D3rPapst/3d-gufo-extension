// TripoSG: DINOv2 position table resampling (see dinov2_positions.hpp).
// AI-assisted (Claude Code), 2026-12-22.
#include "dinov2_positions.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace gufo::triposg {
namespace {

// PyTorch's cubic convolution weights (A = -0.75) for the taps at -1, 0, 1, 2 around floor(src).
void cubic_weights(double t, double w[4]) {
    const double a = -0.75;
    auto k1 = [&](double x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };          // |x| <= 1
    auto k2 = [&](double x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };    // 1 < |x| < 2
    w[0] = k2(t + 1);
    w[1] = k1(t);
    w[2] = k1(1 - t);
    w[3] = k2(2 - t);
}

}  // namespace

bool valid_image_size(int size) { return size >= 224 && size <= 518 && size % 14 == 0; }

std::vector<float> dinov2_resample_positions(const std::vector<float>& table, int n_in, int n_out, int width, bool scale_mode) {
    if (n_in < 1 || n_out < 1 || width < 1 ||
        table.size() != (static_cast<std::size_t>(n_in) * static_cast<std::size_t>(n_in) + 1) * static_cast<std::size_t>(width))
        return {};
    if (n_in == n_out) return table;
    const std::size_t W = static_cast<std::size_t>(width), NI = static_cast<std::size_t>(n_in), NO = static_cast<std::size_t>(n_out);
    const double scale = scale_mode ? 1.0 / ((static_cast<double>(n_out) + 0.1) / static_cast<double>(n_in))
                                    : static_cast<double>(n_in) / static_cast<double>(n_out);
    // One axis: m[o][i] = weight of input i for output o (border taps clamp, weights add up).
    std::vector<double> m(NO * NI, 0.0);
    for (int o = 0; o < n_out; ++o) {
        const double src = (static_cast<double>(o) + 0.5) * scale - 0.5;
        const double fl = std::floor(src);
        double w[4];
        cubic_weights(src - fl, w);
        for (int k = 0; k < 4; ++k) {
            const int idx = std::clamp(static_cast<int>(fl) - 1 + k, 0, n_in - 1);
            m[static_cast<std::size_t>(o) * NI + static_cast<std::size_t>(idx)] += w[k];
        }
    }
    const float* patches = table.data() + W;
    // Rows (y) first, then columns (x), in double; rounded to float once at the end.
    std::vector<double> mid(NO * NI * W, 0.0);
    for (std::size_t o = 0; o < NO; ++o)
        for (std::size_t y = 0; y < NI; ++y) {
            const double wy = m[o * NI + y];
            if (wy == 0.0) continue;
            for (std::size_t x = 0; x < NI; ++x) {
                const float* s = patches + (y * NI + x) * W;
                double* d = mid.data() + (o * NI + x) * W;
                for (std::size_t c = 0; c < W; ++c) d[c] += wy * static_cast<double>(s[c]);
            }
        }
    std::vector<float> out((NO * NO + 1) * W);
    std::copy(table.begin(), table.begin() + static_cast<std::ptrdiff_t>(W), out.begin());
    std::vector<double> acc(W);
    for (std::size_t o = 0; o < NO; ++o)
        for (std::size_t p = 0; p < NO; ++p) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (std::size_t x = 0; x < NI; ++x) {
                const double wx = m[p * NI + x];
                if (wx == 0.0) continue;
                const double* s = mid.data() + (o * NI + x) * W;
                for (std::size_t c = 0; c < W; ++c) acc[c] += wx * s[c];
            }
            float* d = out.data() + (1 + o * NO + p) * W;
            for (std::size_t c = 0; c < W; ++c) d[c] = static_cast<float>(acc[c]);
        }
    return out;
}

bool dinov2_positions_for_grid(int grid, const std::vector<float>& baked, int baked_grid, const std::vector<float>& trained,
                               int trained_grid, int width, std::vector<float>* out, std::string* error) {
    if (grid == baked_grid) {
        *out = baked;
        return true;
    }
    const std::size_t rows = static_cast<std::size_t>(trained_grid) * static_cast<std::size_t>(trained_grid) + 1;
    if (grid < 1 || trained.size() != rows * static_cast<std::size_t>(width)) {
        if (error)
            *error = "DINOv2: no trained position table in the weights file (embeddings.position_embeddings), only image_size " +
                     std::to_string(baked_grid * 14) + " is available";
        return false;
    }
    *out = dinov2_resample_positions(trained, trained_grid, grid, width, true);
    return !out->empty();
}

}  // namespace gufo::triposg
