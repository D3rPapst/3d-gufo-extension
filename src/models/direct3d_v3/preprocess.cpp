// Direct3D-V3: reference image preprocessing (see preprocess.hpp).
// Written with AI assistance (Claude Code), 2026-12-13.
#include "src/models/direct3d_v3/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "src/models/direct3d_v3/config.hpp"

namespace gufo::direct3d_v3 {
namespace {

struct Coefficients {
    std::vector<int> first, count;
    std::vector<std::int32_t> weights;   // [out, ksize]
    int ksize = 0;
};

// PIL precompute_coeffs with the bilinear (triangle) filter, support 1.
Coefficients pil_bilinear_coefficients(int in_size, int out_size) {
    constexpr int kPrecision = 22;
    const double scale = static_cast<double>(in_size) / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 1.0 * filterscale;
    Coefficients c;
    c.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    c.first.resize(static_cast<std::size_t>(out_size));
    c.count.resize(static_cast<std::size_t>(out_size));
    c.weights.assign(static_cast<std::size_t>(out_size) * static_cast<std::size_t>(c.ksize), 0);
    std::vector<double> k(static_cast<std::size_t>(c.ksize));
    const double ss = 1.0 / filterscale;
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        int xmin = static_cast<int>(center - support + 0.5);
        xmin = std::max(xmin, 0);
        int xmax = static_cast<int>(center + support + 0.5);
        xmax = std::min(xmax, in_size) - xmin;
        double ww = 0;
        for (int x = 0; x < xmax; ++x) {
            const double t = std::fabs((x + xmin - center + 0.5) * ss);
            k[static_cast<std::size_t>(x)] = t < 1.0 ? 1.0 - t : 0.0;
            ww += k[static_cast<std::size_t>(x)];
        }
        for (int x = 0; x < xmax; ++x) {
            const double w = ww != 0.0 ? k[static_cast<std::size_t>(x)] / ww : k[static_cast<std::size_t>(x)];
            c.weights[static_cast<std::size_t>(xx) * static_cast<std::size_t>(c.ksize) + static_cast<std::size_t>(x)] =
                static_cast<std::int32_t>(w < 0 ? w * (1 << kPrecision) - 0.5 : w * (1 << kPrecision) + 0.5);
        }
        c.first[static_cast<std::size_t>(xx)] = xmin;
        c.count[static_cast<std::size_t>(xx)] = xmax;
    }
    return c;
}

std::uint8_t clip8(std::int64_t value) {
    value >>= 22;
    return static_cast<std::uint8_t>(std::clamp<std::int64_t>(value, 0, 255));
}

float cubic(float x) {   // a = -0.5 (torch upsample_bicubic2d_aa / PIL BICUBIC)
    constexpr float a = -0.5f;
    x = std::fabs(x);
    if (x < 1.f) return ((a + 2.f) * x - (a + 3.f)) * x * x + 1.f;
    if (x < 2.f) return (((x - 5.f) * x + 8.f) * x - 4.f) * a;
    return 0.f;
}

struct AaWeights {
    std::vector<int> first, count;
    std::vector<float> w;   // [out, ksize]
    int ksize = 0;
};

// torch _compute_indices_min_size_weights_aa (align_corners = False, antialias = True).
AaWeights torch_aa_weights(int in_size, int out_size) {
    const float scale = static_cast<float>(in_size) / static_cast<float>(out_size);
    const float support = scale >= 1.f ? 2.f * scale : 2.f;
    const float invscale = scale >= 1.f ? 1.f / scale : 1.f;
    AaWeights a;
    a.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    a.first.resize(static_cast<std::size_t>(out_size));
    a.count.resize(static_cast<std::size_t>(out_size));
    a.w.assign(static_cast<std::size_t>(out_size) * static_cast<std::size_t>(a.ksize), 0.f);
    for (int i = 0; i < out_size; ++i) {
        const float center = scale * (static_cast<float>(i) + 0.5f);
        const int xmin = std::max(static_cast<int>(center - support + 0.5f), 0);
        const int xsize = std::min(static_cast<int>(center + support + 0.5f), in_size) - xmin;
        float total = 0.f;
        float* w = a.w.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(a.ksize);
        for (int j = 0; j < xsize; ++j) {
            w[j] = cubic((static_cast<float>(j + xmin) - center + 0.5f) * invscale);
            total += w[j];
        }
        for (int j = 0; j < xsize; ++j) w[j] = total != 0.f ? w[j] / total : 0.f;
        a.first[static_cast<std::size_t>(i)] = xmin;
        a.count[static_cast<std::size_t>(i)] = xsize;
    }
    return a;
}

}  // namespace

std::vector<std::uint8_t> resize_pil_bilinear(const std::uint8_t* px, int ch, int width, int height, int out_width,
                                              int out_height) {
    if (px == nullptr || ch <= 0 || width <= 0 || height <= 0 || out_width <= 0 || out_height <= 0) return {};
    const Coefficients cx = pil_bilinear_coefficients(width, out_width);
    const Coefficients cy = pil_bilinear_coefficients(height, out_height);
    const std::size_t C = static_cast<std::size_t>(ch);
    std::vector<std::uint8_t> horizontal(static_cast<std::size_t>(height) * static_cast<std::size_t>(out_width) * C);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y)
        for (int xx = 0; xx < out_width; ++xx)
            for (std::size_t c = 0; c < C; ++c) {
                std::int64_t sum = std::int64_t{1} << 21;
                const std::size_t wb = static_cast<std::size_t>(xx) * static_cast<std::size_t>(cx.ksize);
                for (int x = 0; x < cx.count[static_cast<std::size_t>(xx)]; ++x)
                    sum += static_cast<std::int64_t>(cx.weights[wb + static_cast<std::size_t>(x)]) *
                           px[(static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                               static_cast<std::size_t>(cx.first[static_cast<std::size_t>(xx)] + x)) * C + c];
                horizontal[(static_cast<std::size_t>(y) * static_cast<std::size_t>(out_width) + static_cast<std::size_t>(xx)) * C + c] =
                    clip8(sum);
            }
    std::vector<std::uint8_t> out(static_cast<std::size_t>(out_height) * static_cast<std::size_t>(out_width) * C);
#pragma omp parallel for schedule(static)
    for (int yy = 0; yy < out_height; ++yy)
        for (int x = 0; x < out_width; ++x)
            for (std::size_t c = 0; c < C; ++c) {
                std::int64_t sum = std::int64_t{1} << 21;
                const std::size_t wb = static_cast<std::size_t>(yy) * static_cast<std::size_t>(cy.ksize);
                for (int y = 0; y < cy.count[static_cast<std::size_t>(yy)]; ++y)
                    sum += static_cast<std::int64_t>(cy.weights[wb + static_cast<std::size_t>(y)]) *
                           horizontal[(static_cast<std::size_t>(cy.first[static_cast<std::size_t>(yy)] + y) *
                                           static_cast<std::size_t>(out_width) +
                                       static_cast<std::size_t>(x)) * C + c];
                out[(static_cast<std::size_t>(yy) * static_cast<std::size_t>(out_width) + static_cast<std::size_t>(x)) * C + c] =
                    clip8(sum);
            }
    return out;
}

std::vector<float> resize_bicubic_aa(const float* plane, int width, int height, int out_width, int out_height) {
    if (plane == nullptr || width <= 0 || height <= 0 || out_width <= 0 || out_height <= 0) return {};
    const AaWeights wx = torch_aa_weights(width, out_width);
    const AaWeights wy = torch_aa_weights(height, out_height);
    // Width first (the last dimension), then height.
    std::vector<float> tmp(static_cast<std::size_t>(height) * static_cast<std::size_t>(out_width));
#pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < out_width; ++x) {
            const float* w = wx.w.data() + static_cast<std::size_t>(x) * static_cast<std::size_t>(wx.ksize);
            const float* src = plane + static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + wx.first[static_cast<std::size_t>(x)];
            float s = 0.f;
            for (int j = 0; j < wx.count[static_cast<std::size_t>(x)]; ++j) s += w[j] * src[j];
            tmp[static_cast<std::size_t>(y) * static_cast<std::size_t>(out_width) + static_cast<std::size_t>(x)] = s;
        }
    std::vector<float> out(static_cast<std::size_t>(out_height) * static_cast<std::size_t>(out_width));
#pragma omp parallel for schedule(static)
    for (int y = 0; y < out_height; ++y) {
        const float* w = wy.w.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(wy.ksize);
        for (int x = 0; x < out_width; ++x) {
            float s = 0.f;
            for (int j = 0; j < wy.count[static_cast<std::size_t>(y)]; ++j)
                s += w[j] * tmp[static_cast<std::size_t>(wy.first[static_cast<std::size_t>(y)] + j) * static_cast<std::size_t>(out_width) +
                                static_cast<std::size_t>(x)];
            out[static_cast<std::size_t>(y) * static_cast<std::size_t>(out_width) + static_cast<std::size_t>(x)] = s;
        }
    }
    return out;
}

bool prepare_image(const std::uint8_t* rgba, int width, int height, std::vector<std::uint8_t>* out, std::string* error) {
    if (rgba == nullptr || out == nullptr || width <= 0 || height <= 0) {
        if (error) *error = "Direct3D-V3: empty image";
        return false;
    }
    const std::size_t W = static_cast<std::size_t>(width), H = static_cast<std::size_t>(height);
    std::size_t fg = 0;
    int x0 = width, y0 = height, x1 = -1, y1 = -1;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            if (rgba[(static_cast<std::size_t>(y) * W + static_cast<std::size_t>(x)) * 4 + 3] > 0) {
                ++fg;
                x0 = std::min(x0, x);
                x1 = std::max(x1, x);
                y0 = std::min(y0, y);
                y1 = std::max(y1, y);
            }
    // foreground.mean() >= 0.001: crop to the box of alpha > 0
    if (!(static_cast<double>(fg) / static_cast<double>(W * H) >= 0.001)) {
        x0 = 0;
        y0 = 0;
        x1 = width - 1;
        y1 = height - 1;
    }
    const int cw = x1 - x0 + 1, chh = y1 - y0 + 1;
    const int side = std::max(cw, chh);
    if (side > kMaxCutoutSide) {
        if (error)
            *error = "Direct3D-V3: input image is too large (the cutout of " + std::to_string(cw) + " x " + std::to_string(chh) +
                     " pixels must be at most " + std::to_string(kMaxCutoutSide) + " pixels a side)";
        return false;
    }
    const int left = (side - cw) / 2, top = (side - chh) / 2;
    std::vector<std::uint8_t> square(static_cast<std::size_t>(side) * static_cast<std::size_t>(side) * 3, 255);
    for (int y = 0; y < chh; ++y)
        for (int x = 0; x < cw; ++x) {
            const std::uint8_t* p = rgba + (static_cast<std::size_t>(y + y0) * W + static_cast<std::size_t>(x + x0)) * 4;
            const double alpha = p[3] / 255.0;
            std::uint8_t* q = square.data() +
                              (static_cast<std::size_t>(y + top) * static_cast<std::size_t>(side) + static_cast<std::size_t>(x + left)) * 3;
            for (int c = 0; c < 3; ++c) {
                // (127 * (1 - alpha) + rgb * alpha).astype(uint8), then rgb[:, :, ::-1]
                const double v = 127.0 * (1.0 - alpha) + static_cast<double>(p[2 - c]) * alpha;
                q[c] = static_cast<std::uint8_t>(v);
            }
        }
    if (side == kPrepareSize) {
        *out = std::move(square);
    } else {
        *out = resize_pil_bilinear(square.data(), 3, side, side, kPrepareSize, kPrepareSize);
    }
    return true;
}

std::vector<float> stage_pixels(const std::vector<std::uint8_t>& prepared, int side, int size) {
    static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
    const std::size_t S = static_cast<std::size_t>(side);
    std::vector<float> out(3 * static_cast<std::size_t>(size) * static_cast<std::size_t>(size));
    std::vector<float> plane(S * S);
    for (int c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < S * S; ++i) plane[i] = static_cast<float>(prepared[i * 3 + static_cast<std::size_t>(c)]) / 255.f;
        std::vector<float> r = size == side ? plane : resize_bicubic_aa(plane.data(), side, side, size, size);
        float* dst = out.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
        for (std::size_t i = 0; i < r.size(); ++i) dst[i] = (r[i] - kMean[c]) / kStd[c];
    }
    return out;
}

}  // namespace gufo::direct3d_v3
