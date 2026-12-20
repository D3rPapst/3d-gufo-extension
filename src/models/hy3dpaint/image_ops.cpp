// Hunyuan3D-2.1 Paint: image helpers that mirror PIL / transformers / OpenCV / torch fp16 behaviour
// (see paint_cpu.hpp).
// Written with AI assistance (Claude Code), 2026-12-20.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "src/models/hy3dpaint/paint_cpu.hpp"

namespace gufo::hy3dpaint {

namespace {

// ---- PIL Resample.c (8 bpc) ----
constexpr int kPrecisionBits = 32 - 8 - 2;

double bicubic_filter(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

// precompute_coeffs + normalize_coeffs_8bpc
int coeffs(int in_size, int out_size, std::vector<int>& bounds, std::vector<int>& kk) {
    const double scale = double(in_size) / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 2.0 * filterscale;
    const int ksize = int(std::ceil(support)) * 2 + 1;
    bounds.assign(std::size_t(out_size) * 2, 0);
    kk.assign(std::size_t(out_size) * ksize, 0);
    std::vector<double> k(ksize);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = int(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = int(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        for (int x = 0; x < xmax; ++x) {
            const double w = bicubic_filter((x + xmin - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; ++x)
            if (ww != 0.0) k[x] /= ww;
        for (int x = xmax; x < ksize; ++x) k[x] = 0;
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = xmax;
        for (int x = 0; x < ksize; ++x) {
            const double v = k[x] * (1 << kPrecisionBits);
            kk[std::size_t(xx) * ksize + x] = v < 0 ? int(-0.5 + v) : int(0.5 + v);
        }
    }
    return ksize;
}

inline std::uint8_t clip8(int in) {
    if (in >= (1 << kPrecisionBits) * 256) return 255;
    if (in <= 0) return 0;
    return std::uint8_t(in >> kPrecisionBits);
}

Image8 resample(const Image8& in, int ow, int oh) {
    std::vector<int> bx, kx, by, ky;
    const int ksx = coeffs(in.w, ow, bx, kx);
    const int ksy = coeffs(in.h, oh, by, ky);
    const int C = in.c;
    // vertical rows needed
    const int ybox_first = by[0];
    const int ybox_last = by[(oh - 1) * 2] + by[(oh - 1) * 2 + 1];
    Image8 tmp;
    tmp.w = ow;
    tmp.h = ybox_last - ybox_first;
    tmp.c = C;
    tmp.px.assign(std::size_t(tmp.w) * tmp.h * C, 0);
    const bool need_h = ow != in.w, need_v = oh != in.h;
    const Image8* src = &in;
    int row0 = 0;
    if (need_h) {
        for (int y = 0; y < tmp.h; ++y)
            for (int xx = 0; xx < ow; ++xx) {
                const int xmin = bx[xx * 2], xmax = bx[xx * 2 + 1];
                const int* k = &kx[std::size_t(xx) * ksx];
                for (int c = 0; c < C; ++c) {
                    int ss = 1 << (kPrecisionBits - 1);
                    for (int x = 0; x < xmax; ++x)
                        ss += int(in.px[(std::size_t(y + ybox_first) * in.w + x + xmin) * C + c]) * k[x];
                    tmp.px[(std::size_t(y) * ow + xx) * C + c] = clip8(ss);
                }
            }
        src = &tmp;
        row0 = ybox_first;
    }
    if (!need_v) {
        if (!need_h) return in;
        return tmp;
    }
    Image8 out;
    out.w = ow;
    out.h = oh;
    out.c = C;
    out.px.assign(std::size_t(ow) * oh * C, 0);
    for (int yy = 0; yy < oh; ++yy) {
        const int ymin = by[yy * 2] - row0, ymax = by[yy * 2 + 1];
        const int* k = &ky[std::size_t(yy) * ksy];
        for (int xx = 0; xx < ow; ++xx)
            for (int c = 0; c < C; ++c) {
                int ss = 1 << (kPrecisionBits - 1);
                for (int y = 0; y < ymax; ++y) ss += int(src->px[(std::size_t(y + ymin) * src->w + xx) * C + c]) * k[y];
                out.px[(std::size_t(yy) * ow + xx) * C + c] = clip8(ss);
            }
    }
    return out;
}

}  // namespace

Image8 pil_resize_bicubic(const Image8& in, int w, int h) {
    if (in.w == w && in.h == h) return in;
    if (in.c != 4) return resample(in, w, h);
    // RGBA -> RGBa (premultiplied), resize, RGBa -> RGBA
    Image8 pm = in;
    for (std::size_t i = 0; i < pm.px.size(); i += 4) {
        const unsigned a = pm.px[i + 3];
        for (int c = 0; c < 3; ++c) {
            const unsigned tmp = unsigned(pm.px[i + c]) * a + 128;
            pm.px[i + c] = std::uint8_t(((tmp >> 8) + tmp) >> 8);
        }
    }
    Image8 out = resample(pm, w, h);
    for (std::size_t i = 0; i < out.px.size(); i += 4) {
        const unsigned a = out.px[i + 3];
        if (a == 255 || a == 0) continue;
        for (int c = 0; c < 3; ++c) {
            const unsigned v = (255u * out.px[i + c]) / a;
            out.px[i + c] = std::uint8_t(std::min(v, 255u));
        }
    }
    return out;
}

Image8 paste_on_white(const Image8& rgba) {
    Image8 out;
    out.w = rgba.w;
    out.h = rgba.h;
    out.c = 3;
    out.px.resize(std::size_t(out.w) * out.h * 3);
    for (std::size_t p = 0; p < std::size_t(out.w) * out.h; ++p) {
        const unsigned m = rgba.px[p * 4 + 3];
        for (int c = 0; c < 3; ++c) {
            const unsigned v = 255u * (255u - m) + unsigned(rgba.px[p * 4 + c]) * m;
            const unsigned tmp = v + 128;
            out.px[p * 3 + c] = std::uint8_t(((tmp >> 8) + tmp) >> 8);
        }
    }
    return out;
}

Image8 prepare_reference(const Image8& in, int view_size) {
    Image8 im = pil_resize_bicubic(in, 512, 512);
    if (im.c == 4) im = paste_on_white(im);
    else if (im.c == 1) {
        Image8 rgb{im.w, im.h, 3, std::vector<std::uint8_t>(std::size_t(im.w) * im.h * 3)};
        for (std::size_t i = 0; i < std::size_t(im.w) * im.h; ++i) rgb.px[i * 3] = rgb.px[i * 3 + 1] = rgb.px[i * 3 + 2] = im.px[i];
        im = std::move(rgb);
    }
    if (view_size != 512) im = pil_resize_bicubic(im, view_size, view_size);
    return im;
}

std::vector<float> dino_pixels(const Image8& rgb) {
    // resize shortest edge 256 (BICUBIC), center crop 224, rescale 1/255, ImageNet normalisation
    int w = 256, h = 256;
    if (rgb.w != rgb.h) {
        if (rgb.w < rgb.h) h = int(256.0 * rgb.h / rgb.w);
        else w = int(256.0 * rgb.w / rgb.h);
    }
    const Image8 r = pil_resize_bicubic(rgb, w, h);
    const int top = (h - 224) / 2, left = (w - 224) / 2;
    const double mean[3] = {0.485, 0.456, 0.406}, stdv[3] = {0.229, 0.224, 0.225};
    std::vector<float> out(3 * 224 * 224);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < 224; ++y)
            for (int x = 0; x < 224; ++x) {
                const float v = float(double(r.px[(std::size_t(y + top) * w + x + left) * 3 + c]) * (1.0 / 255.0));
                out[(std::size_t(c) * 224 + y) * 224 + x] = float((double(v) - float(mean[c])) / float(stdv[c]));
            }
    return out;
}

std::vector<std::uint8_t> half_size_u8(const std::vector<std::uint8_t>& rgb8, int w, int h) {
    const int ow = w / 2, oh = h / 2;
    std::vector<std::uint8_t> out(std::size_t(ow) * oh * 3);
    auto f = [](std::uint8_t k) { return float(double(k) / 255.0); };
    for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x)
            for (int c = 0; c < 3; ++c) {
                const std::size_t a = (std::size_t(2 * y) * w + 2 * x) * 3 + c, b = a + 3, d = a + std::size_t(w) * 3, e = d + 3;
                const float v = ((f(rgb8[a]) + f(rgb8[b])) + (f(rgb8[d]) + f(rgb8[e]))) * 0.25f;
                const float s = v * 255.f;
                out[(std::size_t(y) * ow + x) * 3 + c] = std::uint8_t(std::min(255.f, std::max(0.f, s)));
            }
    return out;
}

// ---- voxel indices (torch fp16 arithmetic) ----
namespace {
// float -> IEEE half -> float, round to nearest even
float to_half(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = x & 0x80000000u;
    float a = std::fabs(f);
    if (a >= 65520.f) return sign ? -INFINITY : INFINITY;
    if (a < 6.103515625e-05f) {   // subnormal half: multiples of 2^-24
        const float q = std::nearbyint(a * 16777216.f) / 16777216.f;
        return sign ? -q : q;
    }
    int e;
    std::frexp(a, &e);   // a = m * 2^e, m in [0.5, 1)
    const float ulp = std::ldexp(1.f, e - 11);
    const float q = std::nearbyint(a / ulp) * ulp;
    return sign ? -q : q;
}
}  // namespace

std::vector<std::vector<std::int32_t>> voxel_indices(const std::vector<Image8>& maps) {
    const int nv = int(maps.size());
    const int res = maps[0].w;
    const int H = res / 8;
    // position.half(): float32(k / 255) rounded to half; [nv, res, res, 3]
    float lut[256];
    for (int k = 0; k < 256; ++k) lut[k] = to_half(float(k) / 255.f);
    std::vector<float> pos(std::size_t(nv) * res * res * 3);
    for (int v = 0; v < nv; ++v)
        for (std::size_t i = 0; i < std::size_t(res) * res * 3; ++i) pos[std::size_t(v) * res * res * 3 + i] = lut[maps[v].px[i]];
    const int grids[4] = {H, H / 2, H / 4, H / 8};
    const int vres[4] = {H * 8, H * 4, H * 2, H};
    std::vector<std::vector<std::int32_t>> out(4);
    for (int l = 0; l < 4; ++l) {
        const int g = grids[l], cell = res / g;
        const int thres = (cell * cell) / 16;
        // valid mask, zero the invalid pixels in place (persists into the next levels)
        std::vector<std::uint8_t> valid(std::size_t(nv) * res * res);
        for (std::size_t p = 0; p < valid.size(); ++p) {
            float* q = &pos[p * 3];
            valid[p] = q[0] != 1.f && q[1] != 1.f && q[2] != 1.f;
            if (!valid[p]) q[0] = q[1] = q[2] = 0.f;
        }
        auto& o = out[l];
        o.assign(std::size_t(nv) * g * g * 3, 0);
        for (int v = 0; v < nv; ++v)
            for (int gy = 0; gy < g; ++gy)
                for (int gx = 0; gx < g; ++gx) {
                    double s[3] = {0, 0, 0};
                    long long cnt = 0;
                    for (int y = gy * cell; y < (gy + 1) * cell; ++y)
                        for (int x = gx * cell; x < (gx + 1) * cell; ++x) {
                            const std::size_t p = (std::size_t(v) * res + y) * res + x;
                            for (int c = 0; c < 3; ++c) s[c] += pos[p * 3 + c];
                            cnt += valid[p];
                        }
                    for (int c = 0; c < 3; ++c) {
                        float gp = to_half(float(s[c]));
                        gp = to_half(gp / float(std::max<long long>(cnt, 1)));
                        if (cnt < thres) gp = 0.f;
                        gp = std::min(1.f, std::max(0.f, gp));
                        gp = to_half(gp * float(vres[l] - 1));
                        o[((std::size_t(v) * g + gy) * g + gx) * 3 + c] = std::int32_t(std::nearbyint(gp));
                    }
                }
    }
    return out;
}

void rope_tables(const std::vector<std::int32_t>& vox, int vr, std::vector<float>* cs, std::vector<float>* sn) {
    // get_1d_rotary_pos_embed(dim, arange(vr)) for dim 24 (x, y) and 16 (z), F32
    auto table = [vr](int dim, std::vector<float>& c, std::vector<float>& s) {
        c.assign(std::size_t(vr) * dim, 0.f);
        s.assign(std::size_t(vr) * dim, 0.f);
        for (int i = 0; i < dim / 2; ++i) {
            const float f = 1.0f / std::pow(10000.f, float(2 * i) / float(dim));
            for (int p = 0; p < vr; ++p) {
                const float a = float(p) * f;
                c[std::size_t(p) * dim + 2 * i] = c[std::size_t(p) * dim + 2 * i + 1] = std::cos(a);
                s[std::size_t(p) * dim + 2 * i] = s[std::size_t(p) * dim + 2 * i + 1] = std::sin(a);
            }
        }
    };
    std::vector<float> xc, xs, zc, zs;
    table(24, xc, xs);
    table(16, zc, zs);
    const std::size_t rows = vox.size() / 3;
    cs->assign(rows * 64, 0.f);
    sn->assign(rows * 64, 0.f);
    for (std::size_t r = 0; r < rows; ++r) {
        const int x = vox[r * 3], y = vox[r * 3 + 1], z = vox[r * 3 + 2];
        float* c = &(*cs)[r * 64];
        float* s = &(*sn)[r * 64];
        for (int i = 0; i < 24; ++i) {
            c[i] = xc[std::size_t(x) * 24 + i];
            s[i] = xs[std::size_t(x) * 24 + i];
            c[24 + i] = xc[std::size_t(y) * 24 + i];
            s[24 + i] = xs[std::size_t(y) * 24 + i];
        }
        for (int i = 0; i < 16; ++i) {
            c[48 + i] = zc[std::size_t(z) * 16 + i];
            s[48 + i] = zs[std::size_t(z) * 16 + i];
        }
    }
}

}  // namespace gufo::hy3dpaint
