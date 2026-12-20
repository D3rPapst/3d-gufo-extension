// Hunyuan3D-2.1 Paint: the two OpenCV 4.10 functions the paint pipeline calls, ported from
// modules/imgproc/src/canny.cpp (Canny, 3x3 Sobel with BORDER_REPLICATE, L1 gradient, integer
// non-maximum suppression with TG22 = 13573, hysteresis) and modules/photo/src/inpaint.cpp
// (cv::inpaint with INPAINT_NS on 8-bit 3-channel images: fast marching order with insertion order
// on ties, icvNSInpaintFMM). OpenCV is Apache 2.0 licensed (licenses/).
// Written with AI assistance (Claude Code), 2026-12-20.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <queue>
#include <vector>

#include "src/models/hy3dpaint/paint_cpu.hpp"

namespace gufo::hy3dpaint {

std::vector<std::uint8_t> canny(const std::vector<std::uint8_t>& img, int w, int h, int low, int high) {
    auto at = [&](int y, int x) {
        y = std::min(std::max(y, 0), h - 1);
        x = std::min(std::max(x, 0), w - 1);
        return int(img[std::size_t(y) * w + x]);
    };
    std::vector<short> dx(std::size_t(w) * h), dy(std::size_t(w) * h);
    std::vector<int> mag(std::size_t(w + 2) * (h + 2), 0);   // with a zero border
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int gx = (at(y - 1, x + 1) - at(y - 1, x - 1)) + 2 * (at(y, x + 1) - at(y, x - 1)) + (at(y + 1, x + 1) - at(y + 1, x - 1));
            const int gy = (at(y + 1, x - 1) - at(y - 1, x - 1)) + 2 * (at(y + 1, x) - at(y - 1, x)) + (at(y + 1, x + 1) - at(y - 1, x + 1));
            dx[std::size_t(y) * w + x] = short(gx);
            dy[std::size_t(y) * w + x] = short(gy);
            mag[std::size_t(y + 1) * (w + 2) + x + 1] = std::abs(gx) + std::abs(gy);
        }
    // map: 0 candidate, 1 not an edge, 2 edge; one-pixel border of 1
    const int ms = w + 2;
    std::vector<std::uint8_t> map(std::size_t(ms) * (h + 2), 1);
    std::vector<std::uint8_t*> stack;
    const int TG22 = 13573;
    for (int y = 0; y < h; ++y) {
        const int* mp = &mag[std::size_t(y) * ms + 1];
        const int* ma = &mag[std::size_t(y + 1) * ms + 1];
        const int* mn = &mag[std::size_t(y + 2) * ms + 1];
        std::uint8_t* pm = &map[std::size_t(y + 1) * ms + 1];
        for (int x = 0; x < w; ++x) {
            const int m = ma[x];
            bool cand = false;
            if (m > low) {
                const short xs = dx[std::size_t(y) * w + x], ys = dy[std::size_t(y) * w + x];
                const int ax = std::abs(int(xs));
                const int ay = std::abs(int(ys)) << 15;
                const int tg22x = ax * TG22;
                if (ay < tg22x) {
                    cand = m > ma[x - 1] && m >= ma[x + 1];
                } else {
                    const int tg67x = tg22x + (ax << 16);
                    if (ay > tg67x) {
                        cand = m > mp[x] && m >= mn[x];
                    } else {
                        const int s = (xs ^ ys) < 0 ? -1 : 1;
                        cand = m > mp[x - s] && m > mn[x + s];
                    }
                }
            }
            if (cand) {
                if (m > high) {
                    pm[x] = 2;
                    stack.push_back(pm + x);
                } else {
                    pm[x] = 0;
                }
            } else {
                pm[x] = 1;
            }
        }
    }
    while (!stack.empty()) {
        std::uint8_t* m = stack.back();
        stack.pop_back();
        const std::ptrdiff_t s = ms;
        std::uint8_t* nb[8] = {m - s - 1, m - s, m - s + 1, m - 1, m + 1, m + s - 1, m + s, m + s + 1};
        for (auto* q : nb)
            if (!*q) {
                *q = 2;
                stack.push_back(q);
            }
    }
    std::vector<std::uint8_t> out(std::size_t(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) out[std::size_t(y) * w + x] = map[std::size_t(y + 1) * ms + x + 1] == 2 ? 255 : 0;
    return out;
}

namespace {

constexpr std::uint8_t KNOWN = 0, BAND = 1, INSIDE = 2;

struct HeapElem {
    float T;
    int i, j, order;
    bool operator>(const HeapElem& r) const {
        if (T > r.T) return true;
        if (T < r.T) return false;
        return order > r.order;
    }
};

}  // namespace

void inpaint_ns(std::vector<std::uint8_t>& out_img, const std::vector<std::uint8_t>& inpaint_mask, int cols, int rows, int range) {
    range = std::min(std::max(range, 1), 100);
    const int ecols = cols + 2, erows = rows + 2;
    auto idx = [ecols](int i, int j) { return std::size_t(i) * ecols + j; };
    std::vector<std::uint8_t> mask(std::size_t(erows) * ecols, KNOWN), band(mask.size(), 0), f(mask.size(), KNOWN);
    std::vector<float> t(mask.size(), 1.0e6f);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            if (inpaint_mask[std::size_t(i) * cols + j] != 0) mask[idx(i + 1, j + 1)] = INSIDE;
    auto set_border = [&](std::vector<std::uint8_t>& m) {
        for (int j = 0; j < ecols; ++j) m[idx(0, j)] = 0;
        for (int i = 1; i < erows - 1; ++i) m[idx(i, 0)] = m[idx(i, ecols - 1)] = 0;
        for (int j = 0; j < ecols; ++j) m[idx(erows - 1, j)] = 0;
    };
    set_border(mask);
    // band = dilate(mask, 3x3 cross) - mask
    for (int i = 0; i < erows; ++i)
        for (int j = 0; j < ecols; ++j) {
            std::uint8_t v = mask[idx(i, j)];
            if (i > 0) v = std::max(v, mask[idx(i - 1, j)]);
            if (i < erows - 1) v = std::max(v, mask[idx(i + 1, j)]);
            if (j > 0) v = std::max(v, mask[idx(i, j - 1)]);
            if (j < ecols - 1) v = std::max(v, mask[idx(i, j + 1)]);
            const int d = int(v) - int(mask[idx(i, j)]);
            band[idx(i, j)] = std::uint8_t(std::max(d, 0));
        }
    set_border(band);
    std::priority_queue<HeapElem, std::vector<HeapElem>, std::greater<HeapElem>> heap;
    int next_order = 0;
    for (int i = 0; i < erows; ++i)
        for (int j = 0; j < ecols; ++j)
            if (band[idx(i, j)] != 0) heap.push({0.f, i, j, next_order++});
    for (std::size_t p = 0; p < f.size(); ++p) {
        if (band[p]) f[p] = BAND;
        if (mask[p]) f[p] = INSIDE;
        if (band[p]) t[p] = 0;
    }
    // note: cvSet(f, INSIDE, mask) uses mask != 0 as the selector
    auto solve = [&](int i1, int j1, int i2, int j2) {
        double sol, a11 = t[idx(i1, j1)], a22 = t[idx(i2, j2)], m12 = std::min(a11, a22);
        if (f[idx(i1, j1)] != INSIDE) {
            if (f[idx(i2, j2)] != INSIDE) {
                if (std::fabs(a11 - a22) >= 1.0) sol = 1 + m12;
                else sol = (a11 + a22 + std::sqrt(double(2 - (a11 - a22) * (a11 - a22)))) * 0.5;
            } else {
                sol = 1 + a11;
            }
        } else if (f[idx(i2, j2)] != INSIDE) {
            sol = 1 + a22;
        } else {
            sol = 1 + m12;
        }
        return float(sol);
    };
    auto min4 = [](float a, float b, float c, float d) {
        a = std::min(a, b);
        c = std::min(c, d);
        return std::min(a, c);
    };
    auto px = [&](int y, int x, int c) -> std::uint8_t& { return out_img[(std::size_t(y) * cols + x) * 3 + c]; };
    const int frows = erows, fcols = ecols;
    while (!heap.empty()) {
        const int ii = heap.top().i, jj = heap.top().j;
        heap.pop();
        f[idx(ii, jj)] = KNOWN;
        for (int q = 0; q < 4; ++q) {
            int i = 0, j = 0;
            if (q == 0) { i = ii - 1; j = jj; }
            else if (q == 1) { i = ii; j = jj - 1; }
            else if (q == 2) { i = ii + 1; j = jj; }
            else { i = ii; j = jj + 1; }
            if ((i <= 0) || (j <= 0) || (i > erows - 1) || (j > ecols - 1)) continue;
            if (f[idx(i, j)] != INSIDE) continue;
            const float dist = min4(solve(i - 1, j, i, j - 1), solve(i + 1, j, i, j - 1), solve(i - 1, j, i, j + 1),
                                    solve(i + 1, j, i, j + 1));
            t[idx(i, j)] = dist;
            float Ia[3] = {0, 0, 0};
            float s[3] = {1.0e-20f, 1.0e-20f, 1.0e-20f};
            for (int k = i - range; k <= i + range; ++k) {
                const int km = k - 1 + (k == 1), kp = k - 1 - (k == frows - 2);
                for (int l = j - range; l <= j + range; ++l) {
                    const int lm = l - 1 + (l == 1), lp = l - 1 - (l == fcols - 2);
                    if (!(k > 0 && l > 0 && k < frows - 1 && l < fcols - 1)) continue;
                    if (!((f[idx(k, l)] != INSIDE) && ((l - j) * (l - j) + (k - i) * (k - i) <= range * range))) continue;
                    for (int color = 0; color <= 2; ++color) {
                        const float ry = float(k - i), rx = float(l - j);
                        const float len = rx * rx + ry * ry;
                        const float dst = 1 / (len * len + 1);
                        float gx, gy;
                        if (f[idx(k + 1, l)] != INSIDE) {
                            if (f[idx(k - 1, l)] != INSIDE)
                                gx = float(std::abs(int(px(kp + 1, lm, color)) - int(px(kp, lm, color))) +
                                           std::abs(int(px(kp, lm, color)) - int(px(km - 1, lm, color))));
                            else
                                gx = float(std::abs(int(px(kp + 1, lm, color)) - int(px(kp, lm, color)))) * 2.0f;
                        } else {
                            if (f[idx(k - 1, l)] != INSIDE)
                                gx = float(std::abs(int(px(kp, lm, color)) - int(px(km - 1, lm, color)))) * 2.0f;
                            else
                                gx = 0;
                        }
                        if (f[idx(k, l + 1)] != INSIDE) {
                            if (f[idx(k, l - 1)] != INSIDE)
                                gy = float(std::abs(int(px(km, lp + 1, color)) - int(px(km, lm, color))) +
                                           std::abs(int(px(km, lm, color)) - int(px(km, lm - 1, color))));
                            else
                                gy = float(std::abs(int(px(km, lp + 1, color)) - int(px(km, lm, color)))) * 2.0f;
                        } else {
                            if (f[idx(k, l - 1)] != INSIDE)
                                gy = float(std::abs(int(px(km, lm, color)) - int(px(km, lm - 1, color)))) * 2.0f;
                            else
                                gy = 0;
                        }
                        gx = -gx;
                        float dir = rx * gx + ry * gy;
                        if (std::fabs(dir) <= 0.01) {
                            dir = 0.000001f;
                        } else {
                            const float lg = gx * gx + gy * gy;
                            dir = float(std::fabs((rx * gx + ry * gy) / std::sqrt(len * lg)));
                        }
                        const float wgt = dst * dir;
                        Ia[color] += wgt * float(px(k - 1, l - 1, color));
                        s[color] += wgt;
                    }
                }
            }
            for (int color = 0; color <= 2; ++color) {
                const double v = double(Ia[color]) / s[color];
                const long r = std::lrint(v);
                px(i - 1, j - 1, color) = std::uint8_t(std::min<long>(std::max<long>(r, 0), 255));
            }
            f[idx(i, j)] = BAND;
            heap.push({dist, i, j, next_order++});
        }
    }
}

}  // namespace gufo::hy3dpaint
