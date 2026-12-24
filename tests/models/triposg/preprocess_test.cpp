// CPU tests for src/models/triposg/preprocess.*: alpha validity rule (20-bin
// histogram, 1 %), bounding box + 10 % padding exactly like image_process.load_image,
// white compositing, PIL bicubic resize identities (same size = identity, constant
// image stays constant, downscale averages), centre crop and normalisation.
// AI-assisted (Claude Code), 2026-11-12.
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/triposg/preprocess.hpp"

namespace tp = gufo::triposg;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

std::vector<std::uint8_t> Rgba(int w, int h, std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t a) {
    std::vector<std::uint8_t> v(static_cast<std::size_t>(w) * h * 4);
    for (std::size_t i = 0; i < v.size(); i += 4) { v[i] = r; v[i + 1] = g; v[i + 2] = b; v[i + 3] = a; }
    return v;
}

void Paint(std::vector<std::uint8_t>& img, int w, int x0, int y0, int x1, int y1, std::uint8_t r, std::uint8_t g,
           std::uint8_t b, std::uint8_t a) {
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) {
            std::uint8_t* p = img.data() + (static_cast<std::size_t>(y) * w + x) * 4;
            p[0] = r; p[1] = g; p[2] = b; p[3] = a;
        }
}

void AlphaRuleTest() {
    const int w = 100, h = 100;
    auto img = Rgba(w, h, 10, 20, 30, 0);
    Expect(!tp::alpha_is_valid(img.data(), w, h), "all transparent: invalid");
    Paint(img, w, 0, 0, 10, 10, 1, 2, 3, 255);  // 1 % opaque
    Expect(tp::alpha_is_valid(img.data(), w, h), "1 % opaque + rest transparent: valid");
    auto opaque = Rgba(w, h, 1, 2, 3, 255);
    Expect(!tp::alpha_is_valid(opaque.data(), w, h), "all opaque: invalid (no alpha path)");
    Paint(opaque, w, 0, 0, 10, 9, 0, 0, 0, 5);  // 0.9 % in bin 0
    Expect(!tp::alpha_is_valid(opaque.data(), w, h), "0.9 % transparent: invalid");
    Paint(opaque, w, 0, 0, 10, 10, 0, 0, 0, 12);  // 1 % in bin 0 (12 < 12.8)
    Expect(tp::alpha_is_valid(opaque.data(), w, h), "1 % with alpha 12: valid (bin 0)");
    Paint(opaque, w, 0, 0, 10, 10, 0, 0, 0, 13);
    Expect(!tp::alpha_is_valid(opaque.data(), w, h), "alpha 13 is bin 1: invalid");
    auto semi = Rgba(w, h, 1, 2, 3, 243);
    Paint(semi, w, 0, 0, 10, 10, 0, 0, 0, 0);
    Expect(!tp::alpha_is_valid(semi.data(), w, h), "alpha 243 is bin 18: invalid");
    Paint(semi, w, 50, 50, 60, 60, 0, 0, 0, 244);
    Expect(tp::alpha_is_valid(semi.data(), w, h), "alpha 244 is bin 19: valid");
    tp::Preprocessed pre;
    std::string error;
    Expect(!tp::preprocess_rgba(Rgba(w, h, 1, 2, 3, 255).data(), w, h, &pre, &error) && !error.empty(),
           "preprocess rejects images without usable alpha");
}

void BoundingBoxAndPaddingTest() {
    // 300x200 image, opaque red box at x 40..139 (w 100), y 70..129 (h 60): w > h.
    const int w = 300, h = 200;
    auto img = Rgba(w, h, 0, 0, 0, 0);
    Paint(img, w, 40, 70, 140, 130, 200, 30, 30, 255);
    tp::Preprocessed pre;
    std::string error;
    Expect(tp::preprocess_rgba(img.data(), w, h, &pre, &error), "preprocess ok: " + error);
    Expect(pre.used_alpha, "alpha path used");
    Expect(pre.bbox[0] == 40 && pre.bbox[1] == 70 && pre.bbox[2] == 100 && pre.bbox[3] == 60, "bbox 40,70 100x60");
    // pad_left = int(100 * 0.1) = 10; pad_top = int(10 + (100 - 60) / 2) = 30 -> 120 x 120.
    Expect(pre.square_width == 120 && pre.square_height == 120,
           "square 120x120 (" + std::to_string(pre.square_width) + "x" + std::to_string(pre.square_height) + ")");
    // Corner is white, centre is the box colour.
    Expect(pre.square[0] == 255 && pre.square[1] == 255 && pre.square[2] == 255, "padding is white");
    const std::size_t centre = (static_cast<std::size_t>(60) * 120 + 60) * 3;
    Expect(pre.square[centre] == 200 && pre.square[centre + 1] == 30 && pre.square[centre + 2] == 30,
           "opaque pixel keeps its colour");
    Expect(pre.pixels.size() == 3u * 224 * 224, "output [3,224,224]");
    // Centre of the crop: box colour normalised; corner: white normalised.
    const float mean[3] = {0.485f, 0.456f, 0.406f}, sd[3] = {0.229f, 0.224f, 0.225f};
    const float scale = static_cast<float>(0.00392156862745098);
    for (int c = 0; c < 3; ++c) {
        const float got = pre.pixels[(static_cast<std::size_t>(c) * 224 + 112) * 224 + 112];
        const std::uint8_t colour = c == 0 ? 200 : 30;
        const float want = (static_cast<float>(colour) * scale - mean[c]) / sd[c];
        Expect(std::fabs(got - want) < 1e-5f, "centre pixel normalised channel " + std::to_string(c));
        const float corner = pre.pixels[(static_cast<std::size_t>(c) * 224) * 224];
        const float want_white = (255.f * scale - mean[c]) / sd[c];
        Expect(std::fabs(corner - want_white) < 1e-5f, "corner pixel white channel " + std::to_string(c));
    }

    // Tall box (h > w): 60 wide, 100 tall -> pad_top = 10, pad_left = int(10 + 20) = 30 -> 120x120.
    auto tall = Rgba(w, h, 0, 0, 0, 0);
    Paint(tall, w, 100, 50, 160, 150, 10, 200, 10, 255);
    Expect(tp::preprocess_rgba(tall.data(), w, h, &pre, &error), "tall preprocess ok");
    Expect(pre.square_width == 120 && pre.square_height == 120, "tall square 120x120");

    // Semi-transparent pixel composites on white in float32 like the reference:
    // alpha 128 of (0,0,0) -> 1 - fp32(128/255) = 0.49803919 -> * 255 = 126.99999 -> 126
    // after (img * 255).astype(np.uint8) truncation (127 would be the rounded value).
    auto semi = Rgba(w, h, 0, 0, 0, 0);
    Paint(semi, w, 0, 0, 100, 100, 0, 0, 0, 255);
    Paint(semi, w, 50, 50, 51, 51, 0, 0, 0, 128);
    Expect(tp::preprocess_rgba(semi.data(), w, h, &pre, &error), "semi preprocess ok");
    const std::size_t at = (static_cast<std::size_t>(10 + 50) * pre.square_width + 10 + 50) * 3;
    Expect(pre.square[at] == 126, "alpha 128 over white truncates to 126 (" + std::to_string(pre.square[at]) + ")");
    Paint(semi, w, 50, 50, 51, 51, 0, 0, 0, 64);  // 1 - fp32(64/255) = 0.7490196 -> 191.0 exactly? -> 190 or 191
    Expect(tp::preprocess_rgba(semi.data(), w, h, &pre, &error), "semi preprocess ok 2");
    Expect(pre.square[at] == 190 || pre.square[at] == 191, "alpha 64 over white ~ 191 (" + std::to_string(pre.square[at]) + ")");
}

void ResizeTest() {
    // Identity at equal size.
    std::vector<std::uint8_t> img(16 * 16 * 3);
    for (std::size_t i = 0; i < img.size(); ++i) img[i] = static_cast<std::uint8_t>((i * 37) % 251);
    const auto same = tp::resize_rgb_pil_bicubic(img.data(), 16, 16, 16, 16);
    Expect(same == img, "resize to the same size is the identity");
    // Constant stays constant on down- and upscale.
    std::vector<std::uint8_t> flat(40 * 30 * 3, 77);
    for (auto v : tp::resize_rgb_pil_bicubic(flat.data(), 40, 30, 13, 9))
        if (v != 77) { Expect(false, "constant downscale"); break; }
    for (auto v : tp::resize_rgb_pil_bicubic(flat.data(), 40, 30, 90, 70))
        if (v != 77) { Expect(false, "constant upscale"); break; }
    // Half black / half white, downscaled 8x: the border pixel becomes mid grey, far pixels stay.
    std::vector<std::uint8_t> half(64 * 8 * 3, 0);
    for (int y = 0; y < 8; ++y)
        for (int x = 32; x < 64; ++x)
            for (int c = 0; c < 3; ++c) half[(static_cast<std::size_t>(y) * 64 + x) * 3 + c] = 255;
    const auto down = tp::resize_rgb_pil_bicubic(half.data(), 64, 8, 8, 1);
    Expect(down.size() == 8 * 3, "downscale size");
    Expect(down[0] == 0 && down[7 * 3] == 255, "far pixels keep black / white");
    Expect(down[3 * 3] < 60 && down[4 * 3] > 195, "edge pixels lean to their side (" + std::to_string(down[3 * 3]) + "," + std::to_string(down[4 * 3]) + ")");
}

// gufo.image_size: the options for the other sizes (multiples of 14 up to 518) keep the 256 -> 224
// ratio, 224 is the default path bit for bit, and the larger sizes give [3, size, size] of the same crop.
void ImageSizeTest() {
    const tp::PreprocessOptions d, a = tp::preprocess_options_for(224), b = tp::preprocess_options_for(448), c = tp::preprocess_options_for(518),
                                z = tp::preprocess_options_for(0);
    Expect(a.resize_shortest == d.resize_shortest && a.crop == d.crop && a.padding_ratio == d.padding_ratio, "224: the default options");
    Expect(z.resize_shortest == 256 && z.crop == 224, "0: the default options");
    Expect(b.resize_shortest == 512 && b.crop == 448, "448: resize 512, crop 448");
    Expect(c.resize_shortest == 592 && c.crop == 518, "518: resize 592, crop 518");
    // resize = round(size * 256 / 224), crop = size.
    const int pairs[][2] = {{238, 272}, {252, 288}, {266, 304}, {280, 320}, {308, 352}, {336, 384}, {392, 448}, {504, 576}};
    for (const auto& p : pairs) {
        const tp::PreprocessOptions o = tp::preprocess_options_for(p[0]);
        Expect(o.resize_shortest == p[1] && o.crop == p[0] && o.padding_ratio == d.padding_ratio,
               std::to_string(p[0]) + ": resize " + std::to_string(p[1]) + ", crop " + std::to_string(p[0]));
    }
    const int w = 300, h = 200;
    auto img = Rgba(w, h, 0, 0, 0, 0);
    Paint(img, w, 40, 70, 140, 130, 200, 30, 30, 255);
    Paint(img, w, 45, 72, 70, 90, 10, 120, 240, 255);
    tp::Preprocessed base, same, big;
    std::string error;
    Expect(tp::preprocess_rgba(img.data(), w, h, &base, &error) && tp::preprocess_rgba(img.data(), w, h, &same, &error, a),
           "224 preprocess ok: " + error);
    Expect(base.pixels == same.pixels && base.square == same.square, "image_size 224 is bit-identical to the default call");
    const float mean[3] = {0.485f, 0.456f, 0.406f}, sd[3] = {0.229f, 0.224f, 0.225f};
    const float scale = static_cast<float>(0.00392156862745098);
    for (int size : {252, 280, 336, 448, 518}) {
        Expect(tp::preprocess_rgba(img.data(), w, h, &big, &error, tp::preprocess_options_for(size)), "preprocess ok at " + std::to_string(size) + ": " + error);
        const std::size_t S = static_cast<std::size_t>(size);
        Expect(big.pixels.size() == 3 * S * S, "output [3," + std::to_string(size) + "," + std::to_string(size) + "]");
        if (big.pixels.size() != 3 * S * S) continue;
        Expect(big.square == base.square, "the square before the resize does not depend on the size");
        for (int ch = 0; ch < 3; ++ch) {
            const std::uint8_t colour = ch == 0 ? 200 : 30;
            const float got = big.pixels[(static_cast<std::size_t>(ch) * S + S / 2) * S + S / 2];
            Expect(std::fabs(got - (static_cast<float>(colour) * scale - mean[ch]) / sd[ch]) < 1e-5f, "centre pixel, size " + std::to_string(size));
            Expect(std::fabs(big.pixels[static_cast<std::size_t>(ch) * S * S] - (255.f * scale - mean[ch]) / sd[ch]) < 1e-5f,
                   "corner white, size " + std::to_string(size));
        }
        // Same view at a finer scale: the mean over the image stays close to the 224 one.
        double m0 = 0, m1 = 0;
        for (float v : base.pixels) m0 += v;
        for (float v : big.pixels) m1 += v;
        m0 /= static_cast<double>(base.pixels.size());
        m1 /= static_cast<double>(big.pixels.size());
        Expect(std::fabs(m0 - m1) < 0.02, "same crop at size " + std::to_string(size) + " (mean " + std::to_string(m0) + " / " + std::to_string(m1) + ")");
    }
}

}  // namespace

// Degenerate request images: bands that are very thin in either direction, the smallest box,
// boxes that are very long in one direction, the resize with an empty source or target.
void DegenerateTest() {
    // Transparent image with the rectangle [x0, x1) x [y0, y1) opaque.
    auto image = [](int w, int h, int x0, int y0, int x1, int y1) {
        std::vector<std::uint8_t> px(static_cast<std::size_t>(w) * h * 4, 0);
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) {
                std::uint8_t* p = px.data() + (static_cast<std::size_t>(y) * w + x) * 4;
                p[0] = 200; p[1] = 10; p[2] = 10; p[3] = 255;
            }
        return px;
    };
    auto complete = [](const tp::Preprocessed& pre) {
        if (pre.pixels.size() != 3u * 224 * 224 || pre.square_width <= 0 || pre.square_height <= 0) return false;
        if (pre.square.size() != static_cast<std::size_t>(pre.square_width) * pre.square_height * 3) return false;
        for (float v : pre.pixels)
            if (!std::isfinite(v)) return false;
        return true;
    };
    tp::Preprocessed pre;
    std::string error;
    // Bands of 1 .. 3 pixels over the full side of 100 x 100, flat and upright (one row is 1 % of
    // the image, which the alpha rule needs as opaque pixels).
    for (int n = 1; n <= 3; ++n)
        for (int upright = 0; upright < 2; ++upright) {
            const auto img = upright ? image(100, 100, 40, 0, 40 + n, 100) : image(100, 100, 0, 40, 100, 40 + n);
            error.clear();
            const bool ok = tp::preprocess_rgba(img.data(), 100, 100, &pre, &error);
            Expect(ok && complete(pre) && pre.bbox[2] == (upright ? n : 100) && pre.bbox[3] == (upright ? 100 : n),
                   std::string(upright ? "upright" : "flat") + " band of " + std::to_string(n) + " pixels: " + error);
        }
    // One visible pixel in 8 x 8 (1.6 % opaque): box 1 x 1, square 1 x 1, enlarged.
    const auto one = image(8, 8, 3, 3, 4, 4);
    error.clear();
    const bool one_ok = tp::preprocess_rgba(one.data(), 8, 8, &pre, &error);
    Expect(one_ok && complete(pre) && pre.square_width == 1 && pre.square_height == 1, "one visible pixel: " + error);
    // Nothing visible, everything visible: both fail the alpha rule.
    const std::vector<std::uint8_t> none(32 * 32 * 4, 0);
    Expect(!tp::preprocess_rgba(none.data(), 32, 32, &pre, &error) && !error.empty(), "empty alpha plane rejected");
    Expect(!tp::preprocess_rgba(Rgba(32, 32, 9, 9, 9, 255).data(), 32, 32, &pre, &error), "full alpha plane rejected");
    // A box of 20000 x 20 needs a square of 24000 x 24000 pixels (1.7 GB): rejected before it is allocated.
    const auto wide = image(20000, 40, 0, 0, 20000, 20);
    error.clear();
    const bool wide_ok = tp::preprocess_rgba(wide.data(), 20000, 40, &pre, &error);
    Expect(!wide_ok && error.find("too large") != std::string::npos, "20000 x 20 box rejected: " + error);
    const auto tall = image(40, 20000, 0, 0, 20, 20000);
    Expect(!tp::preprocess_rgba(tall.data(), 40, 20000, &pre, &error) && error.find("too large") != std::string::npos,
           "20 x 20000 box rejected");
    // Long, below the limit.
    const auto longer = image(4000, 40, 0, 0, 4000, 20);
    error.clear();
    const bool longer_ok = tp::preprocess_rgba(longer.data(), 4000, 40, &pre, &error);
    Expect(longer_ok && complete(pre) && pre.square_width == 4800, "4000 x 20 box accepted: " + error);
    // Missing arguments and broken options.
    tp::PreprocessOptions bad;
    bad.resize_shortest = 0;
    Expect(!tp::preprocess_rgba(nullptr, 8, 8, &pre, &error) && !tp::preprocess_rgba(one.data(), 0, 8, &pre, &error) &&
               !tp::preprocess_rgba(one.data(), 8, -1, &pre, &error) && !tp::preprocess_rgba(one.data(), 8, 8, nullptr, &error) &&
               !tp::preprocess_rgba(one.data(), 8, 8, &pre, &error, bad),
           "null image, null result, non-positive sizes and options rejected");
    // The resize itself.
    const std::vector<std::uint8_t> rgb(50 * 2 * 3, 90);
    Expect(tp::resize_rgb_pil_bicubic(rgb.data(), 50, 2, 40, 0).empty() && tp::resize_rgb_pil_bicubic(rgb.data(), 50, 2, 0, 40).empty() &&
               tp::resize_rgb_pil_bicubic(rgb.data(), 50, 2, -1, 4).empty() && tp::resize_rgb_pil_bicubic(rgb.data(), 0, 2, 4, 4).empty() &&
               tp::resize_rgb_pil_bicubic(rgb.data(), 50, 0, 4, 4).empty() && tp::resize_rgb_pil_bicubic(nullptr, 50, 2, 4, 4).empty(),
           "bicubic resize with an empty source or target is empty");
    bool same = true;
    for (const auto& r : {tp::resize_rgb_pil_bicubic(rgb.data(), 50, 2, 40, 1), tp::resize_rgb_pil_bicubic(rgb.data(), 2, 50, 1, 40),
                          tp::resize_rgb_pil_bicubic(rgb.data(), 1, 1, 7, 9), tp::resize_rgb_pil_bicubic(rgb.data(), 50, 2, 1, 1)}) {
        same = same && !r.empty();
        for (std::uint8_t v : r) same = same && v == 90;
    }
    Expect(same, "bicubic resize to one row / one column keeps a constant image");
}

int main() {
    DegenerateTest();
    AlphaRuleTest();
    BoundingBoxAndPaddingTest();
    ResizeTest();
    ImageSizeTest();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "preprocess_test: ok\n";
    return 0;
}
