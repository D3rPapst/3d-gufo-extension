// CPU tests for src/models/triposg/dinov2_positions.cpp (gufo.image_size): accepted sizes, the
// bicubic resample of the DINOv2 position table against values from the converter's NumPy
// reference (tools/triposg/convert_hf_to_gufo.py bicubic_resample, the code that baked the
// 224 px table), constants and linear ramps, and the choice of the table per grid.
// With GUFO_TEST_POSITIONS_IN=<raw float32 [1370, 1024]> and GUFO_TEST_POSITIONS_OUT=<prefix>
// it also writes the 16 and 32 grid tables of a real trained table for an offline comparison.
// AI-assisted (Claude Code), 2026-12-22.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/triposg/dinov2_positions.hpp"

namespace tp = gufo::triposg;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// Row 0 is the CLS row (value 100 + c), patch row i has sin(0.37 i + 1.3 c) + 0.01 i.
std::vector<float> Table(int n, int width) {
    std::vector<float> t(static_cast<std::size_t>(n * n + 1) * static_cast<std::size_t>(width));
    for (int c = 0; c < width; ++c) t[static_cast<std::size_t>(c)] = 100.f + static_cast<float>(c);
    for (int i = 0; i < n * n; ++i)
        for (int c = 0; c < width; ++c)
            t[static_cast<std::size_t>(i + 1) * static_cast<std::size_t>(width) + static_cast<std::size_t>(c)] =
                static_cast<float>(std::sin(0.37 * i + 1.3 * c) + 0.01 * i);
    return t;
}

struct Ref {
    int row;
    float v[4];
};

void CheckRef(const std::vector<float>& out, const Ref* refs, int count, const std::string& name) {
    double worst = 0;
    for (int k = 0; k < count; ++k)
        for (int c = 0; c < 4; ++c)
            worst = std::max(worst, static_cast<double>(std::fabs(out[static_cast<std::size_t>(refs[k].row + 1) * 4 + static_cast<std::size_t>(c)] - refs[k].v[c])));
    std::printf("positions %s: max abs diff to the NumPy reference %.3g\n", name.c_str(), worst);
    Expect(worst < 5e-6, name + " matches the NumPy reference");
}

void SizesTest() {
    // Every multiple of the patch size from 224 to 518 (22 sizes), nothing else.
    int accepted = 0;
    for (int size = -28; size <= 1100; ++size) {
        const bool want = size >= 224 && size <= 518 && size % 14 == 0;
        Expect(tp::valid_image_size(size) == want, "size " + std::to_string(size) + (want ? " accepted" : " rejected"));
        accepted += tp::valid_image_size(size) ? 1 : 0;
    }
    Expect(accepted == 22, "22 sizes: 224, 238, ..., 518");
    for (int good : {224, 238, 252, 280, 308, 336, 392, 448, 504, 518}) Expect(tp::valid_image_size(good), "size " + std::to_string(good) + " accepted");
    for (int bad : {0, -224, 14, 210, 223, 225, 256, 512, 532, 1036}) Expect(!tp::valid_image_size(bad), "size " + std::to_string(bad) + " rejected");
}

void ReferenceTest() {
    const std::vector<float> table = Table(37, 4);
    // Values of bicubic_resample(table[1:], 37, n_out, mode) at a few rows (float32).
    const Ref scale32[] = {{0, {0.0977492705f, 0.97193557f, 0.454163104f, -0.697030246f}},
                           {1, {0.525941133f, 0.976674914f, 0.0463719703f, -0.902071774f}},
                           {31, {1.04300594f, 1.23340511f, 0.173221841f, -0.584373057f}},
                           {167, {2.08113599f, 1.22393954f, 1.83418369f, 3.0178597f}},
                           {515, {6.7622447f, 5.86291695f, 6.46159792f, 7.68121862f}},
                           {1023, {13.489275f, 12.6963053f, 13.2634783f, 14.3598852f}}};
    const Ref scale16[] = {{0, {0.962991357f, 0.985718608f, -0.126574621f, -0.744376183f}},
                           {1, {1.17593443f, 0.297824591f, -0.672823548f, -0.314008236f}},
                           {15, {1.42971718f, 1.17831039f, 0.0168602709f, -0.353106052f}},
                           {87, {5.5189352f, 5.43653011f, 4.23794556f, 3.67911124f}},
                           {131, {6.30299091f, 7.46849871f, 8.12880802f, 7.31656408f}},
                           {255, {14.1515427f, 12.9891291f, 12.3774042f, 13.2125463f}}};
    const Ref scale20[] = {{0, {0.607253f, 1.0165838f, 0.12248449f, -0.76518744f}},
                           {1, {1.0394418f, 0.64897406f, -0.47746426f, -0.68963844f}},
                           {19, {1.2500839f, 1.1796288f, 0.081941284f, -0.434864f}},
                           {133, {4.5744343f, 3.5200698f, 3.8854358f, 5.13527f}},
                           {210, {7.328536f, 6.2314005f, 6.4610224f, 7.681004f}},
                           {399, {13.915263f, 12.783494f, 12.681984f, 13.759444f}}};
    const Ref scale24[] = {{0, {0.37048432f, 1.001727f, 0.27984977f, -0.7375956f}},
                           {1, {0.82208794f, 0.850876f, -0.22975934f, -0.83668476f}},
                           {23, {1.1419122f, 1.1956605f, 0.1316647f, -0.4913189f}},
                           {155, {2.6876f, 3.1589632f, 4.395475f, 4.5856423f}},
                           {300, {7.4781437f, 6.2783937f, 6.263314f, 7.454995f}},
                           {575, {13.721972f, 12.7221775f, 12.939352f, 14.055335f}}};
    const Ref size32[] = {{0, {0.100141436f, 0.97217977f, 0.452658027f, -0.697323203f}},
                          {1, {0.52914089f, 0.975912333f, 0.0435772277f, -0.901991308f}},
                          {31, {1.06906557f, 1.2204231f, 0.142224073f, -0.585967481f}},
                          {167, {2.0554719f, 1.22947383f, 1.87523377f, 3.04671216f}},
                          {515, {6.71457958f, 5.87311172f, 6.53927326f, 7.73713636f}},
                          {1023, {13.3875427f, 12.6904392f, 13.4103584f, 14.4926176f}}};
    const auto a = tp::dinov2_resample_positions(table, 37, 32, 4, true);
    const auto b = tp::dinov2_resample_positions(table, 37, 16, 4, true);
    const auto c = tp::dinov2_resample_positions(table, 37, 32, 4, false);
    Expect(a.size() == (32u * 32 + 1) * 4 && b.size() == (16u * 16 + 1) * 4 && c.size() == a.size(), "output sizes");
    if (a.size() != (32u * 32 + 1) * 4 || b.size() != (16u * 16 + 1) * 4 || c.size() != a.size()) return;
    CheckRef(a, scale32, 6, "37 -> 32 (448 px), scale mode");
    CheckRef(b, scale16, 6, "37 -> 16 (224 px), scale mode");
    CheckRef(c, size32, 6, "37 -> 32, size mode");
    const auto d = tp::dinov2_resample_positions(table, 37, 20, 4, true);
    const auto e = tp::dinov2_resample_positions(table, 37, 24, 4, true);
    Expect(d.size() == (20u * 20 + 1) * 4 && e.size() == (24u * 24 + 1) * 4, "output sizes, grids 20 and 24");
    if (d.size() == (20u * 20 + 1) * 4) CheckRef(d, scale20, 6, "37 -> 20 (280 px), scale mode");
    if (e.size() == (24u * 24 + 1) * 4) CheckRef(e, scale24, 6, "37 -> 24 (336 px), scale mode");
    for (const auto* t : {&a, &b, &c})
        for (int ch = 0; ch < 4; ++ch) Expect((*t)[static_cast<std::size_t>(ch)] == 100.f + static_cast<float>(ch), "CLS row kept");
}

void PropertiesTest() {
    const int W = 3;
    // A constant table stays constant (the weights of each output add up to 1, also at the border).
    std::vector<float> flat(static_cast<std::size_t>(37 * 37 + 1) * W, 0.25f);
    for (int n : {16, 17, 18, 20, 22, 24, 28, 32, 36, 37, 40})
        for (bool mode : {true, false}) {
            const auto out = tp::dinov2_resample_positions(flat, 37, n, W, mode);
            Expect(out.size() == static_cast<std::size_t>(n * n + 1) * W, "constant: size for grid " + std::to_string(n));
            float worst = 0;
            for (float v : out) worst = std::max(worst, std::fabs(v - 0.25f));
            Expect(worst < 1e-6f, "constant table stays constant, grid " + std::to_string(n));
        }
    // The same grid returns the table itself.
    const auto table = Table(37, W);
    Expect(tp::dinov2_resample_positions(table, 37, 37, W, true) == table, "37 -> 37 is the identity");
    // A ramp in x stays a rising ramp close to out(o) = (o + 0.5) * scale - 0.5 (the A = -0.75 kernel
    // is not exact for linear data, the error is a few hundredths of an input cell).
    std::vector<float> ramp(static_cast<std::size_t>(37 * 37 + 1) * 1, 0.f);
    for (int y = 0; y < 37; ++y)
        for (int x = 0; x < 37; ++x) ramp[static_cast<std::size_t>(1 + y * 37 + x)] = static_cast<float>(x);
    const auto out = tp::dinov2_resample_positions(ramp, 37, 32, 1, true);
    const double scale = 1.0 / (32.1 / 37.0);
    float worst = 0;
    bool rising = true;
    for (int y = 0; y < 32; ++y)
        for (int x = 2; x < 30; ++x) {
            const float v = out[static_cast<std::size_t>(1 + y * 32 + x)];
            worst = std::max(worst, std::fabs(v - static_cast<float>((x + 0.5) * scale - 0.5)));
            rising = rising && v > out[static_cast<std::size_t>(1 + y * 32 + x - 1)];
        }
    Expect(worst < 0.1f && rising, "linear ramp stays a ramp in the interior (" + std::to_string(worst) + ")");
    // Wrong sizes give an empty result.
    Expect(tp::dinov2_resample_positions(table, 36, 16, W, true).empty(), "table / grid mismatch rejected");
}

void ChoiceTest() {
    const int W = 2;
    const auto trained = Table(37, W);
    std::vector<float> baked(static_cast<std::size_t>(16 * 16 + 1) * W, 7.f);
    std::vector<float> out;
    std::string error;
    Expect(tp::dinov2_positions_for_grid(16, baked, 16, trained, 37, W, &out, &error) && out == baked, "grid 16: the baked table, untouched");
    Expect(tp::dinov2_positions_for_grid(37, baked, 16, trained, 37, W, &out, &error) && out == trained, "grid 37: the trained table");
    Expect(tp::dinov2_positions_for_grid(32, baked, 16, trained, 37, W, &out, &error) && out.size() == static_cast<std::size_t>(32 * 32 + 1) * W &&
               out == tp::dinov2_resample_positions(trained, 37, 32, W, true),
           "grid 32: resampled in scale mode");
    // Every grid between the baked and the trained one comes from the trained table, like 448 px.
    for (int grid = 17; grid <= 36; ++grid)
        Expect(tp::dinov2_positions_for_grid(grid, baked, 16, trained, 37, W, &out, &error) &&
                   out.size() == static_cast<std::size_t>(grid * grid + 1) * W && out == tp::dinov2_resample_positions(trained, 37, grid, W, true),
               "grid " + std::to_string(grid) + ": resampled in scale mode");
    Expect(!tp::dinov2_positions_for_grid(32, baked, 16, {}, 37, W, &out, &error) && !error.empty(), "no trained table: error");
    error.clear();
    Expect(tp::dinov2_positions_for_grid(16, baked, 16, {}, 37, W, &out, &error) && error.empty(), "no trained table: 224 still works");
}

// Offline comparison on a real table (not part of the automatic run).
void RealTableDump() {
    const char* in = std::getenv("GUFO_TEST_POSITIONS_IN");
    const char* out = std::getenv("GUFO_TEST_POSITIONS_OUT");
    if (!in || !*in || !out || !*out) return;
    std::vector<float> table(1370u * 1024);
    FILE* f = std::fopen(in, "rb");
    if (!f || std::fread(table.data(), 4, table.size(), f) != table.size()) {
        Expect(false, "real table: cannot read " + std::string(in));
        if (f) std::fclose(f);
        return;
    }
    std::fclose(f);
    for (int n : {16, 32}) {
        const auto t = tp::dinov2_resample_positions(table, 37, n, 1024, true);
        const std::string path = std::string(out) + "_" + std::to_string(n) + ".f32";
        FILE* g = std::fopen(path.c_str(), "wb");
        Expect(g && std::fwrite(t.data(), 4, t.size(), g) == t.size(), "real table: write " + path);
        if (g) std::fclose(g);
    }
}

}  // namespace

int main() {
    SizesTest();
    ReferenceTest();
    PropertiesTest();
    ChoiceTest();
    RealTableDump();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "dinov2_positions_test: ok\n";
    return 0;
}
