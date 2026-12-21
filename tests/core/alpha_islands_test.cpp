// CPU tests for src/core/image/alpha_islands.cpp: a figure with one opaque pixel in each
// corner (the case that made every model crop the whole frame) keeps the figure, loses the
// four pixels and gets the figure's bounding box back; detached parts of a useful size stay;
// a clean image is unchanged. With GUFO3D_ALPHA_TEST_RGBA=<file> (tools/rgba_dump.py: "RGBA",
// u32 width, u32 height, pixels) a real image is checked as well; GUFO3D_ALPHA_TEST_BOX="x0 y0 x1 y1"
// gives the expected box of alpha > 0 after the cleanup.
// AI-assisted (Claude Code), 2026-12-21.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/image/alpha_islands.hpp"

namespace g3 = gufo::models::gufo3d;

namespace {
int failures = 0;
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

struct Box { int x0, y0, x1, y1; };
Box AlphaBox(const std::vector<std::uint8_t>& px, int w, int h) {
    Box b{w, h, -1, -1};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (px[(static_cast<std::size_t>(y) * w + x) * 4 + 3] > 0) {
                b.x0 = std::min(b.x0, x); b.y0 = std::min(b.y0, y); b.x1 = std::max(b.x1, x); b.y1 = std::max(b.y1, y);
            }
    return b;
}
std::string Str(Box b) { return std::to_string(b.x0) + "," + std::to_string(b.y0) + ".." + std::to_string(b.x1) + "," + std::to_string(b.y1); }

void Fill(std::vector<std::uint8_t>* px, int w, int x0, int y0, int x1, int y1, std::uint8_t a) {
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            std::uint8_t* p = px->data() + (static_cast<std::size_t>(y) * w + x) * 4;
            p[0] = 200; p[1] = 120; p[2] = 80; p[3] = a;
        }
}

void RealImage(const char* path) {
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    std::uint32_t w = 0, h = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&w), 4);
    f.read(reinterpret_cast<char*>(&h), 4);
    if (!f || std::memcmp(magic, "RGBA", 4) != 0 || w == 0 || h == 0 || w > 16384 || h > 16384) { Expect(false, std::string("read ") + path); return; }
    std::vector<std::uint8_t> px(static_cast<std::size_t>(w) * h * 4);
    f.read(reinterpret_cast<char*>(px.data()), static_cast<std::streamsize>(px.size()));
    if (!f) { Expect(false, std::string("read pixels of ") + path); return; }
    const Box before = AlphaBox(px, static_cast<int>(w), static_cast<int>(h));
    const g3::AlphaIslandStats st = g3::drop_alpha_islands(&px, static_cast<int>(w), static_cast<int>(h));
    const Box after = AlphaBox(px, static_cast<int>(w), static_cast<int>(h));
    std::cout << path << ": " << w << "x" << h << ", islands " << st.islands << ", dropped " << st.dropped << " (" << st.dropped_pixels
              << " px), box " << Str(before) << " -> " << Str(after) << '\n';
    if (const char* want = std::getenv("GUFO3D_ALPHA_TEST_BOX")) {
        Box e{};
        std::istringstream(want) >> e.x0 >> e.y0 >> e.x1 >> e.y1;
        Expect(after.x0 == e.x0 && after.y0 == e.y0 && after.x1 == e.x1 && after.y1 == e.y1, "real image box " + Str(after) + " == " + Str(e));
    }
}
}  // namespace

int main() {
    const int W = 256, H = 256;
    // figure + one opaque pixel per corner
    {
        std::vector<std::uint8_t> px(static_cast<std::size_t>(W) * H * 4, 0);
        Fill(&px, W, 60, 30, 190, 220, 255);
        Fill(&px, W, 58, 100, 59, 140, 90);   // soft edge attached to the figure
        for (const auto& c : {std::pair{0, 0}, std::pair{W - 1, 0}, std::pair{0, H - 1}, std::pair{W - 1, H - 1}}) Fill(&px, W, c.first, c.second, c.first, c.second, 255);
        Expect(Str(AlphaBox(px, W, H)) == "0,0..255,255", "corner pixels widen the box to the frame");
        const g3::AlphaIslandStats st = g3::drop_alpha_islands(&px, W, H);
        Expect(st.islands == 5 && st.dropped == 4 && st.dropped_pixels == 4, "four corner islands dropped (" + std::to_string(st.dropped) + ")");
        Expect(Str(AlphaBox(px, W, H)) == "58,30..190,220", "box back on the figure: " + Str(AlphaBox(px, W, H)));
    }
    // a detached part of useful size (1 % of the figure) stays, a 3x3 speck goes
    {
        std::vector<std::uint8_t> px(static_cast<std::size_t>(W) * H * 4, 0);
        Fill(&px, W, 50, 50, 149, 149, 255);    // 10 000 px
        Fill(&px, W, 200, 60, 209, 69, 255);    // 100 px = 1 %
        Fill(&px, W, 230, 230, 232, 232, 255);  // 9 px
        const g3::AlphaIslandStats st = g3::drop_alpha_islands(&px, W, H);
        Expect(st.islands == 3 && st.dropped == 1 && st.dropped_pixels == 9, "only the speck is dropped");
        Expect(Str(AlphaBox(px, W, H)) == "50,50..209,149", "detached part kept: " + Str(AlphaBox(px, W, H)));
    }
    // diagonal neighbours belong to the same island (8-connected); clean image unchanged
    {
        std::vector<std::uint8_t> px(static_cast<std::size_t>(W) * H * 4, 0);
        Fill(&px, W, 10, 10, 100, 100, 255);
        Fill(&px, W, 101, 101, 101, 101, 255);
        const std::vector<std::uint8_t> copy = px;
        const g3::AlphaIslandStats st = g3::drop_alpha_islands(&px, W, H);
        Expect(st.islands == 1 && st.dropped == 0 && px == copy, "clean image unchanged");
    }
    if (const char* real = std::getenv("GUFO3D_ALPHA_TEST_RGBA")) RealImage(real);
    if (failures == 0) std::cout << "alpha_islands_test: all passed\n";
    return failures == 0 ? 0 : 1;
}
