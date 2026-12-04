// PNG writer (src/models/trellis2/png.cpp) with and without zlib: structure, compression of flat
// images and, with an output folder as argument, the PNGs plus their raw pixels for a decode check
// with Python's zlib (tools/check_png.py). Written with AI assistance (Claude Code).
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "src/models/trellis2/png.hpp"

namespace {

int failures = 0;

void Expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::vector<std::uint8_t> Image(int w, int h, int channels, int kind) {
    std::vector<std::uint8_t> px(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * static_cast<std::size_t>(channels));
    std::uint32_t state = 12345u;
    for (std::size_t i = 0; i < px.size(); ++i) {
        if (kind == 0) px[i] = 200;                                   // flat
        else if (kind == 1) px[i] = static_cast<std::uint8_t>((i / static_cast<std::size_t>(channels)) % 251);   // gradient
        else { state = state * 1664525u + 1013904223u; px[i] = static_cast<std::uint8_t>(state >> 24); }        // noise
    }
    return px;
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path out = argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path();
    struct Case { int w, h, channels, kind; };
    const Case cases[] = {{1, 1, 3, 0}, {64, 64, 4, 0}, {300, 200, 3, 1}, {128, 128, 4, 2}, {1024, 64, 4, 1}};
    int index = 0;
    for (const Case& c : cases) {
        const std::vector<std::uint8_t> px = Image(c.w, c.h, c.channels, c.kind);
        const std::vector<std::uint8_t> png = c.channels == 4
            ? gufo::trellis2::encode_png_rgba(px.data(), c.w, c.h)
            : gufo::trellis2::encode_png_rgb(px.data(), c.w, c.h);
        const std::string name = "case" + std::to_string(index++);
        Expect(png.size() > 8 + 25 + 12 && png[1] == 'P' && png[2] == 'N' && png[3] == 'G', name + ": PNG signature and chunks");
        if (c.kind == 0 && c.w * c.h > 16)
            Expect(png.size() * 10 < px.size(), name + ": flat image compresses at least 10x (" + std::to_string(png.size()) + " bytes)");
        if (!out.empty()) {
            std::ofstream(out / (name + ".png"), std::ios::binary).write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
            std::ofstream(out / (name + ".raw"), std::ios::binary).write(reinterpret_cast<const char*>(px.data()), static_cast<std::streamsize>(px.size()));
        }
    }
    if (failures == 0) std::printf("png_test: ok\n");
    return failures == 0 ? 0 : 1;
}
