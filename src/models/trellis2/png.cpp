// TRELLIS.2: PNG writer and voxel slice mosaic (see png.hpp).
// AI-assisted (Claude Code), 2026-11-12.
#include "src/models/trellis2/png.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>

#if GUFO3D_HAVE_ZLIB
#include <zlib.h>
#endif

namespace gufo::trellis2 {
namespace {

std::uint32_t crc_table[256];
bool crc_ready = false;

std::uint32_t crc32(const std::uint8_t* data, std::size_t n, std::uint32_t crc = 0xFFFFFFFFu) {
    if (!crc_ready) {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crc_table[i] = c;
        }
        crc_ready = true;
    }
    for (std::size_t i = 0; i < n; ++i) crc = crc_table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    return crc;
}

void put_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v >> 24)); out.push_back(static_cast<std::uint8_t>(v >> 16));
    out.push_back(static_cast<std::uint8_t>(v >> 8)); out.push_back(static_cast<std::uint8_t>(v));
}

void chunk(std::vector<std::uint8_t>& out, const char* type, const std::vector<std::uint8_t>& data) {
    put_be32(out, static_cast<std::uint32_t>(data.size()));
    std::vector<std::uint8_t> body(type, type + 4);
    body.insert(body.end(), data.begin(), data.end());
    out.insert(out.end(), body.begin(), body.end());
    put_be32(out, crc32(body.data(), body.size()) ^ 0xFFFFFFFFu);
}

#if !GUFO3D_HAVE_ZLIB
// Without zlib (upstream gufo has none): a zlib stream with one deflate block of fixed Huffman
// codes and greedy LZ77 matches (32 KiB window, hash of 3 bytes). Smaller than zlib level 6
// would make it only on noisy textures; flat atlas regions compress well.
struct BitWriter {
    std::vector<std::uint8_t>& out;
    std::uint32_t acc = 0;
    int n = 0;
    void put(std::uint32_t bits, int count) {   // LSB first
        acc |= bits << n;
        n += count;
        while (n >= 8) { out.push_back(static_cast<std::uint8_t>(acc)); acc >>= 8; n -= 8; }
    }
    void huff(std::uint32_t code, int len) {    // Huffman codes go MSB first
        std::uint32_t r = 0;
        for (int i = 0; i < len; ++i) r |= ((code >> i) & 1u) << (len - 1 - i);
        put(r, len);
    }
    void flush() { if (n > 0) out.push_back(static_cast<std::uint8_t>(acc)); acc = 0; n = 0; }
};

void fixed_literal(BitWriter& w, int v) {
    if (v < 144) w.huff(0x30u + static_cast<std::uint32_t>(v), 8);
    else if (v < 256) w.huff(0x190u + static_cast<std::uint32_t>(v - 144), 9);
    else if (v < 280) w.huff(static_cast<std::uint32_t>(v - 256), 7);
    else w.huff(0xC0u + static_cast<std::uint32_t>(v - 280), 8);
}

std::vector<std::uint8_t> zlib_fixed(const std::vector<std::uint8_t>& raw) {
    static const int len_base[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                                     35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const int len_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                                      3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const int dist_base[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
                                      257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
                                      8193, 12289, 16385, 24577};
    static const int dist_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
                                       7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    std::vector<std::uint8_t> z = {0x78, 0x01};
    BitWriter w{z};
    w.put(1, 1);   // BFINAL
    w.put(1, 2);   // BTYPE = 01, fixed Huffman
    constexpr int kHashBits = 15;
    std::vector<std::int64_t> head(std::size_t{1} << kHashBits, -1);
    const std::size_t size = raw.size();
    auto hash = [&](std::size_t i) {
        return ((static_cast<std::uint32_t>(raw[i]) << 16) ^ (static_cast<std::uint32_t>(raw[i + 1]) << 8) ^ raw[i + 2]) *
                   2654435761u >> (32 - kHashBits);
    };
    std::size_t i = 0;
    while (i < size) {
        int best = 0;
        std::size_t dist = 0;
        if (i + 3 <= size) {
            const std::uint32_t h = hash(i);
            const std::int64_t cand = head[h];
            head[h] = static_cast<std::int64_t>(i);
            if (cand >= 0 && i - static_cast<std::size_t>(cand) <= 32768) {
                const std::size_t c = static_cast<std::size_t>(cand);
                const std::size_t limit = std::min<std::size_t>(258, size - i);
                std::size_t l = 0;
                while (l < limit && raw[c + l] == raw[i + l]) ++l;
                if (l >= 3) { best = static_cast<int>(l); dist = i - c; }
            }
        }
        if (best == 0) {
            fixed_literal(w, raw[i]);
            ++i;
            continue;
        }
        int lc = 28;
        while (len_base[lc] > best) --lc;
        fixed_literal(w, 257 + lc);
        if (len_extra[lc] > 0) w.put(static_cast<std::uint32_t>(best - len_base[lc]), len_extra[lc]);
        int dc = 29;
        while (dist_base[dc] > static_cast<int>(dist)) --dc;
        w.huff(static_cast<std::uint32_t>(dc), 5);
        if (dist_extra[dc] > 0) w.put(static_cast<std::uint32_t>(static_cast<int>(dist) - dist_base[dc]), dist_extra[dc]);
        // Index the covered positions so later matches can start inside this one.
        for (std::size_t k = i + 1; k < i + static_cast<std::size_t>(best) && k + 3 <= size; ++k)
            head[hash(k)] = static_cast<std::int64_t>(k);
        i += static_cast<std::size_t>(best);
    }
    fixed_literal(w, 256);   // end of block
    w.flush();
    std::uint32_t a = 1, b = 0;
    for (std::uint8_t v : raw) { a = (a + v) % 65521u; b = (b + a) % 65521u; }
    put_be32(z, (b << 16) | a);
    return z;
}
#endif

}  // namespace

std::vector<std::uint8_t> encode_png(const std::uint8_t* pixels, int width, int height, int channels) {
    std::vector<std::uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<std::uint8_t> ihdr;
    put_be32(ihdr, static_cast<std::uint32_t>(width));
    put_be32(ihdr, static_cast<std::uint32_t>(height));
    ihdr.insert(ihdr.end(), {8, static_cast<std::uint8_t>(channels == 4 ? 6 : 2), 0, 0, 0});
    chunk(png, "IHDR", ihdr);
    const std::size_t row = static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
    std::vector<std::uint8_t> raw;
    raw.reserve(static_cast<std::size_t>(height) * (row + 1));
    for (int y = 0; y < height; ++y) {
        raw.push_back(0);   // filter: none
        raw.insert(raw.end(), pixels + static_cast<std::size_t>(y) * row, pixels + static_cast<std::size_t>(y + 1) * row);
    }
#if GUFO3D_HAVE_ZLIB
    uLongf dest_len = compressBound(static_cast<uLong>(raw.size()));
    std::vector<std::uint8_t> z(dest_len);
    if (compress2(z.data(), &dest_len, raw.data(), static_cast<uLong>(raw.size()), 6) != Z_OK) dest_len = 0;
    z.resize(dest_len);
#else
    const std::vector<std::uint8_t> z = zlib_fixed(raw);
#endif
    chunk(png, "IDAT", z);
    chunk(png, "IEND", {});
    return png;
}

std::vector<std::uint8_t> encode_png_rgb(const std::uint8_t* rgb, int width, int height) { return encode_png(rgb, width, height, 3); }
std::vector<std::uint8_t> encode_png_rgba(const std::uint8_t* rgba, int width, int height) { return encode_png(rgba, width, height, 4); }

bool write_png_rgb(const std::filesystem::path& path, const std::uint8_t* rgb, int width, int height, std::string* error) {
    const std::vector<std::uint8_t> png = encode_png_rgb(rgb, width, height);
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (error) *error = "cannot write " + path.string();
        return false;
    }
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    return static_cast<bool>(out);
}

std::vector<std::uint8_t> slice_mosaic(const float* grid, int res, float lo, float hi, int scale, int* width, int* height) {
    const int tiles = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(res))));
    const int tile = res * scale + 1;
    *width = tiles * tile;
    *height = static_cast<int>((res + tiles - 1) / tiles) * tile;
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(*width) * static_cast<std::size_t>(*height) * 3, 40);
    const float range = hi > lo ? hi - lo : 1.f;
    for (int z = 0; z < res; ++z) {
        const int tx = (z % tiles) * tile, ty = (z / tiles) * tile;
        for (int y = 0; y < res; ++y)
            for (int x = 0; x < res; ++x) {
                const float v = grid[(static_cast<std::size_t>(x) * res + y) * res + z];
                const float g = std::clamp((v - lo) / range, 0.f, 1.f);
                const std::uint8_t c = static_cast<std::uint8_t>(g * 255.f);
                for (int sy = 0; sy < scale; ++sy)
                    for (int sx = 0; sx < scale; ++sx) {
                        std::uint8_t* p = rgb.data() + (static_cast<std::size_t>(ty + y * scale + sy) * static_cast<std::size_t>(*width) +
                                                        static_cast<std::size_t>(tx + x * scale + sx)) * 3;
                        p[0] = c; p[1] = c; p[2] = c;
                    }
            }
    }
    return rgb;
}

}  // namespace gufo::trellis2
