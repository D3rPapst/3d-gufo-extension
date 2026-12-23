// Checked access to a binary glTF (GLB) that arrives with a request. Every reader of the extension
// goes through these helpers: the container split (header, chunk lengths), JSON numbers used as
// indices or sizes, and accessors (indices, required fields, byte range without wrap-around).
// Limits keep one file from asking for unbounded memory. Header only.
// Written with AI assistance (Claude Code), 2026-12-23.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>

#include <gufo/ext/json.hpp>

namespace gufo::mesh::glb {

inline constexpr std::size_t kMaxNodes = std::size_t{1} << 20;
inline constexpr std::size_t kMaxVertices = std::size_t{1} << 25;   // 33.5 million, all primitives together
inline constexpr std::size_t kMaxIndices = 3 * kMaxVertices;
inline constexpr float kMaxCoordinate = 1e9f;                       // |x|, |y|, |z| of a position

// JSON number that is a whole value in [0, 2^53).
inline bool whole(const json::Value& v, std::uint64_t* out) {
    if (!v.is_number()) return false;
    const double d = v.as_double();
    if (!std::isfinite(d) || d < 0.0 || d != std::floor(d) || d >= 9007199254740992.0) return false;
    *out = static_cast<std::uint64_t>(d);
    return true;
}

// JSON number that is a whole value in [0, limit): an index into something of size `limit`.
inline bool index_of(const json::Value& v, std::size_t limit, std::size_t* out) {
    std::uint64_t u = 0;
    if (!whole(v, &u) || u >= limit) return false;
    *out = static_cast<std::size_t>(u);
    return true;
}

// Optional member `key`: absent -> `def`; present -> must be a whole number.
inline bool optional_whole(const json::Value& object, const char* key, std::uint64_t def, std::uint64_t* out) {
    const json::Value* v = object.find(key);
    if (!v) {
        *out = def;
        return true;
    }
    return whole(*v, out);
}

// Member `key` if it is an array (size() of an object counts members, items() is its array part).
inline const json::Value* array_member(const json::Value& object, const char* key) {
    const json::Value* v = object.find(key);
    return v && v->is_array() ? v : nullptr;
}

inline bool add_ok(std::uint64_t a, std::uint64_t b, std::uint64_t* r) {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) return false;
    *r = a + b;
    return true;
}
inline bool mul_ok(std::uint64_t a, std::uint64_t b, std::uint64_t* r) {
    if (b != 0 && a > std::numeric_limits<std::uint64_t>::max() / b) return false;
    *r = a * b;
    return true;
}

// Finite and within kMaxCoordinate (bit test, independent of floating-point compiler modes).
inline bool coordinate_ok(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    if ((bits & 0x7F800000u) == 0x7F800000u) return false;
    return v >= -kMaxCoordinate && v <= kMaxCoordinate;
}
inline bool coordinate_ok(double v) {
    std::uint64_t bits;
    std::memcpy(&bits, &v, 8);
    if ((bits & 0x7FF0000000000000ull) == 0x7FF0000000000000ull) return false;
    return v >= -static_cast<double>(kMaxCoordinate) && v <= static_cast<double>(kMaxCoordinate);
}

inline std::uint32_t le32(const std::uint8_t* p) {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}

struct Chunks {
    std::span<const std::uint8_t> json, bin;   // views into the input
};

// Header (magic, version 2, total length within the data), then the JSON chunk first and the first
// BIN chunk after it; other chunks are skipped. Every chunk length is checked against the total.
inline bool split(std::span<const std::uint8_t> g, Chunks* out, std::string* error) {
    auto fail = [&](const char* what) {
        if (error) *error = what;
        return false;
    };
    *out = Chunks{};
    if (g.size() < 20 || std::memcmp(g.data(), "glTF", 4) != 0) return fail("not a binary glTF (GLB)");
    if (le32(g.data() + 4) != 2) return fail("unsupported GLB version");
    const std::uint64_t total = le32(g.data() + 8);
    if (total > g.size()) return fail("GLB length exceeds the data");
    if (total < 20) return fail("GLB too short");
    std::uint64_t pos = 12;
    bool first = true, have_bin = false;
    while (pos + 8 <= total) {
        const std::uint64_t len = le32(g.data() + pos);
        const std::uint32_t type = le32(g.data() + pos + 4);
        pos += 8;
        if (len > total - pos) return fail("GLB chunk runs past the end");
        if (first) {
            if (type != 0x4E4F534Au) return fail("GLB does not start with a JSON chunk");
            out->json = g.subspan(static_cast<std::size_t>(pos), static_cast<std::size_t>(len));
            first = false;
        } else if (type == 0x004E4942u && !have_bin) {
            out->bin = g.subspan(static_cast<std::size_t>(pos), static_cast<std::size_t>(len));
            have_bin = true;
        }
        pos += len;
        pos = (pos + 3) & ~std::uint64_t{3};   // chunks start on 4-byte boundaries
    }
    if (out->json.empty()) return fail("GLB without JSON chunk");
    return true;
}

inline std::size_t component_size(std::uint64_t component_type) {
    switch (component_type) {
        case 5120: case 5121: return 1;   // BYTE, UNSIGNED_BYTE
        case 5122: case 5123: return 2;   // SHORT, UNSIGNED_SHORT
        case 5125: case 5126: return 4;   // UNSIGNED_INT, FLOAT
        default: return 0;
    }
}

struct Accessor {
    const std::uint8_t* data = nullptr;   // first element; element i at data + i * stride
    std::size_t count = 0, stride = 0, element = 0;
    int component = 0;                    // 5120 .. 5126
    int width = 0;                        // components per element
};

// Resolves accessor `index` (a JSON value from the file) into the BIN chunk. Checks: the index, the
// bufferView index, buffer 0, componentType / count / type present and allowed, count <= max_count,
// byteStride >= element size, and that offset + (count - 1) * stride + element fits the bufferView
// (when it states a byteLength) and the BIN chunk, computed without wrap-around.
inline bool accessor(const json::Value& root, std::span<const std::uint8_t> bin, const json::Value& index,
                     std::size_t max_count, Accessor* out, std::string* error) {
    auto fail = [&](const std::string& what) {
        if (error) *error = what;
        return false;
    };
    const json::Value* accs = array_member(root, "accessors");
    std::size_t ai = 0;
    if (!accs || !index_of(index, accs->size(), &ai)) return fail("accessor index out of range");
    const json::Value& a = accs->items()[ai];
    const std::string tag = "accessor " + std::to_string(ai);
    if (!a.is_object()) return fail(tag + " is not an object");
    if (a.find("sparse")) return fail("sparse accessors are not supported");
    const json::Value* bvi = a.find("bufferView");
    if (!bvi) return fail("accessor without bufferView");
    const json::Value* views = array_member(root, "bufferViews");
    std::size_t vi = 0;
    if (!views || !index_of(*bvi, views->size(), &vi)) return fail(tag + ": bufferView index out of range");
    const json::Value& bv = views->items()[vi];
    if (!bv.is_object()) return fail(tag + ": bufferView is not an object");
    std::uint64_t buffer = 0;
    if (!optional_whole(bv, "buffer", 0, &buffer) || buffer != 0) return fail("only the GLB's own buffer is supported");

    std::uint64_t component = 0, count = 0;
    const json::Value* ct = a.find("componentType");
    if (!ct || !whole(*ct, &component) || component_size(component) == 0)
        return fail(tag + ": componentType missing or not supported");
    const json::Value* cn = a.find("count");
    if (!cn || !whole(*cn, &count)) return fail(tag + ": count missing or not a whole number");
    if (count > max_count) return fail(tag + ": count above the limit of " + std::to_string(max_count));
    const json::Value* ty = a.find("type");
    const std::string type = ty && ty->is_string() ? ty->str() : std::string();
    const int width = type == "SCALAR" ? 1 : type == "VEC2" ? 2 : type == "VEC3" ? 3 : type == "VEC4" ? 4
                    : type == "MAT2" ? 4 : type == "MAT3" ? 9 : type == "MAT4" ? 16 : 0;
    if (width == 0) return fail(tag + ": type missing or not supported");
    const std::uint64_t element = component_size(component) * static_cast<std::uint64_t>(width);

    const std::uint64_t bin_size = bin.size();
    std::uint64_t view_offset = 0, acc_offset = 0;
    if (!optional_whole(bv, "byteOffset", 0, &view_offset) || !optional_whole(a, "byteOffset", 0, &acc_offset))
        return fail(tag + ": byteOffset is not a whole number");
    if (view_offset > bin_size || acc_offset > bin_size - view_offset) return fail(tag + " runs past the binary chunk");
    const std::uint64_t offset = view_offset + acc_offset;
    std::uint64_t available = bin_size - offset;
    if (const json::Value* bl = bv.find("byteLength")) {
        std::uint64_t view_length = 0;
        if (!whole(*bl, &view_length)) return fail(tag + ": byteLength is not a whole number");
        if (view_length > bin_size - view_offset) return fail(tag + ": bufferView runs past the binary chunk");
        if (acc_offset > view_length) return fail(tag + " runs past its bufferView");
        available = view_length - acc_offset;
    }
    std::uint64_t stride = element;
    if (const json::Value* bs = bv.find("byteStride")) {
        if (!whole(*bs, &stride)) return fail(tag + ": byteStride is not a whole number");
        if (stride < element) return fail(tag + ": byteStride smaller than the element");
    }
    if (count != 0) {
        std::uint64_t span_bytes = 0, need = 0;
        if (!mul_ok(count - 1, stride, &span_bytes) || !add_ok(span_bytes, element, &need) || need > available)
            return fail(tag + " runs past the binary chunk");
    }
    out->data = bin.data() + offset;
    out->count = static_cast<std::size_t>(count);
    out->stride = static_cast<std::size_t>(stride);
    out->element = static_cast<std::size_t>(element);
    out->component = static_cast<int>(component);
    out->width = width;
    return true;
}

}  // namespace gufo::mesh::glb
