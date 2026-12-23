// Broken GLB files for the reader tests: a one-triangle GLB built from JSON pieces, a list of files
// that are wrong in one place each (indices, sizes, required fields, container, node graph), and a
// seeded mutator. Nothing here is read from disk.
// Written with AI assistance (Claude Code), 2026-12-23.
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace glbtest {

using Bytes = std::vector<std::uint8_t>;

inline void put32(Bytes& out, std::uint32_t x) {
    for (int k = 0; k < 4; ++k) out.push_back(std::uint8_t(x >> (8 * k)));
}

// 3 float positions (36 bytes), 3 uint16 indices (6 bytes), 2 bytes padding.
inline Bytes triangle_bin() {
    Bytes bin;
    const float p[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    bin.resize(36);
    std::memcpy(bin.data(), p, 36);
    for (std::uint16_t i = 0; i < 3; ++i) {
        bin.push_back(std::uint8_t(i));
        bin.push_back(0);
    }
    bin.push_back(0);
    bin.push_back(0);
    return bin;
}

inline Bytes container(std::string json, Bytes bin) {
    while (json.size() % 4) json.push_back(' ');
    while (bin.size() % 4) bin.push_back(0);
    Bytes glb;
    put32(glb, 0x46546C67);
    put32(glb, 2);
    put32(glb, std::uint32_t(28 + json.size() + bin.size()));
    put32(glb, std::uint32_t(json.size()));
    put32(glb, 0x4E4F534A);
    glb.insert(glb.end(), json.begin(), json.end());
    put32(glb, std::uint32_t(bin.size()));
    put32(glb, 0x004E4942);
    glb.insert(glb.end(), bin.begin(), bin.end());
    return glb;
}

// The JSON pieces of the valid file; a case replaces one of them. An empty piece leaves its key out.
struct Spec {
    std::string scene = "0";
    std::string scenes = R"([{"nodes":[0]}])";
    std::string nodes = R"([{"mesh":0}])";
    std::string meshes = R"([{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}])";
    std::string position = R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"})";
    std::string indices = R"({"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"})";
    std::string accessors;   // when set, replaces [position, indices]
    std::string view0 = R"({"buffer":0,"byteOffset":0,"byteLength":36})";
    std::string view1 = R"({"buffer":0,"byteOffset":36,"byteLength":6})";
    std::string views;       // when set, replaces [view0, view1]
    std::string buffers = R"([{"byteLength":44}])";
    Bytes bin = triangle_bin();

    std::string json() const {
        std::string j = R"({"asset":{"version":"2.0"})";
        auto add = [&](const char* key, const std::string& value) {
            if (!value.empty()) j += std::string(",\"") + key + "\":" + value;
        };
        add("scene", scene);
        add("scenes", scenes);
        add("nodes", nodes);
        add("meshes", meshes);
        add("accessors", accessors.empty() ? "[" + position + "," + indices + "]" : accessors);
        add("bufferViews", views.empty() ? "[" + view0 + "," + view1 + "]" : views);
        add("buffers", buffers);
        return j + "}";
    }
    Bytes glb() const { return container(json(), bin); }
};

enum class Expect {
    kFail,        // every reader reports an error
    kFailNodes,   // readers that walk scenes / nodes report an error; the others must only survive
    kNoCrash      // any result, no crash
};

struct Case {
    std::string name;
    Bytes glb;
    Expect expect = Expect::kFail;
};

inline std::vector<Case> broken_cases() {
    std::vector<Case> c;
    auto spec = [&](const std::string& name, Expect e, const Spec& s) { c.push_back({name, s.glb(), e}); };
    const char* bad_numbers[] = {"7", "-1", "0.5", "1e300", "4294967296", "18446744073709551616", "\"0\"", "null", "[0]", "true"};

    // ---- accessor / bufferView / buffer indices
    for (const char* n : bad_numbers) {
        Spec s;
        s.meshes = std::string(R"([{"primitives":[{"attributes":{"POSITION":)") + n + R"(},"indices":1}]}])";
        spec(std::string("POSITION accessor index ") + n, Expect::kFail, s);
        Spec t;
        t.meshes = std::string(R"([{"primitives":[{"attributes":{"POSITION":0},"indices":)") + n + "}]}]";
        spec(std::string("indices accessor index ") + n, Expect::kFail, t);
        Spec v;
        v.position = std::string(R"({"bufferView":)") + n + R"(,"componentType":5126,"count":3,"type":"VEC3"})";
        spec(std::string("bufferView index ") + n, Expect::kFail, v);
    }
    {
        Spec s;
        s.view0 = R"({"buffer":1,"byteOffset":0,"byteLength":36})";
        spec("buffer index 1", Expect::kFail, s);
        s.view0 = R"({"buffer":-1,"byteOffset":0,"byteLength":36})";
        spec("buffer index -1", Expect::kFail, s);
    }
    // ---- required accessor fields, allowed values
    {
        Spec s;
        s.position = R"({"componentType":5126,"count":3,"type":"VEC3"})";
        spec("accessor without bufferView", Expect::kFail, s);
        s.position = R"({"bufferView":0,"count":3,"type":"VEC3"})";
        spec("accessor without componentType", Expect::kFail, s);
        s.position = R"({"bufferView":0,"componentType":5126,"type":"VEC3"})";
        spec("accessor without count", Expect::kFail, s);
        s.position = R"({"bufferView":0,"componentType":5126,"count":3})";
        spec("accessor without type", Expect::kFail, s);
        s.position = R"({"bufferView":0,"componentType":1234,"count":3,"type":"VEC3"})";
        spec("componentType 1234", Expect::kFail, s);
        s.position = R"({"bufferView":0,"componentType":5126.5,"count":3,"type":"VEC3"})";
        spec("componentType 5126.5", Expect::kFail, s);
        s.position = R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC5"})";
        spec("type VEC5", Expect::kFail, s);
        s.position = R"({"bufferView":0,"componentType":5126,"count":3,"type":3})";
        spec("type is a number", Expect::kFail, s);
        s.position = R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC2"})";
        spec("POSITION is VEC2", Expect::kFail, s);
        s.position = R"({"bufferView":0,"componentType":5123,"count":3,"type":"VEC3"})";
        spec("POSITION is UNSIGNED_SHORT", Expect::kFail, s);
        s.position = "7";
        spec("accessor is a number", Expect::kFail, s);
        s.position = R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","sparse":{"count":1}})";
        spec("sparse accessor", Expect::kFail, s);
    }
    {
        Spec s;
        s.indices = R"({"bufferView":1,"componentType":5120,"count":3,"type":"SCALAR"})";
        spec("indices are BYTE", Expect::kFail, s);
        s.indices = R"({"bufferView":1,"componentType":5126,"count":1,"type":"SCALAR"})";
        spec("indices are FLOAT", Expect::kFail, s);
        s.indices = R"({"bufferView":1,"componentType":5123,"count":1,"type":"VEC3"})";
        spec("indices are VEC3", Expect::kFail, s);
        s.indices = R"({"bufferView":1,"componentType":5123,"count":1,"type":"MAT4"})";
        spec("indices are MAT4", Expect::kFail, s);
    }
    // ---- counts, offsets, strides: wrap-around and limits
    for (const char* n : {"-3", "2.5", "4", "1000", "40000000", "4294967296", "1537228672809129302", "6148914691236517206",
                          "9007199254740991", "9007199254740993", "18446744073709551615", "18446744073709551616", "1e30",
                          "1e308", "\"3\"", "null"}) {
        Spec s;
        s.position = std::string(R"({"bufferView":0,"componentType":5126,"count":)") + n + R"(,"type":"VEC3"})";
        spec(std::string("POSITION count ") + n, Expect::kFail, s);
        Spec t;
        t.indices = std::string(R"({"bufferView":1,"componentType":5123,"count":)") + n + R"(,"type":"SCALAR"})";
        spec(std::string("indices count ") + n, Expect::kFail, t);
    }
    for (const char* n : {"-4", "0.5", "40", "4294967296", "9007199254740991", "18446744073709551580", "18446744073709551616",
                          "1e300", "\"0\""}) {
        Spec s;
        s.view0 = std::string(R"({"buffer":0,"byteOffset":)") + n + R"(,"byteLength":36})";
        spec(std::string("bufferView byteOffset ") + n, Expect::kFail, s);
        Spec t;
        t.position = std::string(R"({"bufferView":0,"byteOffset":)") + n + R"(,"componentType":5126,"count":3,"type":"VEC3"})";
        spec(std::string("accessor byteOffset ") + n, Expect::kFail, t);
    }
    for (const char* n : {"0", "4", "11", "-12", "12.5", "16", "4294967296", "9223372036854775808", "18446744073709551612",
                          "1e300", "\"12\""}) {
        Spec s;
        s.view0 = std::string(R"({"buffer":0,"byteOffset":0,"byteLength":36,"byteStride":)") + n + "}";
        spec(std::string("byteStride ") + n, Expect::kFail, s);
    }
    for (const char* n : {"-1", "35", "35.5", "45", "4294967296", "18446744073709551616", "\"36\""}) {
        Spec s;
        s.view0 = std::string(R"({"buffer":0,"byteOffset":0,"byteLength":)") + n + "}";
        spec(std::string("bufferView byteLength ") + n, Expect::kFail, s);
    }
    {
        // count * stride wraps to a small value in 64 bits: 2^62 + 1 elements of stride 16 -> 16 * 2^62 = 0 (mod 2^64)
        Spec s;
        s.view0 = R"({"buffer":0,"byteOffset":0,"byteStride":16})";
        s.position = R"({"bufferView":0,"componentType":5126,"count":4611686018427387905,"type":"VEC3"})";
        spec("count * stride wraps", Expect::kFail, s);
    }
    {
        // (count - 1) * stride does not fit 64 bits although both values pass their own checks
        Spec s;
        s.view1 = R"({"buffer":0,"byteOffset":36,"byteStride":4503599627370496})";
        s.indices = R"({"bufferView":1,"componentType":5123,"count":99999999,"type":"SCALAR"})";
        spec("(count - 1) * stride overflows 64 bits", Expect::kFail, s);
        s.view1 = R"({"buffer":0,"byteOffset":36,"byteStride":9007199254740990})";
        s.indices = R"({"bufferView":1,"componentType":5123,"count":2049,"type":"SCALAR"})";
        spec("(count - 1) * stride just below 2^64", Expect::kFail, s);
    }
    {
        Spec s;
        s.bin.clear();
        spec("empty BIN chunk", Expect::kFail, s);
    }
    // ---- data
    {
        Spec s;
        s.bin[36] = 9;
        spec("index value out of range", Expect::kFail, s);
        Spec n;
        const std::uint32_t nan_bits = 0x7FC00000u, inf_bits = 0x7F800000u;
        std::memcpy(n.bin.data() + 4, &nan_bits, 4);
        spec("NaN position", Expect::kFail, n);
        Spec i;
        std::memcpy(i.bin.data() + 16, &inf_bits, 4);
        spec("infinite position", Expect::kFail, i);
        Spec big;
        const float huge = 3e38f;
        std::memcpy(big.bin.data(), &huge, 4);
        spec("oversized position", Expect::kFail, big);
    }
    // ---- JSON shape
    {
        Spec s;
        s.meshes = R"({"a":{"primitives":[]},"b":2})";
        spec("meshes is an object", Expect::kFail, s);
        s.meshes = R"([{"primitives":{"a":1,"b":2}}])";
        spec("primitives is an object", Expect::kFail, s);
        Spec a;
        a.accessors = R"({"a":{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},"b":{}})";
        spec("accessors is an object", Expect::kFail, a);
        Spec v;
        v.views = R"({"a":{"buffer":0,"byteLength":36},"b":{"buffer":0,"byteOffset":36,"byteLength":6}})";
        spec("bufferViews is an object", Expect::kFail, v);
        Spec m;
        m.meshes = R"([{"primitives":[{"attributes":{"POSITION":0},"indices":1,"mode":1e40}]}])";
        spec("mode 1e40", Expect::kNoCrash, m);
        m.meshes = R"([{"primitives":[{"attributes":{"POSITION":0},"indices":1,"mode":-4}]}])";
        spec("mode -4", Expect::kFail, m);
        m.meshes = R"([{"primitives":[7,"x",null,[]]}])";
        spec("primitives are not objects", Expect::kFail, m);
        c.push_back({"JSON with NaN", container(R"({"nodes":[{"mesh":NaN}],"meshes":[]})", triangle_bin()), Expect::kFail});
        c.push_back({"JSON is an array", container("[1,2,3]", triangle_bin()), Expect::kFail});
        c.push_back({"JSON is truncated", container(R"({"nodes":[{"mesh":0)", triangle_bin()), Expect::kFail});
    }
    // ---- container
    {
        const Bytes ok = Spec().glb();
        auto with = [&](const std::string& name, std::size_t at, std::uint32_t value) {
            Bytes g = ok;
            for (int k = 0; k < 4; ++k) g[at + k] = std::uint8_t(value >> (8 * k));
            c.push_back({name, g, Expect::kFail});
        };
        const std::uint32_t json_len = std::uint32_t(ok[12]) | (std::uint32_t(ok[13]) << 8);
        with("bad magic", 0, 0x12345678);
        with("version 1", 4, 1);
        with("total length beyond the file", 8, std::uint32_t(ok.size()) + 4);
        with("total length 0xFFFFFFFF", 8, 0xFFFFFFFFu);
        with("total length 12", 8, 12);
        with("JSON chunk longer than the file", 12, std::uint32_t(ok.size()));
        with("JSON chunk length 0xFFFFFFFF", 12, 0xFFFFFFFFu);
        with("JSON chunk length 0xFFFFFFF8", 12, 0xFFFFFFF8u);
        with("first chunk is not JSON", 16, 0x004E4942);
        with("BIN chunk longer than the file", 20 + json_len, 4096);
        with("BIN chunk length 0xFFFFFFFC", 20 + json_len, 0xFFFFFFFCu);
        for (std::size_t n : {std::size_t(0), std::size_t(3), std::size_t(12), std::size_t(19), std::size_t(24), ok.size() - 1}) {
            Bytes g(ok.begin(), ok.begin() + n);
            c.push_back({"file cut to " + std::to_string(n) + " bytes", g, Expect::kFail});
        }
        // BIN chunk first, JSON second
        Bytes swapped;
        const std::string j = Spec().json();
        const Bytes bin = triangle_bin();
        put32(swapped, 0x46546C67);
        put32(swapped, 2);
        put32(swapped, 0);
        put32(swapped, std::uint32_t(bin.size()));
        put32(swapped, 0x004E4942);
        swapped.insert(swapped.end(), bin.begin(), bin.end());
        std::string padded = j;
        while (padded.size() % 4) padded.push_back(' ');
        put32(swapped, std::uint32_t(padded.size()));
        put32(swapped, 0x4E4F534A);
        swapped.insert(swapped.end(), padded.begin(), padded.end());
        for (int k = 0; k < 4; ++k) swapped[8 + k] = std::uint8_t(std::uint32_t(swapped.size()) >> (8 * k));
        c.push_back({"BIN chunk before the JSON chunk", swapped, Expect::kFail});
    }
    // ---- scenes and nodes
    for (const char* n : {"99", "1", "-1", "0.5", "1e30", "18446744073709551616", "\"0\"", "null"}) {
        Spec s;   // the reported case: no scenes, child index from the file
        s.scene.clear();
        s.scenes.clear();
        s.nodes = std::string(R"([{"mesh":0,"children":[)") + n + "]}]";
        spec(std::string("child index ") + n + " without scenes", Expect::kFailNodes, s);
        Spec t;
        t.nodes = std::string(R"([{"mesh":0,"children":[)") + n + "]}]";
        spec(std::string("child index ") + n + " with a scene", Expect::kFailNodes, t);
        Spec u;
        u.scene = n;
        spec(std::string("scene index ") + n, Expect::kFailNodes, u);
        Spec v;
        v.scenes = std::string(R"([{"nodes":[)") + n + "]}]";
        spec(std::string("scene node index ") + n, Expect::kFailNodes, v);
        Spec w;
        w.nodes = std::string(R"([{"mesh":)") + n + "}]";
        spec(std::string("mesh index ") + n, Expect::kFailNodes, w);
    }
    {
        Spec s;
        s.nodes = R"([{"children":[1]},{"children":[0],"mesh":0}])";
        spec("node cycle of two", Expect::kFailNodes, s);
        s.nodes = R"([{"children":[0],"mesh":0}])";
        spec("node is its own child", Expect::kFailNodes, s);
        s.nodes = R"([{"children":[1,2]},{"children":[3]},{"children":[3]},{"mesh":0}])";
        spec("node with two parents", Expect::kFailNodes, s);
        s.nodes = R"([{"children":[1,1,1,1]},{"mesh":0}])";
        spec("child listed four times", Expect::kFailNodes, s);
        Spec r;
        r.scenes = R"([{"nodes":[0,0]}])";
        spec("root listed twice", Expect::kFailNodes, r);
        Spec o;
        o.nodes = R"({"a":{"mesh":0},"b":{"mesh":0}})";
        spec("nodes is an object", Expect::kFailNodes, o);
        o.nodes = R"([{"mesh":0,"children":{"a":0,"b":0}}])";
        spec("children is an object", Expect::kFailNodes, o);
        Spec sc;
        sc.scenes = R"([{"nodes":{"a":0}}])";
        spec("scene nodes is an object", Expect::kFailNodes, sc);
        Spec big;
        big.nodes = R"([{"mesh":0,"matrix":[1e308,0,0,0,0,1e308,0,0,0,0,1e308,0,0,0,0,1]}])";
        spec("node matrix 1e308", Expect::kFailNodes, big);
        big.nodes = R"([{"mesh":0,"scale":[1e200,1e200,1e200],"translation":[1e300,0,0]}])";
        spec("node scale 1e200", Expect::kFailNodes, big);
        Spec many;   // one node more than the limit of 2^20
        many.nodes = R"([{"mesh":0})";
        many.nodes.reserve(3 * (std::size_t{1} << 20) + 64);
        for (std::size_t i = 0; i < (std::size_t{1} << 20); ++i) many.nodes += ",{}";
        many.nodes += "]";
        many.scenes = R"([{"nodes":[0]}])";
        spec("node count above the limit", Expect::kFailNodes, many);
    }
    // ---- accepted or rejected, never a crash
    {
        Spec s;
        s.nodes = R"([{"mesh":0,"translation":{"a":1,"b":2,"c":3},"rotation":{"a":1,"b":2,"c":3,"d":4},"scale":{"a":1,"b":2,"c":3}}])";
        spec("TRS given as objects", Expect::kNoCrash, s);
        s.nodes = R"([{"mesh":0,"matrix":{"a":1}}])";
        spec("matrix given as an object", Expect::kNoCrash, s);
        Spec e;
        e.scenes = "[]";
        spec("empty scenes array", Expect::kNoCrash, e);
        e.scenes = R"({"a":{"nodes":[0]}})";
        spec("scenes is an object", Expect::kNoCrash, e);
        e.scenes = "[7]";
        spec("scene is a number", Expect::kNoCrash, e);
        Spec b;
        b.buffers = R"({"a":1,"b":2})";
        spec("buffers is an object", Expect::kNoCrash, b);
        b.buffers = "[7]";
        spec("buffer is a number", Expect::kNoCrash, b);
        Spec m;
        m.meshes = R"([{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1},"indices":1}]}])";
        spec("COLOR_0 shorter than its element", Expect::kNoCrash, m);
        m.meshes = R"([{"primitives":[{"attributes":7,"indices":1}]}])";
        spec("attributes is a number", Expect::kNoCrash, m);
    }
    return c;
}

// xorshift64*, fixed seed: the same mutations on every run.
struct Rng {
    std::uint64_t s;
    std::uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    std::size_t below(std::size_t n) { return static_cast<std::size_t>(next() % n); }
};

// One mutated file: numbers of the JSON replaced by boundary values, structural characters or bytes
// of the JSON changed, then (sometimes) header fields or the length of the file.
inline Bytes mutate(Rng& rng) {
    static const char* const numbers[] = {"-1", "0", "1", "2", "3", "4", "7", "12", "36", "44", "255", "65535", "65536",
                                           "5120", "5121", "5123", "5125", "5126", "2147483647", "2147483648", "4294967295",
                                           "4294967296", "9007199254740991", "9007199254740992", "1537228672809129302",
                                           "4611686018427387905", "9223372036854775807", "9223372036854775808",
                                           "18446744073709551615", "18446744073709551616", "1e19", "1e308", "0.5", "-0.0",
                                           "1e-320", "null", "true", "\"x\"", "[]", "{}", "[0]", "{\"a\":0}"};
    Spec s;
    if (rng.below(4) == 0) {
        s.scene.clear();
        s.scenes.clear();
    }
    if (rng.below(3) == 0) s.nodes = R"([{"children":[1,2],"translation":[0,1,0]},{"mesh":0,"scale":[2,2,2]},{"mesh":0,"children":[3]},{}])";
    if (rng.below(4) == 0) s.view0 = R"({"buffer":0,"byteOffset":0,"byteLength":36,"byteStride":12})";
    std::string j = s.json();
    const std::size_t edits = 1 + rng.below(3);
    for (std::size_t e = 0; e < edits; ++e) {
        const std::size_t kind = rng.below(10);
        if (kind < 7) {   // replace one number token
            std::vector<std::pair<std::size_t, std::size_t>> tokens;
            for (std::size_t i = 0; i < j.size();) {
                const bool digit = j[i] >= '0' && j[i] <= '9';
                if (digit && i > 0 && (j[i - 1] == ':' || j[i - 1] == '[' || j[i - 1] == ',')) {
                    std::size_t k = i;
                    while (k < j.size() && ((j[k] >= '0' && j[k] <= '9') || j[k] == '.')) ++k;
                    tokens.push_back({i, k - i});
                    i = k;
                } else {
                    ++i;
                }
            }
            if (!tokens.empty()) {
                const auto t = tokens[rng.below(tokens.size())];
                j.replace(t.first, t.second, numbers[rng.below(sizeof numbers / sizeof numbers[0])]);
            }
        } else if (kind < 9) {   // change one byte
            j[rng.below(j.size())] = static_cast<char>(rng.below(2) ? " {}[],:\"0-9eE.\\"[rng.below(15)] : rng.below(256));
        } else {   // drop a stretch
            const std::size_t at = rng.below(j.size());
            j.erase(at, 1 + rng.below(8));
        }
    }
    Bytes bin = s.bin;
    if (rng.below(5) == 0) bin[rng.below(bin.size())] = std::uint8_t(rng.below(256));
    if (rng.below(12) == 0) bin.resize(rng.below(bin.size() + 1));
    Bytes g = container(j, bin);
    if (rng.below(6) == 0) {   // a header or chunk field
        const std::size_t json_len = (j.size() + 3) & ~std::size_t{3};
        const std::size_t fields[] = {4, 8, 12, 16, 20 + json_len, 24 + json_len};
        const std::size_t at = fields[rng.below(6)];
        const std::uint32_t values[] = {0, 1, 4, 12, 20, std::uint32_t(g.size()), std::uint32_t(g.size()) + 1, 0x7FFFFFFFu,
                                        0xFFFFFFF8u, 0xFFFFFFFFu, static_cast<std::uint32_t>(rng.next())};
        const std::uint32_t v = values[rng.below(11)];
        if (at + 4 <= g.size())
            for (int k = 0; k < 4; ++k) g[at + k] = std::uint8_t(v >> (8 * k));
    }
    if (rng.below(15) == 0) g.resize(rng.below(g.size() + 1));
    return g;
}

// A reader under test: returns its result, fills `error` on failure and `broken` when a result it
// accepted is inconsistent (an index outside the vertices, a second pass that disagrees ...).
struct Reader {
    std::string name;
    bool walks_nodes = false;
    std::function<bool(const Bytes& glb, std::string* error, std::string* broken)> read;
};

// The valid file is accepted, every broken case gives a short printable error (or, for kNoCrash,
// any consistent result), and `mutations` seeded mutations are read without a crash.
inline int run(const std::vector<Reader>& readers, int mutations) {
    int failures = 0;
    auto expect = [&](bool ok, const std::string& what) {
        if (!ok) {
            std::cerr << "FAIL: " << what << '\n';
            ++failures;
        }
    };
    auto clean = [](const std::string& e) {
        if (e.empty() || e.size() > 300) return false;
        for (const char ch : e)
            if (static_cast<unsigned char>(ch) < 0x20 || static_cast<unsigned char>(ch) > 0x7E) return false;
        return true;
    };
    const Bytes valid = Spec().glb();
    const std::vector<Case> cases = broken_cases();
    for (const Reader& r : readers) {
        std::string error, broken;
        expect(r.read(valid, &error, &broken), r.name + ": the valid file is read (" + error + ")");
        expect(broken.empty(), r.name + ": valid file: " + broken);
        int rejected = 0;
        for (const Case& c : cases) {
            error.clear();
            broken.clear();
            const bool ok = r.read(c.glb, &error, &broken);
            expect(broken.empty(), r.name + ": " + c.name + ": " + broken);
            const bool must_fail = c.expect == Expect::kFail || (c.expect == Expect::kFailNodes && r.walks_nodes);
            if (must_fail) expect(!ok, r.name + ": " + c.name + ": accepted");
            if (!ok) {
                ++rejected;
                expect(clean(error), r.name + ": " + c.name + ": error text '" + error + "'");
            }
        }
        Rng rng{0x9E3779B97F4A7C15ull};
        int accepted = 0;
        for (int i = 0; i < mutations; ++i) {
            const Bytes g = mutate(rng);
            error.clear();
            broken.clear();
            const bool ok = r.read(g, &error, &broken);
            accepted += ok ? 1 : 0;
            expect(broken.empty(), r.name + ": mutation " + std::to_string(i) + ": " + broken);
            if (!ok) expect(clean(error), r.name + ": mutation " + std::to_string(i) + ": error text '" + error + "'");
        }
        std::cout << r.name << ": " << cases.size() << " broken files (" << rejected << " rejected), " << mutations
                  << " mutations (" << accepted << " accepted, " << mutations - accepted << " rejected)\n";
    }
    return failures;
}

}  // namespace glbtest
