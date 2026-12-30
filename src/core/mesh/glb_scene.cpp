// Triangle meshes of a GLB scene (see glb_scene.hpp). Written with AI assistance (Claude Code).
#include "src/core/mesh/glb_scene.hpp"

#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

#include <gufo/ext/json.hpp>

#include "src/core/mesh/glb_checked.hpp"

namespace gufo::mesh {
namespace {

using json::Value;
using Mat = std::array<double, 16>;   // column-major

Mat identity() {
    Mat m{};
    m[0] = m[5] = m[10] = m[15] = 1;
    return m;
}
Mat mul(const Mat& a, const Mat& b) {
    Mat r{};
    for (int c = 0; c < 4; ++c)
        for (int rr = 0; rr < 4; ++rr) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += a[k * 4 + rr] * b[c * 4 + k];
            r[c * 4 + rr] = s;
        }
    return r;
}
double num(const Value& v) { return v.as_double(); }

Mat local_matrix(const Value& node) {
    if (const Value* m = node.find("matrix"); m && m->is_array() && m->size() == 16) {
        Mat r;
        for (int i = 0; i < 16; ++i) r[i] = num(m->items()[i]);
        return r;
    }
    double t[3] = {0, 0, 0}, q[4] = {0, 0, 0, 1}, s[3] = {1, 1, 1};
    if (const Value* v = node.find("translation"); v && v->is_array() && v->size() == 3)
        for (int i = 0; i < 3; ++i) t[i] = num(v->items()[i]);
    if (const Value* v = node.find("rotation"); v && v->is_array() && v->size() == 4)
        for (int i = 0; i < 4; ++i) q[i] = num(v->items()[i]);
    if (const Value* v = node.find("scale"); v && v->is_array() && v->size() == 3)
        for (int i = 0; i < 3; ++i) s[i] = num(v->items()[i]);
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double R[9] = {1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
                         2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
                         2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)};   // columns
    Mat m{};
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r) m[c * 4 + r] = R[c * 3 + r] * s[c];
    m[12] = t[0];
    m[13] = t[1];
    m[14] = t[2];
    m[15] = 1;
    return m;
}

constexpr std::size_t kMaxWarnings = 64;

}  // namespace

bool read_glb_meshes(std::span<const std::uint8_t> g, GlbMeshes* out, std::string* error) {
    namespace glb = gufo::mesh::glb;
    auto fail = [&](const std::string& e) {
        if (error) *error = e;
        return false;
    };
    auto warn = [&](const std::string& w) {
        if (out->warnings.size() < kMaxWarnings) out->warnings.push_back(w);
    };
    // The file comes from the request: container, indices and byte ranges are checked (glb_checked.hpp).
    glb::Chunks chunks;
    std::string err;
    if (!glb::split(g, &chunks, &err)) return fail(err);
    out->json.assign(chunks.json.begin(), chunks.json.end());
    out->bin.assign(chunks.bin.begin(), chunks.bin.end());
    Value root;
    try {
        root = json::parse(std::string(out->json.begin(), out->json.end()));
    } catch (const std::exception& e) {
        return fail(std::string("GLB JSON: ") + e.what());
    }
    const Value* nodes = glb::array_member(root, "nodes");
    const Value* meshes = glb::array_member(root, "meshes");
    if (!nodes || !meshes) return fail("GLB has no nodes / meshes");
    const std::size_t node_count = nodes->size();
    if (node_count > glb::kMaxNodes) return fail("GLB has more than " + std::to_string(glb::kMaxNodes) + " nodes");
    // glTF node graphs are strict trees: a node that is queued a second time (cycle, shared child,
    // repeated root) ends the read, so the walk visits every node at most once.
    std::vector<char> queued(node_count, 0);
    std::vector<std::size_t> roots;
    const Value* scenes = glb::array_member(root, "scenes");
    if (scenes && scenes->size() > 0) {
        std::size_t s = 0;
        if (const Value* sv = root.find("scene"); sv && !glb::index_of(*sv, scenes->size(), &s))
            return fail("scene index out of range");
        if (const Value* sn = scenes->items()[s].find("nodes")) {
            if (!sn->is_array()) return fail("scene nodes is not an array");
            for (const Value& n : sn->items()) {
                std::size_t i = 0;
                if (!glb::index_of(n, node_count, &i)) return fail("bad node index");
                roots.push_back(i);
            }
        }
    } else {
        std::vector<char> child(node_count, 0);
        for (const Value& n : nodes->items())
            if (const Value* c = n.find("children")) {
                if (!c->is_array()) return fail("node children is not an array");
                for (const Value& k : c->items()) {
                    std::size_t i = 0;
                    if (!glb::index_of(k, node_count, &i)) return fail("bad node index");
                    child[i] = 1;
                }
            }
        for (std::size_t i = 0; i < node_count; ++i)
            if (!child[i]) roots.push_back(i);
    }
    auto reached_twice = [&](std::size_t i) {
        return fail("GLB node " + std::to_string(i) + " is reached more than once (cycle or shared node)");
    };
    std::set<std::size_t> used_mesh;
    std::vector<std::pair<std::size_t, Mat>> stack;
    for (auto it = roots.rbegin(); it != roots.rend(); ++it) {
        if (queued[*it]) return reached_twice(*it);
        queued[*it] = 1;
        stack.push_back({*it, identity()});
    }
    std::size_t index_total = 0;
    while (!stack.empty()) {
        auto [ni, parent] = stack.back();
        stack.pop_back();
        const Value& node = nodes->items()[ni];
        const Mat world = mul(parent, local_matrix(node));
        if (const Value* c = node.find("children")) {
            if (!c->is_array()) return fail("node children is not an array");
            for (auto k = c->items().rbegin(); k != c->items().rend(); ++k) {
                std::size_t i = 0;
                if (!glb::index_of(*k, node_count, &i)) return fail("bad node index");
                if (queued[i]) return reached_twice(i);
                queued[i] = 1;
                stack.push_back({i, world});
            }
        }
        const Value* mi = node.find("mesh");
        if (!mi) continue;
        std::size_t mesh = 0;
        if (!glb::index_of(*mi, meshes->size(), &mesh)) return fail("mesh index out of range");
        if (used_mesh.count(mesh)) {
            warn("mesh " + std::to_string(mesh) + " is instanced more than once; only the first instance is read");
            continue;
        }
        used_mesh.insert(mesh);
        const Value* prims = glb::array_member(meshes->items()[mesh], "primitives");
        if (!prims) continue;
        for (std::size_t p = 0; p < prims->size(); ++p) {
            const Value& pr = prims->items()[p];
            std::uint64_t mode = 4;
            if (!glb::optional_whole(pr, "mode", 4, &mode)) return fail("bad primitive mode");
            if (mode != 4) {
                warn("primitive with mode " + std::to_string(mode) + " skipped");
                continue;
            }
            const Value* attrs = pr.find("attributes");
            const Value* pa = attrs ? attrs->find("POSITION") : nullptr;
            if (!pa) continue;
            glb::Accessor v;
            if (!glb::accessor(root, out->bin, *pa, glb::kMaxVertices, &v, &err)) return fail(err);
            if (v.component != 5126 || v.width != 3) return fail("POSITION must be FLOAT VEC3");
            const std::size_t count = v.count;
            if (count > glb::kMaxVertices - out->positions.size())
                return fail("the GLB holds more than " + std::to_string(glb::kMaxVertices) + " vertices");
            GlbPrimitive gp;
            gp.node = int(ni);
            gp.mesh = int(mesh);
            gp.primitive = int(p);
            gp.first = out->positions.size();
            gp.count = count;
            gp.world = world;
            for (std::size_t i = 0; i < count; ++i) {
                float q[3];
                std::memcpy(q, v.data + i * v.stride, 12);
                GlbMeshes::Vec3 w;
                for (int r = 0; r < 3; ++r) {
                    const double d = world[r] * q[0] + world[4 + r] * q[1] + world[8 + r] * q[2] + world[12 + r];
                    if (!glb::coordinate_ok(d)) return fail("POSITION holds a non-finite or oversized coordinate");
                    w[r] = static_cast<float>(d);
                }
                out->positions.push_back(w);
            }
            auto face = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
                if (a >= count || b >= count || c >= count) return false;
                out->faces.push_back(GlbMeshes::Face{std::int32_t(gp.first + a), std::int32_t(gp.first + b), std::int32_t(gp.first + c)});
                return true;
            };
            if (const Value* ia = pr.find("indices")) {
                glb::Accessor iv;
                if (!glb::accessor(root, out->bin, *ia, glb::kMaxIndices, &iv, &err)) return fail(err);
                if (iv.width != 1 || (iv.component != 5121 && iv.component != 5123 && iv.component != 5125))
                    return fail("indices must be UNSIGNED_BYTE, UNSIGNED_SHORT or UNSIGNED_INT SCALAR");
                if (iv.count > glb::kMaxIndices - index_total)
                    return fail("the GLB holds more than " + std::to_string(glb::kMaxIndices) + " indices");
                index_total += iv.count;
                auto at = [&](std::size_t i) -> std::uint32_t {
                    const std::uint8_t* e = iv.data + i * iv.stride;
                    return iv.component == 5121 ? e[0] : iv.component == 5123 ? std::uint32_t(e[0] | (e[1] << 8)) : glb::le32(e);
                };
                for (std::size_t i = 0; i + 2 < iv.count; i += 3)
                    if (!face(at(i), at(i + 1), at(i + 2))) return fail("index out of range");
            } else {
                if (count > glb::kMaxIndices - index_total)
                    return fail("the GLB holds more than " + std::to_string(glb::kMaxIndices) + " indices");
                index_total += count;
                for (std::size_t i = 0; i + 2 < count; i += 3)
                    face(std::uint32_t(i), std::uint32_t(i + 1), std::uint32_t(i + 2));
            }
            out->primitives.push_back(gp);
        }
    }
    if (out->faces.empty()) return fail("the GLB holds no triangles");
    return true;
}

}  // namespace gufo::mesh
