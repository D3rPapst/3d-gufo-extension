// UniRig GLB in / rigged GLB out (see glb_rig.hpp). Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/unirig/glb_rig.hpp"

#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

#include <gufo/ext/json.hpp>

#include "src/core/mesh/glb_checked.hpp"

namespace gufo::unirig {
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
// json::Value has no mutable element access; its arrays are plain members, so this is safe.
Value& mut(const Value& v) { return const_cast<Value&>(v); }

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

bool invert(const Mat& m, Mat* out) {
    // general 4x4 inverse (cofactors)
    const double* a = m.data();
    double inv[16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];
    const double det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if (!(std::abs(det) > 1e-300)) return false;
    for (int i = 0; i < 16; ++i) (*out)[i] = inv[i] / det;
    return true;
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
            warn("mesh " + std::to_string(mesh) + " is instanced more than once; only the first instance is rigged");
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
                Vec3 w;
                for (int r = 0; r < 3; ++r) {
                    const double d = world[r] * q[0] + world[4 + r] * q[1] + world[8 + r] * q[2] + world[12 + r];
                    if (!glb::coordinate_ok(d)) return fail("POSITION holds a non-finite or oversized coordinate");
                    w[r] = static_cast<float>(d);
                }
                out->positions.push_back(w);
            }
            auto face = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
                if (a >= count || b >= count || c >= count) return false;
                out->faces.push_back(Face{std::int32_t(gp.first + a), std::int32_t(gp.first + b), std::int32_t(gp.first + c)});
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

bool write_rigged_glb(const GlbMeshes& in, const std::vector<RigBone>& bones,
                      const std::vector<std::array<std::uint16_t, 4>>& joints,
                      const std::vector<std::array<float, 4>>& weights, std::vector<std::uint8_t>* glb,
                      std::string* error) {
    Value root;
    try {
        root = json::parse(std::string(in.json.begin(), in.json.end()));
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
    // `in` normally comes from read_glb_meshes; the references it holds are checked again, so a
    // GlbMeshes that does not match its JSON gives an error instead of an out-of-range access.
    auto fail = [&](const char* what) {
        if (error) *error = what;
        return false;
    };
    namespace checked = gufo::mesh::glb;   // `glb` is the output parameter here
    const Value* in_nodes = checked::array_member(root, "nodes");
    const Value* in_meshes = checked::array_member(root, "meshes");
    if (!in_nodes || !in_meshes) return fail("GLB has no nodes / meshes");
    if (joints.size() < in.positions.size() || weights.size() < in.positions.size())
        return fail("joints / weights do not cover every position");
    for (const RigBone& b : bones)
        if (b.parent >= int(bones.size())) return fail("bone parent out of range");
    for (const GlbPrimitive& p : in.primitives) {
        if (p.node < 0 || std::size_t(p.node) >= in_nodes->size() || p.mesh < 0 || std::size_t(p.mesh) >= in_meshes->size() ||
            p.primitive < 0 || p.first > in.positions.size() || p.count > in.positions.size() - p.first)
            return fail("primitive does not match the GLB");
        const Value* prims = checked::array_member(in_meshes->items()[std::size_t(p.mesh)], "primitives");
        if (!prims || std::size_t(p.primitive) >= prims->size() || !prims->items()[std::size_t(p.primitive)].is_object())
            return fail("primitive does not match the GLB");
    }
    std::vector<std::uint8_t> bin = in.bin;
    auto align4 = [&] {
        while (bin.size() % 4) bin.push_back(0);
    };
    if (!root.find("bufferViews")) root["bufferViews"] = Value::array();
    if (!root.find("accessors")) root["accessors"] = Value::array();
    if (!root.find("skins")) root["skins"] = Value::array();
    // every top-level key exists before references into the root object are taken (no reallocation later)
    if (const Value* sc = checked::array_member(root, "scenes"); !sc || sc->size() == 0) {
        // No scene in the input: the reader took every node without a parent as a root. The new scene
        // lists the same nodes, so the meshes stay in it next to the armature.
        Value s = Value::object();
        s["nodes"] = Value::array();
        const Value* ns = checked::array_member(root, "nodes");   // looked up again: keys were added above
        std::vector<char> child(ns->size(), 0);
        for (const Value& n : ns->items())
            if (const Value* c = checked::array_member(n, "children"))
                for (const Value& k : c->items())
                    if (std::size_t i = 0; checked::index_of(k, child.size(), &i)) child[i] = 1;
        for (std::size_t i = 0; i < child.size(); ++i)
            if (!child[i]) s["nodes"].push_back(static_cast<double>(i));
        root["scenes"] = Value::array();
        root["scenes"].push_back(std::move(s));
        root["scene"] = 0;
    }
    if (!root.find("scene")) root["scene"] = 0;
    std::size_t scene_index = 0;
    if (!checked::index_of(*root.find("scene"), root["scenes"].size(), &scene_index)) return fail("scene index out of range");
    if (!checked::array_member(root, "buffers") || root["buffers"].size() == 0) {
        root["buffers"] = Value::array();
        root["buffers"].push_back(Value::object());
    }
    Value& views = root["bufferViews"];
    Value& accs = root["accessors"];
    Value& skins = root["skins"];
    Value& nodes = root["nodes"];
    auto add_view = [&](const void* data, std::size_t bytes, int target) {
        align4();
        Value v = Value::object();
        v["buffer"] = 0;
        v["byteOffset"] = static_cast<double>(bin.size());
        v["byteLength"] = static_cast<double>(bytes);
        if (target) v["target"] = target;
        const auto* p = static_cast<const std::uint8_t*>(data);
        bin.insert(bin.end(), p, p + bytes);
        views.push_back(std::move(v));
        return int(views.size() - 1);
    };
    auto add_acc = [&](int view, int comp, std::size_t count, const char* type) {
        Value a = Value::object();
        a["bufferView"] = view;
        a["componentType"] = comp;
        a["count"] = static_cast<double>(count);
        a["type"] = type;
        accs.push_back(std::move(a));
        return int(accs.size() - 1);
    };
    // joint nodes (translation relative to the parent joint, no rotation)
    const int base = int(nodes.size());
    const int J = int(bones.size());
    for (int j = 0; j < J; ++j) {
        Value n = Value::object();
        n["name"] = bones[j].name;
        Value t = Value::array();
        for (int k = 0; k < 3; ++k) {
            const double pv = bones[j].parent >= 0 ? bones[bones[j].parent].head[k] : 0.0;
            t.push_back(bones[j].head[k] - pv);
        }
        n["translation"] = std::move(t);
        Value ch = Value::array();
        for (int c = 0; c < J; ++c)
            if (bones[c].parent == j) ch.push_back(base + c);
        if (ch.size()) n["children"] = std::move(ch);
        nodes.push_back(std::move(n));
    }
    // armature roots into the scene
    {
        Value& sc = mut(root["scenes"].items()[scene_index]);
        if (!checked::array_member(sc, "nodes")) sc["nodes"] = Value::array();
        for (int j = 0; j < J; ++j)
            if (bones[j].parent < 0) sc["nodes"].push_back(base + j);
    }
    // one skin per mesh node
    std::map<int, int> skin_of_node;
    for (const GlbPrimitive& p : in.primitives) {
        if (skin_of_node.count(p.node)) continue;
        std::vector<float> ibm(std::size_t(J) * 16);
        for (int j = 0; j < J; ++j) {
            Mat t = identity();
            for (int k = 0; k < 3; ++k) t[12 + k] = -bones[j].head[k];
            const Mat m = mul(t, p.world);
            for (int k = 0; k < 16; ++k) ibm[std::size_t(j) * 16 + k] = static_cast<float>(m[k]);
        }
        const int acc = add_acc(add_view(ibm.data(), ibm.size() * 4, 0), 5126, std::size_t(J), "MAT4");
        Value sk = Value::object();
        Value js = Value::array();
        for (int j = 0; j < J; ++j) js.push_back(base + j);
        sk["joints"] = std::move(js);
        sk["inverseBindMatrices"] = acc;
        for (int j = 0; j < J; ++j)
            if (bones[j].parent < 0) {
                sk["skeleton"] = base + j;
                break;
            }
        sk["name"] = "unirig";
        skins.push_back(std::move(sk));
        skin_of_node[p.node] = int(skins.size() - 1);
        mut(nodes.items()[std::size_t(p.node)])["skin"] = skin_of_node[p.node];
    }
    // JOINTS_0 / WEIGHTS_0
    Value& meshes = root["meshes"];
    for (const GlbPrimitive& p : in.primitives) {
        std::vector<std::uint16_t> jj(p.count * 4);
        std::vector<float> ww(p.count * 4);
        for (std::size_t i = 0; i < p.count; ++i)
            for (int k = 0; k < 4; ++k) {
                jj[i * 4 + k] = joints[p.first + i][k];
                ww[i * 4 + k] = weights[p.first + i][k];
            }
        const int aj = add_acc(add_view(jj.data(), jj.size() * 2, 34962), 5123, p.count, "VEC4");
        const int aw = add_acc(add_view(ww.data(), ww.size() * 4, 34962), 5126, p.count, "VEC4");
        Value& attrs = mut(mut(meshes.items()[std::size_t(p.mesh)])["primitives"].items()[std::size_t(p.primitive)])["attributes"];
        attrs["JOINTS_0"] = aj;
        attrs["WEIGHTS_0"] = aw;
    }
    align4();
    mut(root["buffers"].items()[0])["byteLength"] = static_cast<double>(bin.size());
    std::string text = root.dump();
    while (text.size() % 4) text.push_back(' ');
    if (text.size() > 0xFFFFFFFFull || bin.size() > 0xFFFFFFFFull || 28ull + text.size() + bin.size() > 0xFFFFFFFFull)
        return fail("the rigged GLB would exceed 4 GB");
    glb->clear();
    auto put32 = [&](std::uint32_t x) {
        for (int k = 0; k < 4; ++k) glb->push_back(std::uint8_t(x >> (8 * k)));
    };
    const std::uint32_t total = 12 + 8 + std::uint32_t(text.size()) + 8 + std::uint32_t(bin.size());
    put32(0x46546C67);
    put32(2);
    put32(total);
    put32(std::uint32_t(text.size()));
    put32(0x4E4F534A);
    glb->insert(glb->end(), text.begin(), text.end());
    put32(std::uint32_t(bin.size()));
    put32(0x004E4942);
    glb->insert(glb->end(), bin.begin(), bin.end());
    return true;
}

}  // namespace gufo::unirig
