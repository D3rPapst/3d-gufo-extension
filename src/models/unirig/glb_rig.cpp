// UniRig GLB in / rigged GLB out (see glb_rig.hpp). Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/unirig/glb_rig.hpp"

#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

#include <gufo/ext/json.hpp>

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
    if (const Value* v = node.find("translation"); v && v->size() == 3)
        for (int i = 0; i < 3; ++i) t[i] = num(v->items()[i]);
    if (const Value* v = node.find("rotation"); v && v->size() == 4)
        for (int i = 0; i < 4; ++i) q[i] = num(v->items()[i]);
    if (const Value* v = node.find("scale"); v && v->size() == 3)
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

std::uint32_t u32(const std::uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (std::uint32_t(p[3]) << 24); }

struct View {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0, stride = 0;
};

// accessor -> element pointer view (byte offset applied), component type, count, type width
bool accessor(const Value& root, const std::vector<std::uint8_t>& bin, int index, View* v, int* comp, std::size_t* count,
              int* width, std::string* error) {
    const Value* accs = root.find("accessors");
    if (!accs || index < 0 || std::size_t(index) >= accs->size()) {
        *error = "accessor " + std::to_string(index) + " missing";
        return false;
    }
    const Value& a = accs->items()[index];
    if (a.find("sparse")) {
        *error = "sparse accessors are not supported";
        return false;
    }
    const Value* bvi = a.find("bufferView");
    if (!bvi) {
        *error = "accessor without bufferView";
        return false;
    }
    const Value& bv = root.find("bufferViews")->items()[std::size_t(bvi->as_double())];
    if (const Value* b = bv.find("buffer"); b && b->as_double() != 0) {
        *error = "only the GLB's own buffer is supported";
        return false;
    }
    *comp = int(a.find("componentType")->as_double());
    *count = std::size_t(a.find("count")->as_double());
    const std::string type = a.member_str("type");
    *width = type == "SCALAR" ? 1 : type == "VEC2" ? 2 : type == "VEC3" ? 3 : type == "VEC4" ? 4 : 0;
    const int csize = (*comp == 5120 || *comp == 5121) ? 1 : (*comp == 5122 || *comp == 5123) ? 2 : 4;
    const std::size_t off = std::size_t((bv.find("byteOffset") ? bv.find("byteOffset")->as_double() : 0) +
                                        (a.find("byteOffset") ? a.find("byteOffset")->as_double() : 0));
    const std::size_t stride = bv.find("byteStride") ? std::size_t(bv.find("byteStride")->as_double()) : std::size_t(csize * *width);
    const std::size_t need = *count ? off + stride * (*count - 1) + std::size_t(csize * *width) : off;
    if (need > bin.size()) {
        *error = "accessor " + std::to_string(index) + " runs past the binary chunk";
        return false;
    }
    v->data = bin.data() + off;
    v->stride = stride;
    v->size = *count;
    return true;
}

}  // namespace

bool read_glb_meshes(std::span<const std::uint8_t> g, GlbMeshes* out, std::string* error) {
    auto fail = [&](const std::string& e) {
        if (error) *error = e;
        return false;
    };
    if (g.size() < 20 || std::memcmp(g.data(), "glTF", 4) != 0) return fail("not a binary glTF (GLB)");
    std::size_t pos = 12;
    while (pos + 8 <= g.size()) {
        const std::uint32_t len = u32(&g[pos]), type = u32(&g[pos + 4]);
        if (pos + 8 + len > g.size()) return fail("GLB chunk runs past the end");
        if (type == 0x4E4F534A) out->json.assign(g.begin() + pos + 8, g.begin() + pos + 8 + len);
        else if (type == 0x004E4942) out->bin.assign(g.begin() + pos + 8, g.begin() + pos + 8 + len);
        pos += 8 + ((len + 3) & ~3u);
    }
    if (out->json.empty()) return fail("GLB without JSON chunk");
    Value root;
    try {
        root = json::parse(std::string(out->json.begin(), out->json.end()));
    } catch (const std::exception& e) {
        return fail(std::string("GLB JSON: ") + e.what());
    }
    const Value* nodes = root.find("nodes");
    const Value* meshes = root.find("meshes");
    if (!nodes || !meshes) return fail("GLB has no nodes / meshes");
    std::vector<int> roots;
    if (const Value* scenes = root.find("scenes"); scenes && scenes->size() > 0) {
        const int s = root.find("scene") ? int(root.find("scene")->as_double()) : 0;
        if (const Value* sn = scenes->items()[std::size_t(s)].find("nodes"))
            for (const Value& n : sn->items()) roots.push_back(int(n.as_double()));
    } else {
        std::vector<char> child(nodes->size(), 0);
        for (const Value& n : nodes->items())
            if (const Value* c = n.find("children"))
                for (const Value& k : c->items()) child[std::size_t(k.as_double())] = 1;
        for (std::size_t i = 0; i < nodes->size(); ++i)
            if (!child[i]) roots.push_back(int(i));
    }
    std::set<int> used_mesh;
    std::string err;
    std::vector<std::pair<int, Mat>> stack;
    for (auto it = roots.rbegin(); it != roots.rend(); ++it) stack.push_back({*it, identity()});
    int guard = 0;
    while (!stack.empty()) {
        if (++guard > 1000000) return fail("GLB node graph too deep");
        auto [ni, parent] = stack.back();
        stack.pop_back();
        if (ni < 0 || std::size_t(ni) >= nodes->size()) return fail("bad node index");
        const Value& node = nodes->items()[std::size_t(ni)];
        const Mat world = mul(parent, local_matrix(node));
        if (const Value* c = node.find("children"))
            for (auto k = c->items().rbegin(); k != c->items().rend(); ++k) stack.push_back({int(k->as_double()), world});
        const Value* mi = node.find("mesh");
        if (!mi) continue;
        const int mesh = int(mi->as_double());
        if (used_mesh.count(mesh)) {
            out->warnings.push_back("mesh " + std::to_string(mesh) + " is instanced more than once; only the first instance is rigged");
            continue;
        }
        used_mesh.insert(mesh);
        const Value* prims = meshes->items()[std::size_t(mesh)].find("primitives");
        if (!prims) continue;
        for (std::size_t p = 0; p < prims->size(); ++p) {
            const Value& pr = prims->items()[p];
            const int mode = pr.find("mode") ? int(pr.find("mode")->as_double()) : 4;
            if (mode != 4) {
                out->warnings.push_back("primitive with mode " + std::to_string(mode) + " skipped");
                continue;
            }
            const Value* attrs = pr.find("attributes");
            const Value* pa = attrs ? attrs->find("POSITION") : nullptr;
            if (!pa) continue;
            View v;
            int comp = 0, width = 0;
            std::size_t count = 0;
            if (!accessor(root, out->bin, int(pa->as_double()), &v, &comp, &count, &width, &err)) return fail(err);
            if (comp != 5126 || width != 3) return fail("POSITION must be FLOAT VEC3");
            GlbPrimitive gp;
            gp.node = ni;
            gp.mesh = mesh;
            gp.primitive = int(p);
            gp.first = out->positions.size();
            gp.count = count;
            gp.world = world;
            for (std::size_t i = 0; i < count; ++i) {
                float q[3];
                std::memcpy(q, v.data + i * v.stride, 12);
                Vec3 w;
                for (int r = 0; r < 3; ++r)
                    w[r] = static_cast<float>(world[r] * q[0] + world[4 + r] * q[1] + world[8 + r] * q[2] + world[12 + r]);
                out->positions.push_back(w);
            }
            std::vector<std::uint32_t> idx;
            if (const Value* ia = pr.find("indices")) {
                View iv;
                int ic = 0, iw = 0;
                std::size_t n = 0;
                if (!accessor(root, out->bin, int(ia->as_double()), &iv, &ic, &n, &iw, &err)) return fail(err);
                idx.resize(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const std::uint8_t* e = iv.data + i * iv.stride;
                    idx[i] = ic == 5121 ? e[0] : ic == 5123 ? std::uint32_t(e[0] | (e[1] << 8)) : u32(e);
                }
            } else {
                idx.resize(count);
                for (std::size_t i = 0; i < count; ++i) idx[i] = std::uint32_t(i);
            }
            for (std::size_t i = 0; i + 2 < idx.size(); i += 3) {
                if (idx[i] >= count || idx[i + 1] >= count || idx[i + 2] >= count) return fail("index out of range");
                out->faces.push_back(Face{std::int32_t(gp.first + idx[i]), std::int32_t(gp.first + idx[i + 1]),
                                          std::int32_t(gp.first + idx[i + 2])});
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
    std::vector<std::uint8_t> bin = in.bin;
    auto align4 = [&] {
        while (bin.size() % 4) bin.push_back(0);
    };
    if (!root.find("bufferViews")) root["bufferViews"] = Value::array();
    if (!root.find("accessors")) root["accessors"] = Value::array();
    if (!root.find("skins")) root["skins"] = Value::array();
    // every top-level key exists before references into the root object are taken (no reallocation later)
    if (!root.find("scenes")) {
        Value s = Value::object();
        s["nodes"] = Value::array();
        root["scenes"] = Value::array();
        root["scenes"].push_back(std::move(s));
    }
    if (!root.find("scene")) root["scene"] = 0;
    if (!root.find("buffers") || root["buffers"].size() == 0) {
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
        if (!root.find("scenes")) {
            Value s = Value::object();
            s["nodes"] = Value::array();
            root["scenes"] = Value::array();
            root["scenes"].push_back(std::move(s));
            root["scene"] = 0;
        }
        const int s = root.find("scene") ? int(root.find("scene")->as_double()) : 0;
        Value& sc = mut(root["scenes"].items()[std::size_t(s)]);
        if (!sc.find("nodes")) sc["nodes"] = Value::array();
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
    if (!root.find("buffers") || root["buffers"].size() == 0) {
        root["buffers"] = Value::array();
        root["buffers"].push_back(Value::object());
    }
    mut(root["buffers"].items()[0])["byteLength"] = static_cast<double>(bin.size());
    std::string text = root.dump();
    while (text.size() % 4) text.push_back(' ');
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
