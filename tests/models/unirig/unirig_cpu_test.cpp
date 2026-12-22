// CPU tests of the UniRig port without weights: serialisation codes against pointcept's encode(),
// the token grammar and detokenisation, FPS, voxelisation of a cube, voxel skin on a bar, and a
// GLB round trip with armature.
// Written with AI assistance (Claude Code), 2026-12-20.
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/unirig/glb_rig.hpp"
#include "src/models/unirig/prep.hpp"
#include "src/models/unirig/skeleton.hpp"

namespace u = gufo::unirig;

namespace {
int failures = 0;
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// box mesh [lo, hi]^3 as 12 triangles (outward normals)
void Box(float lo, float hi, std::vector<u::Vec3>* v, std::vector<u::Face>* f, float sx = 1, float off = 0) {
    v->clear();
    for (int i = 0; i < 8; ++i)
        v->push_back({(i & 1 ? hi : lo) * sx + off, i & 2 ? hi : lo, i & 4 ? hi : lo});
    const int q[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    f->clear();
    for (const auto& s : q) {
        f->push_back({s[0], s[1], s[2]});
        f->push_back({s[0], s[2], s[3]});
    }
}
}  // namespace

int main() {
    // pointcept serialization (depth 9), values from its encode()
    const std::int64_t g[6][3] = {{0, 0, 0}, {1, 2, 3}, {5, 0, 7}, {100, 200, 300}, {399, 17, 256}, {7, 7, 7}};
    const std::uint64_t z[6] = {0, 29, 333, 22710080, 92285222, 511};
    const std::uint64_t zt[6] = {0, 43, 203, 26839744, 54543510, 511};
    const std::uint64_t h[6] = {0, 48, 430, 33097122, 117137404, 365};
    const std::uint64_t ht[6] = {0, 38, 142, 24135698, 41644618, 365};
    for (int i = 0; i < 6; ++i) {
        Expect(u::z_order_code(g[i][0], g[i][1], g[i][2], 9) == z[i], "z-order " + std::to_string(i));
        Expect(u::z_order_code(g[i][1], g[i][0], g[i][2], 9) == zt[i], "z-trans " + std::to_string(i));
        Expect(u::hilbert_code(g[i][0], g[i][1], g[i][2], 9) == h[i], "hilbert " + std::to_string(i));
        Expect(u::hilbert_code(g[i][1], g[i][0], g[i][2], 9) == ht[i], "hilbert-trans " + std::to_string(i));
    }
    // grammar: after bos + class only class / part / joint tokens; after a joint triple also branch / eos
    {
        u::Grammar gr;
        gr.push(u::kTokBos);
        gr.push(u::kTokClsArticulationXl);
        bool m[u::kVocab];
        gr.allowed(m);
        Expect(m[0] && m[255] && m[u::kTokSpring] && m[u::kTokEos] && !m[u::kTokBranch], "grammar after class");
        for (int t : {10, 20, 30}) gr.push(t);
        gr.allowed(m);
        Expect(m[u::kTokBranch] && m[u::kTokEos] && m[5], "grammar after a joint");
        gr.push(u::kTokBranch);
        gr.allowed(m);
        Expect(!m[u::kTokEos] && m[5], "grammar after branch");
    }
    // detokenize: root, child, branch from root
    {
        const std::vector<int> ids = {u::kTokBos, u::kTokClsArticulationXl, 128, 128, 128, 128, 128, 200,
                                      u::kTokBranch, 128, 128, 128, 200, 128, 128, u::kTokEos};
        u::Skeleton sk;
        std::string err;
        Expect(u::detokenize(ids, &sk, &err), "detokenize: " + err);
        Expect(sk.joints.size() == 3, "3 joints");
        Expect(sk.parents.size() == 3 && sk.parents[0] == -1 && sk.parents[1] == 0 && sk.parents[2] == 0, "parents");
        Expect(sk.names.size() == 3 && sk.names[2] == "bone_2", "names");
        Expect(std::abs(sk.joints[1][2] - ((200 + 0.5f) / 256 * 2 - 1)) < 1e-6f, "undiscretize");
    }
    // FPS starts at 0 and picks the farthest point next
    {
        std::vector<u::Vec3> p = {{0, 0, 0}, {0.1f, 0, 0}, {1, 0, 0}, {0.5f, 0, 0}};
        const auto idx = u::farthest_points(p, 3);
        Expect(idx[0] == 0 && idx[1] == 2 && idx[2] == 3, "fps order");
    }
    // voxelisation of a cube [-0.5, 0.5]^3 at grid 20: cells with centres inside
    {
        std::vector<u::Vec3> v;
        std::vector<u::Face> f;
        Box(-0.5f, 0.5f, &v, &f);
        const auto cells = u::voxelize_inside(v, f, 20);
        Expect(cells.size() == 1000, "cube voxels " + std::to_string(cells.size()));
    }
    // voxel skin on a bar along x with two joints: ends follow their joint
    {
        std::vector<u::Vec3> v;
        std::vector<u::Face> f;
        Box(-0.2f, 0.2f, &v, &f, 5.f, 0.f);   // x in [-1, 1]
        std::vector<std::int32_t> weld;
        // prepare_mesh expects the glTF frame; the bar is symmetric enough for the check
        const u::PreparedMesh m = u::prepare_mesh(v, f, &weld);
        std::vector<u::Vec3> joints = {{-0.6f, 0, 0}, {0.6f, 0, 0}};
        std::vector<float> s;
        std::size_t nv = 0;
        std::string err;
        u::VoxelSkinOptions o;
        o.grid = 32;
        Expect(u::voxel_skin(m, joints, o, &s, &nv, &err), "voxel_skin: " + err);
        bool ok = true;
        for (std::size_t i = 0; i < m.vertices.size(); ++i) {
            const int near = m.vertices[i][0] < 0 ? 0 : 1;
            ok = ok && s[i * 2 + near] > 0.5f;
        }
        Expect(ok && nv > 0, "voxel skin follows the nearer joint");
    }
    // GLB round trip with an armature
    {
        std::vector<u::Vec3> v;
        std::vector<u::Face> f;
        Box(-1, 1, &v, &f);
        // minimal GLB: one node, one mesh, positions + indices
        std::vector<std::uint8_t> bin;
        for (const auto& p : v)
            for (float c : p) {
                const auto* b = reinterpret_cast<const std::uint8_t*>(&c);
                bin.insert(bin.end(), b, b + 4);
            }
        for (const auto& t : f)
            for (std::int32_t c : t) {
                const std::uint16_t s = static_cast<std::uint16_t>(c);
                bin.push_back(std::uint8_t(s & 0xFF));
                bin.push_back(std::uint8_t(s >> 8));
            }
        std::string js =
            "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0,\"translation\":[0,1,0]}],"
            "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1}]}],"
            "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],"
            "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":96},{\"buffer\":0,\"byteOffset\":96,\"byteLength\":72}],"
            "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":8,\"type\":\"VEC3\",\"min\":[-1,-1,-1],\"max\":[1,1,1]},"
            "{\"bufferView\":1,\"componentType\":5123,\"count\":36,\"type\":\"SCALAR\"}]}";
        while (js.size() % 4) js.push_back(' ');
        while (bin.size() % 4) bin.push_back(0);
        std::vector<std::uint8_t> glb;
        auto put = [&](std::uint32_t x) {
            for (int k = 0; k < 4; ++k) glb.push_back(std::uint8_t(x >> (8 * k)));
        };
        put(0x46546C67);
        put(2);
        put(std::uint32_t(28 + js.size() + bin.size()));
        put(std::uint32_t(js.size()));
        put(0x4E4F534A);
        glb.insert(glb.end(), js.begin(), js.end());
        put(std::uint32_t(bin.size()));
        put(0x004E4942);
        glb.insert(glb.end(), bin.begin(), bin.end());
        u::GlbMeshes in;
        std::string err;
        Expect(u::read_glb_meshes(glb, &in, &err), "read glb: " + err);
        Expect(in.positions.size() == 8 && in.faces.size() == 12, "glb mesh size");
        Expect(std::abs(in.positions[0][1] - 0.f) < 1e-6f, "node translation applied");
        std::vector<u::RigBone> bones(2);
        bones[0] = {"root", -1, {0, 1, 0}};
        bones[1] = {"tip", 0, {0, 2, 0}};
        std::vector<std::array<std::uint16_t, 4>> jj(8, {0, 1, 0, 0});
        std::vector<std::array<float, 4>> ww(8, {0.5f, 0.5f, 0, 0});
        std::vector<std::uint8_t> out;
        Expect(u::write_rigged_glb(in, bones, jj, ww, &out, &err), "write rigged glb: " + err);
        u::GlbMeshes back;
        Expect(u::read_glb_meshes(out, &back, &err), "re-read rigged glb: " + err);
        Expect(back.positions.size() == 8, "rigged glb keeps the mesh");
        const std::string j2(back.json.begin(), back.json.end());
        Expect(j2.find("JOINTS_0") != std::string::npos && j2.find("WEIGHTS_0") != std::string::npos &&
                   j2.find("inverseBindMatrices") != std::string::npos && j2.find("\"tip\"") != std::string::npos,
               "rigged glb has skin data");
    }
    // rigid head default by skeleton class: on for vroid, off for articulationxl (any object)
    Expect(u::default_rigid_head("vroid"), "rigid head default on for vroid");
    Expect(!u::default_rigid_head("articulationxl"), "rigid head default off for articulationxl");

    std::cout << (failures ? "FAILED" : "OK") << " (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
