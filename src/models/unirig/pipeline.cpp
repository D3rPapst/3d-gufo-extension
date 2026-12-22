// UniRig pipeline (see pipeline.hpp). Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/unirig/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

#include "src/models/unirig/glb_rig.hpp"
#include "src/models/unirig/prep.hpp"

namespace gufo::unirig {
namespace {

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// Head joint: "J_Bip_C_Head" (vroid), else the highest leaf whose parent has one child, at depth >= 3, and
// which is above every other joint. -1 when nothing fits (e.g. a non-humanoid object).
int find_head(const Skeleton& sk) {
    const int J = static_cast<int>(sk.joints.size());
    for (int j = 0; j < J; ++j)
        if (sk.names[j] == "J_Bip_C_Head") return j;
    std::vector<int> nchild(J, 0);
    for (int j = 0; j < J; ++j)
        if (sk.parents[j] >= 0) ++nchild[sk.parents[j]];
    int best = -1;
    for (int j = 0; j < J; ++j) {
        if (nchild[j] != 0 || sk.parents[j] < 0 || nchild[sk.parents[j]] != 1) continue;
        int depth = 0;
        for (int p = j; p >= 0; p = sk.parents[p]) ++depth;
        if (depth < 3) continue;
        if (best < 0 || sk.joints[j][2] > sk.joints[best][2]) best = j;
    }
    if (best < 0) return -1;
    for (int j = 0; j < J; ++j)
        if (j != best && sk.joints[j][2] >= sk.joints[best][2]) return -1;
    return best;
}

// Rigid head on the reskinned weights rs [V x J] (vertices and joints in the same frame, Z up):
// a vertex becomes 100 % head when its strongest bone is the head or one of its ancestors and it lies above
// the head joint, or when its strongest bone is the head and it lies above the neck joint. Returns the count.
std::size_t rigid_head(const Skeleton& sk, const std::vector<Vec3>& verts, const std::vector<Vec3>& joints,
                       std::vector<float>* rs) {
    const int head = find_head(sk);
    if (head < 0) return 0;
    const int J = static_cast<int>(sk.joints.size());
    std::vector<char> chain(J, 0);
    for (int p = head; p >= 0; p = sk.parents[p]) chain[p] = 1;
    const int neck = sk.parents[head];
    const float zh = joints[head][2], zn = joints[neck][2];
    std::size_t n = 0;
    for (std::size_t v = 0; v < verts.size(); ++v) {
        float* row = rs->data() + v * J;
        const int top = static_cast<int>(std::max_element(row, row + J) - row);
        const float z = verts[v][2];
        if (!((chain[top] && z >= zh) || (top == head && z >= zn))) continue;
        std::fill(row, row + J, 0.f);
        row[head] = 1.f;
        ++n;
    }
    return n;
}

}  // namespace

bool rig_glb(SkeletonNet& skel, SkinNet& skin_net, std::span<const std::uint8_t> glb, const RigOptions& o,
             RigResult* out, std::string* error) {
    auto report = [&](const char* phase, int permille) {
        if (o.progress) o.progress(phase, permille, 1000);
    };
    auto cancelled = [&] {
        if (o.cancel && o.cancel->load()) {
            if (error) *error = "the job was cancelled";
            return true;
        }
        return false;
    };
    auto t0 = std::chrono::steady_clock::now();
    report("prepare", 0);
    GlbMeshes in;
    if (!read_glb_meshes(glb, &in, error)) return false;
    out->warnings = in.warnings;
    std::vector<std::int32_t> weld;
    const PreparedMesh m = prepare_mesh(in.positions, in.faces, &weld);
    out->vertices = in.positions.size();
    out->faces = in.faces.size();
    out->welded_vertices = m.vertices.size();
    Random rng(o.seed);
    const Samples ar = sample_mix(m, 65536, 8192, rng);
    out->seconds_prepare = since(t0);
    if (cancelled()) return false;

    // ---- skeleton
    t0 = std::chrono::steady_clock::now();
    report("encode", 20);
    if (!skel.Encode(ar.points, ar.normals, nullptr, error)) return false;
    out->seconds_encode = since(t0);
    t0 = std::chrono::steady_clock::now();
    auto decoder = skel.Decoder(o.cls);
    DecodeOptions d;
    d.cls = o.cls;
    d.greedy = o.greedy;
    d.beams = o.beams;
    d.max_new_tokens = o.max_new_tokens;
    d.seed = o.seed ^ 0x5DEECE66Dull;
    d.full_hands = o.full_hands;
    d.cancel = o.cancel;
    d.progress = [&](int step, int) { report("tokens", 40 + std::min(step, 600) * 400 / 600); };
    if (!decode_tokens(*decoder, d, &out->tokens, error)) return false;
    decoder.reset();
    if (!detokenize(out->tokens, &out->skeleton, error)) {
        if (error) *error = "the skeleton decoder produced an invalid sequence: " + *error;
        return false;
    }
    out->seconds_tokens = since(t0);
    out->warnings.insert(out->warnings.end(), out->skeleton.warnings.begin(), out->skeleton.warnings.end());
    const Skeleton& sk = out->skeleton;
    const int J = static_cast<int>(sk.joints.size());
    if (cancelled()) return false;

    // ---- voxel skin prior (mesh-normalised frame: m.vertices, joints as predicted)
    t0 = std::chrono::steady_clock::now();
    report("voxel", 450);
    std::vector<Vec3> joints(J);
    for (int j = 0; j < J; ++j) joints[j] = sk.joints[j];
    VoxelSkinOptions vo;
    vo.cancel = o.cancel;
    std::vector<float> vskin;
    if (!voxel_skin(m, joints, vo, &vskin, &out->voxels, error)) return false;
    out->seconds_voxel = since(t0);

    // ---- skin transform: AugmentAffine over vertices and joints (identity unless a joint leaves the box)
    t0 = std::chrono::steady_clock::now();
    report("skin", 600);
    double lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
        lo[a] = 1e300;
        hi[a] = -1e300;
    }
    for (const auto& v : m.vertices)
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], double(v[a]));
            hi[a] = std::max(hi[a], double(v[a]));
        }
    for (const auto& v : joints)
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], double(v[a]));
            hi[a] = std::max(hi[a], double(v[a]));
        }
    double ext = 0, c2[3];
    for (int a = 0; a < 3; ++a) {
        c2[a] = (lo[a] + hi[a]) / 2;
        ext = std::max(ext, hi[a] - lo[a]);
    }
    const double s2 = ext > 0 ? ext / 2 : 1;
    PreparedMesh ms = m;
    for (auto& v : ms.vertices)
        for (int a = 0; a < 3; ++a) v[a] = static_cast<float>((v[a] - c2[a]) / s2);
    std::vector<Vec3> joints2 = joints;
    for (auto& v : joints2)
        for (int a = 0; a < 3; ++a) v[a] = static_cast<float>((v[a] - c2[a]) / s2);
    Random rng2(o.seed + 1);
    const Samples ss = sample_mix(ms, 32768, 8192, rng2, vskin, J);
    std::vector<float> pred;
    if (!skin_net.Predict(ss.points, ss.normals, ss.groups, joints2, &pred, nullptr, error)) return false;
    // voxel mask: skin_mask[:, parent] += skin_mask[:, child] (children in ascending order), ^ voxel_mask(3)
    const std::size_t N = ss.points.size();
    std::vector<float> mask = ss.groups;
    for (int i = 0; i < J; ++i)
        if (sk.parents[i] >= 0)
            for (std::size_t v = 0; v < N; ++v) mask[v * J + sk.parents[i]] += mask[v * J + i];
    for (std::size_t v = 0; v < N; ++v) {
        double sum = 0;
        for (int j = 0; j < J; ++j) {
            const double mk = mask[v * J + j];
            const double x = pred[v * J + j] * mk * mk * mk;
            pred[v * J + j] = static_cast<float>(x);
            sum += x;
        }
        for (int j = 0; j < J; ++j) pred[v * J + j] = sum > 0 ? static_cast<float>(pred[v * J + j] / sum) : 1.f / J;
    }
    out->seconds_skin = since(t0);
    if (cancelled()) return false;

    // ---- reskin onto the welded vertices, top 4
    t0 = std::chrono::steady_clock::now();
    report("reskin", 900);
    std::vector<float> rs = reskin(ss.points, pred, ms, sk.parents, J);
    if (o.rigid_head) {
        const std::size_t n = rigid_head(sk, ms.vertices, joints2, &rs);
        out->warnings.push_back(n ? "rigid head: " + std::to_string(n) + " vertices set to the head bone"
                                  : "rigid head: no head joint found, weights unchanged");
    }
    out->seconds_reskin = since(t0);
    t0 = std::chrono::steady_clock::now();
    report("export", 970);
    const std::size_t V = ms.vertices.size();
    std::vector<std::array<std::uint16_t, 4>> wj(V);
    std::vector<std::array<float, 4>> ww(V);
    std::vector<int> idx(J);
    for (std::size_t v = 0; v < V; ++v) {
        std::iota(idx.begin(), idx.end(), 0);
        const float* row = rs.data() + v * J;
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return row[a] > row[b]; });
        double sum = 0;
        for (int k = 0; k < 4 && k < J; ++k) sum += row[idx[k]];
        for (int k = 0; k < 4; ++k) {
            if (k < J && sum > 0) {
                wj[v][k] = static_cast<std::uint16_t>(idx[k]);
                ww[v][k] = static_cast<float>(row[idx[k]] / sum);
            } else {
                wj[v][k] = 0;
                ww[v][k] = k == 0 && sum <= 0 ? 1.f : 0.f;
            }
        }
    }
    std::vector<std::array<std::uint16_t, 4>> pj(in.positions.size());
    std::vector<std::array<float, 4>> pw(in.positions.size());
    for (std::size_t i = 0; i < in.positions.size(); ++i) {
        pj[i] = wj[weld[i]];
        pw[i] = ww[weld[i]];
    }
    // joints back: normalised Blender frame -> Blender world -> glTF (x, z, -y)
    std::vector<RigBone> bones(J);
    for (int j = 0; j < J; ++j) {
        double b[3];
        for (int a = 0; a < 3; ++a) b[a] = double(sk.joints[j][a]) * m.scale + m.center[a];
        bones[j].head = {b[0], b[2], -b[1]};
        bones[j].parent = sk.parents[j];
        bones[j].name = sk.names[j];
    }
    if (!write_rigged_glb(in, bones, pj, pw, &out->glb, error)) return false;
    out->seconds_export = since(t0);
    report("export", 1000);
    return true;
}

}  // namespace gufo::unirig
