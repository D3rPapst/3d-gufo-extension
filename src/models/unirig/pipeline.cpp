// UniRig pipeline (see pipeline.hpp). Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/unirig/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

#include "src/models/unirig/glb_rig.hpp"
#include "src/models/unirig/head_region.hpp"
#include "src/models/unirig/prep.hpp"

namespace gufo::unirig {
namespace {

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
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
    out->seconds_prepare = since(t0);
    if (cancelled()) return false;

    // ---- skeleton: sample, encode, decode, check; again with the next seed while it is implausible
    std::vector<std::string> attempt_warnings;
    auto make = [&](std::uint64_t seed, std::string* err) {
        auto ts = std::chrono::steady_clock::now();
        report("encode", 20);
        Random rng(seed);
        const Samples ar = sample_mix(m, 65536, 8192, rng);
        if (!skel.Encode(ar.points, ar.normals, nullptr, err)) return false;
        out->seconds_encode += since(ts);
        ts = std::chrono::steady_clock::now();
        auto decoder = skel.Decoder(o.cls);
        DecodeOptions d;
        d.cls = o.cls;
        d.greedy = o.greedy;
        d.beams = o.beams;
        d.max_new_tokens = o.max_new_tokens;
        d.seed = seed ^ 0x5DEECE66Dull;
        d.full_hands = o.full_hands;
        d.cancel = o.cancel;
        d.progress = [&](int step, int) { report("tokens", 40 + std::min(step, 600) * 400 / 600); };
        out->tokens.clear();
        out->skeleton = Skeleton();
        if (!decode_tokens(*decoder, d, &out->tokens, err)) return false;
        decoder.reset();
        if (!detokenize(out->tokens, &out->skeleton, err)) {
            if (err) *err = "the skeleton decoder produced an invalid sequence: " + *err;
            return false;
        }
        out->seconds_tokens += since(ts);
        attempt_warnings = out->skeleton.warnings;
        // head joint against the mesh (same normalised frame); moved down on request, before the skin step sees it
        out->head_joint = check_head_joint(out->skeleton, m.vertices);
        if (!out->head_joint.plausible) {
            if (o.fix_head_joint) fix_head_joint(&out->skeleton, m.vertices, &out->head_joint);
            attempt_warnings.push_back(out->head_joint.warning);
        }
        if (o.cancel && o.cancel->load()) {
            if (err) *err = "the job was cancelled";
            return false;
        }
        return true;
    };
    if (!find_plausible_skeleton(o.seed, o.retry_implausible, make, [&] { return check_skeleton(out->skeleton, m.vertices); },
                                 &out->skeleton_search, error))
        return false;
    const std::uint64_t seed = out->skeleton_search.seed_used;
    out->warnings.insert(out->warnings.end(), out->skeleton_search.warnings.begin(), out->skeleton_search.warnings.end());
    out->warnings.insert(out->warnings.end(), attempt_warnings.begin(), attempt_warnings.end());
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
    Random rng2(seed + 1);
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
    out->stray_bones = check_stray_bones(sk, ms.vertices, joints2, o.fix_stray_bones, &rs);
    for (const StrayBone& s : out->stray_bones) out->warnings.push_back(s.warning);
    if (o.rigid_head) {
        out->rigid_head = apply_rigid_head(sk, ms.vertices, ms.faces, joints2, o.rigid_head_mode, HeadRegionOptions(), &rs);
        out->warnings.insert(out->warnings.end(), out->rigid_head.warnings.begin(), out->rigid_head.warnings.end());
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
