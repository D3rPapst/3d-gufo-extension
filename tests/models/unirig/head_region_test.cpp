// CPU tests of the rigid head region (src/models/unirig/head_region.hpp) on synthetic figures: a lathe surface
// with a sphere head, a thin neck, a torso and a "beard" lobe that reaches from the face over the neck onto the
// chest (one welded surface, a groove where the lobe meets the torso). Mode "connected" must take the lobe with
// the head and leave the torso alone, also with a groove across the face or a chest joint that sits too high;
// mode "height" cuts the lobe at the head joint; without a clean cut, or with a cut through the head,
// "connected" falls back to "height".
// With two arguments the test is a tool: <dump> <out> reads a mesh with weights and a skeleton (int32 V, F, J,
// head; float verts[V*3] Z up; int32 faces[F*3]; int32 parents[J]; float joints[J*3]; float weights[V*J];
// optional int32 torso_joint[J]; optional float front[3]) and writes the head share (float[V]) of mode "connected", for checks against
// real figures.
// Written with AI assistance (Claude Code), 2026-12-23.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/unirig/head_region.hpp"

namespace u = gufo::unirig;

namespace {
int failures = 0;
const u::Vec3 kFront = {1, 0, 0};   // the figures face +x: the lobe is there
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

constexpr double kPi = 3.14159265358979323846;
enum class Shape { kBeard, kNoBeard, kColumn, kMouthGroove, kShortBeard };
// kMouthGroove: the bearded figure with a deep groove across the whole lobe just below the head joint (between
// moustache and chin beard). kShortBeard: the lobe ends in front of the neck (z = 0.22), above the torso.

// Radius of the lathe surface at height z and angle phi (front = phi 0).
double Radius(double z, double phi, Shape shape) {
    if (shape == Shape::kColumn) return 0.3;
    double r = 0.15;                                   // neck
    if (z < 0.0) r = 0.35;                             // torso
    else if (z < 0.1) {                                // shoulders
        const double s = z / 0.1;
        r = 0.35 + (0.15 - 0.35) * s * s * (3 - 2 * s);
    }
    const double d = 0.42 * 0.42 - (z - 0.58) * (z - 0.58);   // head: sphere of radius 0.42 around z = 0.58
    if (d > 0) r = std::max(r, std::sqrt(d));
    if (shape == Shape::kBeard || shape == Shape::kMouthGroove || shape == Shape::kShortBeard) {
        const double a = std::fabs(std::remainder(phi, 2 * kPi));
        const double groove = 0.05, bottom = shape == Shape::kShortBeard ? 0.22 : -0.15;
        if (a < 0.8 && z >= bottom && z <= 0.45) {
            r = std::max(r, 0.42);                                                                    // the lobe
            if (shape == Shape::kMouthGroove && z >= 0.37 && z <= 0.43) r = 0.34;
        } else if (a < 0.8 + groove / 0.35 && z >= bottom - groove && z < 0.1) {
            r = std::min(r, 0.27);                                                                    // groove on the torso
        }
    }
    return r;
}

struct Figure {
    std::vector<u::Vec3> v;
    std::vector<u::Face> f;
};

Figure MakeFigure(Shape shape, int nz = 121, int nphi = 96) {
    Figure m;
    m.v.push_back({0, 0, -1});
    const int rings = nz - 2;
    for (int i = 0; i < rings; ++i) {
        const double z = -1 + 2.0 * (i + 1) / (nz - 1);
        double cap = 1;
        if (z < -0.92) {
            const double s = (z + 1) / 0.08 - 1;
            cap = std::sqrt(std::max(1 - s * s, 0.0));
        }
        for (int k = 0; k < nphi; ++k) {
            const double phi = 2 * kPi * k / nphi, r = Radius(z, phi, shape) * cap;
            m.v.push_back({float(r * std::cos(phi)), float(r * std::sin(phi)), float(z)});
        }
    }
    m.v.push_back({0, 0, 1});
    const int top = static_cast<int>(m.v.size()) - 1;
    for (int k = 0; k < nphi; ++k) {
        const int k2 = (k + 1) % nphi;
        m.f.push_back({0, 1 + k2, 1 + k});
        m.f.push_back({top, 1 + (rings - 1) * nphi + k, 1 + (rings - 1) * nphi + k2});
        for (int i = 0; i + 1 < rings; ++i) {
            const int a = 1 + i * nphi + k, b = 1 + i * nphi + k2, c = 1 + (i + 1) * nphi + k, d = 1 + (i + 1) * nphi + k2;
            m.f.push_back({a, b, d});
            m.f.push_back({a, d, c});
        }
    }
    return m;
}

// A chain hips - spine - chest - upper chest - neck - head on the axis at the heights jz.
u::Skeleton MakeSkeleton(const std::vector<float>& jz, bool vroid_names = true) {
    static const char* names[] = {"J_Bip_C_Hips", "J_Bip_C_Spine", "J_Bip_C_Chest", "J_Bip_C_UpperChest", "J_Bip_C_Neck", "J_Bip_C_Head"};
    u::Skeleton sk;
    for (std::size_t j = 0; j < jz.size(); ++j) {
        sk.joints.push_back({0, 0, jz[j]});
        sk.tails.push_back({0, 0, jz[j] + 0.1f});
        sk.parents.push_back(static_cast<int>(j) - 1);
        sk.names.push_back(vroid_names && jz.size() == 6 ? names[j] : "bone_" + std::to_string(j));
    }
    return sk;
}

double Angle(const u::Vec3& p) { return std::fabs(std::atan2(double(p[1]), double(p[0]))); }
double Rxy(const u::Vec3& p) { return std::hypot(double(p[0]), double(p[1])); }
bool InLobe(const u::Vec3& p, float bottom = -0.14f, float top = 0.44f) {
    return Rxy(p) > 0.41 && p[2] <= top && p[2] >= bottom && Angle(p) < 0.7;
}

// Raw weights as a network might give them: one-hot on the joint below the vertex, the lobe on the upper chest.
std::vector<float> MakeWeights(const Figure& m, const std::vector<float>& jz, bool lobe_on_chest, float lobe_bottom = -0.15f) {
    const int J = static_cast<int>(jz.size());
    std::vector<float> rs(m.v.size() * J, 0.f);
    for (std::size_t i = 0; i < m.v.size(); ++i) {
        int j = 0;
        for (int k = 0; k < J; ++k)
            if (jz[k] <= m.v[i][2]) j = k;
        if (lobe_on_chest && Rxy(m.v[i]) > 0.4 && m.v[i][2] >= lobe_bottom && m.v[i][2] <= 0.45f) j = 3;
        rs[i * J + j] = 1.f;
    }
    return rs;
}

float HeadShare(const std::vector<float>& rs, std::size_t v, int J, int head) { return rs[v * J + head]; }

int Tool(const char* in_path, const char* out_path) {
    std::ifstream in(in_path, std::ios::binary);
    std::int32_t h[4];
    if (!in.read(reinterpret_cast<char*>(h), sizeof h)) {
        std::cerr << "cannot read " << in_path << '\n';
        return 2;
    }
    const std::size_t V = h[0], F = h[1], J = h[2];
    std::vector<u::Vec3> v(V), joints(J);
    std::vector<u::Face> f(F);
    std::vector<std::int32_t> parents32(J);
    std::vector<float> rs(V * J);
    in.read(reinterpret_cast<char*>(v.data()), V * sizeof(u::Vec3));
    in.read(reinterpret_cast<char*>(f.data()), F * sizeof(u::Face));
    in.read(reinterpret_cast<char*>(parents32.data()), J * sizeof(std::int32_t));
    in.read(reinterpret_cast<char*>(joints.data()), J * sizeof(u::Vec3));
    if (!in.read(reinterpret_cast<char*>(rs.data()), V * J * sizeof(float))) {
        std::cerr << "short file " << in_path << '\n';
        return 2;
    }
    std::vector<std::int32_t> mask32(J);
    std::vector<char> mask;
    if (in.read(reinterpret_cast<char*>(mask32.data()), J * sizeof(std::int32_t))) mask.assign(mask32.begin(), mask32.end());
    u::Vec3 front = {0, 0, 0};
    const bool has_front = static_cast<bool>(in.read(reinterpret_cast<char*>(front.data()), sizeof front));
    const std::vector<int> parents(parents32.begin(), parents32.end());
    std::vector<float> share;
    u::HeadRegionStats st;
    std::string why;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = u::connected_head_share(v, f, rs, parents, joints, h[3], u::HeadRegionOptions(), &share, &st, &why,
                                            mask.empty() ? nullptr : &mask, has_front ? &front : nullptr);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("connected: %s head_vertices %zu transition_vertices %zu cut_length %.4f face_cut %.3f torso_height %.3f seed_head %zu "
                "seed_torso %zu solved %zu iterations %d seconds %.2f %s\n",
                ok ? "ok" : "no clean cut", st.head_vertices, st.transition_vertices, st.cut_length, st.face_cut, st.torso_height,
                st.seed_head, st.seed_torso, st.solved, st.iterations, seconds, why.c_str());
    std::vector<char> is_head;
    std::vector<float> rs2 = rs;
    const std::size_t n = u::rigid_head_height(parents, v, joints, h[3], &rs2, &is_head);
    std::printf("height: head_vertices %zu cut_length %.4f\n", n, u::border_length(v, f, is_head));
    if (!ok) return 1;
    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(share.data()), share.size() * sizeof(float));
    return out ? 0 : 2;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3) return Tool(argv[1], argv[2]);
    const std::vector<float> jz = {-0.8f, -0.5f, -0.2f, 0.0f, 0.2f, 0.45f};
    const int J = 6, head = 5;
    const u::HeadRegionOptions opt;

    // ---- the bearded figure, mode "connected": the lobe belongs to the head, the torso stays
    {
        const Figure m = MakeFigure(Shape::kBeard);
        const u::Skeleton sk = MakeSkeleton(jz);
        Expect(u::find_head(sk) == head, "head joint by name");
        std::vector<float> rs = MakeWeights(m, jz, true);
        std::vector<float> share;
        u::HeadRegionStats st;
        std::string why;
        const bool ok = u::connected_head_share(m.v, m.f, rs, sk.parents, sk.joints, head, opt, &share, &st, &why);
        Expect(ok, "beard: a clean cut is found (" + why + ")");
        if (ok) {
            std::size_t lobe = 0, skull = 0, seeds = 0;
            float lobe_min = 1, torso_max = 0, chest_max = 0, skull_min = 1;
            for (std::size_t i = 0; i < m.v.size(); ++i) {
                const u::Vec3& p = m.v[i];
                if (InLobe(p)) {
                    ++lobe;
                    lobe_min = std::min(lobe_min, share[i]);
                }
                if (p[2] >= 0.45f) {
                    ++skull;
                    skull_min = std::min(skull_min, share[i]);
                }
                if (p[2] < -0.05f && !(Angle(p) < 1.0 && p[2] > -0.21f)) torso_max = std::max(torso_max, share[i]);
                if (p[2] < -0.21f && Angle(p) < 0.7) chest_max = std::max(chest_max, share[i]);
                if (p[2] >= 0.45f || p[2] < -0.2f) ++seeds;
                Expect(share[i] >= 0.f && share[i] <= 1.f, "beard: share in 0..1");
            }
            Expect(lobe > 500, "beard: the test figure has a lobe (" + std::to_string(lobe) + " vertices)");
            Expect(lobe_min >= 0.85f, "beard: the whole lobe follows the head (smallest share " + std::to_string(lobe_min) + ")");
            Expect(skull_min >= 0.999f, "beard: the skull follows the head");
            Expect(torso_max <= 0.05f, "beard: the torso beside and behind the lobe stays (largest share " + std::to_string(torso_max) + ")");
            Expect(chest_max <= 0.05f, "beard: the chest under the lobe stays (largest share " + std::to_string(chest_max) + ")");
            Expect(st.seed_head == skull && st.seed_head + st.seed_torso + st.solved == seeds + st.solved &&
                       st.seed_head + st.seed_torso + st.solved == m.v.size(),
                   "beard: seeds are the skull above the head joint and the torso below the chest joint");
            Expect(st.head_vertices >= skull + lobe && st.head_vertices < m.v.size() / 2 + lobe, "beard: head vertex count");
            Expect(st.cut_length > 1.0 && st.cut_length < 6.0, "beard: cut length " + std::to_string(st.cut_length));
            Expect(st.transition_vertices > 0 && st.transition_vertices < st.head_vertices / 4, "beard: narrow transition");
            // a soft seam: no edge jumps from 0 to 1
            float jump = 0;
            for (const u::Face& t : m.f)
                for (int e = 0; e < 3; ++e) jump = std::max(jump, std::fabs(share[t[e]] - share[t[(e + 1) % 3]]));
            Expect(jump < 0.7f, "beard: soft seam (largest step along an edge " + std::to_string(jump) + ")");

            // weights: head share t, the rest keeps its joint
            u::apply_head_share(sk.parents, head, share, &rs);
            double worst_sum = 0, worst_share = 0;
            for (std::size_t i = 0; i < m.v.size(); ++i) {
                double sum = 0;
                for (int j = 0; j < J; ++j) sum += rs[i * J + j];
                worst_sum = std::max(worst_sum, std::fabs(sum - 1));
                worst_share = std::max(worst_share, std::fabs(double(HeadShare(rs, i, J, head)) - share[i]));
            }
            Expect(worst_sum < 1e-5 && worst_share < 1e-5, "beard: rows sum to 1 and the head weight is the share");
        }

        // the whole step: report, and the difference to "height"
        std::vector<float> a = MakeWeights(m, jz, true), b = a;
        const u::RigidHeadReport rc = u::apply_rigid_head(sk, m.v, m.f, sk.joints, "connected", opt, &a);
        const u::RigidHeadReport rh = u::apply_rigid_head(sk, m.v, m.f, sk.joints, "height", opt, &b);
        Expect(rc.requested == "connected" && rc.used == "connected" && rc.head == head && rc.warnings.size() == 1 &&
                   rc.warnings[0].find("rigid head (connected): ") == 0,
               "report of mode connected");
        Expect(rh.requested == "height" && rh.used == "height" && rh.warnings.size() == 1 &&
                   rh.warnings[0] == "rigid head: " + std::to_string(rh.stats.head_vertices) + " vertices set to the head bone",
               "report of mode height");
        std::size_t lobe_height = 0, lobe_connected = 0, lobe = 0;
        for (std::size_t i = 0; i < m.v.size(); ++i)
            if (InLobe(m.v[i])) {
                ++lobe;
                lobe_height += HeadShare(b, i, J, head) > 0.5f;
                lobe_connected += HeadShare(a, i, J, head) > 0.5f;
            }
        Expect(lobe_height == 0, "height: the lobe below the head joint is cut off (" + std::to_string(lobe_height) + " of " +
                                     std::to_string(lobe) + " follow the head)");
        Expect(lobe_connected == lobe, "connected: the whole lobe follows the head");
        Expect(rc.stats.head_vertices > rh.stats.head_vertices && rh.stats.cut_length > 2.0 && rh.stats.cut_length < 3.0,
               "connected has more head vertices than height; the border of height is the circle at the head joint");
        // unknown mode strings behave like "height"
        std::vector<float> c = MakeWeights(m, jz, true);
        Expect(u::apply_rigid_head(sk, m.v, m.f, sk.joints, "", opt, &c).used == "height" && c == b, "empty mode is height");
    }

    // ---- a groove inside the face is never the cut: deep groove across the whole lobe just below the head joint
    {
        const Figure m = MakeFigure(Shape::kMouthGroove);
        const u::Skeleton sk = MakeSkeleton(jz);
        const std::vector<float> rs = MakeWeights(m, jz, true);
        std::vector<float> share;
        u::HeadRegionStats st;
        std::string why;
        const bool ok = u::connected_head_share(m.v, m.f, rs, sk.parents, sk.joints, head, opt, &share, &st, &why);
        Expect(ok, "mouth groove: a clean cut is found (" + why + ")");
        if (ok) {
            std::size_t below = 0, groove = 0;
            float below_min = 1, groove_min = 1, torso_max = 0;
            for (std::size_t i = 0; i < m.v.size(); ++i) {
                const u::Vec3& p = m.v[i];
                if (InLobe(p, -0.14f, 0.35f)) {
                    ++below;
                    below_min = std::min(below_min, share[i]);
                }
                if (Angle(p) < 0.7 && p[2] >= 0.37f && p[2] <= 0.43f) {
                    ++groove;
                    groove_min = std::min(groove_min, share[i]);
                }
                if (p[2] < -0.21f) torso_max = std::max(torso_max, share[i]);
            }
            Expect(below > 400 && groove > 50, "mouth groove: the figure has the groove and a lobe below it");
            Expect(below_min >= 0.85f, "mouth groove: the lobe below the groove follows the head (smallest share " + std::to_string(below_min) + ")");
            Expect(groove_min >= 0.95f, "mouth groove: the groove itself follows the head (smallest share " + std::to_string(groove_min) + ")");
            Expect(torso_max <= 0.05f && st.face_cut == 0.0, "mouth groove: the cut stays at the neck, none of it on the head");
        }
    }

    // ---- a chest joint that sits too high does not claim the beard: short lobe in front of the neck, chest joint
    // above its lower end. The torso seed by height starts half a skull height below the head joint at the earliest.
    {
        const Figure m = MakeFigure(Shape::kShortBeard);
        const std::vector<float> high = {-0.8f, -0.5f, 0.36f, 0.38f, 0.40f, 0.45f};
        const u::Skeleton sk = MakeSkeleton(high);
        const std::vector<float> rs = MakeWeights(m, high, true, 0.22f);
        std::vector<float> share;
        u::HeadRegionStats st;
        std::string why;
        const bool ok = u::connected_head_share(m.v, m.f, rs, sk.parents, sk.joints, head, opt, &share, &st, &why);
        Expect(ok, "high chest joint: a clean cut is found (" + why + ")");
        if (ok) {
            std::size_t lobe = 0;
            float lobe_min = 1;
            for (std::size_t i = 0; i < m.v.size(); ++i)
                if (InLobe(m.v[i], 0.23f)) {
                    ++lobe;
                    lobe_min = std::min(lobe_min, share[i]);
                }
            Expect(lobe > 200 && lobe_min >= 0.85f, "high chest joint: the lobe follows the head (smallest share " + std::to_string(lobe_min) + ")");
            Expect(std::fabs(st.torso_height - 0.175) < 1e-3, "high chest joint: torso seed below 0.175, not below the chest joint at 0.36");
        }
        // without the limit (torso_drop far negative = the chest joint alone decides) the same figure is cut through
        // the lobe, and the self-check refuses that cut
        u::HeadRegionOptions old = opt;
        old.torso_drop = -100;
        Expect(!u::connected_head_share(m.v, m.f, rs, sk.parents, sk.joints, head, old, &share, &st, &why, nullptr, &kFront) &&
                   why.find("the cut runs through the face: ") == 0 && st.face_cut > 0.5,
               "high chest joint without the limit: the cut through the lobe is refused (" + why + ")");
    }

    // ---- wrong torso seed inside the beard: the cut would run across the lobe at the head joint -> refused
    {
        const Figure m = MakeFigure(Shape::kBeard);
        const u::Skeleton sk = MakeSkeleton(jz);
        std::vector<float> rs = MakeWeights(m, jz, true);
        for (std::size_t i = 0; i < m.v.size(); ++i)
            if (Rxy(m.v[i]) > 0.4 && m.v[i][2] < 0.35f && m.v[i][2] >= -0.15f) {   // lower lobe: strongest bone = hips
                std::fill(rs.begin() + i * J, rs.begin() + (i + 1) * J, 0.f);
                rs[i * J + 0] = 1.f;
            }
        std::vector<float> share, ref = rs;
        u::HeadRegionStats st;
        std::string why;
        Expect(!u::connected_head_share(m.v, m.f, rs, sk.parents, sk.joints, head, opt, &share, &st, &why, nullptr, &kFront) &&
                   why.find("the cut runs through the face: ") == 0 && st.face_cut > 0.5,
               "wrong torso seed in the lobe: the cut through the head is refused (" + why + ")");
        // the whole step takes the front from the feet: foot -> toe base points to +x
        u::Skeleton skf = sk;
        for (const char* nm : {"J_Bip_L_Foot", "J_Bip_L_ToeBase"}) {
            skf.joints.push_back({std::string(nm) == "J_Bip_L_ToeBase" ? 0.3f : 0.1f, 0.1f, -0.95f});
            skf.tails.push_back(skf.joints.back());
            skf.parents.push_back(std::string(nm) == "J_Bip_L_ToeBase" ? static_cast<int>(skf.joints.size()) - 2 : 0);
            skf.names.push_back(nm);
        }
        std::vector<float> rsf(m.v.size() * skf.joints.size(), 0.f), reff;
        for (std::size_t i = 0; i < m.v.size(); ++i) std::copy(rs.begin() + i * J, rs.begin() + (i + 1) * J, rsf.begin() + i * skf.joints.size());
        reff = rsf;
        const u::RigidHeadReport r = u::apply_rigid_head(skf, m.v, m.f, skf.joints, "connected", opt, &rsf);
        u::rigid_head_height(skf.parents, m.v, skf.joints, head, &reff);
        Expect(rsf == reff, "wrong torso seed in the lobe: the fallback gives the weights of mode height");
        // without feet there is no front and the face is not judged: the cut through the lobe passes
        Expect(u::apply_rigid_head(sk, m.v, m.f, sk.joints, "connected", opt, &rs).used == "connected", "no front direction: the face check is skipped");
        rs = ref;
        u::rigid_head_height(sk.parents, m.v, sk.joints, head, &ref);
        Expect(r.used == "height" && r.warnings.size() == 2 &&
                   r.warnings[0].find("found no clean cut (the cut runs through the face") != std::string::npos,
               "wrong torso seed in the lobe: fallback to height with a warning");
        // the same vertices on a spring bone (a joint outside torso_joint) seed nothing: the lobe follows the head
        std::vector<char> named(J, 1);
        named[0] = 0;
        std::vector<float> rs2 = MakeWeights(m, jz, true);
        for (std::size_t i = 0; i < m.v.size(); ++i)
            if (Rxy(m.v[i]) > 0.4 && m.v[i][2] < 0.35f && m.v[i][2] >= -0.15f) {
                std::fill(rs2.begin() + i * J, rs2.begin() + (i + 1) * J, 0.f);
                rs2[i * J + 0] = 1.f;
            }
        const bool ok = u::connected_head_share(m.v, m.f, rs2, sk.parents, sk.joints, head, opt, &share, &st, &why, &named);
        float lobe_min = 1;
        if (ok)
            for (std::size_t i = 0; i < m.v.size(); ++i)
                if (InLobe(m.v[i])) lobe_min = std::min(lobe_min, share[i]);
        Expect(ok && lobe_min >= 0.85f, "joints outside torso_joint do not seed the torso (" + why + ")");
    }

    // ---- the face check looks only at the front: the same wrong seed at the BACK of the head (as hair that lies
    // on the back would give a border as far out as the head) is not refused when the front is +x
    {
        const Figure m = MakeFigure(Shape::kBeard);
        const u::Skeleton sk = MakeSkeleton(jz);
        std::vector<float> rs = MakeWeights(m, jz, true);
        for (std::size_t i = 0; i < m.v.size(); ++i)
            if (Rxy(m.v[i]) > 0.4 && m.v[i][2] < 0.35f && m.v[i][2] >= -0.15f) {
                std::fill(rs.begin() + i * J, rs.begin() + (i + 1) * J, 0.f);
                rs[i * J + 0] = 1.f;
            }
        const u::Vec3 back = {-1, 0, 0};
        std::vector<float> share;
        u::HeadRegionStats st;
        std::string why;
        Expect(u::connected_head_share(m.v, m.f, rs, sk.parents, sk.joints, head, opt, &share, &st, &why, nullptr, &back) && st.face_cut == 0.0,
               "a border on the head away from the front is not judged (" + why + ")");
    }

    // ---- no beard: head and neck against the torso
    {
        const Figure m = MakeFigure(Shape::kNoBeard);
        const u::Skeleton sk = MakeSkeleton(jz);
        const std::vector<float> rs = MakeWeights(m, jz, false);
        std::vector<float> share;
        u::HeadRegionStats st;
        std::string why;
        const bool ok = u::connected_head_share(m.v, m.f, rs, sk.parents, sk.joints, head, opt, &share, &st, &why);
        Expect(ok, "no beard: a clean cut is found (" + why + ")");
        if (ok) {
            float torso_max = 0, head_min = 1;
            for (std::size_t i = 0; i < m.v.size(); ++i) {
                if (m.v[i][2] < -0.02f) torso_max = std::max(torso_max, share[i]);
                if (m.v[i][2] > 0.25f) head_min = std::min(head_min, share[i]);
            }
            Expect(torso_max <= 0.05f && head_min >= 0.95f, "no beard: torso " + std::to_string(torso_max) + ", head " + std::to_string(head_min));
        }
    }

    // ---- loose parts keep one value: above the neck joint with the head, below with the torso
    {
        Figure m = MakeFigure(Shape::kNoBeard);
        const std::size_t base = m.v.size();
        auto add_tetra = [&](float x, float z) {
            const std::int32_t b = static_cast<std::int32_t>(m.v.size());
            m.v.push_back({x, 0.6f, z});
            m.v.push_back({x + 0.03f, 0.6f, z});
            m.v.push_back({x, 0.63f, z});
            m.v.push_back({x, 0.6f, z + 0.03f});
            m.f.push_back({b, b + 2, b + 1});
            m.f.push_back({b, b + 1, b + 3});
            m.f.push_back({b, b + 3, b + 2});
            m.f.push_back({b + 1, b + 2, b + 3});
        };
        add_tetra(0.0f, 0.30f);    // beside the face, below the head joint, above the neck joint
        add_tetra(0.2f, -0.10f);   // beside the chest, above the chest joint
        const u::Skeleton sk = MakeSkeleton(jz);
        const std::vector<float> rs = MakeWeights(m, jz, false);
        std::vector<float> share;
        std::string why;
        const bool ok = u::connected_head_share(m.v, m.f, rs, sk.parents, sk.joints, head, opt, &share, nullptr, &why);
        Expect(ok, "loose parts: a clean cut is found (" + why + ")");
        if (ok) {
            bool up = true, down = true;
            for (int k = 0; k < 4; ++k) {
                up = up && share[base + k] == 1.f;
                down = down && share[base + 4 + k] == 0.f;
            }
            Expect(up, "loose part above the neck joint follows the head as a whole");
            Expect(down, "loose part below the neck joint stays as a whole");
        }
    }

    // ---- no clean cut -> "height"
    {
        // a) nothing seeds the torso: a short skeleton, every joint is near the head, the mesh ends above the root
        const Figure m = MakeFigure(Shape::kBeard);
        const std::vector<float> jz3 = {-2.0f, 0.2f, 0.45f};
        const u::Skeleton sk = MakeSkeleton(jz3, false);
        Expect(u::find_head(sk) == 2, "head joint by shape (highest leaf of a chain)");
        std::vector<float> rs = MakeWeights(m, jz3, false), ref = rs;
        std::vector<float> share;
        std::string why;
        Expect(!u::connected_head_share(m.v, m.f, rs, sk.parents, sk.joints, 2, opt, &share, nullptr, &why) &&
                   why.find("no torso seed") == 0,
               "no torso seed is reported (" + why + ")");
        const u::RigidHeadReport r = u::apply_rigid_head(sk, m.v, m.f, sk.joints, "connected", opt, &rs);
        const std::size_t n = u::rigid_head_height(sk.parents, m.v, sk.joints, 2, &ref);
        Expect(r.requested == "connected" && r.used == "height" && r.warnings.size() == 2 &&
                   r.warnings[0].find("found no clean cut (no torso seed") != std::string::npos &&
                   r.warnings[0].find("using \"height\"") != std::string::npos,
               "fallback is reported");
        Expect(rs == ref && r.stats.head_vertices == n && n > 0, "fallback gives exactly the weights of mode height");

        // b) a plain column: no neck, no crease, the transition is half as long as the head
        const Figure col = MakeFigure(Shape::kColumn);
        const std::vector<float> jzc = {-0.95f, -0.93f, -0.9f, 0.0f, 0.5f, 0.9f};
        const u::Skeleton skc = MakeSkeleton(jzc);
        std::vector<float> rc = MakeWeights(col, jzc, false);
        u::HeadRegionStats st;
        Expect(!u::connected_head_share(col.v, col.f, rc, skc.parents, skc.joints, 5, opt, &share, &st, &why) &&
                   why.find("no clean cut: ") == 0 && st.transition_vertices * 5 > st.head_vertices * 2,
               "column: the wide transition is no clean cut (" + why + ")");
        Expect(u::apply_rigid_head(skc, col.v, col.f, skc.joints, "connected", opt, &rc).used == "height", "column: fallback to height");
    }

    // ---- no head joint: weights unchanged; broken input does not crash
    {
        const Figure m = MakeFigure(Shape::kNoBeard, 21, 12);
        u::Skeleton sk = MakeSkeleton({0.0f, 0.5f}, false);   // depth 2: no head
        std::vector<float> rs = MakeWeights(m, {0.0f, 0.5f}, false), ref = rs;
        const u::RigidHeadReport r = u::apply_rigid_head(sk, m.v, m.f, sk.joints, "connected", opt, &rs);
        Expect(r.used == "none" && r.head == -1 && rs == ref && r.warnings.size() == 1 &&
                   r.warnings[0] == "rigid head: no head joint found, weights unchanged",
               "no head joint: unchanged");

        Figure bad = MakeFigure(Shape::kBeard, 41, 24);
        bad.f.push_back({0, 1, 1 << 30});
        bad.f.push_back({-1, 2, 3});
        bad.f.push_back({5, 5, 6});
        const u::Skeleton sk6 = MakeSkeleton(jz);
        std::vector<float> rb = MakeWeights(bad, jz, true);
        const u::RigidHeadReport rr = u::apply_rigid_head(sk6, bad.v, bad.f, sk6.joints, "connected", opt, &rb);
        Expect(rr.used == "connected" || rr.used == "height", "faces with bad indices are skipped");
        std::vector<float> share;
        std::string why;
        Expect(!u::connected_head_share({}, {}, {}, sk6.parents, sk6.joints, head, opt, &share, nullptr, &why), "empty mesh: no cut");
        Expect(!u::connected_head_share(bad.v, bad.f, rb, sk6.parents, sk6.joints, 0, opt, &share, nullptr, &why), "root as head: no cut");
        Expect(!u::connected_head_share(bad.v, bad.f, rb, sk6.parents, sk6.joints, 17, opt, &share, nullptr, &why), "head index out of range: no cut");
    }

    // ---- apply_head_share on rows without one of the two groups
    {
        const std::vector<int> parents = {-1, 0, 1};
        std::vector<float> rs = {0, 0, 1,      // only head, share 0.25 -> 0.75 to the parent of the head
                                 1, 0, 0,      // only root, share 0.5 -> half to the head
                                 0.2f, 0.6f, 0.2f,   // mixed, share 0.5 -> head 0.5, others 0.125 / 0.375
                                 0, 0, 0};     // empty row, share 1 -> head
        u::apply_head_share(parents, 2, {0.25f, 0.5f, 0.5f, 1.f}, &rs);
        const std::vector<float> want = {0, 0.75f, 0.25f, 0.5f, 0, 0.5f, 0.125f, 0.375f, 0.5f, 0, 0, 1};
        bool same = true;
        for (std::size_t i = 0; i < want.size(); ++i) same = same && std::fabs(rs[i] - want[i]) < 1e-6f;
        Expect(same, "apply_head_share: rows without head or without other weights");
    }

    // ---- head joint plausibility: position between neck joint and crown (the figures reach from -1 to 1)
    {
        const Figure m = MakeFigure(Shape::kBeard);
        auto position = [&](float neck, float hd) {
            const u::Skeleton sk = MakeSkeleton({-0.8f, -0.5f, -0.2f, 0.0f, neck, hd});
            return u::check_head_joint(sk, m.v);
        };
        const u::HeadJointCheck good = position(0.3f, 0.4f);
        Expect(good.head == head && good.plausible && !good.fixed && good.warning.empty() && std::fabs(good.position - 0.1 / 0.7) < 1e-4,
               "head joint at 14 % between neck joint and crown is plausible");
        // heights measured on real figures, as shares of the figure height: sound 72 / 67 %, faulty 78 / 63 % and 95 / 66 %
        Expect(position(0.34f, 0.44f).plausible, "head 72 %, neck 67 % of the height: plausible");
        const u::HeadJointCheck mid = position(0.26f, 0.56f), crown = position(0.32f, 0.90f);
        Expect(!mid.plausible && std::fabs(mid.position - 0.3 / 0.74) < 1e-4 && mid.warning.find("head joint implausibly high: 41 %") == 0,
               "head 78 %, neck 63 % of the height: implausible (" + mid.warning + ")");
        Expect(!crown.plausible && crown.position > 0.8 && crown.warning.find("gufo.fix_head_joint") != std::string::npos,
               "head 95 %, neck 66 % of the height: implausible");

        // the fix: down the line neck -> head to 10 %, the old position becomes the tail of the head bone
        u::Skeleton sk = MakeSkeleton({-0.8f, -0.5f, -0.2f, 0.0f, 0.2f, 0.95f});
        sk.joints[head][0] = 0.1f;   // the head joint leans sideways: the fix stays on the line
        u::HeadJointCheck c = u::check_head_joint(sk, m.v);
        Expect(!c.plausible && std::fabs(c.position - 0.75 / 0.8) < 1e-4, "crown-level head joint is implausible");
        const auto old = sk.joints[head];
        Expect(u::fix_head_joint(&sk, m.v, &c) && c.fixed && !c.plausible && c.warning.find("head joint was implausibly high (94 %") == 0,
               "fix reports what it did (" + c.warning + ")");
        Expect(std::fabs(sk.joints[head][2] - 0.28f) < 1e-4f && std::fabs(sk.joints[head][0] - 0.1f * 0.08f / 0.75f) < 1e-4f &&
                   sk.tails[head] == old && sk.tails[4] == sk.joints[head],
               "fix: head joint at 10 % on the line from the neck joint, tails follow");
        Expect(!u::fix_head_joint(&sk, m.v, &c), "fix runs once");
        const u::HeadJointCheck again = u::check_head_joint(sk, m.v);
        Expect(again.plausible && std::fabs(again.position - 0.1) < 1e-4, "after the fix the head joint is plausible");
        u::HeadJointCheck fine = good;
        u::Skeleton sk_good = MakeSkeleton({-0.8f, -0.5f, -0.2f, 0.0f, 0.3f, 0.4f});
        Expect(!u::fix_head_joint(&sk_good, m.v, &fine) && sk_good.joints[head][2] == 0.4f, "a plausible head joint is not moved");

        // rigid head on the fixed skeleton: the lobe follows the head again
        sk.joints[head][0] = 0;
        const std::vector<float> jzf = {-0.8f, -0.5f, -0.2f, 0.0f, 0.2f, 0.28f};
        std::vector<float> rs = MakeWeights(m, jzf, true);
        std::vector<float> share;
        std::string why;
        const bool ok = u::connected_head_share(m.v, m.f, rs, sk.parents, sk.joints, head, opt, &share, nullptr, &why);
        float lobe_min = 1;
        if (ok)
            for (std::size_t i = 0; i < m.v.size(); ++i)
                if (InLobe(m.v[i])) lobe_min = std::min(lobe_min, share[i]);
        Expect(ok && lobe_min >= 0.85f, "fixed head joint: the lobe follows the head (" + why + ", smallest share " + std::to_string(lobe_min) + ")");

        // not checked: no vroid head joint; implausible without a fix: head joint below the neck joint
        const u::Skeleton plain = MakeSkeleton({-2.0f, 0.2f, 0.95f}, false);
        Expect(u::check_head_joint(plain, m.v).head == -1 && u::check_head_joint(plain, m.v).plausible, "no vroid names: not checked");
        u::Skeleton below = MakeSkeleton({-0.8f, -0.5f, -0.2f, 0.0f, 0.4f, 0.3f});
        u::HeadJointCheck cb = u::check_head_joint(below, m.v);
        Expect(!cb.plausible && !u::fix_head_joint(&below, m.v, &cb) && below.joints[head][2] == 0.3f, "head joint below the neck joint: warned, not moved");
        Expect(u::check_head_joint(MakeSkeleton(jz), {}).head == -1, "empty mesh: not checked");
    }

    // ---- free bones in the wrong place: a bone under the hand that is the strongest bone of the beard lobe
    {
        const Figure m = MakeFigure(Shape::kBeard);
        u::Skeleton sk = MakeSkeleton(jz);
        auto add = [&](const char* name, int parent, float x, float y, float z) {
            sk.joints.push_back({x, y, z});
            sk.tails.push_back({x, y, z + 0.05f});
            sk.parents.push_back(parent);
            sk.names.push_back(name);
            return static_cast<int>(sk.joints.size()) - 1;
        };
        const int hand = add("J_Bip_R_Hand", 3, -0.9f, 0.0f, 0.0f);
        const int stray = add("bone_7", hand, -0.95f, 0.0f, 0.0f);      // hangs on the hand, weights on the lobe
        const int glove = add("bone_8", hand, -0.92f, 0.0f, 0.02f);     // hangs on the hand, weights near the hand
        const int hair = add("bone_9", head, 0.0f, 0.0f, 1.0f);         // hangs on the head, weights far down the torso
        const int JJ = static_cast<int>(sk.joints.size());
        std::vector<float> rs(m.v.size() * JJ, 0.f);
        std::size_t lobe = 0, only = 0;
        for (std::size_t i = 0; i < m.v.size(); ++i) {
            const u::Vec3& p = m.v[i];
            float* row = rs.data() + i * JJ;
            if (InLobe(p)) {
                ++lobe;
                if (p[2] < 0.0f) {
                    row[stray] = 1.f;          // nothing else in the row
                    ++only;
                } else {
                    row[stray] = 0.6f;
                    row[4] = 0.3f;
                    row[3] = 0.1f;
                }
            } else if (p[2] < -0.99f) {
                row[glove] = 1.f;              // far from the hand, but a single vertex: below the count
            } else if (p[2] < -0.5f) {
                row[hair] = 0.7f;
                row[0] = 0.3f;
            } else {
                row[p[2] > 0.45f ? head : 2] = 1.f;
            }
        }
        std::vector<float> keep = rs;
        const std::vector<u::StrayBone> found = u::check_stray_bones(sk, m.v, sk.joints, false, &rs);
        Expect(found.size() == 1 && rs == keep, "stray bones: one found, weights untouched without the fix");
        if (found.size() == 1) {
            const u::StrayBone& b = found[0];
            Expect(b.bone == stray && b.anchor == hand && b.vertices == lobe && !b.fixed && b.distance > 1.0 && b.nearest_distance < 0.5 &&
                       sk.names[b.nearest].rfind("J_Bip_C_", 0) == 0,
                   "stray bone: bone, anchor, vertex count, distances");
            Expect(b.warning.find("free bone bone_7 hangs on J_Bip_R_Hand but is the strongest bone of " + std::to_string(lobe) + " vertices ") == 0 &&
                       b.warning.find("gufo.fix_stray_bones gives its weight to the other bones") != std::string::npos,
                   "stray bone warning (" + b.warning + ")");
        }
        const std::vector<u::StrayBone> fixed = u::check_stray_bones(sk, m.v, sk.joints, true, &rs);
        bool gone = true, sums = true, split = true, nearest_named = true;
        for (std::size_t i = 0; i < m.v.size(); ++i) {
            const float* row = rs.data() + i * JJ;
            const float* old = keep.data() + i * JJ;
            double a2 = 0, b2 = 0;
            for (int j = 0; j < JJ; ++j) {
                a2 += row[j];
                b2 += old[j];
            }
            gone = gone && row[stray] == 0.f;
            sums = sums && std::fabs(a2 - b2) < 1e-5;
            if (old[stray] == 0.6f) split = split && std::fabs(row[4] - 0.75f) < 1e-5f && std::fabs(row[3] - 0.25f) < 1e-5f;
            if (old[stray] == 1.f) {
                int owner = -1;
                for (int j = 0; j < JJ; ++j)
                    if (row[j] == 1.f) owner = j;
                nearest_named = nearest_named && owner >= 2 && owner <= 4;   // chest, upper chest or neck: the joints beside the lobe
            }
            if (old[stray] == 0.f) sums = sums && std::equal(row, row + JJ, old);
        }
        Expect(fixed.size() == 1 && fixed[0].fixed && fixed[0].warning.find("its weight was given to the other bones") != std::string::npos,
               "stray bone fix is reported");
        Expect(gone && sums && split, "stray bone fix: weight removed, rows keep their sum and the shares of the other bones");
        Expect(only > 100 && nearest_named, "stray bone fix: rows with nothing else go to the nearest named joint");
        Expect(u::check_stray_bones(sk, m.v, sk.joints, false, &rs).empty(), "after the fix nothing is stray");
        // not checked without vroid names, and with weights of the wrong size
        const u::Skeleton plain = MakeSkeleton({-2.0f, 0.2f, 0.95f}, false);
        std::vector<float> r3(m.v.size() * 3, 0.f);
        Expect(u::check_stray_bones(plain, m.v, plain.joints, true, &r3).empty(), "no vroid names: no stray bones");
        std::vector<float> wrong(7, 0.f);
        Expect(u::check_stray_bones(sk, m.v, sk.joints, true, &wrong).empty(), "weights of the wrong size: nothing done");
    }

    // ---- option names
    Expect(u::rigid_head_mode_valid("height") && u::rigid_head_mode_valid("connected"), "mode names");
    Expect(!u::rigid_head_mode_valid("") && !u::rigid_head_mode_valid("Connected") && !u::rigid_head_mode_valid("auto"), "wrong mode names");
    Expect(std::string(u::default_rigid_head_mode("vroid")) == "connected" && std::string(u::default_rigid_head_mode("articulationxl")) == "height",
           "default mode: connected for vroid, height otherwise");
    Expect(u::default_fix_head_joint("vroid") && !u::default_fix_head_joint("articulationxl"), "head joint fix: default on for vroid only");
    Expect(u::default_fix_stray_bones("vroid") && !u::default_fix_stray_bones("articulationxl"), "stray bone fix: default on for vroid only");

    std::cout << (failures ? "FAILED" : "OK") << " (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
