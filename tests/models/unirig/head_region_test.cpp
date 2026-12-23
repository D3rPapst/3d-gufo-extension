// CPU tests of the rigid head region (src/models/unirig/head_region.hpp) on synthetic figures: a lathe surface
// with a sphere head, a thin neck, a torso and a "beard" lobe that reaches from the face over the neck onto the
// chest (one welded surface, a groove where the lobe meets the torso). Mode "connected" must take the lobe with
// the head and leave the torso alone; mode "height" cuts the lobe at the head joint; without a clean cut
// "connected" falls back to "height".
// With two arguments the test is a tool: <dump> <out> reads a mesh with weights and a skeleton (int32 V, F, J,
// head; float verts[V*3] Z up; int32 faces[F*3]; int32 parents[J]; float joints[J*3]; float weights[V*J]) and
// writes the head share (float[V]) of mode "connected", for checks against real figures.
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
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

constexpr double kPi = 3.14159265358979323846;
enum class Shape { kBeard, kNoBeard, kColumn };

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
    if (shape == Shape::kBeard) {
        const double a = std::fabs(std::remainder(phi, 2 * kPi));
        const double groove = 0.05;
        if (a < 0.8 && z >= -0.15 && z <= 0.45) r = std::max(r, 0.42);                               // the lobe
        else if (a < 0.8 + groove / 0.35 && z >= -0.15 - groove && z < 0.1) r = std::min(r, 0.27);   // groove on the torso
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
bool InLobe(const u::Vec3& p) { return Rxy(p) > 0.41 && p[2] <= 0.44f && p[2] >= -0.14f && Angle(p) < 0.7; }

// Raw weights as a network might give them: one-hot on the joint below the vertex, the lobe on the upper chest.
std::vector<float> MakeWeights(const Figure& m, const std::vector<float>& jz, bool lobe_on_chest) {
    const int J = static_cast<int>(jz.size());
    std::vector<float> rs(m.v.size() * J, 0.f);
    for (std::size_t i = 0; i < m.v.size(); ++i) {
        int j = 0;
        for (int k = 0; k < J; ++k)
            if (jz[k] <= m.v[i][2]) j = k;
        if (lobe_on_chest && Rxy(m.v[i]) > 0.4 && m.v[i][2] >= -0.15f && m.v[i][2] <= 0.45f) j = 3;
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
    const std::vector<int> parents(parents32.begin(), parents32.end());
    std::vector<float> share;
    u::HeadRegionStats st;
    std::string why;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = u::connected_head_share(v, f, rs, parents, joints, h[3], u::HeadRegionOptions(), &share, &st, &why);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("connected: %s head_vertices %zu transition_vertices %zu cut_length %.4f seed_head %zu seed_torso %zu solved %zu "
                "iterations %d seconds %.2f %s\n",
                ok ? "ok" : "no clean cut", st.head_vertices, st.transition_vertices, st.cut_length, st.seed_head, st.seed_torso,
                st.solved, st.iterations, seconds, why.c_str());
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

    // ---- option names
    Expect(u::rigid_head_mode_valid("height") && u::rigid_head_mode_valid("connected"), "mode names");
    Expect(!u::rigid_head_mode_valid("") && !u::rigid_head_mode_valid("Connected") && !u::rigid_head_mode_valid("auto"), "wrong mode names");
    Expect(std::string(u::default_rigid_head_mode("vroid")) == "height" && std::string(u::default_rigid_head_mode("articulationxl")) == "height",
           "default mode");

    std::cout << (failures ? "FAILED" : "OK") << " (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
