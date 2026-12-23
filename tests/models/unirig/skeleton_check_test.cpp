// CPU tests of the skeleton plausibility check and the retry with derived seeds (src/models/unirig/
// skeleton_check.hpp) on synthetic skeletons: sound large-headed and adult proportions, the spine chain in a foot,
// swapped sides, feet too high; and a fake generator that gives nonsense for the first seed and a sound skeleton
// for the second.
// Written with AI assistance (Claude Code), 2026-12-23.
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/unirig/skeleton_check.hpp"

namespace u = gufo::unirig;

namespace {
int failures = 0;
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// The mesh only matters by its lowest and highest vertex: a figure from z = -1 to 1. Heights below are shares of
// that height (0 = sole, 1 = crown).
const std::vector<u::Vec3> kMesh = {{0, 0, -1}, {0.3f, 0, 0}, {-0.3f, 0.1f, 0.5f}, {0, 0, 1}};
float Z(double share) { return static_cast<float>(-1 + 2 * share); }

struct Body {
    double hips = 0.30, spine = 0.35, chest = 0.42, upper_chest = 0.49, neck = 0.57, head = 0.61;   // a sound large-headed figure
    double foot_l = 0.08, foot_r = 0.08;
    float arm_l = 0.22f, arm_r = -0.21f, leg_l = 0.12f, leg_r = -0.12f;                             // x of the upper arms / legs
    bool vroid = true;
};

u::Skeleton Make(const Body& b) {
    u::Skeleton sk;
    auto add = [&](const char* name, int parent, float x, double share) {
        sk.joints.push_back({x, 0, Z(share)});
        sk.tails.push_back({x, 0, Z(share) + 0.05f});
        sk.parents.push_back(parent);
        sk.names.push_back(b.vroid ? std::string(name) : "bone_" + std::to_string(sk.joints.size() - 1));
        return static_cast<int>(sk.joints.size()) - 1;
    };
    const int hips = add("J_Bip_C_Hips", -1, 0, b.hips);
    const int spine = add("J_Bip_C_Spine", hips, 0, b.spine);
    const int chest = add("J_Bip_C_Chest", spine, 0, b.chest);
    const int upper = add("J_Bip_C_UpperChest", chest, 0, b.upper_chest);
    const int neck = add("J_Bip_C_Neck", upper, 0, b.neck);
    add("J_Bip_C_Head", neck, 0, b.head);
    add("J_Bip_L_UpperArm", upper, b.arm_l, b.upper_chest + 0.04);
    add("J_Bip_R_UpperArm", upper, b.arm_r, b.upper_chest + 0.04);
    const int ll = add("J_Bip_L_UpperLeg", hips, b.leg_l, b.hips - 0.03);
    const int rl = add("J_Bip_R_UpperLeg", hips, b.leg_r, b.hips - 0.03);
    add("J_Bip_L_Foot", ll, b.leg_l, b.foot_l);
    add("J_Bip_R_Foot", rl, b.leg_r, b.foot_r);
    return sk;
}

bool Has(const u::SkeletonCheck& c, const std::string& text) {
    for (const std::string& r : c.reasons)
        if (r.find(text) != std::string::npos) return true;
    return false;
}
std::string All(const u::SkeletonCheck& c) {
    std::string s;
    for (const std::string& r : c.reasons) s += r + " | ";
    return s;
}
}  // namespace

int main() {
    // ---- sound skeletons
    {
        const u::SkeletonCheck c = u::check_skeleton(Make(Body()), kMesh);
        Expect(c.checked && c.plausible && c.reasons.empty(), "sound large-headed figure is plausible (" + All(c) + ")");
        Body tall;   // long hair figure measured at 42 / 45 / 51 / 58 / 65 / 71 %
        tall.hips = 0.42, tall.spine = 0.45, tall.chest = 0.51, tall.upper_chest = 0.58, tall.neck = 0.65, tall.head = 0.71, tall.foot_l = tall.foot_r = 0.10;
        Expect(u::check_skeleton(Make(tall), kMesh).plausible, "sound figure with the highest measured chain is plausible");
        Body adult;
        adult.hips = 0.53, adult.spine = 0.60, adult.chest = 0.68, adult.upper_chest = 0.76, adult.neck = 0.84, adult.head = 0.88, adult.foot_l = adult.foot_r = 0.04;
        Expect(u::check_skeleton(Make(adult), kMesh).plausible, "adult proportions are plausible");
        Body mirrored;   // the figure looks the other way: left is at negative x
        mirrored.arm_l = -0.22f, mirrored.arm_r = 0.21f, mirrored.leg_l = -0.12f, mirrored.leg_r = 0.12f;
        Expect(u::check_skeleton(Make(mirrored), kMesh).plausible, "a figure facing the other way is plausible");
        Body crown;      // head joint near the crown: the business of check_head_joint, not of this check
        crown.head = 0.95;
        Expect(u::check_skeleton(Make(crown), kMesh).plausible, "a head joint that is only too high is not judged here");
    }

    // ---- the spine chain in a foot (measured: upper chest 19 %, neck 6 %, head 2 % of the height)
    {
        Body b;
        b.upper_chest = 0.19, b.neck = 0.06, b.head = 0.02;
        const u::SkeletonCheck c = u::check_skeleton(Make(b), kMesh);
        Expect(c.checked && !c.plausible, "chain in the foot is implausible");
        Expect(Has(c, "J_Bip_C_UpperChest (19 % of the height) is not above J_Bip_C_Chest (42 % of the height)") &&
                   Has(c, "J_Bip_C_Neck (6 % of the height) is not above J_Bip_C_UpperChest (19 % of the height)") &&
                   Has(c, "J_Bip_C_Head (2 % of the height) is not above J_Bip_C_Neck (6 % of the height)") &&
                   Has(c, "neck joint at 6 % of the height (expected above 40 %)"),
               "chain in the foot: every broken step and the low neck are named (" + All(c) + ")");
    }

    // ---- single faults
    {
        Body low;
        low.hips = 0.10, low.spine = 0.20, low.foot_l = low.foot_r = 0.05;
        const u::SkeletonCheck c1 = u::check_skeleton(Make(low), kMesh);
        Expect(!c1.plausible && c1.reasons.size() == 1 && Has(c1, "hips at 10 % of the height (expected above 15 %)"), "hips too low (" + All(c1) + ")");
        Body above;
        above.head = 1.05;
        Expect(Has(u::check_skeleton(Make(above), kMesh), "head joint above the top of the mesh"), "head joint above the mesh");
        Body feet;
        feet.foot_r = 0.45;
        const u::SkeletonCheck c2 = u::check_skeleton(Make(feet), kMesh);
        Expect(!c2.plausible && c2.reasons.size() == 1 && Has(c2, "J_Bip_R_Foot at 45 % of the height (expected below 30 %)"), "a foot too high (" + All(c2) + ")");
        Body foot_at_hips;
        foot_at_hips.hips = 0.20, foot_at_hips.spine = 0.3, foot_at_hips.foot_l = 0.25;
        Expect(Has(u::check_skeleton(Make(foot_at_hips), kMesh), "J_Bip_L_Foot is not below the hips"), "a foot above the hips");
        Body arms;
        arms.arm_r = 0.20f;
        const u::SkeletonCheck c3 = u::check_skeleton(Make(arms), kMesh);
        Expect(!c3.plausible && c3.reasons.size() == 1 && Has(c3, "left and right upper arm lie on the same side"), "both arms on one side (" + All(c3) + ")");
        Body legs;
        legs.leg_l = -0.05f;
        Expect(Has(u::check_skeleton(Make(legs), kMesh), "left and right upper leg lie on the same side"), "both legs on one side");
        Body crossed;   // arms and legs each on two sides, but the left arm over the right leg
        crossed.arm_l = -0.22f, crossed.arm_r = 0.21f;
        const u::SkeletonCheck c4 = u::check_skeleton(Make(crossed), kMesh);
        Expect(!c4.plausible && c4.reasons.size() == 1 && Has(c4, "left arm and left leg lie on different sides"), "arms swapped against the legs (" + All(c4) + ")");
    }

    // ---- not checked: no vroid names, no mesh
    {
        Body plain;
        plain.vroid = false;
        plain.neck = 0.05;
        const u::SkeletonCheck c = u::check_skeleton(Make(plain), kMesh);
        Expect(!c.checked && c.plausible && c.reasons.empty(), "no vroid names: not checked");
        Expect(!u::check_skeleton(Make(Body()), {}).checked && !u::check_skeleton(Make(Body()), {{0, 0, 1}, {1, 0, 1}}).checked, "no mesh height: not checked");
    }

    // ---- retry with a fake generator: nonsense for some seeds, a sound skeleton for the others
    {
        u::Skeleton current;
        std::vector<std::uint64_t> asked;
        std::uint64_t bad_below = 43;   // seeds below this give the chain in the foot
        auto make = [&](std::uint64_t seed, std::string*) {
            asked.push_back(seed);
            Body b;
            if (seed < bad_below) b.upper_chest = 0.19, b.neck = 0.06, b.head = 0.02;
            current = Make(b);
            return true;
        };
        auto check = [&] { return u::check_skeleton(current, kMesh); };
        u::SkeletonSearch s;
        std::string err;

        Expect(u::find_plausible_skeleton(42, 3, make, check, &s, &err), "search runs");
        Expect(s.attempts == 2 && s.seed_used == 43 && s.check.plausible && asked == std::vector<std::uint64_t>({42, 43}), "second seed is used");
        Expect(s.rejected.size() == 1 && s.rejected[0].seed == 42 && s.rejected[0].reasons.size() == 4, "the first attempt is kept as rejected with its reasons");
        Expect(s.warnings.size() == 2 && s.warnings[0].find("skeleton implausible with seed 42 (") == 0 &&
                   s.warnings[0].find("); trying seed 43") != std::string::npos && s.warnings[1] == "skeleton plausible with seed 43 (attempt 2)",
               "warnings of a successful retry");
        Expect(u::check_skeleton(current, kMesh).plausible, "the sound skeleton stays in place");

        asked.clear();
        Expect(u::find_plausible_skeleton(50, 3, make, check, &s, &err) && s.attempts == 1 && s.seed_used == 50 && s.rejected.empty() &&
                   s.warnings.empty() && asked.size() == 1,
               "a plausible first skeleton: one attempt, no warning");

        asked.clear();
        Expect(u::find_plausible_skeleton(42, 0, make, check, &s, &err) && s.attempts == 1 && s.seed_used == 42 && !s.check.plausible &&
                   s.rejected.empty() && s.warnings.size() == 1 && s.warnings[0].find("SKELETON IMPLAUSIBLE (seed 42, no retry): ") == 0,
               "retries 0: the implausible skeleton comes back with a clear warning");

        asked.clear();
        bad_below = 1000;
        Expect(u::find_plausible_skeleton(42, 3, make, check, &s, &err), "search with only bad seeds still returns");
        Expect(s.attempts == 4 && s.seed_used == 45 && !s.check.plausible && s.rejected.size() == 3 && asked == std::vector<std::uint64_t>({42, 43, 44, 45}),
               "only bad seeds: four attempts, the last one is used");
        Expect(s.warnings.size() == 4 && s.warnings[3].find("SKELETON IMPLAUSIBLE after 4 attempts (seeds 42 to 45): ") == 0 &&
                   s.warnings[3].find("not usable as a humanoid rig") != std::string::npos,
               "only bad seeds: clear final warning");
        asked.clear();
        Expect(u::find_plausible_skeleton(42, 99, make, check, &s, &err) && s.attempts == u::kMaxRetryImplausible + 1, "retries are capped");

        // a generator error ends the search; an unchecked skeleton is never retried
        int calls = 0;
        auto failing = [&](std::uint64_t seed, std::string* e) {
            ++calls;
            if (seed == 43) {
                *e = "cancelled";
                return false;
            }
            Body b;
            b.neck = 0.06, b.head = 0.02, b.upper_chest = 0.19;
            current = Make(b);
            return true;
        };
        Expect(!u::find_plausible_skeleton(42, 3, failing, check, &s, &err) && err == "cancelled" && calls == 2, "a generator error ends the search");
        calls = 0;
        auto plain = [&](std::uint64_t, std::string*) {
            ++calls;
            Body b;
            b.vroid = false;
            b.neck = 0.05;
            current = Make(b);
            return true;
        };
        Expect(u::find_plausible_skeleton(42, 3, plain, check, &s, &err) && calls == 1 && s.attempts == 1 && !s.check.checked && s.warnings.empty(),
               "a skeleton without vroid names is not retried");
    }

    Expect(u::default_retry_implausible("vroid") == 3 && u::default_retry_implausible("articulationxl") == 0, "retry default: 3 for vroid, 0 otherwise");

    std::cout << (failures ? "FAILED" : "OK") << " (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
