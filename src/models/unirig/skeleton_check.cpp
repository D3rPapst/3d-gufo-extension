// UniRig: skeleton plausibility and the retry with derived seeds (see skeleton_check.hpp).
// Written with AI assistance (Claude Code), 2026-12-23.
#include "src/models/unirig/skeleton_check.hpp"

#include <algorithm>
#include <cmath>

namespace gufo::unirig {
namespace {

constexpr int kUp = 2;   // Blender frame

std::string percent(double share) { return std::to_string(static_cast<int>(std::lround(share * 100))) + " %"; }

std::string join(const std::vector<std::string>& parts) {
    std::string s;
    for (const std::string& p : parts) s += (s.empty() ? "" : "; ") + p;
    return s;
}

}  // namespace

SkeletonCheck check_skeleton(const Skeleton& sk, const std::vector<Vec3>& verts) {
    SkeletonCheck c;
    const int J = static_cast<int>(sk.joints.size());
    auto find = [&](const char* name) {
        for (int j = 0; j < J; ++j)
            if (sk.names[j] == name) return j;
        return -1;
    };
    static const char* const kChain[] = {"J_Bip_C_Hips", "J_Bip_C_Spine", "J_Bip_C_Chest", "J_Bip_C_UpperChest", "J_Bip_C_Neck", "J_Bip_C_Head"};
    int chain[6];
    for (int i = 0; i < 6; ++i) {
        chain[i] = find(kChain[i]);
        if (chain[i] < 0) return c;
    }
    if (verts.empty()) return c;
    double lo = verts[0][kUp], hi = lo;
    for (const Vec3& v : verts) {
        lo = std::min(lo, double(v[kUp]));
        hi = std::max(hi, double(v[kUp]));
    }
    if (!(hi > lo)) return c;
    c.checked = true;
    auto height = [&](int j) { return (double(sk.joints[j][kUp]) - lo) / (hi - lo); };
    auto name_at = [&](int j) { return sk.names[j] + " (" + percent(height(j)) + " of the height)"; };

    for (int i = 0; i + 1 < 6; ++i)
        if (!(sk.joints[chain[i + 1]][kUp] > sk.joints[chain[i]][kUp]))
            c.reasons.push_back(name_at(chain[i + 1]) + " is not above " + name_at(chain[i]));
    if (height(chain[0]) < kHipsMinHeight)
        c.reasons.push_back("hips at " + percent(height(chain[0])) + " of the height (expected above " + percent(kHipsMinHeight) + ")");
    if (height(chain[4]) < kNeckMinHeight)
        c.reasons.push_back("neck joint at " + percent(height(chain[4])) + " of the height (expected above " + percent(kNeckMinHeight) + ")");
    if (height(chain[5]) > 1.0) c.reasons.push_back("head joint above the top of the mesh");

    for (const char* foot : {"J_Bip_L_Foot", "J_Bip_R_Foot"}) {
        const int f = find(foot);
        if (f < 0) continue;
        if (height(f) > kFootMaxHeight)
            c.reasons.push_back(std::string(foot) + " at " + percent(height(f)) + " of the height (expected below " + percent(kFootMaxHeight) + ")");
        else if (!(sk.joints[f][kUp] < sk.joints[chain[0]][kUp]))
            c.reasons.push_back(std::string(foot) + " is not below the hips");
    }

    // sides, across the hips (the figure may face either way: only "different sides" and "arm with its leg" count)
    const double cx = sk.joints[chain[0]][0];
    auto side = [&](int j) { return double(sk.joints[j][0]) - cx; };
    const int la = find("J_Bip_L_UpperArm"), ra = find("J_Bip_R_UpperArm"), ll = find("J_Bip_L_UpperLeg"), rl = find("J_Bip_R_UpperLeg");
    if (la >= 0 && ra >= 0 && !(side(la) * side(ra) < 0)) c.reasons.push_back("left and right upper arm lie on the same side of the hips");
    if (ll >= 0 && rl >= 0 && !(side(ll) * side(rl) < 0)) c.reasons.push_back("left and right upper leg lie on the same side of the hips");
    if (la >= 0 && ll >= 0 && side(la) * side(ll) < 0) c.reasons.push_back("left arm and left leg lie on different sides of the hips");

    c.plausible = c.reasons.empty();
    return c;
}

bool find_plausible_skeleton(std::uint64_t seed, int retries,
                             const std::function<bool(std::uint64_t seed, std::string* error)>& make,
                             const std::function<SkeletonCheck()>& check, SkeletonSearch* out, std::string* error) {
    SkeletonSearch s;
    retries = std::clamp(retries, 0, kMaxRetryImplausible);
    for (int k = 0; k <= retries; ++k) {
        s.seed_used = seed + static_cast<std::uint64_t>(k);
        if (!make(s.seed_used, error)) return false;
        ++s.attempts;
        s.check = check();
        if (s.check.plausible || !s.check.checked) break;
        if (k == retries) break;
        s.rejected.push_back({s.seed_used, s.check.reasons});
        s.warnings.push_back("skeleton implausible with seed " + std::to_string(s.seed_used) + " (" + join(s.check.reasons) +
                             "); trying seed " + std::to_string(s.seed_used + 1));
    }
    if (s.check.checked && !s.check.plausible) {
        std::string tried = s.attempts > 1 ? " after " + std::to_string(s.attempts) + " attempts (seeds " + std::to_string(seed) + " to " +
                                                 std::to_string(s.seed_used) + ")"
                                           : " (seed " + std::to_string(s.seed_used) + ", no retry)";
        s.warnings.push_back("SKELETON IMPLAUSIBLE" + tried + ": " + join(s.check.reasons) +
                             ". The result is not usable as a humanoid rig; try another seed");
    } else if (s.attempts > 1) {
        s.warnings.push_back("skeleton plausible with seed " + std::to_string(s.seed_used) + " (attempt " + std::to_string(s.attempts) + ")");
    }
    if (out) *out = std::move(s);
    return true;
}

}  // namespace gufo::unirig
