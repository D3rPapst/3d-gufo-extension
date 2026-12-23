// UniRig: is a decoded skeleton with vroid names a plausible humanoid for this mesh, and the retry with derived
// seeds when it is not (gufo.retry_implausible). An addition to the original pipeline: the skeleton network
// sometimes writes the whole spine chain into a foot or swaps heights, depending on the seed (seen: neck joint at
// 6 %, head joint at 2 % of the figure height with one seed, a sound skeleton with three others on the same mesh).
// CPU only. See docs/models/unirig.md.
// Written with AI assistance (Claude Code), 2026-12-23.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "src/models/unirig/prep.hpp"
#include "src/models/unirig/skeleton.hpp"

namespace gufo::unirig {

// Limits as shares of the figure height (lowest to highest vertex along the up axis). Sound skeletons measured on
// large-headed figures: hips 30 to 42 %, neck joint 51 to 67 %, feet 7 to 10 %; a figure of adult proportions has
// hips near 53 % and the neck joint near 84 %. The limits leave about half of the smallest sound value as margin.
inline constexpr double kHipsMinHeight = 0.15;
inline constexpr double kNeckMinHeight = 0.40;
inline constexpr double kFootMaxHeight = 0.30;

struct SkeletonCheck {
    bool checked = false;               // false: no vroid body chain, nothing checked
    bool plausible = true;
    std::vector<std::string> reasons;   // empty when plausible
};

// Rules (joints and verts in the same frame, Z up):
// - the chain hips, spine, chest, upper chest, neck, head rises strictly in height;
// - hips above kHipsMinHeight, neck joint above kNeckMinHeight, head joint not above the top of the mesh;
// - both feet below kFootMaxHeight and below the hips;
// - left and right upper arm, and left and right upper leg, on different sides of the hips; the left arm on the
//   side of the left leg.
// A head joint that is merely too high inside the head is not judged here (check_head_joint, gufo.fix_head_joint).
SkeletonCheck check_skeleton(const Skeleton& sk, const std::vector<Vec3>& verts);

struct SkeletonSearch {
    std::uint64_t seed_used = 0;
    int attempts = 0;                   // skeletons generated
    SkeletonCheck check;                // of the skeleton that is used
    struct Rejected {
        std::uint64_t seed = 0;
        std::vector<std::string> reasons;
    };
    std::vector<Rejected> rejected;     // the attempts before it
    std::vector<std::string> warnings;
};

// Generates a skeleton with `seed`, then with seed + 1, seed + 2, ... while check() calls it implausible, at most
// `retries` more times. make(seed) builds the skeleton into the caller's state (false + error ends the search with
// false); check() judges that state. The last skeleton stays in place also when it is still implausible: the search
// then returns true with a clear warning, so a job never hangs on a mesh the network cannot rig.
bool find_plausible_skeleton(std::uint64_t seed, int retries,
                             const std::function<bool(std::uint64_t seed, std::string* error)>& make,
                             const std::function<SkeletonCheck()>& check, SkeletonSearch* out, std::string* error);

// Default of RigOptions::retry_implausible (gufo.retry_implausible, GUFO_UNIRIG_RETRY_IMPLAUSIBLE): 3 for "vroid",
// the only class that is checked; 0 otherwise.
inline int default_retry_implausible(const std::string& cls) { return cls == "vroid" ? 3 : 0; }
inline constexpr int kMaxRetryImplausible = 10;

}  // namespace gufo::unirig
