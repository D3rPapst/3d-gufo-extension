// UniRig, rigid head: which vertices follow the head joint 100 % after the reskin (gufo.rigid_head, an addition
// to the original pipeline). Two ways to find the region:
//   height     every vertex above the head joint whose strongest bone is the head or one of its ancestors, and
//              every vertex above the neck joint whose strongest bone is the head. A horizontal border.
//   connected  the part of the surface that hangs together with the skull: a harmonic field between a skull seed
//              and a torso seed with conductances that are small across concave creases (collar, the groove
//              under a beard), so a beard, long ears or hair below the head joint stay with the head and the
//              border follows the crease. The border is soft (see connected_head_share).
// CPU only, no weights needed. See docs/models/unirig.md.
// Written with AI assistance (Claude Code), 2026-12-23.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "src/models/unirig/prep.hpp"
#include "src/models/unirig/skeleton.hpp"

namespace gufo::unirig {

// Head joint: "J_Bip_C_Head" (vroid), else the highest leaf whose parent has one child, at depth >= 3, and
// which is above every other joint. -1 when nothing fits (e.g. a non-humanoid object).
int find_head(const Skeleton& sk);

struct HeadRegionOptions {
    double crease_scale = 0.01;    // concavity (in mean edge lengths) at which the conductance of an edge falls to 1/e
    double crease_floor = 0.002;   // smallest conductance factor of an edge
    int concavity_smooth = 2;      // umbrella smoothing steps of the per-vertex concavity
    int near_distance = 4;         // joints up to this tree distance from the head never seed the torso by weight
    double share_low = 0.3, share_high = 0.7;   // field values mapped to head share 0 and 1 (smoothstep between)
    int share_smooth = 5;          // umbrella smoothing steps of the share: the seam is at least a few edges wide
    double max_transition = 0.35;  // more transition vertices than this fraction of the head vertices = no clean cut
    int max_iterations = 5000;     // conjugate gradient
    double tolerance = 1e-5;       // relative residual
};

struct HeadRegionStats {
    std::size_t head_vertices = 0;         // share >= 0.5 (height: weight set to 1)
    std::size_t transition_vertices = 0;   // 0.05 < share < 0.95
    std::size_t seed_head = 0, seed_torso = 0, solved = 0;
    double cut_length = 0;                 // length of the border share = 0.5 on the surface, in the units of `verts`
    int iterations = 0;
};

// Head share t [V] in 0..1 of every vertex (1 = follows the head, 0 = does not), from the mesh (welded, Z up),
// the raw weights rs [V x J] (only the strongest bone of a vertex is used, for the torso seed) and the joints in
// the same frame. false + reason when there is no clean cut: no vertex above the head joint, nothing that seeds
// the torso, the solver does not converge, or the transition is wider than max_transition.
bool connected_head_share(const std::vector<Vec3>& verts, const std::vector<Face>& faces, const std::vector<float>& rs,
                          const std::vector<int>& parents, const std::vector<Vec3>& joints, int head,
                          const HeadRegionOptions& o, std::vector<float>* share, HeadRegionStats* stats,
                          std::string* reason);

// Writes the share into the weights: the head joint and its descendants get t of a row (their distribution is
// kept; all of it goes to the head joint when they had none), the other joints 1 - t (distribution kept; the
// parent of the head when they had none).
void apply_head_share(const std::vector<int>& parents, int head, const std::vector<float>& share,
                      std::vector<float>* rs);

// The "height" rule on rs. Returns the number of vertices set to the head joint; is_head [V] (optional) marks them.
std::size_t rigid_head_height(const std::vector<int>& parents, const std::vector<Vec3>& verts,
                              const std::vector<Vec3>& joints, int head, std::vector<float>* rs,
                              std::vector<char>* is_head = nullptr);

// Length of the border between marked and unmarked vertices on the surface (dual curve through the edge
// midpoints and face centroids).
double border_length(const std::vector<Vec3>& verts, const std::vector<Face>& faces, const std::vector<char>& mark);

struct RigidHeadReport {
    std::string requested;   // "height" | "connected"
    std::string used;        // "height" | "connected" | "none" (no head joint, weights unchanged)
    int head = -1;
    HeadRegionStats stats;
    std::vector<std::string> warnings;   // what was done, and why "connected" fell back to "height"
};

// The whole step of the pipeline: finds the head joint, applies `mode` to rs and falls back from "connected" to
// "height" when there is no clean cut.
RigidHeadReport apply_rigid_head(const Skeleton& sk, const std::vector<Vec3>& verts, const std::vector<Face>& faces,
                                 const std::vector<Vec3>& joints, const std::string& mode,
                                 const HeadRegionOptions& o, std::vector<float>* rs);

}  // namespace gufo::unirig
