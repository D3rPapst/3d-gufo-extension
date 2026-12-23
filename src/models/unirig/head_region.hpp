// UniRig, rigid head: which vertices follow the head joint 100 % after the reskin (gufo.rigid_head, an addition
// to the original pipeline). Two ways to find the region:
//   height     every vertex above the head joint whose strongest bone is the head or one of its ancestors, and
//              every vertex above the neck joint whose strongest bone is the head. A horizontal border.
//   connected  the part of the surface that hangs together with the skull: a harmonic field between a skull seed
//              and a torso seed with conductances that are small across concave creases (collar, the groove
//              under a beard), so a beard, long ears or hair below the head joint stay with the head and the
//              border follows the crease. The border is soft (see connected_head_share). A border that runs over
//              the outer surface of the head in front (through the face or a beard) is refused.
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

// Plausibility of the head joint of a skeleton with vroid names against the mesh (same frame, Z up). The skeleton
// network sometimes puts J_Bip_C_Head near the crown instead of at the base of the skull (seen on bearded,
// large-headed figures); the head then turns about a point inside the skull and almost nothing lies above the joint.
// position = (head joint - neck joint) / (highest vertex - neck joint) along the up axis: 0.08 to 0.17 on figures
// with a sound skeleton, 0.41 to 0.86 on the faulty ones.
struct HeadJointCheck {
    int head = -1;            // -1: no head joint with a vroid name, nothing checked
    double position = 0;
    bool plausible = true;
    bool fixed = false;
    std::string warning;      // empty when plausible
};
inline constexpr double kHeadJointMaxPosition = 0.3;   // above this the head joint is implausible
inline constexpr double kHeadJointFixPosition = 0.1;   // where fix_head_joint puts it
HeadJointCheck check_head_joint(const Skeleton& sk, const std::vector<Vec3>& verts);
// Moves an implausible head joint down the line neck joint -> head joint to kHeadJointFixPosition and updates the
// check (fixed, warning). The old position becomes the tail of the head bone. false when nothing was changed.
bool fix_head_joint(Skeleton* sk, const std::vector<Vec3>& verts, HeadJointCheck* check);

// Free bones in the wrong place (skeletons with vroid names). The network may hang a free bone ("bone_<i>") on the
// end of a limb, e.g. under a finger tip, and still make it the strongest bone of vertices far away (seen: several
// thousand vertices of the right chest and shoulder, and of the beard, on a bone under J_Bip_R_Little3). Moving
// that limb then drags them.
// A free bone is stray when its named ancestor is not on the chain hips ... head, at least kStrayMinVertices
// vertices have it as their strongest bone, and their centre lies farther than kStrayMinDistance from that
// ancestor and more than kStrayRatio times as far as from the nearest named joint. Free bones on the trunk and the
// head (hair, coat, skirt) are never stray: they reach far from their anchor by design.
struct StrayBone {
    int bone = -1, anchor = -1, nearest = -1;   // the free bone, its named ancestor, the named joint nearest to the vertices
    std::size_t vertices = 0;                   // vertices whose strongest bone it is
    double distance = 0, nearest_distance = 0;  // centre of those vertices to the anchor / to the nearest named joint
    bool fixed = false;
    std::string warning;
};
inline constexpr std::size_t kStrayMinVertices = 50;
inline constexpr double kStrayMinDistance = 0.25;   // in the units of `verts` (normalised frame: largest box edge = 2)
inline constexpr double kStrayRatio = 2.0;
// rs [V x J] as after the reskin. With fix the weight of every stray bone is removed from all rows and the rest of
// each row is scaled back to its old sum (the network's remaining bones); a row that had nothing else goes to the
// named joint nearest to the vertex.
std::vector<StrayBone> check_stray_bones(const Skeleton& sk, const std::vector<Vec3>& verts, const std::vector<Vec3>& joints,
                                         bool fix, std::vector<float>* rs);

struct HeadRegionOptions {
    double crease_scale = 0.01;    // concavity (in mean edge lengths) at which the conductance of an edge falls to 1/e
    double crease_floor = 0.002;   // smallest conductance factor of an edge
    int concavity_smooth = 2;      // umbrella smoothing steps of the per-vertex concavity
    int near_distance = 4;         // joints up to this tree distance from the head never seed the torso by weight
    // Sizes below are fractions of the skull height H (highest skull vertex - head joint) or of the skull radius R
    // in the direction of the point: the 90th percentile of the horizontal distance of the skull vertices from the
    // skull axis, per sector of 360 / sectors degrees together with both neighbour sectors.
    int sectors = 16;
    double torso_drop = 0.5;       // the torso seed by height starts at least this far (x H) below the head joint
    double face_drop = 0.15;       // the face zone reaches this far (x H) below the head joint
    double face_radius_low = 0.5, face_radius_high = 0.62;   // creases in the face zone count fully below / not above (x R)
    double face_cut_radius = 0.8;  // a border in the face zone beyond this radius (x R) lies on the head itself
    double front_cos = 0.7071;     // the face check looks at the border within this cone around the front direction (45 degrees)
    double max_face_cut = 0.25;    // more than this share of the front border on the head itself = the cut runs through the face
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
    double face_cut = 0;                   // share of the border in front of the head that lies on the head itself (0 = none)
    double torso_height = 0;               // the torso seed by height lies below this (up axis)
    int iterations = 0;
};

// Head share t [V] in 0..1 of every vertex (1 = follows the head, 0 = does not), from the mesh (welded, Z up),
// the raw weights rs [V x J] (only the strongest bone of a vertex is used, for the torso seed) and the joints in
// the same frame. torso_joint [J] (optional) marks the joints whose vertices may seed the torso by weight; joints
// of unknown meaning (spring bones) should be left out. false + reason when there is no clean cut: no vertex above
// the head joint, nothing that seeds the torso, the solver does not converge, the transition is wider than
// max_transition, or the border runs through the face (max_face_cut). front (optional, horizontal part used) is the
// direction the figure faces: only the border in front of the head is judged, because long hair that lies on the
// shoulders puts a sound border as far out as the head at the sides and the back. Without it the face is not judged.
bool connected_head_share(const std::vector<Vec3>& verts, const std::vector<Face>& faces, const std::vector<float>& rs,
                          const std::vector<int>& parents, const std::vector<Vec3>& joints, int head,
                          const HeadRegionOptions& o, std::vector<float>* share, HeadRegionStats* stats,
                          std::string* reason, const std::vector<char>* torso_joint = nullptr,
                          const Vec3* front = nullptr);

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
// "height" when there is no clean cut. In a skeleton with vroid names only the named joints ("J_Bip_...") seed
// the torso by weight, the free spring bones do not, and the front of the figure for the face check comes from the
// feet (foot -> toe base).
RigidHeadReport apply_rigid_head(const Skeleton& sk, const std::vector<Vec3>& verts, const std::vector<Face>& faces,
                                 const std::vector<Vec3>& joints, const std::string& mode,
                                 const HeadRegionOptions& o, std::vector<float>* rs);

}  // namespace gufo::unirig
