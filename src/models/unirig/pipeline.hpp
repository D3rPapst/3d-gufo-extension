// UniRig pipeline: GLB in -> skeleton (Michelangelo + OPT decoder) -> voxel skin prior -> skin network
// -> reskin onto the mesh -> top-4 weights -> the input GLB with armature and skin.
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "src/models/unirig/head_region.hpp"
#include "src/models/unirig/net.hpp"
#include "src/models/unirig/skeleton_check.hpp"
#include "src/models/unirig/skeleton.hpp"

namespace gufo::unirig {

struct RigOptions {
    std::uint64_t seed = 42;
    std::string cls = "articulationxl";   // skeleton class token: articulationxl | vroid
    bool greedy = false;
    int beams = 15;
    int max_new_tokens = 2048;
    // After skinning: vertices of the skull region get weight 1 on the head joint (see rigid_head()).
    // The server request resolves its default per class (default_rigid_head(): vroid on, articulationxl off).
    bool rigid_head = true;
    // How the region is found: "height" (above the head joint) or "connected" (what hangs together with the
    // skull, see head_region.hpp); "connected" falls back to "height" when there is no clean cut.
    std::string rigid_head_mode = "height";
    // An implausibly high head joint (check_head_joint, vroid names) is moved down before the skin step. The check
    // itself always runs and warns.
    bool fix_head_joint = false;
    // Free bones in the wrong place (check_stray_bones) lose their weights to the other bones. The check itself
    // always runs and warns.
    bool fix_stray_bones = false;
    // An implausible skeleton (check_skeleton, vroid names) is generated again with seed + 1, seed + 2, ..., at most
    // this many times; 0 = never. The whole run then uses the seed that gave the plausible skeleton.
    int retry_implausible = 0;
    // Complete humanoid (22 body + 30 hand joints, fixed tree) enforced by the grammar; needs a class with a parts
    // table (vroid). See Grammar::enable_full_hands().
    bool full_hands = false;
    const std::atomic<bool>* cancel = nullptr;
    // permille of the whole job
    std::function<void(const std::string& phase, int done, int total)> progress;
};

struct RigResult {
    std::vector<std::uint8_t> glb;
    Skeleton skeleton;               // normalised frame
    std::vector<int> tokens;
    std::size_t vertices = 0, faces = 0, welded_vertices = 0, voxels = 0;
    double seconds_prepare = 0, seconds_encode = 0, seconds_tokens = 0, seconds_voxel = 0, seconds_skin = 0,
           seconds_reskin = 0, seconds_export = 0;
    std::vector<std::string> warnings;
    RigidHeadReport rigid_head;      // used == "" when the option was off
    HeadJointCheck head_joint;       // head == -1: not checked (no vroid head joint)
    std::vector<StrayBone> stray_bones;
    SkeletonSearch skeleton_search;  // seed used, attempts, the check of the skeleton and the rejected attempts
};

bool rig_glb(SkeletonNet& skel, SkinNet& skin, std::span<const std::uint8_t> glb, const RigOptions& o, RigResult* out,
             std::string* error);

}  // namespace gufo::unirig
