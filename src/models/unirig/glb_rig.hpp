// UniRig: reading the triangle meshes of a GLB (all scene nodes, world transforms applied) and writing
// the same GLB back with an armature: joint nodes, one skin per mesh node, JOINTS_0 / WEIGHTS_0 on every
// primitive. Everything else of the input (materials, textures, UVs, extras) is kept byte for byte.
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/models/unirig/prep.hpp"

namespace gufo::unirig {

struct GlbPrimitive {
    int node = 0, mesh = 0, primitive = 0;
    std::size_t first = 0, count = 0;   // range in GlbMeshes::positions
    std::array<double, 16> world{};     // column-major node world matrix
};

struct GlbMeshes {
    std::vector<std::uint8_t> json, bin;   // the input's chunks
    std::vector<Vec3> positions;           // world frame (glTF, Y up)
    std::vector<Face> faces;               // index positions
    std::vector<GlbPrimitive> primitives;
    std::vector<std::string> warnings;
};

bool read_glb_meshes(std::span<const std::uint8_t> glb, GlbMeshes* out, std::string* error);

struct RigBone {
    std::string name;
    int parent = -1;
    std::array<double, 3> head{};   // world frame (glTF)
};

// weights: per position (GlbMeshes::positions order) 4 joint indices and 4 weights.
bool write_rigged_glb(const GlbMeshes& in, const std::vector<RigBone>& bones,
                      const std::vector<std::array<std::uint16_t, 4>>& joints,
                      const std::vector<std::array<float, 4>>& weights, std::vector<std::uint8_t>* glb,
                      std::string* error);

}  // namespace gufo::unirig
