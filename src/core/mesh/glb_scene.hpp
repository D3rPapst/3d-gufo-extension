// Reading the triangle meshes of a GLB: all scene nodes with their world transforms applied, the
// primitives in order, and the input's JSON and BIN chunks kept byte for byte, so a caller can write
// the same file back with additions. Every index, size and offset goes through glb_checked.hpp.
// Used by the paint port of gufo3d_hunyuan (exported with gufo3d_mesh_print).
// Written with AI assistance (Claude Code).
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace gufo::mesh {

struct GlbPrimitive {
    int node = 0, mesh = 0, primitive = 0;
    std::size_t first = 0, count = 0;   // range in GlbMeshes::positions
    std::array<double, 16> world{};     // column-major node world matrix
};

struct GlbMeshes {
    using Vec3 = std::array<float, 3>;
    using Face = std::array<std::int32_t, 3>;
    std::vector<std::uint8_t> json, bin;   // the input's chunks
    std::vector<Vec3> positions;           // world frame (glTF, Y up)
    std::vector<Face> faces;               // index positions
    std::vector<GlbPrimitive> primitives;
    std::vector<std::string> warnings;
};

bool read_glb_meshes(std::span<const std::uint8_t> glb, GlbMeshes* out, std::string* error);

}  // namespace gufo::mesh
