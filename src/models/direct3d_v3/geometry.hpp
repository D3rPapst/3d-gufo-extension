// Direct3D-V3: CPU geometry around the transformer (see config.hpp for the code base):
//   * fit + voxelisation of the coarse mesh into 8^3 surface patches (utils/voxelization.py
//     mesh_patches + third_party/voxelization voxel_kernel.cu),
//   * the two window partitions of the split-window attention (sparse_atten.py
//     calc_window_partition) and the 3-axis RoPE table (SparseRotaryPositionEmbedder),
//   * sparse marching cubes on the sampled patches (utils/sparse_mc.py, classic 256-case table),
//   * hole filling (utils/fill_holes.py + third_party/fill_holes: boundary loops, ear clipping
//     with an edge-length limit).
// Written with AI assistance (Claude Code), 2026-12-13.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "src/models/trellis2/mesh.hpp"

namespace gufo::direct3d_v3 {

using Mesh = trellis2::Mesh;

struct PatchCoord {
    std::int32_t x = 0, y = 0, z = 0;
    bool operator==(const PatchCoord& o) const { return x == o.x && y == o.y && z == o.z; }
};

// Patches holding surface voxels of `mesh` (vertices already in the voxel frame [-0.5, 0.5]^3:
// sample i of an axis sits at i / (resolution - 1) - 0.5). A voxel i spans [i, i + 1] samples
// and counts when the triangle touches the closed cube (separating-axis test); every voxel also
// claims the patches of its +1 neighbours. Result in lexicographic (x, y, z) order like
// torch.nonzero. Large triangles are halved first (the union keeps the same voxels).
std::vector<PatchCoord> voxelize_patches(const Mesh& mesh, int resolution, int patch);

struct FitResult {
    std::vector<PatchCoord> coords;
    float scale = 1.f;     // the extra shrink of the max_tokens loop (1 = none)
    int attempts = 1;
};
// mesh_patches: centre the bounding box, longest side -> 1.9, times 0.5 (voxelize), and shrink by
// 0.99 while there are more than max_tokens patches. Fails when the mesh is empty or cannot fit.
bool fit_patches(const Mesh& mesh, int resolution, int patch, int max_tokens, FitResult* out, std::string* error);

// One window grid: tokens in window order (`order`, a permutation) and the length of each
// non-empty window in that order (calc_window_partition; the order inside a window is free).
struct WindowPartition {
    std::vector<std::int32_t> order;
    std::vector<std::int32_t> starts, lengths;
};
WindowPartition window_partition(const std::vector<PatchCoord>& coords, int window, int shift);

// RoPE angles [n, head_dim / 2]: pair p of a head rotates by coord[p / f] * theta^(-(p % f) / f),
// f = head_dim / 6 (x, y, z blocks of f frequencies; interleaved pairs (2p, 2p + 1)).
std::vector<float> rope_angles(const std::vector<PatchCoord>& coords, int head_dim, float theta = 10000.f);

// sparse_mc_infer without the hole filling: vertices in [-0.5, 0.5] (sample / (res - 1) - 0.5),
// one vertex per crossed sample edge (sorted by the packed edge key like torch.unique), faces in
// cube order. sdf: [n, patch^3] (local sample (i / p^2, i / p % p, i % p)), threshold subtracted.
struct McStats {
    std::size_t samples = 0, cubes = 0;
};
bool sparse_marching_cubes(const std::vector<PatchCoord>& coords, const float* sdf, int resolution, int patch,
                           float threshold, Mesh* out, McStats* stats, std::string* error);

// fill_holes_torch(vertices, faces, max_edge_length): drops faces with two boundary edges and
// the first face of each non-manifold edge, then closes boundary loops whose edges (and the new
// diagonals) are at most `max_edge` long by ear clipping (angle score, +10 for existing edges).
struct HoleStats {
    std::size_t removed_faces = 0, loops = 0, filled = 0, added_faces = 0;
};
HoleStats fill_holes(Mesh* mesh, float max_edge);

}  // namespace gufo::direct3d_v3
