// TripoSG: dual marching cubes (Nielson, "Dual Marching Cubes", IEEE Visualization 2004) as
// used by the original's default extraction path (flash_extract_geometry + DiffDMC).
// Written from the paper's description, no code taken from other implementations.
//
// One vertex per surface patch of a cell (a cell holds 1-4 patches): the mean of the patch's
// edge crossings. Every lattice edge with a sign change yields a quad joining the patch
// vertices of its four cells (split into two triangles along the shorter diagonal). The
// patches of a cell are found from its faces: a face with two crossings joins them, a face
// with four crossings (ambiguous) is resolved with the asymptotic decider, which depends only
// on the four face values, so both cells of a face agree and the surface is closed. The
// interior ambiguity of a cell (tunnel cases) is not resolved: such a cell gets one patch.
//
// Samples may be NaN (not queried, as the original's flash path): a cell with a NaN corner has
// no vertex and the quads that need it are skipped (counted in skipped_quads).
// AI-assisted (Claude Code), 2026-12-21.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "src/models/triposg/marching_cubes.hpp"

namespace gufo::triposg {

struct DmcOptions {
    float iso_level = 0.f;
    // As MarchingCubesOptions::inside_positive: false for the TripoSG decoder (negative inside).
    bool inside_positive = false;
};

// Dense samples of a box of lattice points [origin, origin + size) of a larger grid, FP32 or
// IEEE half, index ((x - ox) * sy + (y - oy)) * sz + (z - oz).
struct DmcBlockView {
    const float* values = nullptr;
    const std::uint16_t* half_values = nullptr;
    long origin[3] = {0, 0, 0};
    long size[3] = {0, 0, 0};
    float at(long x, long y, long z) const {
        const std::size_t i = (static_cast<std::size_t>(x - origin[0]) * static_cast<std::size_t>(size[1]) +
                               static_cast<std::size_t>(y - origin[1])) *
                                  static_cast<std::size_t>(size[2]) +
                              static_cast<std::size_t>(z - origin[2]);
        return values ? values[i] : ScalarGrid::half_to_float(half_values[i]);
    }
    bool contains(long x, long y, long z) const {
        return x >= origin[0] && y >= origin[1] && z >= origin[2] && x < origin[0] + size[0] && y < origin[1] + size[1] &&
               z < origin[2] + size[2];
    }
};

// Builds one mesh from blocks of a grid with `points[a]` samples per axis spanning
// [min[a], max[a]] (sample 0 at min, sample n-1 at max). Cell vertices are cached by cell, so
// blocks may overlap and may be added in any order; each lattice edge must be added once.
class DmcBuilder {
public:
    DmcBuilder(const DmcOptions& options, const long points[3], const float min[3], const float max[3]);
    // Emits the quads of the lattice edges whose lower end p satisfies lo <= p < hi (per axis).
    // The view must hold the lattice points [lo - 1, hi] (clipped to the grid) on every axis.
    void add_block(const DmcBlockView& view, const long lo[3], const long hi[3]);
    Mesh take();
    std::size_t skipped_quads() const { return skipped_; }
    std::size_t cells() const { return cells_.size(); }

private:
    struct CellInfo {
        std::uint32_t first_vertex = 0;  // UINT32_MAX: cell has a NaN corner
        std::uint8_t edge_patch[12];     // patch of each local edge (255: no crossing)
    };
    const CellInfo& cell(const DmcBlockView& view, long x, long y, long z);
    float value(const DmcBlockView& view, long x, long y, long z) const;

    DmcOptions o_;
    long n_[3];
    float min_[3], step_[3];
    std::unordered_map<std::uint64_t, CellInfo> cells_;
    Mesh mesh_;
    std::size_t skipped_ = 0;
};

// Whole grid in one block.
Mesh dual_marching_cubes(const ScalarGrid& grid, const DmcOptions& options = {}, std::size_t* skipped_quads = nullptr);

}  // namespace gufo::triposg
