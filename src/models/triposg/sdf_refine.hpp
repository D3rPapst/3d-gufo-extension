// TripoSG: geometry extraction beyond the 512 grid of sdf_grid.hpp.
//
// 1. extract_flash_grid: the original's default path (flash_extract_geometry): a dense 64^3
//    grid, then 127, 253 and 505 points per axis; each level queries only the points near the
//    previous level's surface (sign change to one of the 6 neighbours or |value| < 0.95,
//    dilated by 2 coarse points on the intermediate levels and by 2 fine points on the last).
//    Points that are not queried stay NaN in the final grid (no interpolation); the original
//    then runs dual marching cubes (dual_marching_cubes.hpp), which skips NaN cells.
//
// 2. refine_mesh_blockwise: one more band level on top of a coarse grid, `factor` fine cells per
//    coarse cell (512 -> 1023 points per axis for "1024", factor 3 -> 1534 for "1536", factor 4 ->
//    2045 for "2048") without ever holding the fine grid: the fine lattice is processed
//    in blocks of coarse cells; per block the band points (the same band rule as
//    extract_sdf_grid) are queried, everything else is interpolated from the coarse grid, and
//    the block is meshed right away (marching cubes with welded block seams, or dual marching
//    cubes with a cell cache). With `dense` every fine point is queried (reference, no coarse
//    grid needed).
// AI-assisted (Claude Code), 2026-12-21.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "src/models/triposg/marching_cubes.hpp"
#include "src/models/triposg/sdf_grid.hpp"

namespace gufo::triposg {

// IEEE half quiet NaN (ScalarGrid::float_to_half maps NaN to infinity).
constexpr std::uint16_t kHalfNaN = 0x7E00;

struct FlashGridOptions {
    float bounds = 1.005f;                     // the pipeline passes 1.005 (flash default 1.01)
    std::vector<int> points = {64, 127, 253, 505};  // octree depth 9, min resolution 63, mini grids 4
    float near = 0.95f;                        // |logit| < near marks a point as well
    std::size_t chunk = 1 << 18;               // points per query call
    std::function<void(int level, std::size_t done, std::size_t total)> progress_points;
};

// Final grid in out->half (NaN where not queried), out->n = points.back().
bool extract_flash_grid(const SdfQuery& query, const FlashGridOptions& options, SdfGridResult* out, std::string* error);

enum class SurfaceMethod { mc_classic, mc_join, mc_lewiner, dmc };

struct RefineOptions {
    float bounds = 1.005f;
    SdfBandTest band_test = SdfBandTest::sigmoid_fp16;
    float band = 1.f;
    int dilate = 2;                    // coarse cells added around the band
    int factor = 2;                    // fine cells per coarse cell (2, 3, 4, ...)
    bool dense = false;                // query every fine point (reference)
    int block_cells = 0;               // coarse cells per block edge (0: 32 / factor, at least 4)
    std::size_t batch_points = 1 << 18;  // query this many points at once (several blocks)
    SurfaceMethod method = SurfaceMethod::mc_lewiner;
    float iso_level = 0.f;
    bool inside_positive = false;      // TripoSG decoder: negative inside
    std::function<void(std::size_t blocks_done, std::size_t blocks_total)> progress;
};

struct RefineStats {
    std::size_t fine_points = 0;       // per axis
    std::size_t queried = 0;           // decoder queries (each fine point at most once; seams are shared)
    std::size_t band_cells = 0;        // coarse band cells (after dilation)
    std::size_t blocks = 0, blocks_meshed = 0;
    std::size_t skipped_quads = 0;     // DMC quads without four valid cells
};

// coarse_half: nc^3 samples (index (x * nc + y) * nc + z) on [-bounds, bounds]; may be null with
// dense = true. The fine lattice has factor * (nc - 1) + 1 points per axis, fine point factor * i =
// coarse i; points off the coarse lattice outside the band are trilinear from the coarse grid.
bool refine_mesh_blockwise(const SdfQuery& query, const std::uint16_t* coarse_half, int nc, const RefineOptions& options,
                           Mesh* out, RefineStats* stats, std::string* error);

// In-place box dilation (Chebyshev radius r) of a n^3 byte mask (exposed for the tests).
void dilate_box(std::vector<std::uint8_t>* mask, std::size_t n, int r);

}  // namespace gufo::triposg
