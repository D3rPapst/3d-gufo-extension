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
    float near = 0.95f;                        // |logit - iso| < near marks a point as well
    float iso = 0.f;                           // level (the original's mc_level); sign tests use value - iso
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
    float iso_level = 0.f;             // surface at value = iso_level; band and sign tests use (value - level)
    bool inside_positive = false;      // TripoSG decoder: negative inside
    // Local level: additionally raise the level by up to local_iso on small flat plateaus just above
    // the surface (0 < v <= local_iso, gradient < local_grad per coarse cell, 26-connected parts of at
    // most local_max_points coarse points): thin shells whose field hovers just above 0, like a rolled
    // trouser hem. The raise is a smooth weight (1 within 2 coarse cells, fading over one more), so the
    // extracted field stays continuous. 0 = off.
    float local_iso = 0.f;
    float local_grad = 0.3f;
    std::size_t local_max_points = 50000;
    // Blob guard for the local level: small (<= blob_max_points coarse points), shallow (minimum >=
    // blob_min_value) and compact (sqrt(smallest / largest principal variance) >= blob_min_ratio)
    // inside parts are near-zero blobs, not cloth: around each the weights fade out (0 within the
    // smallest radius, <= blob_max_radius coarse cells plus one, that keeps it separate on the coarse
    // grid, full again 3 cells further out). Flat fragments (hem or jacket pieces, hair strands) are
    // not guarded.
    bool blob_guard = true;
    std::size_t blob_max_points = 500;
    float blob_min_value = -1.5f;
    float blob_min_ratio = 0.3f;
    int blob_max_radius = 12;
    // Bridge guard for the local level: a plateau point that lies in a narrow open gap between two
    // solid bodies (spread fingers, an arm next to the body) is the ridge of that gap, not a shell
    // the decoder nearly predicted; raising the level there fills the gap (webbed fingers). Along
    // the 13 lattice directions (both ways) a point bridges when (1) in one direction both sides
    // hit the inside within bridge_gap coarse steps and reach a value below -bridge_wall within two
    // more steps (two solid walls; hem and jacket shells stay shallower), and (2) in one direction
    // both sides reach a value above bridge_open within bridge_reach steps without crossing the
    // inside (the gap is open to the outside on two opposite sides; the space behind a hem is not).
    // Such points do not raise the level, and the weights fade out around them (0 within
    // bridge_radius coarse cells, full again 2 cells further out).
    bool bridge_guard = true;
    int bridge_gap = 3;
    float bridge_wall = 0.6f;
    float bridge_open = 3.f;
    int bridge_reach = 8;
    float bridge_radius = 3.f;
    std::function<void(std::size_t blocks_done, std::size_t blocks_total)> progress;
};

struct RefineStats {
    std::size_t fine_points = 0;       // per axis
    std::size_t queried = 0;           // decoder queries (each fine point at most once; seams are shared)
    std::size_t band_cells = 0;        // coarse band cells (after dilation)
    std::size_t blocks = 0, blocks_meshed = 0;
    std::size_t skipped_quads = 0;     // DMC quads without four valid cells
    std::size_t near_miss_points = 0;  // coarse plateau points that raise the local level
    std::size_t plateau_parts = 0, plateau_parts_skipped = 0;  // plateau parts used / too large
    std::size_t blobs_guarded = 0;     // blobs kept at the base level (blob guard)
    std::size_t bridge_points = 0;     // plateau points in an open gap between two bodies (bridge guard), not raised
    std::size_t plateau_parts_bridging = 0;  // plateau parts with at least one such point
};

// coarse_half: nc^3 samples (index (x * nc + y) * nc + z) on [-bounds, bounds]; may be null with
// dense = true. The fine lattice has factor * (nc - 1) + 1 points per axis, fine point factor * i =
// coarse i; points off the coarse lattice outside the band are trilinear from the coarse grid.
bool refine_mesh_blockwise(const SdfQuery& query, const std::uint16_t* coarse_half, int nc, const RefineOptions& options,
                           Mesh* out, RefineStats* stats, std::string* error);

// Moves samples within `margin` of the level off it (to level +- margin, keeping the side), so no
// vertex lands exactly on a lattice point (coincident vertices of a half-quantised grid at a level
// like 0.5). Values are in the decoder's sign convention.
void nudge_off_level(std::vector<std::uint16_t>* half, float level, float margin = 1e-2f);

// In-place box dilation (Chebyshev radius r) of a n^3 byte mask (exposed for the tests).
void dilate_box(std::vector<std::uint8_t>* mask, std::size_t n, int r);

}  // namespace gufo::triposg
