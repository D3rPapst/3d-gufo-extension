// TripoSG: hierarchical SDF grid extraction (after hierarchical_extract_geometry):
// a dense coarse grid, then per level a band of voxels around the surface
// (a corner near the surface or a sign change, dilated by `dilate` voxels) is re-queried
// at double resolution while everything else is interpolated from the coarser level. The
// final level is stored as IEEE half (512^3 = 256 MB) for the marching cubes.
// AI-assisted (Claude Code), 2026-11-12; sigmoid band test 2026-12-21.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gufo::triposg {

// Evaluates the decoder at `count` points (xyz interleaved); writes `count` values.
using SdfQuery = std::function<bool(const float* points, int count, std::vector<float>* values, std::string* error)>;

// Which lattice points count as "near the surface" (a voxel with such a corner is refined).
enum class SdfBandTest {
    // |value| < band (Hunyuan3D: band 0.98 on a decoder output saturating at +-1).
    abs_value,
    // TripoSG's find_candidates_band: |sigmoid(value) * 2 - 1| < 1 evaluated in FP16 as the
    // original does (value rounded to half, sigmoid rounded to half, then 2s - 1 rounded to
    // half). FP16 saturates the sigmoid, so this keeps about -9.01 < value < 8.32; `band` is
    // not used. The original's comparison runs on the logits it gets from the decoder
    // (-proj_out), the same values our decoder returns.
    sigmoid_fp16,
};

// True if `value` passes the band test (exposed for the tests).
bool sdf_near_surface(float value, SdfBandTest test, float band);

struct SdfGridOptions {
    std::vector<int> levels = {256, 512};  // samples per axis, each level double the previous
    float bounds = 1.005f;                 // cube [-bounds, bounds]^3, samples incl. both ends
    SdfBandTest band_test = SdfBandTest::abs_value;
    float band = 1.f;                      // abs_value: |value| < band marks a point as near
    int dilate = 1;                        // neighbourhood (in coarse voxels) added to the band
    float iso = 0.f;                       // level: band and sign tests use (value - iso), decoder sign convention
    std::size_t chunk = 1 << 20;           // points per query batch
    std::function<void(const std::string&)> progress;
    // Numeric progress: points of level `level` (0-based, of levels.size()) evaluated so far
    // and the points that level will evaluate (known when the level starts).
    std::function<void(int level, std::size_t done, std::size_t total)> progress_points;
};

struct SdfGridResult {
    std::vector<std::uint16_t> half;  // final level, half precision, index (ix * n + iy) * n + iz
    int n = 0;
    std::vector<std::size_t> queried_per_level;  // points evaluated per level
};

bool extract_sdf_grid(const SdfQuery& query, const SdfGridOptions& options, SdfGridResult* out, std::string* error);

}  // namespace gufo::triposg
