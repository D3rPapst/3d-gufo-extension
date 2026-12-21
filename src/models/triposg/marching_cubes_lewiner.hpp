// TripoSG: Lewiner marching cubes (internal; use marching_cubes() with
// MarchingCubesMethod::lewiner).
// AI-assisted (Claude Code), 2026-12-21.
#pragma once

#include "src/models/triposg/marching_cubes.hpp"

namespace gufo::triposg::detail {

Mesh marching_cubes_lewiner(const ScalarGrid& grid, const MarchingCubesOptions& options);

}  // namespace gufo::triposg::detail
