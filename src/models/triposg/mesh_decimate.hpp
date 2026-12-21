// TripoSG: mesh simplification by quadric-error edge collapse (Garland-Heckbert),
// for the `max_faces` request parameter. Closed meshes stay closed; collapses that
// would flip a triangle are rejected. Degenerate faces are dropped and unused
// vertices removed.
// AI-assisted (Claude Code), 2026-11-12.
#pragma once

#include <cstddef>

#include "src/models/triposg/marching_cubes.hpp"

namespace gufo::triposg {

struct DecimateOptions {
    std::size_t target_faces = 200000;
    // Maximum quadric error allowed for a collapse (relative to the bbox diagonal squared);
    // 0 = no limit (keep collapsing until the target is reached).
    double max_error = 0.0;
    // CuMesh-style cost (TRELLIS.2 export, cumesh simplify_step): the quadric of the planes of
    // the faces currently around the edge (memoryless, not accumulated since the start), plus
    // edge_length_weight * length^2 plus skinny_weight * (1 - shape quality) * length^2 of the
    // triangles after the collapse. The length term makes flat and gently curved regions
    // decimate evenly instead of ending as a few large triangles while detail keeps the budget.
    // All 0 / false = the classic accumulated quadric (TripoSG, Hunyuan3D).
    bool memoryless = false;
    double edge_length_weight = 0.0;   // CuMesh default 1e-2 (object units, object ~ unit cube)
    double skinny_weight = 0.0;        // CuMesh default 1e-3
};

Mesh decimate(const Mesh& mesh, const DecimateOptions& options);

// Removes vertices referenced by no face and faces with repeated vertices.
Mesh compact(const Mesh& mesh);

}  // namespace gufo::triposg
