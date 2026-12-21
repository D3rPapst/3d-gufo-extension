// TRELLIS.2: narrow-band dual-contouring remesh, the CPU counterpart of the original export
// step (o_voxel.postprocess.to_glb with remesh=True, remesh_band=1, remesh_project=0, which calls
// CuMesh remeshing.remesh_narrow_band_dc). The raw dual-grid mesh is replaced by the
// boundary of {x : UDF(x) < band voxels}: the unsigned distance to the raw triangles is
// evaluated on the corners of a sparse grid (8^3 bricks around the surface), corners closer
// than the band are inside, and one dual vertex per crossed cell (mean of the edge
// crossings) is joined into one quad per crossed grid edge. Every crossed edge has its four
// cells in the band, so the result is closed whatever holes, flipped or non-manifold
// triangles the raw mesh has.
//
// Two additions over the original, both on by default:
//  * fill_cavities: grid corners not reachable from the outside are inside, so only the outer
//    surface is kept (the band of a closed raw mesh otherwise also yields an inner, inward
//    facing offset shell, and the raw mesh's own interior pieces become hollow shells).
//  * well_composed: the sign field is repaired so that no grid face has two diagonal inside
//    corners and no cell has exactly two antipodal corners of one class (only corners are
//    added to the inside). On such a field every dual edge carries exactly two quads, so the
//    mesh is edge-manifold as well as closed (the original keeps the few non-manifold edges
//    of plain dual contouring).
// AI-assisted (Claude Code), 2026-12-21.
#pragma once

#include <cstddef>
#include <string>

#include "src/models/trellis2/mesh.hpp"

namespace gufo::trellis2 {

struct RemeshOptions {
    int resolution = 512;      // grid cells per unit (object cube [aabb_min, aabb_max])
    float band = 1.f;          // iso level of the UDF in cells (remesh_band)
    float aabb_min = -0.5f, aabb_max = 0.5f;
    bool fill_cavities = true;
    bool well_composed = true;
    int threads = 0;           // 0 = all OpenMP threads (at most 16)
};

struct RemeshStats {
    int resolution = 0;
    std::size_t bricks = 0;              // allocated 8^3 corner bricks
    std::size_t inside_corners = 0;      // UDF < band
    std::size_t cavity_corners = 0;      // not reachable from the outside, made inside
    std::size_t repaired_corners = 0;    // added to the inside by the well-composed repair
    std::size_t unresolved_cells = 0;    // critical cells the repair could not fix (0 expected)
    std::size_t cells = 0, quads = 0;
    std::size_t missing_quads = 0;       // crossed edges with a cell outside the band (0 expected)
    double seconds_udf = 0, seconds_flood = 0, seconds_repair = 0, seconds_contour = 0;
};

// Remeshes `in` (any triangle soup; orientation, holes and non-manifold edges do not matter).
// The result is wound counter-clockwise seen from outside.
Mesh remesh_narrow_band(const Mesh& in, const RemeshOptions& options, RemeshStats* stats = nullptr);

struct TopologyStats {
    std::size_t open_edges = 0;          // edges with one face
    std::size_t nonmanifold_edges = 0;   // edges with more than two faces
    std::size_t components = 0;          // vertex-connected components (over the faces)
    std::size_t degenerate_faces = 0;    // faces with a repeated vertex index
    bool watertight() const { return open_edges == 0 && nonmanifold_edges == 0; }
};
TopologyStats topology_stats(const Mesh& mesh);

// Raw mesh dump for offline tests: "GTRM", u32 vertices, u32 faces, f32 xyz..., u32 abc...
// (little endian). tools/trellis2/glb_to_dump.py writes the same format from a GLB.
bool write_mesh_dump(const Mesh& mesh, const std::string& path);
bool read_mesh_dump(const std::string& path, Mesh* mesh);

}  // namespace gufo::trellis2
