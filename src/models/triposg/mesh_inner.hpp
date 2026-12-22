// TripoSG / Hunyuan3D: removes parts that lie completely inside the largest part (enclosed bubbles,
// inner walls, the inward-facing shell of a cavity). Marching cubes on a decoder field leaves
// such pieces where the field dips below the level inside the body; they are invisible but count
// as parts, add faces and confuse printing and rigging.
//
// Test: sampled face centroids of a part (all faces for small parts, an even spread of up to
// `samples` otherwise, moved by a tiny irrational offset off the lattice lines) are classified against the largest part by ray parity along +x, +y and +z
// (majority of the three, so a ray grazing an edge does not decide alone). A part is removed when
// at least `inside_share` of its samples are inside. Parts outside or crossing the largest part's
// surface stay.
// AI-assisted (Claude Code), 2026-12-22.
#pragma once

#include <cstddef>

#include "src/models/triposg/marching_cubes.hpp"

namespace gufo::triposg {

struct InnerPartsOptions {
    std::size_t samples = 32;    // face centroids tested per part
    double inside_share = 0.95;  // share of samples that must be inside
};

struct InnerPartsStats {
    std::size_t parts = 0;            // parts before
    std::size_t removed_parts = 0;
    std::size_t removed_faces = 0;
    double removed_area_share = 0.0;  // area of the removed parts / total area
};

// Rewrites *mesh without the enclosed parts (unused vertices dropped).
InnerPartsStats remove_inner_parts(Mesh* mesh, const InnerPartsOptions& options = {});

struct SmallPartsStats {
    std::size_t removed_parts = 0;
    std::size_t removed_faces = 0;
};

// Loose small parts (Hunyuan3D-2's FloaterRemover, pymeshlab nbfaceratio 0.005): parts with fewer
// faces than `ratio` times the faces of the largest part are removed (vertex-connected parts).
SmallPartsStats remove_small_parts(Mesh* mesh, double ratio = 0.005);

}  // namespace gufo::triposg
