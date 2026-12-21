// Input images for the 3D models: small detached alpha islands (stray opaque pixels in the
// corners, specks left by a background remover) are cleared before any model computes its
// alpha bounding box. Every preprocessing (TRELLIS.2 alpha > 204, TripoSG alpha > 0,
// Hunyuan3D-2.1 alpha != 0, Hi3D / Direct3D-V3 / Paint getbbox) crops to the box of all
// opaque pixels, so four single corner pixels make the "object" the whole frame: the figure
// stays small (TripoSG, Hunyuan3D), TRELLIS.2 builds stray triangles at the corners and a
// flattened body.
// Islands = 8-connected components of alpha > 0. The largest island and every island with at
// least `keep_ratio` of its area stay; the others get alpha 0 (colour unchanged).
// AI-assisted (Claude Code), 2026-12-21.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gufo::models::gufo3d {

struct AlphaIslandStats {
    std::size_t islands = 0;          // components of alpha > 0
    std::size_t dropped = 0;          // islands cleared
    std::size_t dropped_pixels = 0;   // pixels cleared
};

// rgba: packed RGBA8, width * height * 4 bytes, changed in place.
AlphaIslandStats drop_alpha_islands(std::vector<std::uint8_t>* rgba, int width, int height, double keep_ratio = 0.005);

}  // namespace gufo::models::gufo3d
