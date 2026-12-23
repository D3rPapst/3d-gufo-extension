// TripoSG: DINOv2 position table for an input size other than the baked 224 px one
// (request option gufo.image_size). The trained table has 1 + 37 * 37 rows (518 px); other
// grids are resampled like transformers' Dinov2Embeddings.interpolate_pos_encoding: the CLS
// row is kept, the patch rows are resized with PyTorch's bicubic kernel (A = -0.75,
// align_corners = False, no antialiasing). No dependencies (CPU tests build it alone).
// AI-assisted (Claude Code), 2026-12-22.
#pragma once

#include <string>
#include <vector>

namespace gufo::triposg {

// Input sizes the pipeline accepts: the multiples of the patch size 14 from 224 (the original's,
// default) to 518 (the size of the trained table); all but 224 are experimental.
bool valid_image_size(int size);

// table: [1 + n_in * n_in, width] (CLS row first, patches row-major y, x) -> [1 + n_out * n_out, width].
// scale_mode true: scale_factor = (n_out + 0.1) / n_in (transformers 4.45, what the converter
// baked into position_embeddings_224); false: size = (n_out, n_out). n_out == n_in returns the
// table unchanged in both modes.
std::vector<float> dinov2_resample_positions(const std::vector<float>& table, int n_in, int n_out, int width,
                                             bool scale_mode = true);

// The table for `grid` patches per side: `baked` when grid == baked_grid (bit-identical to the
// default path), `trained` when grid == trained_grid, else resampled from `trained`. Fails when
// the trained table is needed but absent or of the wrong size.
bool dinov2_positions_for_grid(int grid, const std::vector<float>& baked, int baked_grid, const std::vector<float>& trained,
                               int trained_grid, int width, std::vector<float>* out, std::string* error);

}  // namespace gufo::triposg
