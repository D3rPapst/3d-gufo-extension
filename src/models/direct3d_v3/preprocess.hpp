// Direct3D-V3: reference image as the image encoder sees it (direct3d/utils/image.py
// prepare_image + models/image_encoder.py):
//   * crop to the bounding box of alpha > 0 (unless under 0.1 % of the image is foreground),
//   * composite on grey 127 with uint8 truncation, channels reversed to BGR (kept from the
//     reference implementation), pad white (255) to a square, PIL BILINEAR resize to 1536,
//   * per stage: torch bicubic resize with antialiasing to the stage's image size, /255,
//     ImageNet normalisation (applied to the BGR channels, as in the original).
// The background is not removed here: the image must already carry alpha (BiRefNet is not
// ported; images without alpha count as all foreground, like the original).
// Written with AI assistance (Claude Code), 2026-12-13.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gufo::direct3d_v3 {

// Longest side of the square prepare_image pads the cutout to before the resize to 1536. It
// bounds the memory of that square for cutouts that are very long in one direction.
inline constexpr int kMaxCutoutSide = 16384;

// RGBA8 (width * height * 4 bytes) -> [1536 * 1536 * 3] uint8, BGR, row-major. False (with *error)
// for an empty image and for a cutout above kMaxCutoutSide.
bool prepare_image(const std::uint8_t* rgba, int width, int height, std::vector<std::uint8_t>* out, std::string* error);

// prepared (side x side x 3) -> CHW float [3, size, size], normalised.
std::vector<float> stage_pixels(const std::vector<std::uint8_t>& prepared, int side, int size);

// PIL Image.resize(BILINEAR) for 8-bit images (22-bit fixed point, horizontal pass first).
// Both resize functions are empty when the source is null or a size is not positive.
std::vector<std::uint8_t> resize_pil_bilinear(const std::uint8_t* pixels, int channels, int width, int height,
                                              int out_width, int out_height);

// torch.nn.functional.interpolate(mode="bicubic", align_corners=False, antialias=True) of one
// float plane [h, w] -> [out_h, out_w].
std::vector<float> resize_bicubic_aa(const float* plane, int width, int height, int out_width, int out_height);

}  // namespace gufo::direct3d_v3
