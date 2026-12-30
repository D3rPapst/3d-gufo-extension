// Side-length limit for input images. Gufo limits the pixel count of a request image, not its
// aspect ratio, and the preprocessors pad the object's box to a square of its longer side, so a
// 100000 x 1 image would need a 100000^2 canvas. Every model of this package works at 518 to 1536
// px internally; 8192 px per side is far above any useful input and bounds the padded square
// (TripoSG and Hi3D add up to 20 %) to about 300 MB of RGB8.
// Written with AI assistance (Claude Code).
#pragma once

#include <string>

namespace gufo::models::gufo3d {

inline constexpr int kMaxImageSide = 8192;

// "" when both sides are 1..kMaxImageSide, else why not.
inline std::string image_side_error(int width, int height) {
    if (width <= 0 || height <= 0) return "empty image";
    if (width > kMaxImageSide || height > kMaxImageSide)
        return "image is " + std::to_string(width) + " x " + std::to_string(height) + " px; each side must be at most " +
               std::to_string(kMaxImageSide) + " px";
    return {};
}

}  // namespace gufo::models::gufo3d
