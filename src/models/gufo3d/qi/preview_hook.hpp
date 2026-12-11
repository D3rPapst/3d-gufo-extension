#ifndef GUFO_MODELS_GUFO3D_QI_PREVIEW_HOOK_HPP_
#define GUFO_MODELS_GUFO3D_QI_PREVIEW_HOOK_HPP_

// Live-preview hook of the vendored Qwen-Image runtime. gufo-studio-windows takes it from its
// extension API (ext::PreviewSink); upstream Gufo has no such type, and the 3D models never
// set it, so the vendored copy carries its own definition (same shape, unused here).
// Written with AI assistance (Claude Code).
#include <functional>
#include <span>

namespace gufo::models {

/// The sampler's current estimate of the clean latent, handed to a live preview.
struct LatentPreview {
  int step{0};
  int steps{0};
  int frames{1};
  int height{0};
  int width{0};
  int channels{0};
  bool channel_major{false};
  std::span<const float> data;
};

/// Optional live preview of a running generation; never changes the result.
struct PreviewHook {
  std::function<bool(int step, int steps)> wanted;
  std::function<void(const LatentPreview&)> publish;

  [[nodiscard]] bool Wants(int step, int steps) const {
    return wanted && publish && wanted(step, steps);
  }
};

}  // namespace gufo::models
#endif
