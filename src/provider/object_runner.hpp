// gufo3d as an `object_generation` provider (Gufo's experimental media capability,
// <gufo/ext/experimental/object_generation.hpp>): the host-side glue between the core contract
// and the model runners (triposg::ObjektRunner).
//
// The enum below also names the three models of the companion package gufo3d_hunyuan
// (kHunyuan3d, kHunyuan3dMv, kHy3dPaint): that package registers their providers and brings their
// runners, and wraps them with CreateObjectRunner from here, so the request fields of all models
// are declared and checked in one place. This file is request plumbing of this project; it
// contains no model code.
//
// Everything here is CPU code without HIP, so it builds and is tested in a CPU build with a fake
// runner: the per-model field declarations (Capabilities), the request checks the host runs
// before queueing (ValidateRequest), the mapping of a request onto ObjektRequest, progress and
// cancellation, the print step and the encoded result. The HIP target (provider_hip.cpp) only
// loads the real runner and wraps it with CreateObjectRunner.
// Written with AI assistance (Claude Code).
#ifndef GUFO3D_PROVIDER_OBJECT_RUNNER_HPP_
#define GUFO3D_PROVIDER_OBJECT_RUNNER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gufo/ext/experimental/object_generation.hpp>

#include "src/models/triposg/runner.hpp"

namespace gufo::models::gufo3d {

namespace experimental = gufo::ext::experimental;

enum class Model { kTriposg, kTrellis2, kHunyuan3d, kHunyuan3dMv, kHi3d, kDirect3dV3, kUnirig, kHy3dPaint };

/// Provider ID (manifest `providers[].id`) and public model ID of a model.
[[nodiscard]] std::string_view ProviderId(Model model);
[[nodiscard]] std::string_view PublicModelId(Model model);

/// Most extra views a TRELLIS.2 / Hunyuan3D-2mv request may carry in `gufo.view_2` .. `gufo.view_4`.
inline constexpr int kMaxExtraViews = 3;

/// Hunyuan3D-2mv views of a request: `image` is the view named by `gufo.image_view` (default
/// front); `gufo.view_front` / `view_left` / `view_back` / `view_right` name further views;
/// `gufo.view_2` .. `gufo.view_4` are the positional form (left, back, right - the reference's
/// order front, left, back, right, and the field names TRELLIS.2 uses). A view given twice fails.
/// Fills out->view_ids (index of `rgba`, then of each more_views entry) and out->more_views.
[[nodiscard]] bool MapHunyuan3dMvViews(const ext::ParsedOptions& options, triposg::ObjektRequest* out,
                                       std::string* field, std::string* error);

/// Request fields and `gufo` options of a model. `resolutions` lists the accepted
/// `gufo.resolution` values for the help text; the check itself asks the loaded runner.
[[nodiscard]] experimental::ObjectGenerationCapabilities CapabilitiesFor(Model model);

/// Bytes of a data URL (`data:<type>;base64,<payload>`) or of plain base64; nullopt when the
/// text is not valid base64.
[[nodiscard]] std::optional<std::vector<std::uint8_t>> DecodeDataUrl(std::string_view text);

/// Print-step tuning; production uses the defaults of gufo::mesh::PrintOptions. Tests lower the
/// grid so the CPU step takes milliseconds.
struct PrintTuning {
  int grid = 0;  // 0 = PrintOptions default (720)
};

/// The ObjectGenerationRunner of one loaded model.
class ObjectRunner final : public experimental::ObjectGenerationRunner {
public:
  ObjectRunner(Model model, std::unique_ptr<triposg::ObjektRunner> runner,
               PrintTuning tuning = {});

  [[nodiscard]] bool Generate(const experimental::ObjectGenerationRequest& request,
                              const ext::CancellationCheck& is_cancelled,
                              const experimental::MediaProgress& progress,
                              experimental::ObjectGenerationResult* result,
                              std::string* error) override;
  [[nodiscard]] experimental::ObjectGenerationCapabilities Capabilities() const override;
  [[nodiscard]] bool ValidateRequest(const experimental::ObjectGenerationRequest& request,
                                     std::string* field, std::string* error) const override;
  [[nodiscard]] std::string ModelId() const override;

  /// The ObjektRequest a validated request runs as (exposed for the tests).
  [[nodiscard]] bool MapRequest(const experimental::ObjectGenerationRequest& request,
                                triposg::ObjektRequest* out, std::string* field,
                                std::string* error) const;

private:
  Model model_;
  std::unique_ptr<triposg::ObjektRunner> runner_;
  PrintTuning tuning_;
};

/// Wraps a loaded runner; null `runner` gives null.
[[nodiscard]] std::unique_ptr<experimental::ObjectGenerationRunner> CreateObjectRunner(
    Model model, std::unique_ptr<triposg::ObjektRunner> runner);

}  // namespace gufo::models::gufo3d

#endif  // GUFO3D_PROVIDER_OBJECT_RUNNER_HPP_
