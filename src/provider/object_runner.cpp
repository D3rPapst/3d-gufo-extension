// gufo3d object_generation provider: host-side glue (see object_runner.hpp).
// Written with AI assistance (Claude Code).
#include "src/provider/object_runner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <span>
#include <stop_token>
#include <thread>
#include <utility>

#include <gufo/ext/image.hpp>

#include "src/core/image/alpha_islands.hpp"
#include "src/core/mesh/print_ready.hpp"
#include "src/models/unirig/skeleton.hpp"
#include "src/models/unirig/skeleton_check.hpp"

namespace gufo::models::gufo3d {
namespace {

using ext::OptionSpec;
using ext::OptionType;
using experimental::MediaSupport;

constexpr const char* kViewOptions[kMaxExtraViews] = {"view_2", "view_3", "view_4"};
// Hunyuan3D-2mv: named views (index = view id) and the tags of the positional view_2..4.
constexpr const char* kNamedViewOptions[4] = {"view_front", "view_left", "view_back", "view_right"};
constexpr const char* kViewTags[4] = {"front", "left", "back", "right"};
constexpr int kMaxSteps = 200;
constexpr double kMaxGuidance = 30.0;
constexpr std::int64_t kMaxFaces = 5'000'000;
constexpr std::int64_t kDefaultMaxFaces = 200'000;
constexpr std::int64_t kDirect3dDefaultFaces = 4'000'000;   // DEFAULT_TARGET_FACES of Direct3D-V3
constexpr std::int64_t kDirect3dMinFaces = 10'000;
constexpr std::int64_t kDirect3dMaxTokens = 180'000;
constexpr std::int64_t kMaxTextureSize = 4096;
constexpr double kDefaultEyeHeightMm = 28.0;

OptionSpec Option(const char* name, OptionType type, const char* help) {
  return OptionSpec{.name = name, .type = type, .commands = {}, .help = help};
}

bool Fail(const std::string& name, std::string message, std::string* field, std::string* error) {
  if (field) *field = name;
  if (error) *error = std::move(message);
  return false;
}

template <typename T>
const T* Find(const ext::ParsedOptions& options, std::string_view name) {
  return ext::FindOption<T>(options, name);
}

// Share of the whole job for a phase of the fork's runners (gufo serve objekt), so the job's
// progress rises steadily instead of restarting at every phase.
int ProgressPercent(std::string_view phase, std::uint64_t completed, std::uint64_t total) {
  const double f = total > 0 ? std::clamp(static_cast<double>(completed) / static_cast<double>(total), 0.0, 1.0) : 0.0;
  double lo = 0, hi = 100;
  if (phase == "load") { lo = 0; hi = 1; }
  else if (phase == "encode") { lo = 1; hi = 4; }
  else if (phase == "denoise") { lo = 4; hi = 55; }
  else if (phase == "structure") { lo = 4; hi = 20; }
  else if (phase == "shape") { lo = 20; hi = 35; }
  else if (phase == "upsample") { lo = 35; hi = 37; }
  else if (phase == "shape_hq") { lo = 37; hi = 55; }
  else if (phase == "texture") { lo = 60; hi = 90; }
  else if (phase == "decode") { lo = 55; hi = 90; }
  else if (phase == "mesh") { lo = 90; hi = 97; }
  else if (phase == "export") { lo = 97; hi = 98; }
  else if (phase == "print") { lo = 98; hi = 99; }
  return static_cast<int>(lo + (hi - lo) * f);
}

std::string JsonString(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof buffer, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
          out += buffer;
        } else {
          out += c;
        }
    }
  }
  return out + "\"";
}

std::string JsonNumber(double value) {
  if (!std::isfinite(value)) return "null";
  char buffer[64];
  std::snprintf(buffer, sizeof buffer, "%.6g", value);
  return buffer;
}

// Decodes one image option (data URL or base64 PNG/JPEG/WebP) with Gufo's decoder.
bool DecodeView(const std::string& name, const std::string& text, triposg::ObjektView* view,
                std::string* field, std::string* error) {
  const auto bytes = DecodeDataUrl(text);
  if (!bytes || bytes->empty())
    return Fail("gufo." + name, "gufo." + name + " must be a base64 image or a data URL", field, error);
  try {
    auto decoded = core::DecodeImageRgba(std::span<const std::uint8_t>(*bytes));
    view->width = static_cast<int>(decoded.width);
    view->height = static_cast<int>(decoded.height);
    view->rgba = std::move(decoded.rgba);
  } catch (const std::exception& e) {
    return Fail("gufo." + name, "gufo." + name + ": " + e.what(), field, error);
  }
  return true;
}

bool PrintRequested(const experimental::ObjectGenerationRequest& request) {
  if (request.format == "stl") return true;
  const bool* print = Find<bool>(request.options, "print_ready");
  return print != nullptr && *print;
}

}  // namespace

std::string_view ProviderId(Model model) {
  switch (model) {
    case Model::kTriposg: return "triposg";
    case Model::kTrellis2: return "trellis2";
    case Model::kHunyuan3d: return "hunyuan3d";
    case Model::kHunyuan3dMv: return "hunyuan3d_mv";
    case Model::kHi3d: return "hi3d";
    case Model::kDirect3dV3: return "direct3d";
    case Model::kUnirig: return "unirig";
    case Model::kHy3dPaint: return "hy3dpaint";
  }
  return {};
}

std::string_view PublicModelId(Model model) {
  if (model == Model::kHunyuan3d) return "hunyuan3d-2.1";
  if (model == Model::kHunyuan3dMv) return "hunyuan3d-2mv";
  if (model == Model::kDirect3dV3) return "direct3d-v3";
  if (model == Model::kHy3dPaint) return "hunyuan3d-2.1-paint";
  return ProviderId(model);
}

experimental::ObjectGenerationCapabilities CapabilitiesFor(Model model) {
  experimental::ObjectGenerationCapabilities c;
  if (model == Model::kUnirig) {
    // Rigging: a mesh in (gufo.mesh, or `mesh` on POST /v1/3d/rig), the same GLB with skeleton and skin out.
    c.prompt = MediaSupport::kUnsupported;
    c.image = MediaSupport::kUnsupported;
    c.seed = true;
    c.steps = false;
    c.guidance = false;
    c.formats = {"glb"};
    c.request_options.push_back(Option("mesh", OptionType::kString,
                                       "Required: the mesh to rig, base64 GLB or a data URL (geometry, UVs and textures are kept)"));
    c.request_options.push_back(Option("skeleton_class", OptionType::kString,
                                       "Skeleton style token: articulationxl (default, any object) or vroid (humanoid with fingers, VRoid bone names)"));
    c.request_options.push_back(Option("rigid_head", OptionType::kBoolean,
                                       "true: the whole head (hair, glasses) follows the head bone 100 %; false = raw network weights. Default: true for vroid, false for articulationxl"));
    c.request_options.push_back(Option("rigid_head_mode", OptionType::kString,
                                       "How rigid_head finds the head: height (everything above the head joint) or connected (what hangs together with the skull: beard, ears, hair; soft seam at the collar; falls back to height without a clean cut). Default: connected for vroid, height for articulationxl"));
    c.request_options.push_back(Option("fix_head_joint", OptionType::kBoolean,
                                       "true: a head joint the skeleton network put implausibly high (more than 30 % of the way from the neck joint to the crown; vroid) is moved down to 10 % before skinning. The check itself always runs and warns. Default: true for vroid"));
    c.request_options.push_back(Option("fix_stray_bones", OptionType::kBoolean,
                                       "true: a free bone that hangs on the end of a limb but is the strongest bone of vertices far away (vroid) loses its weight to the other bones. The check itself always runs and warns. Default: true for vroid"));
    c.request_options.push_back(Option("retry_implausible", OptionType::kInteger,
                                       "0..10: when the skeleton is not a plausible humanoid (spine chain not rising, hips or neck far too low, feet too high, sides swapped; vroid) it is generated again with seed + 1, seed + 2, ..., at most this many times; the response names rig.seed_used, rig.attempts and the rejected reasons. 0 = never. Default: 3 for vroid"));
    c.request_options.push_back(Option("full_hands", OptionType::kBoolean,
                                       "true: the skeleton grammar enforces the complete vroid humanoid, 22 body and 30 finger joints (five chains of three per hand). Only with skeleton_class vroid. Default: false"));
    return c;
  }
  if (model == Model::kHy3dPaint) {
    // Texturing: a mesh in (gufo.mesh, or `mesh` on POST /v1/3d/paint) and 1..4 reference images
    // (image, gufo.view_2..4); the same geometry with UVs and baked PBR textures out.
    c.prompt = MediaSupport::kUnsupported;
    c.image = MediaSupport::kRequired;
    c.seed = true;
    c.steps = true;
    c.guidance = true;
    c.formats = {"glb"};
    auto& o = c.request_options;
    o.push_back(Option("mesh", OptionType::kString,
                       "Required: the mesh to paint, base64 GLB or a data URL (positions and triangles are kept; UV seams "
                       "duplicate vertices)"));
    for (const char* name : kViewOptions)
      o.push_back(Option(name, OptionType::kString, "A further reference image (base64 PNG/JPEG/WebP or a data URL)"));
    o.push_back(Option("views", OptionType::kInteger, "Views of the multiview diffusion: 6 (default) .. 9"));
    o.push_back(Option("resolution", OptionType::kInteger, "View size of the multiview diffusion: 512 (default) or 768"));
    o.push_back(Option("super_resolution", OptionType::kBoolean, "Default true: RealESRGAN x4 on the views before baking"));
    o.push_back(Option("pbr", OptionType::kBoolean, "Default true: also bake metallic / roughness"));
    o.push_back(Option("all_references", OptionType::kBoolean,
                       "Default true: every reference image goes into the reference attention; false = only the first "
                       "(like the original pipeline)"));
    return c;
  }
  c.prompt = MediaSupport::kUnsupported;
  c.image = MediaSupport::kRequired;
  c.seed = true;
  c.steps = true;
  // TRELLIS.2 and Hi3D sample without classifier-free guidance.
  // Hunyuan3D-2mv: CFG scale (normal) or the guidance input of the distilled DiT (turbo).
  c.guidance = model == Model::kTriposg || model == Model::kHunyuan3d || model == Model::kHunyuan3dMv ||
               model == Model::kDirect3dV3;
  // glb: the model's mesh (or the print GLB with print_ready); stl: the print step's STL.
  c.formats = {"glb", "stl"};
  auto& o = c.request_options;
  const char* resolution_help =
      model == Model::kTriposg    ? "Marching-cubes grid: 256, 512, 1024 (default), 1536 or 2048"
      : model == Model::kHunyuan3d || model == Model::kHunyuan3dMv ? "Decoding grid: 256, 384 or 512 (default)"
      : model == Model::kHi3d      ? "Refinement ladder: 512, 1024 (default) or 1536"
      : model == Model::kDirect3dV3 ? "Last stage of the cascade: 512, 1024 (default) or 1536 (when shape_transformers_1536 is installed)"
                                   : "512 (default; 256 runs as 512), or 1024 / 1536 when the 1024 flows are installed";
  o.push_back(Option("resolution", OptionType::kInteger, resolution_help));
  if (model == Model::kDirect3dV3)
    o.push_back(Option("max_faces", OptionType::kInteger,
                       "Simplify the final mesh to at most this many faces (default 4000000 like the original, 10000..5000000, 0 = keep all)"));
  else
    o.push_back(Option("max_faces", OptionType::kInteger, "Decimate the mesh to at most this many faces (default 200000, 0 = keep all)"));
  if (model == Model::kTriposg) {
    o.push_back(Option("image_size", OptionType::kInteger,
                       "Experimental: size of the image the DINOv2 encoder sees, 224 (default, as the original) or another multiple of 14 "
                       "up to 518 (238, 252, ..., 518); the model was not trained with the larger sizes, results may be better or worse"));
    o.push_back(Option("num_tokens", OptionType::kInteger,
                       "Experimental: latent tokens, 2048 (default, as trained) or 4096 (about four times the sampling time)"));
  }
  if (model == Model::kTrellis2) {
    o.push_back(Option("texture", OptionType::kBoolean,
                       "Run the texture flow (needs a server started with --trellis2-texture)"));
    o.push_back(Option("texture_size", OptionType::kInteger,
                       "With texture: 0 = vertex colours, else baked PBR textures of this size (default 1024, max 4096)"));
    o.push_back(Option("multi_mode", OptionType::kString,
                       "Several views: stochastic (default) or multidiffusion"));
    o.push_back(Option("metallic_scale", OptionType::kNumber,
                       "With texture: factor on the predicted metallic, 0..1 (default 1 = as the model; the 1024 / 1536 "
                       "texture flow often predicts metal on cloth, 0 = no metal)"));
    for (const char* name : kViewOptions)
      o.push_back(Option(name, OptionType::kString,
                         "A further view of the same object: base64 PNG with alpha or a data URL"));
  }
  if (model == Model::kHunyuan3dMv) {
    o.push_back(Option("image_view", OptionType::kString,
                       "Which view `image` shows: front (default), left, back or right"));
    for (const char* name : kNamedViewOptions)
      o.push_back(Option(name, OptionType::kString,
                         "A further view of the same object from that side (base64 PNG with alpha or a data URL)"));
    for (const char* name : kViewOptions)
      o.push_back(Option(name, OptionType::kString,
                         "Positional further view: view_2 = left, view_3 = back, view_4 = right (as the reference order "
                         "front, left, back, right)"));
  }
  if (model == Model::kHi3d || model == Model::kDirect3dV3)
    o.push_back(Option("mesh", OptionType::kString,
                       model == Model::kHi3d
                           ? "Required: the coarse mesh to refine, base64 GLB or a data URL (for example a hunyuan3d-2.1 result)"
                           : "Required: the coarse mesh, aligned with the image (Y up, front towards +Z), base64 GLB or a data URL "
                             "(for example a hunyuan3d-2.1 result of the same image)"));
  if (model == Model::kDirect3dV3)
    o.push_back(Option("max_tokens", OptionType::kInteger,
                       "Most sparse tokens (8^3 SDF patches) per stage, 1..180000 (default 180000); fewer save memory and time, "
                       "the mesh is shrunk to fit"));
  o.push_back(Option("print_ready", OptionType::kBoolean,
                     "Run the print step: one watertight body in millimetres (response_format stl always does)"));
  o.push_back(Option("print_height_mm", OptionType::kNumber, "Print step: total height in mm (1..2000)"));
  o.push_back(Option("print_eye_height_mm", OptionType::kNumber,
                     "Print step: sole-to-eye height in mm (1..2000; default 28 when no height is given)"));
  o.push_back(Option("print_eye_ratio", OptionType::kNumber, "Print step: eye height as share of the body height (0.5..1, default 0.93)"));
  return c;
}

std::optional<std::vector<std::uint8_t>> DecodeDataUrl(std::string_view text) {
  if (text.starts_with("data:")) {
    const auto comma = text.find(',');
    if (comma == std::string_view::npos || text.substr(0, comma).find(";base64") == std::string_view::npos)
      return std::nullopt;
    text.remove_prefix(comma + 1);
  }
  std::vector<std::uint8_t> out;
  out.reserve(text.size() / 4 * 3);
  std::uint32_t buffer = 0;
  int bits = 0;
  bool padding = false;
  for (const char c : text) {
    int value;
    if (c >= 'A' && c <= 'Z') value = c - 'A';
    else if (c >= 'a' && c <= 'z') value = c - 'a' + 26;
    else if (c >= '0' && c <= '9') value = c - '0' + 52;
    else if (c == '+' || c == '-') value = 62;
    else if (c == '/' || c == '_') value = 63;
    else if (c == '=') { padding = true; continue; }
    else if (c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
    else return std::nullopt;
    if (padding) return std::nullopt;  // data after '='
    buffer = (buffer << 6) | static_cast<std::uint32_t>(value);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<std::uint8_t>((buffer >> bits) & 0xFFu));
    }
  }
  if (bits >= 6) return std::nullopt;  // one dangling character is not base64
  return out;
}

ObjectRunner::ObjectRunner(Model model, std::unique_ptr<triposg::ObjektRunner> runner, PrintTuning tuning)
    : model_(model), runner_(std::move(runner)), tuning_(tuning) {}

experimental::ObjectGenerationCapabilities ObjectRunner::Capabilities() const {
  return CapabilitiesFor(model_);
}

std::string ObjectRunner::ModelId() const {
  if (runner_) {
    if (std::string id = runner_->model_id(); !id.empty()) return id;
  }
  return std::string(PublicModelId(model_));
}

bool MapHunyuan3dMvViews(const ext::ParsedOptions& o, triposg::ObjektRequest* out, std::string* field,
                         std::string* error) {
  triposg::ObjektRequest& r = *out;
  int main_view = 0;
  if (const auto* v = Find<std::string>(o, "image_view")) {
    main_view = -1;
    for (int i = 0; i < 4; ++i)
      if (*v == kViewTags[i]) main_view = i;
    if (main_view < 0)
      return Fail("gufo.image_view", "gufo.image_view must be \"front\", \"left\", \"back\" or \"right\"", field, error);
  }
  std::string given_by[4];
  given_by[main_view] = "image";
  r.view_ids = {main_view};
  r.more_views.clear();
  auto take = [&](int id, const char* name, const std::string& text) {
    if (!given_by[id].empty())
      return Fail(std::string("gufo.") + name,
                  std::string("the ") + kViewTags[id] + " view is given twice (" + given_by[id] + " and gufo." + name + ")",
                  field, error);
    triposg::ObjektView view;
    if (!DecodeView(name, text, &view, field, error)) return false;
    given_by[id] = std::string("gufo.") + name;
    r.view_ids.push_back(id);
    r.more_views.push_back(std::move(view));
    return true;
  };
  for (int i = 0; i < 4; ++i)
    if (const auto* v = Find<std::string>(o, kNamedViewOptions[i]))
      if (!take(i, kNamedViewOptions[i], *v)) return false;
  for (int k = 0; k < kMaxExtraViews; ++k)
    if (const auto* v = Find<std::string>(o, kViewOptions[k]))
      if (!take(k + 1, kViewOptions[k], *v)) return false;
  return true;
}

bool ObjectRunner::MapRequest(const experimental::ObjectGenerationRequest& request, triposg::ObjektRequest* out,
                              std::string* field, std::string* error) const {
  triposg::ObjektRequest& r = *out;
  if (model_ == Model::kUnirig) {
    const auto* mesh = Find<std::string>(request.options, "mesh");
    if (mesh == nullptr) return Fail("gufo.mesh", "unirig requires a mesh: base64 GLB or data URL", field, error);
    auto bytes = DecodeDataUrl(*mesh);
    if (!bytes || bytes->size() < 20 || !std::equal(bytes->begin(), bytes->begin() + 4, "glTF"))
      return Fail("gufo.mesh", "the mesh must be a binary glTF (GLB), base64 or data URL", field, error);
    r.mesh_glb = std::move(*bytes);
    r.seed = request.seed.value_or(42);
    r.rig_class = "articulationxl";
    if (const auto* v = Find<std::string>(request.options, "skeleton_class")) {
      if (*v != "articulationxl" && *v != "vroid")
        return Fail("gufo.skeleton_class", "gufo.skeleton_class must be \"articulationxl\" or \"vroid\"", field, error);
      r.rig_class = *v;
    }
    if (const auto* v = Find<bool>(request.options, "rigid_head")) r.rig_rigid_head = *v ? 1 : 0;
    if (const auto* v = Find<std::string>(request.options, "rigid_head_mode")) {
      if (!unirig::rigid_head_mode_valid(*v))
        return Fail("gufo.rigid_head_mode", "gufo.rigid_head_mode must be \"height\" or \"connected\"", field, error);
      r.rig_rigid_head_mode = *v;
    }
    if (const auto* v = Find<bool>(request.options, "fix_head_joint")) r.rig_fix_head_joint = *v ? 1 : 0;
    if (const auto* v = Find<bool>(request.options, "fix_stray_bones")) r.rig_fix_stray_bones = *v ? 1 : 0;
    if (const auto* v = Find<std::int64_t>(request.options, "retry_implausible")) {
      if (*v < 0 || *v > unirig::kMaxRetryImplausible)
        return Fail("gufo.retry_implausible", "gufo.retry_implausible must be 0..10", field, error);
      r.rig_retry_implausible = static_cast<int>(*v);
    }
    if (const auto* v = Find<bool>(request.options, "full_hands")) {
      std::string why;
      if (*v && !unirig::full_hands_supported(r.rig_class, &why)) return Fail("gufo.full_hands", why, field, error);
      r.rig_full_hands = *v;
    }
    r.preview = false;
    r.print_ready = false;
    r.steps = 1;
    r.resolution = 0;
    return true;
  }
  if (model_ == Model::kHy3dPaint) {
    const auto* mesh = Find<std::string>(request.options, "mesh");
    if (mesh == nullptr) return Fail("gufo.mesh", "hunyuan3d-2.1-paint requires a mesh: base64 GLB or data URL", field, error);
    auto bytes = DecodeDataUrl(*mesh);
    if (!bytes || bytes->size() < 20 || !std::equal(bytes->begin(), bytes->begin() + 4, "glTF"))
      return Fail("gufo.mesh", "the mesh must be a binary glTF (GLB), base64 or data URL", field, error);
    if (!request.image || request.image->rgba.empty() || request.image->width <= 0 || request.image->height <= 0)
      return Fail("image", "hunyuan3d-2.1-paint requires at least one reference image", field, error);
    r.mesh_glb = std::move(*bytes);
    r.rgba = request.image->rgba;
    r.width = request.image->width;
    r.height = request.image->height;
    for (const char* name : kViewOptions) {
      if (const auto* v = Find<std::string>(request.options, name)) {
        triposg::ObjektView view;
        if (!DecodeView(name, *v, &view, field, error)) return false;
        r.more_views.push_back(std::move(view));
      }
    }
    r.seed = request.seed.value_or(0);
    r.steps = request.steps.value_or(runner_->default_steps());
    if (r.steps < 1 || r.steps > 100) return Fail("steps", "steps must be 1..100", field, error);
    r.guidance = request.guidance.value_or(runner_->default_guidance());
    if (!(r.guidance >= 0.0f && r.guidance <= static_cast<float>(kMaxGuidance)))
      return Fail("guidance", "guidance must be 0..30", field, error);
    if (const auto* v = Find<std::int64_t>(request.options, "views")) {
      if (*v < 6 || *v > 9) return Fail("gufo.views", "gufo.views must be 6..9", field, error);
      r.paint_views = static_cast<int>(*v);
    }
    if (const auto* v = Find<std::int64_t>(request.options, "resolution")) {
      if (*v != 512 && *v != 768) return Fail("gufo.resolution", "gufo.resolution must be 512 or 768", field, error);
      r.paint_view_size = static_cast<int>(*v);
    }
    if (const auto* v = Find<bool>(request.options, "super_resolution")) r.paint_super_resolution = *v;
    if (const auto* v = Find<bool>(request.options, "pbr")) r.paint_pbr = *v;
    if (const auto* v = Find<bool>(request.options, "all_references")) r.paint_all_references = *v;
    r.resolution = r.paint_view_size;
    r.preview = false;
    r.print_ready = false;
    return true;
  }
  if (!request.image || request.image->rgba.empty() || request.image->width <= 0 || request.image->height <= 0)
    return Fail("image", "this model requires 'image'", field, error);
  r.rgba = request.image->rgba;
  r.width = request.image->width;
  r.height = request.image->height;

  r.steps = request.steps.value_or(runner_->default_steps());
  if (r.steps < 1 || r.steps > kMaxSteps)
    return Fail("steps", "steps must be 1.." + std::to_string(kMaxSteps), field, error);
  r.guidance = request.guidance.value_or(runner_->default_guidance());
  if (!(r.guidance >= 0.0f && r.guidance <= static_cast<float>(kMaxGuidance)))
    return Fail("guidance", "guidance must be 0..30", field, error);
  r.seed = request.seed.value_or(42);

  const auto& o = request.options;
  r.resolution = runner_->default_resolution();
  if (const auto* v = Find<std::int64_t>(o, "resolution")) {
    const auto allowed = runner_->resolutions();
    if (std::find(allowed.begin(), allowed.end(), *v) == allowed.end()) {
      std::string list;
      for (std::size_t i = 0; i < allowed.size(); ++i)
        list += (i == 0 ? "" : (i + 1 == allowed.size() ? " or " : ", ")) + std::to_string(allowed[i]);
      return Fail("gufo.resolution", "gufo.resolution must be " + list + " for " + ModelId(), field, error);
    }
    r.resolution = static_cast<int>(*v);
  }
  if (model_ == Model::kTriposg) {
    if (const auto* v = Find<std::int64_t>(o, "image_size")) {
      if (*v < 224 || *v > 518 || *v % 14 != 0)
        return Fail("gufo.image_size", "gufo.image_size must be a multiple of 14 between 224 and 518", field, error);
      r.image_size = static_cast<int>(*v);
    }
    if (const auto* v = Find<std::int64_t>(o, "num_tokens")) {
      if (*v != 2048 && *v != 4096) return Fail("gufo.num_tokens", "gufo.num_tokens must be 2048 or 4096", field, error);
      r.num_tokens = static_cast<int>(*v);
    }
  }
  r.max_faces = static_cast<int>(model_ == Model::kDirect3dV3 ? kDirect3dDefaultFaces : kDefaultMaxFaces);
  if (const auto* v = Find<std::int64_t>(o, "max_faces")) {
    if (*v < 0 || *v > kMaxFaces)
      return Fail("gufo.max_faces", "gufo.max_faces must be 0..5000000", field, error);
    if (model_ == Model::kDirect3dV3 && *v != 0 && *v < kDirect3dMinFaces)
      return Fail("gufo.max_faces", "gufo.max_faces must be 0 or 10000..5000000 for direct3d-v3", field, error);
    r.max_faces = static_cast<int>(*v);
  }
  r.preview = false;  // the contract returns one file; no preview PNG

  if (model_ == Model::kTrellis2) {
    if (const auto* v = Find<bool>(o, "texture")) r.texture = *v;
    if (const auto* v = Find<std::int64_t>(o, "texture_size")) {
      if (*v < 0 || *v > kMaxTextureSize)
        return Fail("gufo.texture_size", "gufo.texture_size must be 0..4096", field, error);
      r.texture_size = static_cast<int>(*v);
    }
    if (const auto* v = Find<double>(o, "metallic_scale")) {
      if (!(*v >= 0.0 && *v <= 1.0))
        return Fail("gufo.metallic_scale", "gufo.metallic_scale must be 0..1", field, error);
      r.metallic_scale = *v;
    }
    if (const auto* v = Find<std::string>(o, "multi_mode")) {
      if (*v != "stochastic" && *v != "multidiffusion")
        return Fail("gufo.multi_mode", "gufo.multi_mode must be \"stochastic\" or \"multidiffusion\"", field, error);
      r.multi_mode = *v;
    }
    for (const char* name : kViewOptions) {
      if (const auto* v = Find<std::string>(o, name)) {
        triposg::ObjektView view;
        if (!DecodeView(name, *v, &view, field, error)) return false;
        r.more_views.push_back(std::move(view));
      }
    }
    if (static_cast<int>(r.more_views.size()) + 1 > runner_->max_views())
      return Fail("gufo.view_2", "this model takes at most " + std::to_string(runner_->max_views()) + " views", field, error);
  }
  if (model_ == Model::kHunyuan3dMv && !MapHunyuan3dMvViews(o, &r, field, error)) return false;
  if (model_ == Model::kDirect3dV3) {
    if (const auto* v = Find<std::int64_t>(o, "max_tokens")) {
      if (*v < 1 || *v > kDirect3dMaxTokens)
        return Fail("gufo.max_tokens", "gufo.max_tokens must be 1..180000", field, error);
      r.max_tokens = static_cast<int>(*v);
    }
  }
  if (model_ == Model::kHi3d || model_ == Model::kDirect3dV3) {
    const auto* mesh = Find<std::string>(o, "mesh");
    if (mesh == nullptr)
      return Fail("gufo.mesh", ModelId() + " requires gufo.mesh: the coarse mesh as base64 GLB or data URL", field, error);
    auto bytes = DecodeDataUrl(*mesh);
    if (!bytes || bytes->size() < 20 || !std::equal(bytes->begin(), bytes->begin() + 4, "glTF"))
      return Fail("gufo.mesh", "gufo.mesh must be a binary glTF (GLB), base64 or data URL", field, error);
    r.mesh_glb = std::move(*bytes);
  }

  r.print_ready = PrintRequested(request);
  if (const auto* v = Find<double>(o, "print_height_mm")) {
    if (!std::isfinite(*v) || *v < 1.0 || *v > 2000.0)
      return Fail("gufo.print_height_mm", "gufo.print_height_mm must be 1..2000", field, error);
    r.print_height_mm = *v;
  }
  if (const auto* v = Find<double>(o, "print_eye_height_mm")) {
    if (!std::isfinite(*v) || *v < 1.0 || *v > 2000.0)
      return Fail("gufo.print_eye_height_mm", "gufo.print_eye_height_mm must be 1..2000", field, error);
    r.print_eye_height_mm = *v;
  }
  if (r.print_height_mm > 0 && r.print_eye_height_mm > 0)
    return Fail("gufo.print_eye_height_mm", "give gufo.print_height_mm or gufo.print_eye_height_mm, not both", field, error);
  if (const auto* v = Find<double>(o, "print_eye_ratio")) {
    if (!(*v >= 0.5 && *v <= 1.0))
      return Fail("gufo.print_eye_ratio", "gufo.print_eye_ratio must be 0.5..1", field, error);
    r.print_eye_ratio = *v;
  }
  const bool print_fields = r.print_height_mm > 0 || r.print_eye_height_mm > 0 || Find<double>(o, "print_eye_ratio");
  if (print_fields && !r.print_ready)
    return Fail("gufo.print_ready", "print sizes need gufo.print_ready true or response_format stl", field, error);
  if (r.print_ready && r.print_height_mm <= 0 && r.print_eye_height_mm <= 0) r.print_eye_height_mm = kDefaultEyeHeightMm;
  r.print_format = request.format == "stl" ? "stl" : "glb";
  return true;
}

bool ObjectRunner::ValidateRequest(const experimental::ObjectGenerationRequest& request, std::string* field,
                                   std::string* error) const {
  triposg::ObjektRequest mapped;
  return MapRequest(request, &mapped, field, error);
}

bool ObjectRunner::Generate(const experimental::ObjectGenerationRequest& request,
                            const ext::CancellationCheck& is_cancelled, const experimental::MediaProgress& progress,
                            experimental::ObjectGenerationResult* result, std::string* error) {
  triposg::ObjektRequest r;
  std::string field;
  if (!MapRequest(request, &r, &field, error)) return false;

  std::atomic<bool> cancel{false};
  // The runners poll an atomic flag; the host asks through a callback.
  std::jthread watcher;
  if (is_cancelled) {
    watcher = std::jthread([&cancel, &is_cancelled](std::stop_token stop) {
      while (!stop.stop_requested()) {
        if (is_cancelled()) {
          cancel.store(true);
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    });
  }
  const bool whole_job = runner_->whole_job_progress();
  int reported = 0;
  const auto report = [&](const std::string& phase, int completed, int total) {
    int percent = whole_job && phase != "print"
                      ? (total > 0 ? static_cast<int>(100LL * std::clamp(completed, 0, total) / total) : 0)
                      : ProgressPercent(phase, static_cast<std::uint64_t>(std::max(completed, 0)),
                                        static_cast<std::uint64_t>(std::max(total, 0)));
    reported = std::max(reported, std::clamp(percent, 0, 99));
    if (progress && !progress(phase, static_cast<std::uint64_t>(reported), 100)) cancel.store(true);
  };

  // Stray opaque pixels apart from the object (corner pixels, background-removal specks) would
  // widen every model's alpha crop to the whole frame: clear small detached islands first.
  AlphaIslandStats islands;
  auto clean_view = [&](std::vector<std::uint8_t>* rgba, int w, int h) {
    if (rgba->empty()) return;
    const AlphaIslandStats s = drop_alpha_islands(rgba, w, h);
    islands.islands += s.islands;
    islands.dropped += s.dropped;
    islands.dropped_pixels += s.dropped_pixels;
  };
  clean_view(&r.rgba, r.width, r.height);
  for (auto& v : r.more_views) clean_view(&v.rgba, v.width, v.height);

  triposg::ObjektResult out;
  const auto started = std::chrono::steady_clock::now();
  if (!runner_->Run(r, report, &cancel, &out, error)) {
    if (cancel.load() && error && error->empty()) *error = "the job was cancelled";
    return false;
  }
  if (cancel.load()) {
    if (error) *error = "the job was cancelled";
    return false;
  }

  std::string print_json;
  if (r.print_ready) {
    mesh::PrintOptions po;
    if (tuning_.grid > 0) po.grid = tuning_.grid;
    po.height_mm = r.print_height_mm;
    po.eye_height_mm = r.print_eye_height_mm;
    po.eye_ratio = r.print_eye_ratio;
    po.cancel = &cancel;
    po.progress = [&](int done, int total) { report("print", done, total); };
    if (out.print_source.indices.empty()) {
      if (error) *error = "the model returned no mesh for the print step";
      return false;
    }
    mesh::PrintResult pr;
    if (!mesh::make_print_ready(out.print_source, po, &pr, error)) return false;
    out.print_source = {};
    result->data = r.print_format == "stl"
                       ? mesh::write_stl(pr.mesh)
                       : mesh::write_print_glb(pr.mesh, pr.stats.scale != 1.0 ? 0.001 : 1.0);
    const auto& s = pr.stats;
    print_json = std::string("{\"format\":") + JsonString(r.print_format) +
                 ",\"size_mm\":[" + JsonNumber(s.size[0]) + "," + JsonNumber(s.size[1]) + "," + JsonNumber(s.size[2]) +
                 "],\"scale\":" + JsonNumber(s.scale) + ",\"volume\":" + JsonNumber(s.volume) +
                 ",\"faces\":" + std::to_string(s.faces) + ",\"vertices\":" + std::to_string(s.vertices) +
                 ",\"watertight\":" + (s.check.watertight ? "true" : "false") +
                 ",\"bodies\":" + std::to_string(s.check.bodies) +
                 ",\"check\":" + JsonString(mesh::check_line(s.check)) +
                 ",\"seconds\":" + JsonNumber(s.seconds) + "}";
  } else {
    result->data = std::move(out.glb);
  }
  out.glb.clear();
  out.print_source = {};
  result->seed = r.seed;

  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  std::string t = "{\"model\":" + JsonString(ModelId());
  t += ",\"capability\":" + JsonString(runner_->capability_note());
  t += ",\"steps\":" + std::to_string(r.steps) + ",\"resolution\":" + std::to_string(out.resolution > 0 ? out.resolution : r.resolution);
  t += ",\"views\":" + std::to_string(1 + r.more_views.size());
  t += ",\"vertices\":" + std::to_string(out.vertices) + ",\"faces\":" + std::to_string(out.faces);
  t += ",\"faces_before_decimation\":" + std::to_string(out.faces_before_decimation);
  t += ",\"closed\":" + std::string(out.closed ? "true" : "false") + ",\"volume\":" + JsonNumber(out.volume);
  t += ",\"bbox_min\":[" + JsonNumber(out.bbox_min[0]) + "," + JsonNumber(out.bbox_min[1]) + "," + JsonNumber(out.bbox_min[2]) + "]";
  t += ",\"bbox_max\":[" + JsonNumber(out.bbox_max[0]) + "," + JsonNumber(out.bbox_max[1]) + "," + JsonNumber(out.bbox_max[2]) + "]";
  if (out.tokens > 0) t += ",\"tokens\":" + std::to_string(out.tokens);
  t += ",\"seconds_encode\":" + JsonNumber(out.seconds_encode) + ",\"seconds_denoise\":" + JsonNumber(out.seconds_denoise);
  t += ",\"seconds_decode\":" + JsonNumber(out.seconds_decode) + ",\"seconds_mesh\":" + JsonNumber(out.seconds_mesh);
  t += ",\"seconds_total\":" + JsonNumber(seconds);
  if (const std::string a = runner_->attribution(); !a.empty()) t += ",\"attribution\":" + JsonString(a);
  if (!print_json.empty()) t += ",\"print\":" + print_json;
  if (islands.dropped > 0)
    t += ",\"alpha_islands_dropped\":" + std::to_string(islands.dropped) + ",\"alpha_pixels_dropped\":" + std::to_string(islands.dropped_pixels);
  if (!out.extra_json.empty())
    t += (model_ == Model::kHy3dPaint                               ? ",\"paint\":"
          : model_ == Model::kTrellis2                              ? ",\"mesh\":"
          : model_ == Model::kHunyuan3dMv                           ? ",\"multiview\":"
          : (model_ == Model::kTriposg || model_ == Model::kHunyuan3d) ? ",\"geometry\":"
                                                                    : ",\"rig\":") +
         out.extra_json;
  t += "}";
  result->telemetry_json = std::move(t);
  return true;
}

std::unique_ptr<experimental::ObjectGenerationRunner> CreateObjectRunner(
    Model model, std::unique_ptr<triposg::ObjektRunner> runner) {
  if (!runner) return nullptr;
  return std::make_unique<ObjectRunner>(model, std::move(runner));
}

}  // namespace gufo::models::gufo3d
