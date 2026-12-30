// CPU tests of the gufo3d object_generation glue (src/provider/object_runner.*) with a fake
// model runner: declared fields per model, request checks (what the host answers with 400),
// mapping onto ObjektRequest, progress, cancellation, the print step (STL / print GLB) and the
// telemetry. No weights, no GPU.
// Written with AI assistance (Claude Code).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <gufo/ext/image.hpp>

#include "src/provider/object_runner.hpp"

namespace g = gufo::models::gufo3d;
namespace experimental = gufo::ext::experimental;
using gufo::triposg::ObjektRequest;
using gufo::triposg::ObjektResult;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

std::string Base64(std::span<const std::uint8_t> bytes) {
  static const char* kAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  std::size_t i = 0;
  for (; i + 2 < bytes.size(); i += 3) {
    const std::uint32_t v = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
    out += kAlphabet[(v >> 18) & 63]; out += kAlphabet[(v >> 12) & 63]; out += kAlphabet[(v >> 6) & 63]; out += kAlphabet[v & 63];
  }
  if (i + 1 == bytes.size()) {
    const std::uint32_t v = bytes[i] << 16;
    out += kAlphabet[(v >> 18) & 63]; out += kAlphabet[(v >> 12) & 63]; out += "==";
  } else if (i + 2 == bytes.size()) {
    const std::uint32_t v = (bytes[i] << 16) | (bytes[i + 1] << 8);
    out += kAlphabet[(v >> 18) & 63]; out += kAlphabet[(v >> 12) & 63]; out += kAlphabet[(v >> 6) & 63]; out += '=';
  }
  return out;
}

gufo::mesh::PrintMesh Cube() {
  gufo::mesh::PrintMesh m;
  m.positions = {-0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, -0.5f, 0.5f, -0.5f,
                 -0.5f, -0.5f, 0.5f,  0.5f, -0.5f, 0.5f,  0.5f, 0.5f, 0.5f,  -0.5f, 0.5f, 0.5f};
  m.indices = {0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 3, 0, 4, 3, 4, 7};
  return m;
}

const std::vector<std::uint8_t> kFakeGlb = {'g', 'l', 'T', 'F', 2, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

struct Seen {
  ObjektRequest request;
  int runs = 0;
};

class FakeRunner final : public gufo::triposg::ObjektRunner {
public:
  FakeRunner(Seen* seen, int max_views, std::vector<int> resolutions, int default_resolution, bool wait_for_cancel = false)
      : seen_(seen), max_views_(max_views), resolutions_(std::move(resolutions)),
        default_resolution_(default_resolution), wait_for_cancel_(wait_for_cancel) {}
  bool Run(const ObjektRequest& r, const gufo::triposg::ObjektProgress& progress, const std::atomic<bool>* cancel,
           ObjektResult* out, std::string* error) override {
    seen_->request = r;
    ++seen_->runs;
    if (wait_for_cancel_) {
      for (int i = 0; i < 200 && !cancel->load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
      if (error) *error = "cancelled";
      return false;
    }
    for (int step = 0; step <= 4; ++step) progress("denoise", step, 4);
    progress("mesh", 1, 1);
    out->glb = kFakeGlb;
    out->vertices = 8;
    out->faces = 12;
    out->closed = true;
    if (r.print_ready) out->print_source = Cube();
    return true;
  }
  std::size_t weight_bytes() const override { return 0; }
  int default_steps() const override { return 12; }
  float default_guidance() const override { return 5.f; }
  std::vector<int> resolutions() const override { return resolutions_; }
  int max_views() const override { return max_views_; }
  int default_resolution() const override { return default_resolution_; }
  std::string attribution() const override { return "Built with \"test\""; }

private:
  Seen* seen_;
  int max_views_;
  std::vector<int> resolutions_;
  int default_resolution_;
  bool wait_for_cancel_;
};

std::unique_ptr<g::ObjectRunner> Make(g::Model model, Seen* seen, int max_views = 1, bool wait = false) {
  g::PrintTuning tuning;
  tuning.grid = 48;
  return std::make_unique<g::ObjectRunner>(
      model, std::make_unique<FakeRunner>(seen, max_views, std::vector<int>{256, 512}, 512, wait), tuning);
}

experimental::ObjectGenerationRequest Request() {
  experimental::ObjectGenerationRequest r;
  r.image = gufo::ext::ImageBuffer{.width = 4, .height = 4, .rgba = std::vector<std::uint8_t>(64, 200)};
  r.format = "glb";
  return r;
}

bool HasOption(const experimental::ObjectGenerationCapabilities& c, const std::string& name) {
  for (const auto& o : c.request_options)
    if (o.name == name) return true;
  return false;
}

std::string Invalid(const g::ObjectRunner& runner, const experimental::ObjectGenerationRequest& request) {
  std::string field, error;
  if (runner.ValidateRequest(request, &field, &error)) return "<accepted>";
  return field;
}

void TestCapabilities() {
  const auto tripo = g::CapabilitiesFor(g::Model::kTriposg);
  Expect(tripo.image == experimental::MediaSupport::kRequired, "image required");
  Expect(tripo.prompt == experimental::MediaSupport::kUnsupported, "no prompt");
  Expect(tripo.guidance && tripo.steps && tripo.seed, "triposg: seed, steps, guidance");
  Expect(tripo.formats.size() == 2 && tripo.formats[0] == "glb" && tripo.formats[1] == "stl", "formats glb (default), stl");
  Expect(HasOption(tripo, "resolution") && HasOption(tripo, "print_height_mm"), "triposg options");
  Expect(!HasOption(tripo, "view_2") && !HasOption(tripo, "mesh") && !HasOption(tripo, "texture"), "triposg has no trellis/hi3d options");
  Expect(HasOption(tripo, "image_size") && HasOption(tripo, "num_tokens"), "triposg: image_size, num_tokens");
  const auto trellis = g::CapabilitiesFor(g::Model::kTrellis2);
  Expect(!trellis.guidance, "trellis2 has no guidance");
  Expect(HasOption(trellis, "view_2") && HasOption(trellis, "view_4") && HasOption(trellis, "multi_mode") && HasOption(trellis, "texture"),
         "trellis2 options");
  const auto hi3d = g::CapabilitiesFor(g::Model::kHi3d);
  Expect(!hi3d.guidance && HasOption(hi3d, "mesh") && !HasOption(hi3d, "view_2"), "hi3d options");
  Expect(g::CapabilitiesFor(g::Model::kHunyuan3d).guidance, "hunyuan3d guidance");
  const auto d3 = g::CapabilitiesFor(g::Model::kDirect3dV3);
  Expect(d3.guidance && HasOption(d3, "mesh") && HasOption(d3, "max_tokens") && !HasOption(d3, "view_2"), "direct3d-v3 options");
  Expect(g::PublicModelId(g::Model::kDirect3dV3) == "direct3d-v3" && g::ProviderId(g::Model::kDirect3dV3) == "direct3d", "direct3d ids");
  Expect(g::PublicModelId(g::Model::kHunyuan3d) == "hunyuan3d-2.1" && g::ProviderId(g::Model::kHunyuan3d) == "hunyuan3d", "ids");
  for (const auto& option : trellis.request_options)
    Expect(option.name.find('-') == std::string::npos, "request option names have no dashes: " + option.name);
}

void TestDataUrl() {
  const auto a = g::DecodeDataUrl("data:model/gltf-binary;base64,Z2xURg==");
  Expect(a && a->size() == 4 && std::memcmp(a->data(), "glTF", 4) == 0, "data URL");
  const auto b = g::DecodeDataUrl("Z2xURgI");
  Expect(b && b->size() == 5, "unpadded base64");
  Expect(!g::DecodeDataUrl("data:image/png,raw"), "data URL without base64 refused");
  Expect(!g::DecodeDataUrl("Z2x*"), "invalid character refused");
  Expect(!g::DecodeDataUrl("Z2xURg==Z2"), "data after padding refused");
}

void TestValidation() {
  Seen seen;
  const auto tripo = Make(g::Model::kTriposg, &seen);
  Expect(Invalid(*tripo, Request()) == "<accepted>", "plain request accepted");
  auto r = Request();
  r.image.reset();
  Expect(Invalid(*tripo, r) == "image", "missing image");
  // Gufo limits the pixel count, not the sides: a thin image is refused before a job is queued.
  r = Request(); r.image = gufo::ext::ImageBuffer{.width = 9000, .height = 1, .rgba = std::vector<std::uint8_t>(36000, 200)};
  Expect(Invalid(*tripo, r) == "image", "image side above 8192");
  r = Request(); r.image = gufo::ext::ImageBuffer{.width = 8192, .height = 1, .rgba = std::vector<std::uint8_t>(32768, 200)};
  Expect(Invalid(*tripo, r) == "<accepted>", "image side 8192 accepted");
  r = Request(); r.steps = 201;
  Expect(Invalid(*tripo, r) == "steps", "steps > 200");
  r = Request(); r.guidance = 31.f;
  Expect(Invalid(*tripo, r) == "guidance", "guidance > 30");
  r = Request(); r.options.emplace("resolution", std::int64_t{300});
  Expect(Invalid(*tripo, r) == "gufo.resolution", "resolution not offered");
  r = Request(); r.options.emplace("resolution", std::int64_t{256});
  Expect(Invalid(*tripo, r) == "<accepted>", "resolution 256");
  r = Request(); r.options.emplace("max_faces", std::int64_t{-1});
  Expect(Invalid(*tripo, r) == "gufo.max_faces", "max_faces < 0");
  r = Request(); r.options.emplace("print_height_mm", 50.0);
  Expect(Invalid(*tripo, r) == "gufo.print_ready", "print size without print step");
  r = Request(); r.format = "stl"; r.options.emplace("print_height_mm", 50.0); r.options.emplace("print_eye_height_mm", 40.0);
  Expect(Invalid(*tripo, r) == "gufo.print_eye_height_mm", "both heights");
  r = Request(); r.format = "stl"; r.options.emplace("print_height_mm", 0.5);
  Expect(Invalid(*tripo, r) == "gufo.print_height_mm", "height < 1 mm");
  r = Request(); r.options.emplace("print_ready", true); r.options.emplace("print_eye_ratio", 0.2);
  Expect(Invalid(*tripo, r) == "gufo.print_eye_ratio", "eye ratio < 0.5");

  for (std::int64_t size : {0, 14, 210, 225, 256, 512, 532, -224}) {
    r = Request(); r.options.emplace("image_size", size);
    Expect(Invalid(*tripo, r) == "gufo.image_size", "image_size " + std::to_string(size) + " not offered");
  }
  for (std::int64_t size : {224, 238, 252, 280, 308, 336, 392, 448, 504, 518}) {
    r = Request(); r.options.emplace("image_size", size);
    Expect(Invalid(*tripo, r) == "<accepted>", "image_size " + std::to_string(size));
  }
  r = Request(); r.options.emplace("num_tokens", std::int64_t{3000});
  Expect(Invalid(*tripo, r) == "gufo.num_tokens", "num_tokens 3000 not offered");
  r = Request(); r.options.emplace("num_tokens", std::int64_t{4096}); r.options.emplace("image_size", std::int64_t{518});
  Expect(Invalid(*tripo, r) == "<accepted>", "num_tokens 4096 with image_size 518");

  const auto hi3d = Make(g::Model::kHi3d, &seen);
  Expect(Invalid(*hi3d, Request()) == "gufo.mesh", "hi3d needs a mesh");
  r = Request(); r.options.emplace("mesh", std::string("bm90IGEgZ2xi"));
  Expect(Invalid(*hi3d, r) == "gufo.mesh", "hi3d mesh must be GLB");
  r = Request(); r.options.emplace("mesh", "data:model/gltf-binary;base64," + Base64(kFakeGlb));
  Expect(Invalid(*hi3d, r) == "<accepted>", "hi3d with GLB");

  const auto d3 = Make(g::Model::kDirect3dV3, &seen);
  Expect(Invalid(*d3, Request()) == "gufo.mesh", "direct3d-v3 needs a mesh");
  const std::string glb = "data:model/gltf-binary;base64," + Base64(kFakeGlb);
  r = Request(); r.options.emplace("mesh", glb); r.options.emplace("max_tokens", std::int64_t{180001});
  Expect(Invalid(*d3, r) == "gufo.max_tokens", "max_tokens above 180000");
  r = Request(); r.options.emplace("mesh", glb); r.options.emplace("max_faces", std::int64_t{5000});
  Expect(Invalid(*d3, r) == "gufo.max_faces", "direct3d max_faces below 10000");
  r = Request(); r.options.emplace("mesh", glb); r.options.emplace("max_tokens", std::int64_t{50000});
  Expect(Invalid(*d3, r) == "<accepted>", "direct3d-v3 with GLB and max_tokens");

  const auto trellis = Make(g::Model::kTrellis2, &seen, 2);
  r = Request(); r.options.emplace("multi_mode", std::string("average"));
  Expect(Invalid(*trellis, r) == "gufo.multi_mode", "multi_mode");
  r = Request(); r.options.emplace("view_2", std::string("not base64!"));
  Expect(Invalid(*trellis, r) == "gufo.view_2", "view_2 not base64");
  r = Request(); r.options.emplace("view_3", Base64(kFakeGlb));
  Expect(Invalid(*trellis, r) == "gufo.view_3", "view_3 not an image");
  const std::vector<std::uint8_t> pixels(8 * 6 * 4, 128);
  const auto png = gufo::core::EncodePngRgba(8, 6, pixels);
  r = Request(); r.options.emplace("view_2", "data:image/png;base64," + Base64(png));
  Expect(Invalid(*trellis, r) == "<accepted>", "view_2 PNG");
  r.options.emplace("view_3", Base64(png));
  Expect(Invalid(*trellis, r) == "gufo.view_2", "more views than the runner takes");
  r = Request(); r.options.emplace("texture_size", std::int64_t{5000});
  Expect(Invalid(*trellis, r) == "gufo.texture_size", "texture_size > 4096");
}

void TestMapping() {
  Seen seen;
  const auto trellis = Make(g::Model::kTrellis2, &seen, 4);
  auto r = Request();
  r.seed = 7;
  r.format = "stl";
  const std::vector<std::uint8_t> pixels(8 * 6 * 4, 128);
  const auto png = gufo::core::EncodePngRgba(8, 6, pixels);
  r.options.emplace("view_2", Base64(png));
  r.options.emplace("multi_mode", std::string("multidiffusion"));
  r.options.emplace("texture", true);
  ObjektRequest m;
  std::string field, error;
  Expect(trellis->MapRequest(r, &m, &field, &error), "map: " + error);
  Expect(m.steps == 12 && m.guidance == 5.f && m.seed == 7 && m.resolution == 512, "defaults from the runner");
  Expect(m.more_views.size() == 1 && m.more_views[0].width == 8 && m.more_views[0].height == 6 &&
             m.more_views[0].rgba.size() == 8 * 6 * 4,
         "decoded view");
  Expect(m.multi_mode == "multidiffusion" && m.texture, "trellis options");
  Expect(m.print_ready && m.print_format == "stl" && m.print_eye_height_mm == 28.0 && m.print_height_mm == 0, "stl implies print, 28 mm eyes");
  Expect(!m.preview, "no preview");
  Expect(m.max_faces == 200000, "default max_faces");
}

void TestGenerate() {
  Seen seen;
  const auto tripo = Make(g::Model::kTriposg, &seen);
  std::vector<std::uint64_t> progress;
  const auto on_progress = [&](std::string_view, std::uint64_t completed, std::uint64_t total) {
    Expect(total == 100, "progress in percent");
    progress.push_back(completed);
    return true;
  };
  experimental::ObjectGenerationResult result;
  std::string error;
  Expect(tripo->Generate(Request(), [] { return false; }, on_progress, &result, &error), "generate glb: " + error);
  Expect(result.data == kFakeGlb, "glb passes through");
  Expect(result.seed && *result.seed == 42, "default seed reported");
  Expect(result.telemetry_json.find("\"model\":\"triposg\"") != std::string::npos, "telemetry model");
  Expect(result.telemetry_json.find("\"attribution\":\"Built with \\\"test\\\"\"") != std::string::npos, "telemetry attribution escaped");
  Expect(!progress.empty() && progress.back() <= 99, "progress below 100 until done");
  for (std::size_t i = 1; i < progress.size(); ++i) Expect(progress[i] >= progress[i - 1], "progress rises");

  auto r = Request();
  r.format = "stl";
  r.options.emplace("print_height_mm", 40.0);
  experimental::ObjectGenerationResult stl;
  Expect(tripo->Generate(r, {}, {}, &stl, &error), "generate stl: " + error);
  Expect(seen.request.print_ready && seen.request.print_height_mm == 40.0, "print request reached the runner");
  Expect(stl.data.size() > 84, "stl has triangles");
  if (stl.data.size() > 84) {
    std::uint32_t triangles = 0;
    std::memcpy(&triangles, stl.data.data() + 80, 4);
    Expect(triangles > 0 && stl.data.size() == 84 + 50ull * triangles, "binary STL size");
  }
  Expect(stl.telemetry_json.find("\"print\":{\"format\":\"stl\"") != std::string::npos, "telemetry print");
  Expect(stl.telemetry_json.find("\"watertight\":true") != std::string::npos, "print result watertight");

  r = Request();
  r.options.emplace("print_ready", true);
  experimental::ObjectGenerationResult print_glb;
  Expect(tripo->Generate(r, {}, {}, &print_glb, &error), "generate print glb: " + error);
  Expect(print_glb.data.size() > 20 && std::memcmp(print_glb.data.data(), "glTF", 4) == 0 && print_glb.data != kFakeGlb,
         "print GLB");

  const auto waiting = Make(g::Model::kTriposg, &seen, 1, true);
  experimental::ObjectGenerationResult cancelled;
  error.clear();
  const auto started = std::chrono::steady_clock::now();
  Expect(!waiting->Generate(Request(), [] { return true; }, {}, &cancelled, &error), "cancelled job fails");
  Expect(std::chrono::steady_clock::now() - started < std::chrono::seconds(1), "cancel reaches the runner quickly");
  Expect(!error.empty() && cancelled.data.empty(), "no partial result");
}

}  // namespace

// Hunyuan3D-2.1 Paint: mesh + references in, paint options mapped onto ObjektRequest.
void TestPaint() {
  Seen seen;
  auto runner = Make(g::Model::kHy3dPaint, &seen);
  Expect(runner->ModelId() == "hunyuan3d-2.1-paint", "paint model id");
  const auto caps = runner->Capabilities();
  bool mesh = false, view2 = false;
  for (const auto& o : caps.request_options) {
    mesh = mesh || o.name == "mesh";
    view2 = view2 || o.name == "view_2";
  }
  Expect(mesh && view2 && caps.formats == std::vector<std::string>{"glb"}, "paint declares mesh / view_2, glb only");
  std::string field, error;
  auto r = Request();
  Expect(!runner->ValidateRequest(r, &field, &error) && field == "gufo.mesh", "paint without mesh -> gufo.mesh");
  r.options.insert_or_assign("mesh", std::string("data:model/gltf-binary;base64,") + Base64(kFakeGlb));
  r.options.insert_or_assign("views", std::int64_t{5});
  Expect(!runner->ValidateRequest(r, &field, &error) && field == "gufo.views", "paint views 5 -> gufo.views");
  r.options.insert_or_assign("views", std::int64_t{8});
  r.options.insert_or_assign("resolution", std::int64_t{768});
  r.options.insert_or_assign("all_references", false);
  ObjektRequest m;
  Expect(runner->MapRequest(r, &m, &field, &error), "paint maps: " + error);
  Expect(m.mesh_glb == kFakeGlb && m.paint_views == 8 && m.paint_view_size == 768 && !m.paint_all_references &&
             m.steps == 12 && m.seed == 0 && m.width == 4,
         "paint mapping");
  auto none = Request();
  none.image.reset();
  none.options = r.options;
  Expect(!runner->ValidateRequest(none, &field, &error) && field == "image", "paint without image -> image");
}

// Hunyuan3D-2mv: `image` + named / positional views -> view ids; duplicates and bad tags fail.
void TestHunyuan3dMv() {
  Seen seen;
  const auto mv = Make(g::Model::kHunyuan3dMv, &seen, 4);
  const auto caps = g::CapabilitiesFor(g::Model::kHunyuan3dMv);
  Expect(caps.guidance && caps.steps && HasOption(caps, "image_view") && HasOption(caps, "view_left") &&
             HasOption(caps, "view_back") && HasOption(caps, "view_right") && HasOption(caps, "view_front") &&
             HasOption(caps, "view_2") && HasOption(caps, "resolution") && !HasOption(caps, "multi_mode"),
         "hunyuan3d_mv fields");
  Expect(g::ProviderId(g::Model::kHunyuan3dMv) == "hunyuan3d_mv" && g::PublicModelId(g::Model::kHunyuan3dMv) == "hunyuan3d-2mv",
         "hunyuan3d_mv ids");
  const std::vector<std::uint8_t> pixels(8 * 6 * 4, 128);
  const std::string png = Base64(gufo::core::EncodePngRgba(8, 6, pixels));
  {  // image = front, named back + right
    auto r = Request();
    r.options.emplace("view_back", png);
    r.options.emplace("view_right", png);
    ObjektRequest m;
    std::string field, error;
    Expect(mv->MapRequest(r, &m, &field, &error), "mv map named: " + error);
    Expect(m.view_ids == std::vector<int>({0, 2, 3}) && m.more_views.size() == 2, "mv named views -> ids 0, 2, 3");
    Expect(m.steps == 12 && m.guidance == 5.f && m.resolution == 512, "mv defaults from the runner");
  }
  {  // positional view_2..4 = left, back, right
    auto r = Request();
    r.options.emplace("view_2", png);
    r.options.emplace("view_4", png);
    ObjektRequest m;
    std::string field, error;
    Expect(mv->MapRequest(r, &m, &field, &error), "mv map positional: " + error);
    Expect(m.view_ids == std::vector<int>({0, 1, 3}), "mv view_2 / view_4 -> left, right");
  }
  {  // image shows the back; front given by name
    auto r = Request();
    r.options.emplace("image_view", std::string("back"));
    r.options.emplace("view_front", png);
    ObjektRequest m;
    std::string field, error;
    Expect(mv->MapRequest(r, &m, &field, &error), "mv map image_view: " + error);
    Expect(m.view_ids == std::vector<int>({2, 0}), "mv image_view back + view_front");
  }
  {
    auto r = Request();
    r.options.emplace("view_2", png);
    r.options.emplace("view_left", png);
    Expect(Invalid(*mv, r) == "gufo.view_2", "mv left twice (view_left and view_2) fails");
  }
  {
    auto r = Request();
    r.options.emplace("view_front", png);
    Expect(Invalid(*mv, r) == "gufo.view_front", "mv front twice (image and view_front) fails");
  }
  {
    auto r = Request();
    r.options.emplace("image_view", std::string("top"));
    Expect(Invalid(*mv, r) == "gufo.image_view", "mv unknown image_view fails");
  }
  {
    auto r = Request();
    r.options.emplace("view_back", std::string("not base64 !"));
    Expect(Invalid(*mv, r) == "gufo.view_back", "mv undecodable view fails");
  }
  {  // other models ignore the mv fields' view ids
    Seen s2;
    const auto trellis = Make(g::Model::kTrellis2, &s2, 4);
    auto r = Request();
    ObjektRequest m;
    std::string field, error;
    Expect(trellis->MapRequest(r, &m, &field, &error) && m.view_ids.empty(), "trellis2 leaves view_ids empty");
  }
}

int main() {
  TestHunyuan3dMv();
  TestPaint();
  TestCapabilities();
  TestDataUrl();
  TestValidation();
  TestMapping();
  TestGenerate();
  if (failures == 0) std::cout << "gufo3d provider: all checks passed\n";
  return failures == 0 ? 0 : 1;
}
