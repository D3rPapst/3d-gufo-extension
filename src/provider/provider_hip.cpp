// object_generation providers of gufo3d with their runner factories (HIP target). The extension
// entry (extension.cpp) registers the same IDs with the probes alone.
// Written with AI assistance (Claude Code).
#include <memory>
#include <string>

#include <gufo/ext/experimental/object_generation.hpp>
#include <gufo/ext/generated/gufo3d_constants.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>

#include "src/models/direct3d_v3/runner.hpp"
#include "src/models/hi3d/runner.hpp"
#include "src/models/hunyuan3d/runner.hpp"
#include "src/models/hunyuan3d_mv/runner.hpp"
#include "src/models/hy3dpaint/runner.hpp"
#include "src/models/trellis2/runner.hpp"
#include "src/models/triposg/runner.hpp"
#include "src/models/unirig/runner.hpp"
#include "src/provider/object_runner.hpp"
#include "src/provider/probe.hpp"

namespace {

namespace g = gufo::models::gufo3d;
namespace experimental = gufo::ext::experimental;
namespace constants = gufo::ext::generated::extension_gufo3d;

using Runner = std::unique_ptr<experimental::ObjectGenerationRunner>;

std::filesystem::path PathOf(const std::string& root) {
  return std::filesystem::path(std::u8string(root.begin(), root.end()));
}

Runner CreateTriposg(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  return g::CreateObjectRunner(g::Model::kTriposg, gufo::triposg::CreateObjektRunner(PathOf(options.model_root), error));
}

Runner CreateTrellis2(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  const bool* texture = gufo::ext::FindOption<bool>(options.options, "--trellis2-texture");
  return g::CreateObjectRunner(
      g::Model::kTrellis2,
      gufo::trellis2::CreateObjektRunner(PathOf(options.model_root), texture != nullptr && *texture, error));
}

Runner CreateHunyuan3d(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  return g::CreateObjectRunner(g::Model::kHunyuan3d,
                               gufo::hunyuan3d::CreateObjektRunner(PathOf(options.model_root), error));
}

Runner CreateHunyuan3dMv(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  return g::CreateObjectRunner(g::Model::kHunyuan3dMv,
                               gufo::hunyuan3d_mv::CreateObjektRunner(PathOf(options.model_root), error));
}

Runner CreateHi3d(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  return g::CreateObjectRunner(g::Model::kHi3d, gufo::hi3d::CreateObjektRunner(PathOf(options.model_root), error));
}

Runner CreateDirect3dV3(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  const std::string* encoder = gufo::ext::FindOption<std::string>(options.options, "--direct3d-image-encoder");
  return g::CreateObjectRunner(
      g::Model::kDirect3dV3,
      gufo::direct3d_v3::CreateObjektRunner(PathOf(options.model_root), encoder ? PathOf(*encoder) : std::filesystem::path(),
                                            error));
}

Runner CreateUnirig(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  return g::CreateObjectRunner(g::Model::kUnirig, gufo::unirig::CreateObjektRunner(PathOf(options.model_root), error));
}

Runner CreateHy3dPaint(const experimental::ObjectGenerationRunnerOptions& options, std::string* error) {
  return g::CreateObjectRunner(g::Model::kHy3dPaint, gufo::hy3dpaint::CreateObjektRunner(PathOf(options.model_root), error));
}

}  // namespace

void gufo3d_triposg_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_triposg);
  experimental::RegisterObjectGenerationProvider(
      {.id = "triposg", .probe = &g::ProbeTriposg, .resolve = &g::ResolveTriposg, .create = &CreateTriposg});
}

void gufo3d_trellis2_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_trellis2);
  experimental::RegisterObjectGenerationProvider(
      {.id = "trellis2", .probe = &g::ProbeTrellis2, .resolve = &g::ResolveTrellis2, .create = &CreateTrellis2});
}

void gufo3d_hunyuan3d_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_hunyuan3d);
  experimental::RegisterObjectGenerationProvider(
      {.id = "hunyuan3d", .probe = &g::ProbeHunyuan3d, .resolve = &g::ResolveHunyuan3d, .create = &CreateHunyuan3d});
}

void gufo3d_hunyuan3d_mv_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_hunyuan3d_mv);
  experimental::RegisterObjectGenerationProvider({.id = "hunyuan3d_mv",
                                                  .probe = &g::ProbeHunyuan3dMv,
                                                  .resolve = &g::ResolveHunyuan3dMv,
                                                  .create = &CreateHunyuan3dMv});
}

void gufo3d_hi3d_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_hi3d);
  experimental::RegisterObjectGenerationProvider(
      {.id = "hi3d", .probe = &g::ProbeHi3d, .resolve = &g::ResolveHi3d, .create = &CreateHi3d});
}

void gufo3d_direct3d_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_direct3d);
  experimental::RegisterObjectGenerationProvider(
      {.id = "direct3d", .probe = &g::ProbeDirect3dV3, .resolve = &g::ResolveDirect3dV3, .create = &CreateDirect3dV3});
}

void gufo3d_unirig_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_unirig);
  experimental::RegisterObjectGenerationProvider(
      {.id = "unirig", .probe = &g::ProbeUnirig, .resolve = &g::ResolveUnirig, .create = &CreateUnirig});
}

void gufo3d_hy3dpaint_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(constants::kProvider_hy3dpaint);
  experimental::RegisterObjectGenerationProvider(
      {.id = "hy3dpaint", .probe = &g::ProbeHy3dPaint, .resolve = &g::ResolveHy3dPaint, .create = &CreateHy3dPaint});
}
