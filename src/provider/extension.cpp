// Extension entry of gufo3d: registers the GPU-free probes of the object_generation
// providers, so every build (CPU included) recognises the model files and reports why a
// provider cannot run. The HIP target (provider_hip.cpp) re-registers each ID with its runner
// factory.
// Written with AI assistance (Claude Code).
#include <gufo/ext/experimental/object_generation.hpp>
#include <gufo/ext/registry.hpp>

#include "src/provider/probe.hpp"

void gufo3d_register(gufo::ext::Registry& registry) {
  (void)registry;
  namespace g = gufo::models::gufo3d;
  using gufo::ext::experimental::RegisterObjectGenerationProvider;
  RegisterObjectGenerationProvider({.id = "triposg", .probe = &g::ProbeTriposg, .resolve = &g::ResolveTriposg, .create = nullptr});
  RegisterObjectGenerationProvider({.id = "trellis2", .probe = &g::ProbeTrellis2, .resolve = &g::ResolveTrellis2, .create = nullptr});
  RegisterObjectGenerationProvider({.id = "hunyuan3d", .probe = &g::ProbeHunyuan3d, .resolve = &g::ResolveHunyuan3d, .create = nullptr});
  RegisterObjectGenerationProvider(
      {.id = "hunyuan3d_mv", .probe = &g::ProbeHunyuan3dMv, .resolve = &g::ResolveHunyuan3dMv, .create = nullptr});
  RegisterObjectGenerationProvider({.id = "hi3d", .probe = &g::ProbeHi3d, .resolve = &g::ResolveHi3d, .create = nullptr});
  RegisterObjectGenerationProvider(
      {.id = "direct3d", .probe = &g::ProbeDirect3dV3, .resolve = &g::ResolveDirect3dV3, .create = nullptr});
  RegisterObjectGenerationProvider({.id = "unirig", .probe = &g::ProbeUnirig, .resolve = &g::ResolveUnirig, .create = nullptr});
  RegisterObjectGenerationProvider(
      {.id = "hy3dpaint", .probe = &g::ProbeHy3dPaint, .resolve = &g::ResolveHy3dPaint, .create = nullptr});
}
