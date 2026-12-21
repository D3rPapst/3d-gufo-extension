// GPU-free probes of the gufo3d models for the object_generation providers. Each reads only
// safetensors headers and file names, and claims nothing another provider owns: the converted
// files carry the converter's `gufo.<model>.format` metadata, Hi3D is the official snapshot with
// its Sparc3DPipeline model_index.json.
//
//   triposg    one file, metadata gufo.triposg.format     (tools/triposg/convert_hf_to_gufo.py)
//   hunyuan3d  one file, metadata gufo.hunyuan3d.format   (tools/hunyuan3d/convert_to_gufo.py)
//   hunyuan3d_mv one file, metadata gufo.hunyuan3d_mv.format (tools/hunyuan3d_mv/convert_to_gufo.py)
//   trellis2   a directory with trellis2-<part>.safetensors, metadata gufo.trellis2.format
//   hi3d       the hi3d-official/Hi3Dv1.0 snapshot directory
//   direct3d   the wushuang98/Direct3D-V3-1.1 snapshot directory (Direct3DV3Pipeline model_index.json)
// Written with AI assistance (Claude Code).
#ifndef GUFO3D_PROVIDER_PROBE_HPP_
#define GUFO3D_PROVIDER_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::models::gufo3d {

[[nodiscard]] bool ProbeTriposg(std::string_view model_root);
[[nodiscard]] bool ResolveTriposg(std::string_view model_root, std::string* error);
[[nodiscard]] bool ProbeHunyuan3d(std::string_view model_root);
[[nodiscard]] bool ResolveHunyuan3d(std::string_view model_root, std::string* error);
/// Hunyuan3D-2mv (normal or turbo): one file, metadata gufo.hunyuan3d_mv.format (tools/hunyuan3d_mv/convert_to_gufo.py).
[[nodiscard]] bool ProbeHunyuan3dMv(std::string_view model_root);
[[nodiscard]] bool ResolveHunyuan3dMv(std::string_view model_root, std::string* error);
[[nodiscard]] bool ProbeTrellis2(std::string_view model_root);
[[nodiscard]] bool ResolveTrellis2(std::string_view model_root, std::string* error);
[[nodiscard]] bool ProbeHi3d(std::string_view model_root);
[[nodiscard]] bool ResolveHi3d(std::string_view model_root, std::string* error);
[[nodiscard]] bool ProbeDirect3dV3(std::string_view model_root);
[[nodiscard]] bool ResolveDirect3dV3(std::string_view model_root, std::string* error);
/// UniRig: a directory with unirig_skeleton.safetensors (metadata gufo.unirig.format) and unirig_skin.safetensors
/// (tools/unirig/convert.py).
[[nodiscard]] bool ProbeUnirig(std::string_view model_root);
[[nodiscard]] bool ResolveUnirig(std::string_view model_root, std::string* error);

/// Hunyuan3D-2.1 Paint: a directory with hy3dpaint_unet.safetensors (metadata format gufo.hy3dpaint),
/// hy3dpaint_vae / hy3dpaint_dino (+ hy3dpaint_esrgan) .safetensors (tools/hy3dpaint/convert.py).
[[nodiscard]] bool ProbeHy3dPaint(std::string_view model_root);
[[nodiscard]] bool ResolveHy3dPaint(std::string_view model_root, std::string* error);

/// The `__metadata__` value of `key` in a safetensors header, or "" (missing file, no such key,
/// header over 64 MiB). Reads the header only.
[[nodiscard]] std::string SafetensorsMetadata(const std::string& path, std::string_view key);

}  // namespace gufo::models::gufo3d

#endif  // GUFO3D_PROVIDER_PROBE_HPP_
