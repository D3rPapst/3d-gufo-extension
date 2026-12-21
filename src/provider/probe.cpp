// GPU-free probes of the gufo3d models (see probe.hpp).
// Written with AI assistance (Claude Code).
#include "src/provider/probe.hpp"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <system_error>

#include <gufo/ext/json.hpp>

namespace gufo::models::gufo3d {
namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kMaxHeaderBytes = 64ull << 20;

bool IsFile(const fs::path& path) {
  std::error_code ec;
  return fs::is_regular_file(path, ec);
}

bool IsDirectory(const fs::path& path) {
  std::error_code ec;
  return fs::is_directory(path, ec);
}

fs::path PathOf(std::string_view root) { return fs::path(std::u8string(root.begin(), root.end())); }

std::string MetadataOf(const fs::path& path, std::string_view key);

bool SetError(std::string* error, std::string message) {
  if (error) *error = std::move(message);
  return false;
}

// One converted file whose header carries `key`.
bool ProbeConvertedFile(std::string_view model_root, std::string_view key) {
  const fs::path path = PathOf(model_root);
  return path.extension() == ".safetensors" && IsFile(path) && !MetadataOf(path, key).empty();
}

bool ResolveConvertedFile(std::string_view model_root, std::string_view key, const char* model,
                          const char* converter, std::string* error) {
  const fs::path path = PathOf(model_root);
  if (!IsFile(path)) return SetError(error, std::string(model) + ": no such file " + path.string());
  if (MetadataOf(path, key).empty())
    return SetError(error, std::string(model) + ": " + path.string() + " has no " + std::string(key) +
                               " metadata; convert it with " + converter);
  return true;
}

constexpr const char* kTrellis2Parts[] = {"dinov3", "ss_flow", "ss_dec", "shape_flow_512", "shape_dec"};
constexpr const char* kHi3dFiles[] = {"transformer_512/model.safetensors", "transformer_1024/model.safetensors",
                                      "vae/model.safetensors", "encoder/dinov2-large/model.safetensors",
                                      "encoder/clip-vit-large-patch14/model.safetensors"};

fs::path Trellis2Part(const fs::path& dir, const char* part) {
  return dir / (std::string("trellis2-") + part + ".safetensors");
}

// model_index.json of a diffusers-style snapshot whose _class_name is `cls` and which names
// the components `a` and `b`.
bool PipelineIndex(const fs::path& dir, const char* cls, const char* a, const char* b);

bool Hi3dIndex(const fs::path& dir) { return PipelineIndex(dir, "Sparc3DPipeline", "transformer_1024", "transformer_512"); }

bool Direct3dIndex(const fs::path& dir) {
  return PipelineIndex(dir, "Direct3DV3Pipeline", "shape_transformers_512", "image_encoder");
}

bool PipelineIndex(const fs::path& dir, const char* cls, const char* a, const char* b) {
  const fs::path index = dir / "model_index.json";
  if (!IsFile(index)) return false;
  std::ifstream in(index, std::ios::binary);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (text.size() > (1u << 20)) return false;
  try {
    const json::Value root = json::parse(text);
    return root.is_object() && root.member_str("_class_name") == cls && root.find(a) != nullptr &&
           root.find(b) != nullptr;
  } catch (const std::exception&) {
    return false;
  }
}

std::string MetadataOf(const fs::path& path, std::string_view key) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  unsigned char size_bytes[8] = {};
  if (!in.read(reinterpret_cast<char*>(size_bytes), 8)) return {};
  std::uint64_t size = 0;
  for (int i = 7; i >= 0; --i) size = (size << 8) | size_bytes[i];
  if (size < 2 || size > kMaxHeaderBytes) return {};
  std::string header(static_cast<std::size_t>(size), '\0');
  if (!in.read(header.data(), static_cast<std::streamsize>(size))) return {};
  try {
    const json::Value root = json::parse(header);
    const json::Value* metadata = root.is_object() ? root.find("__metadata__") : nullptr;
    if (metadata == nullptr || !metadata->is_object()) return {};
    return metadata->member_str(std::string(key));
  } catch (const std::exception&) {
    return {};
  }
}

}  // namespace

std::string SafetensorsMetadata(const std::string& path, std::string_view key) { return MetadataOf(PathOf(path), key); }

bool ProbeTriposg(std::string_view model_root) { return ProbeConvertedFile(model_root, "gufo.triposg.format"); }

bool ResolveTriposg(std::string_view model_root, std::string* error) {
  return ResolveConvertedFile(model_root, "gufo.triposg.format", "TripoSG", "tools/triposg/convert_hf_to_gufo.py", error);
}

bool ProbeHunyuan3d(std::string_view model_root) { return ProbeConvertedFile(model_root, "gufo.hunyuan3d.format"); }

bool ResolveHunyuan3d(std::string_view model_root, std::string* error) {
  return ResolveConvertedFile(model_root, "gufo.hunyuan3d.format", "Hunyuan3D-2.1", "tools/hunyuan3d/convert_to_gufo.py",
                              error);
}

bool ProbeHunyuan3dMv(std::string_view model_root) { return ProbeConvertedFile(model_root, "gufo.hunyuan3d_mv.format"); }

bool ResolveHunyuan3dMv(std::string_view model_root, std::string* error) {
  return ResolveConvertedFile(model_root, "gufo.hunyuan3d_mv.format", "Hunyuan3D-2mv",
                              "tools/hunyuan3d_mv/convert_to_gufo.py", error);
}

bool ProbeTrellis2(std::string_view model_root) {
  const fs::path dir = PathOf(model_root);
  if (!IsDirectory(dir)) return false;
  const fs::path ss_flow = Trellis2Part(dir, "ss_flow");
  return IsFile(ss_flow) && !MetadataOf(ss_flow, "gufo.trellis2.format").empty();
}

bool ResolveTrellis2(std::string_view model_root, std::string* error) {
  const fs::path dir = PathOf(model_root);
  if (!IsDirectory(dir)) return SetError(error, "TRELLIS.2: not a directory: " + dir.string());
  for (const char* part : kTrellis2Parts) {
    const fs::path file = Trellis2Part(dir, part);
    if (!IsFile(file))
      return SetError(error, "TRELLIS.2: missing " + file.string() + " (tools/trellis2/convert_hf_to_gufo.py)");
    if (MetadataOf(file, "gufo.trellis2.format").empty())
      return SetError(error, "TRELLIS.2: " + file.string() + " has no gufo.trellis2.format metadata");
  }
  return true;
}

bool ProbeHi3d(std::string_view model_root) {
  const fs::path dir = PathOf(model_root);
  return IsDirectory(dir) && Hi3dIndex(dir);
}

bool ResolveHi3d(std::string_view model_root, std::string* error) {
  const fs::path dir = PathOf(model_root);
  if (!IsDirectory(dir) || !Hi3dIndex(dir))
    return SetError(error, "Hi3D: " + dir.string() + " is not a hi3d-official/Hi3Dv1.0 snapshot (model_index.json)");
  for (const char* f : kHi3dFiles)
    if (!IsFile(dir / f)) return SetError(error, "Hi3D snapshot incomplete, missing " + (dir / f).string());
  return true;
}

bool ProbeDirect3dV3(std::string_view model_root) {
  const fs::path dir = PathOf(model_root);
  return IsDirectory(dir) && Direct3dIndex(dir);
}

bool ResolveDirect3dV3(std::string_view model_root, std::string* error) {
  const fs::path dir = PathOf(model_root);
  if (!IsDirectory(dir) || !Direct3dIndex(dir))
    return SetError(error, "Direct3D-V3: " + dir.string() + " is not a wushuang98/Direct3D-V3-1.1 snapshot (model_index.json)");
  for (const char* f : {"shape_transformers_512/model.safetensors", "shape_transformers_512/config.json"})
    if (!IsFile(dir / f)) return SetError(error, "Direct3D-V3 snapshot incomplete, missing " + (dir / f).string());
  return true;
}

bool ProbeUnirig(std::string_view model_root) {
  const fs::path dir = PathOf(model_root);
  return IsDirectory(dir) && IsFile(dir / "unirig_skin.safetensors") &&
         !MetadataOf(dir / "unirig_skeleton.safetensors", "gufo.unirig.format").empty();
}

bool ResolveUnirig(std::string_view model_root, std::string* error) {
  if (ProbeUnirig(model_root)) return true;
  return SetError(error, "UniRig: " + PathOf(model_root).string() +
                             " needs unirig_skeleton.safetensors and unirig_skin.safetensors from tools/unirig/convert.py");
}

bool ProbeHy3dPaint(std::string_view model_root) {
  const fs::path dir = PathOf(model_root);
  return IsDirectory(dir) && IsFile(dir / "hy3dpaint_vae.safetensors") && IsFile(dir / "hy3dpaint_dino.safetensors") &&
         MetadataOf(dir / "hy3dpaint_unet.safetensors", "format") == "gufo.hy3dpaint";
}

bool ResolveHy3dPaint(std::string_view model_root, std::string* error) {
  if (ProbeHy3dPaint(model_root)) return true;
  return SetError(error, "Hunyuan3D Paint: " + PathOf(model_root).string() +
                             " needs hy3dpaint_unet / _vae / _dino (+ _esrgan) .safetensors from tools/hy3dpaint/convert.py");
}

}  // namespace gufo::models::gufo3d
