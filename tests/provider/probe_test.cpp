// CPU tests of the gufo3d probes (src/provider/probe.*) on small synthetic files: each provider
// claims its own layout only, and the resolvers name what is missing. No weights.
// Written with AI assistance (Claude Code).
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

#include "src/provider/probe.hpp"

namespace g = gufo::models::gufo3d;
namespace fs = std::filesystem;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

void WriteSafetensors(const fs::path& path, const std::string& metadata_json) {
  fs::create_directories(path.parent_path());
  std::string header = "{\"__metadata__\":" + metadata_json + ",\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
  while (header.size() % 8 != 0) header += ' ';
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t size = header.size();
  for (int i = 0; i < 8; ++i) out.put(static_cast<char>((size >> (8 * i)) & 0xFF));
  out << header;
  out.write("\0\0\0\0", 4);
}

void WriteText(const fs::path& path, const std::string& text) {
  fs::create_directories(path.parent_path());
  std::ofstream(path, std::ios::binary) << text;
}

}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("gufo3d-probe-test-" + std::to_string(std::random_device{}()));
  fs::remove_all(root);

  const fs::path tripo = root / "triposg.safetensors";
  WriteSafetensors(tripo, "{\"format\":\"pt\",\"gufo.triposg.format\":\"1\"}");
  const fs::path hunyuan = root / "hunyuan3d-2.1-shape.safetensors";
  WriteSafetensors(hunyuan, "{\"format\":\"pt\",\"gufo.hunyuan3d.format\":\"1\"}");
  const fs::path other = root / "other.safetensors";
  WriteSafetensors(other, "{\"format\":\"pt\"}");

  Expect(g::SafetensorsMetadata(tripo.string(), "gufo.triposg.format") == "1", "metadata read");
  Expect(g::SafetensorsMetadata((root / "missing.safetensors").string(), "x").empty(), "missing file");
  Expect(g::ProbeTriposg(tripo.string()) && !g::ProbeTriposg(hunyuan.string()) && !g::ProbeTriposg(other.string()), "triposg probe");
  Expect(g::ProbeHunyuan3d(hunyuan.string()) && !g::ProbeHunyuan3d(tripo.string()), "hunyuan3d probe");
  const fs::path hunyuan_mv = root / "hunyuan3d-2mv-turbo.safetensors";
  WriteSafetensors(hunyuan_mv, "{\"format\":\"pt\",\"gufo.hunyuan3d_mv.format\":\"1\",\"gufo.hunyuan3d_mv.variant\":\"turbo\"}");
  Expect(g::ProbeHunyuan3dMv(hunyuan_mv.string()) && !g::ProbeHunyuan3dMv(hunyuan.string()) && !g::ProbeHunyuan3d(hunyuan_mv.string()),
         "hunyuan3d_mv probe (and hunyuan3d does not claim it)");
  {
    std::string e;
    Expect(!g::ResolveHunyuan3dMv(hunyuan.string(), &e) && e.find("hunyuan3d_mv/convert_to_gufo.py") != std::string::npos,
           "hunyuan3d_mv resolver names the converter");
  }
  Expect(!g::ProbeTrellis2(tripo.string()) && !g::ProbeHi3d(tripo.string()), "directory probes ignore files");
  std::string error;
  Expect(!g::ResolveTriposg(other.string(), &error) && error.find("convert_hf_to_gufo") != std::string::npos, "triposg resolver names the converter");

  const fs::path trellis = root / "trellis2";
  for (const char* part : {"dinov3", "ss_flow", "ss_dec", "shape_flow_512"})
    WriteSafetensors(trellis / (std::string("trellis2-") + part + ".safetensors"), "{\"gufo.trellis2.format\":\"1\"}");
  Expect(g::ProbeTrellis2(trellis.string()), "trellis2 probe");
  Expect(!g::ProbeTriposg(trellis.string()) && !g::ProbeHi3d(trellis.string()), "others ignore the trellis2 folder");
  error.clear();
  Expect(!g::ResolveTrellis2(trellis.string(), &error) && error.find("shape_dec") != std::string::npos, "trellis2 resolver: missing part");
  WriteSafetensors(trellis / "trellis2-shape_dec.safetensors", "{\"gufo.trellis2.format\":\"1\"}");
  Expect(g::ResolveTrellis2(trellis.string(), &error), "trellis2 complete: " + error);

  const fs::path hi3d = root / "Hi3Dv1.0";
  WriteText(hi3d / "model_index.json",
            "{\"_class_name\":\"Sparc3DPipeline\",\"transformer_512\":\"transformer_512\",\"transformer_1024\":\"transformer_1024\"}");
  Expect(g::ProbeHi3d(hi3d.string()) && !g::ProbeTrellis2(hi3d.string()), "hi3d probe");
  error.clear();
  Expect(!g::ResolveHi3d(hi3d.string(), &error) && error.find("transformer_512") != std::string::npos, "hi3d resolver: missing file");
  for (const char* f : {"transformer_512/model.safetensors", "transformer_1024/model.safetensors", "vae/model.safetensors",
                        "encoder/dinov2-large/model.safetensors", "encoder/clip-vit-large-patch14/model.safetensors"})
    WriteSafetensors(hi3d / f, "{}");
  Expect(g::ResolveHi3d(hi3d.string(), &error), "hi3d complete: " + error);
  const fs::path not_hi3d = root / "diffusers";
  WriteText(not_hi3d / "model_index.json", "{\"_class_name\":\"StableDiffusionPipeline\"}");
  Expect(!g::ProbeHi3d(not_hi3d.string()), "other diffusers snapshot not claimed");
  Expect(!g::ProbeDirect3dV3(not_hi3d.string()) && !g::ProbeDirect3dV3(hi3d.string()), "direct3d ignores other snapshots");

  const fs::path d3 = root / "Direct3D-V3-1.1";
  WriteText(d3 / "model_index.json",
            "{\"_class_name\":\"Direct3DV3Pipeline\",\"image_encoder\":\"facebook/dinov3-vith16plus-pretrain-lvd1689m\","
            "\"shape_transformers_512\":\"shape_transformers_512\",\"shape_transformers_1024\":\"shape_transformers_1024\"}");
  Expect(g::ProbeDirect3dV3(d3.string()) && !g::ProbeHi3d(d3.string()), "direct3d probe");
  Expect(!g::ResolveDirect3dV3(d3.string(), &error) && error.find("shape_transformers_512") != std::string::npos,
         "direct3d resolver: missing stage");
  WriteSafetensors(d3 / "shape_transformers_512" / "model.safetensors", "{}");
  WriteText(d3 / "shape_transformers_512" / "config.json", "{}");
  Expect(g::ResolveDirect3dV3(d3.string(), &error), "direct3d complete: " + error);

  std::error_code ec;
  fs::remove_all(root, ec);
  if (failures == 0) std::cout << "gufo3d probes: all checks passed\n";
  return failures == 0 ? 0 : 1;
}
