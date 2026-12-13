// Direct3D-V3: ObjektRunner (model "direct3d-v3": aligned coarse mesh + image -> fine mesh).
// Request: `mesh` (GLB), `image` (RGBA cutout), `resolution` 512 | 1024 (default) | 1536,
// `steps` (15 per stage), `guidance` (4), `seed`, `max_tokens` (180 000), `max_faces` as the
// simplification target (4 000 000 by default), print fields. The HIP library implements it
// (runner.cpp); builds without HIP link runner_stub.cpp.
// Written with AI assistance (Claude Code), 2026-12-13.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "src/models/triposg/runner.hpp"

namespace gufo::direct3d_v3 {

// `dir`: the wushuang98/Direct3D-V3-1.1 snapshot (model_index.json, shape_transformers_<res>/).
// `image_encoder`: the facebook/dinov3-vith16plus-pretrain-lvd1689m snapshot; empty = search
// next to the snapshot (see find_image_encoder).
std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& dir,
                                                          const std::filesystem::path& image_encoder, std::string* error);

// <dir>/image_encoder, <dir>/dinov3-vith16plus-pretrain-lvd1689m, <dir>/../dinov3-vith16plus-...,
// <dir>/../../facebook/dinov3-vith16plus-... (a Hugging Face style tree); the first that holds a
// model.safetensors, else empty.
std::filesystem::path find_image_encoder(const std::filesystem::path& dir);

// Stages whose model.safetensors and config.json exist (512 is required for every resolution).
std::vector<int> installed_stages(const std::filesystem::path& dir);

}  // namespace gufo::direct3d_v3
