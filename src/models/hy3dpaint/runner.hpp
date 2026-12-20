// Hunyuan3D-2.1 Paint: ObjektRunner (model "hunyuan3d-2.1-paint": GLB + reference images in -> the same
// geometry with UVs and baked PBR textures out). Request: `mesh` (GLB, required), `rgba` (first
// reference image) + `more_views` (further references), seed, steps (15), guidance (3.0) and the
// paint_* fields of ObjektRequest. The HIP library implements it (runner.cpp); builds without HIP
// link runner_stub.cpp.
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "src/models/triposg/runner.hpp"

namespace gufo::hy3dpaint {

// `dir` holds hy3dpaint_{unet,vae,dino,esrgan}.safetensors (tools/hy3dpaint/convert.py).
std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& dir, std::string* error);

bool has_weights(const std::filesystem::path& dir);

}  // namespace gufo::hy3dpaint
