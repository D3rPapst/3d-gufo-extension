// UniRig: ObjektRunner (model "unirig": GLB in -> the same GLB with skeleton and skin weights out).
// Request: `mesh` (GLB, required), `seed`, `rig_class` ("articulationxl" default, "vroid"), `rig_rigid_head`,
// `rig_rigid_head_mode`, `rig_full_hands`. The HIP
// library implements it (runner.cpp); builds without HIP link runner_stub.cpp.
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "src/models/triposg/runner.hpp"

namespace gufo::unirig {

// `dir` holds unirig_skeleton.safetensors and unirig_skin.safetensors (tools/unirig/convert.py).
std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& dir, std::string* error);

// true when both converted files exist in `dir`.
bool has_weights(const std::filesystem::path& dir);

}  // namespace gufo::unirig
