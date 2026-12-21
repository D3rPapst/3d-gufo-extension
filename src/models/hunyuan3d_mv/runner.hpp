// Hunyuan3D-2mv shape: ObjektRunner for the `hunyuan3d_mv` object_generation provider (model ids
// hunyuan3d-2mv and hunyuan3d-2mv-turbo; the variant comes from the converted file). One to four
// views of the same object, each tagged front / left / back / right (ObjektRequest::view_ids),
// in; an untextured, closed mesh out. Request fields as Hunyuan3D-2.1 (`steps`, `guidance`, `seed`,
// `resolution` 256 | 384 | 512, `max_faces`, print fields). The HIP library implements it
// (runner.cpp); builds without HIP link runner_stub.cpp.
// AI-assisted (Claude Code), 2026-12-21.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "src/models/triposg/runner.hpp"

namespace gufo::hunyuan3d_mv {

inline constexpr const char* kModelIdNormal = "hunyuan3d-2mv";
inline constexpr const char* kModelIdTurbo = "hunyuan3d-2mv-turbo";
// Notice text the Tencent Hunyuan 3D 2.0 Community License asks to pass on (section 3.d / 3.e).
inline constexpr const char* kAttribution =
    "Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, "
    "Copyright (c) 2025 Tencent. All Rights Reserved. The trademark rights of \"Tencent Hunyuan\" are owned by "
    "Tencent or its affiliate. Tencent is not affiliated with this service.";

// `weights`: a file from tools/hunyuan3d_mv/convert_to_gufo.py (normal or turbo).
std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& weights, std::string* error);

}  // namespace gufo::hunyuan3d_mv
