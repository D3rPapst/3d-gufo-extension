// Hunyuan3D-2mv: ObjektRunner stub for builds without HIP (see runner.hpp).
// AI-assisted (Claude Code), 2026-12-21.
#include "src/models/hunyuan3d_mv/runner.hpp"

#include <system_error>

namespace gufo::hunyuan3d_mv {

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& weights, std::string* error) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(weights, ec)) {
        if (error) *error = "Hunyuan3D-2mv weights not found: " + weights.string();
        return nullptr;
    }
    if (error) *error = "Hunyuan3D-2mv needs the HIP build (GPU): " + weights.string();
    return nullptr;
}

}  // namespace gufo::hunyuan3d_mv
