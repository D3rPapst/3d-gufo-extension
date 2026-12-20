// Hunyuan3D-2.1 Paint: ObjektRunner stub for builds without HIP (see runner.hpp).
// Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/hy3dpaint/runner.hpp"

#include <system_error>

namespace gufo::hy3dpaint {

bool has_weights(const std::filesystem::path& dir) {
    std::error_code ec;
    return std::filesystem::is_regular_file(dir / "hy3dpaint_unet.safetensors", ec);
}

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& dir, std::string* error) {
    if (error)
        *error = has_weights(dir) ? "Hunyuan3D Paint needs the HIP build (GPU): " + dir.string()
                                  : "not a converted Hunyuan3D Paint directory (hy3dpaint_*.safetensors): " + dir.string();
    return nullptr;
}

}  // namespace gufo::hy3dpaint
