// Direct3D-V3: ObjektRunner stub for builds without HIP (see runner.hpp).
// Written with AI assistance (Claude Code), 2026-12-13.
#include "src/models/direct3d_v3/runner.hpp"

namespace gufo::direct3d_v3 {

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& dir,
                                                          const std::filesystem::path& image_encoder, std::string* error) {
    (void)image_encoder;
    if (installed_stages(dir).empty()) {
        if (error) *error = "not a Direct3D-V3 snapshot (shape_transformers_512 missing): " + dir.string();
        return nullptr;
    }
    if (error) *error = "Direct3D-V3 needs the HIP build (GPU): " + dir.string();
    return nullptr;
}

}  // namespace gufo::direct3d_v3
