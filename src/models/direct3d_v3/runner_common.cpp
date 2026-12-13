// Direct3D-V3: snapshot helpers shared by the HIP runner and the stub (see runner.hpp).
// Written with AI assistance (Claude Code), 2026-12-13.
#include <system_error>
#include <vector>

#include "src/models/direct3d_v3/config.hpp"
#include "src/models/direct3d_v3/runner.hpp"

namespace gufo::direct3d_v3 {

namespace fs = std::filesystem;

fs::path find_image_encoder(const fs::path& dir) {
    static constexpr const char* kName = "dinov3-vith16plus-pretrain-lvd1689m";
    const fs::path candidates[] = {dir / "image_encoder", dir / kName, dir.parent_path() / kName,
                                   dir.parent_path().parent_path() / "facebook" / kName};
    std::error_code ec;
    for (const fs::path& c : candidates)
        if (fs::is_regular_file(c / "model.safetensors", ec)) return c;
    return {};
}

std::vector<int> installed_stages(const fs::path& dir) {
    std::vector<int> out;
    std::error_code ec;
    for (int r : kStages) {
        const fs::path sub = dir / ("shape_transformers_" + std::to_string(r));
        if (fs::is_regular_file(sub / "model.safetensors", ec) && fs::is_regular_file(sub / "config.json", ec))
            out.push_back(r);
    }
    // The cascade starts at 512: without it no stage can run.
    if (out.empty() || out.front() != 512) out.clear();
    return out;
}

}  // namespace gufo::direct3d_v3
