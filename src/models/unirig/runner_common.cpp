// UniRig: helpers shared by the HIP runner and the stub (see runner.hpp).
// Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/unirig/runner.hpp"

namespace gufo::unirig {

bool has_weights(const std::filesystem::path& dir) {
    std::error_code ec;
    return std::filesystem::is_regular_file(dir / "unirig_skeleton.safetensors", ec) &&
           std::filesystem::is_regular_file(dir / "unirig_skin.safetensors", ec);
}

}  // namespace gufo::unirig
