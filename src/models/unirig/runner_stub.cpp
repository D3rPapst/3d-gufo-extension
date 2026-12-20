// UniRig: ObjektRunner stub for builds without HIP (see runner.hpp).
// Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/unirig/runner.hpp"

namespace gufo::unirig {

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& dir, std::string* error) {
    if (error)
        *error = has_weights(dir) ? "UniRig needs the HIP build (GPU): " + dir.string()
                                  : "not a converted UniRig directory (unirig_skeleton / unirig_skin.safetensors): " +
                                        dir.string();
    return nullptr;
}

}  // namespace gufo::unirig
