// Hunyuan3D-2mv shape: 1..4 tagged views -> GLB on the GPU (HIP build only):
// per view the Hunyuan3D preprocessing (recentre 0.15, 512, DINO transform 518) -> DINOv2-giant ->
// + view embedding, views sorted front, left, back, right and concatenated -> flow matching
// (normal: Euler on linspace sigmas with CFG; turbo: consistency sigmas, guidance as DiT input;
// float16 rounding of t and the latents like the reference) -> VAE decoder of Hunyuan3D-2.1's
// layout on the hierarchical grid -> marching cubes (level 0) -> floaters -> decimation -> GLB.
// AI-assisted (Claude Code), 2026-12-21.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "src/models/hunyuan3d_mv/model.hpp"
#include "src/models/triposg/pipeline.hpp"

namespace gufo::hunyuan3d_mv {

using GenerateOptions = triposg::GenerateOptions;
using GenerateResult = triposg::GenerateResult;
using GenerateProgress = triposg::GenerateProgress;

struct View {
    const std::uint8_t* rgba = nullptr;  // packed RGBA8 (alpha = cut-out)
    int width = 0, height = 0;
    int view_id = 0;                     // front 0, left 1, back 2, right 3
};

struct PipelineStats {
    std::size_t grid_points = 0;
    std::vector<int> view_ids;        // as used (sorted)
    int model_calls = 0;
    std::size_t floaters_removed = 0;
    std::size_t inner_parts_removed = 0;  // enclosed parts removed before decimation
    double inner_area_removed = 0.0;      // their share of the surface area
};

class Pipeline {
public:
    ~Pipeline();
    static std::unique_ptr<Pipeline> Load(const std::filesystem::path& weights, std::string* error);
    bool Generate(const std::vector<View>& views, const GenerateOptions& options, const GenerateProgress& progress,
                  const std::atomic<bool>* cancel, GenerateResult* result, std::string* error);
    const FileInfo& info() const;
    const std::vector<float>& last_latents() const;
    const PipelineStats& last_stats() const;
    std::size_t weight_bytes() const;

private:
    struct Impl;
    explicit Pipeline(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Sorted, de-duplicated view order check (CPU, no GPU): false with *error for an empty list,
// more than 4 views, an id outside 0..3 or an id given twice. `order` gets the indices into
// `ids` sorted by view id.
bool sort_views(const std::vector<int>& ids, std::vector<int>* order, std::string* error);

}  // namespace gufo::hunyuan3d_mv
