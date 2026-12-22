// TripoSG: ObjektRunner on top of Pipeline (HIP library).
// AI-assisted (Claude Code), 2026-11-12.
#include "runner.hpp"

#include "src/models/triposg/pipeline.hpp"

#include <cstdio>

namespace gufo::triposg {
namespace {

class PipelineRunner final : public ObjektRunner {
public:
    explicit PipelineRunner(std::unique_ptr<Pipeline> pipeline) : pipeline_(std::move(pipeline)) {}
    bool Run(const ObjektRequest& r, const ObjektProgress& progress, const std::atomic<bool>* cancel, ObjektResult* out,
             std::string* error) override {
        GenerateOptions o;
        o.steps = r.steps;
        o.guidance = r.guidance;
        o.seed = r.seed;
        o.resolution = r.resolution;
        o.max_faces = r.max_faces;
        o.preview = r.preview;
        o.keep_mesh = r.print_ready;
        if (r.image_size > 0) o.image_size = r.image_size;
        if (r.num_tokens > 0) o.num_tokens = r.num_tokens;
        GenerateResult g;
        if (!pipeline_->Generate(r.rgba.data(), r.width, r.height, o, progress, cancel, &g, error)) return false;
        out->glb = std::move(g.glb);
        out->preview_png = std::move(g.preview_png);
        out->vertices = g.vertices;
        out->faces = g.faces;
        out->faces_before_decimation = g.faces_before_decimation;
        for (int a = 0; a < 3; ++a) { out->bbox_min[a] = g.bbox_min[a]; out->bbox_max[a] = g.bbox_max[a]; }
        out->volume = g.volume;
        out->closed = g.closed;
        out->seconds_encode = g.seconds_encode;
        out->seconds_denoise = g.seconds_denoise;
        out->seconds_decode = g.seconds_decode;
        out->seconds_mesh = g.seconds_mesh;
        out->print_source = std::move(g.mesh);
        char extra[384];
        std::snprintf(extra, sizeof extra, "{\"components\":%zu,\"inner_parts_removed\":%zu,\"inner_area_removed\":%.5f,\"floaters_removed\":%zu,\"blobs_guarded\":%zu,\"bridge_points\":%zu,\"image_size\":%d,\"image_tokens\":%d,\"latent_tokens\":%d}",
                      g.components, g.inner_parts_removed, g.inner_area_removed, g.floaters_removed, g.blobs_guarded, g.bridge_points, g.image_size, g.image_tokens, g.latent_tokens);
        out->extra_json = extra;
        return true;
    }
    std::size_t weight_bytes() const override { return pipeline_->weight_bytes(); }
    // 1024 / 1536 / 2048: band 256 -> 512, then a blockwise band level with factor 2 / 3 / 4
    // (pipeline.cpp, sdf_refine.hpp).
    std::vector<int> resolutions() const override { return {256, 512, 1024, 1536, 2048}; }
    // 2.2.32 (22.12.2026): 1024 by default; 512 leaves holes at thin cloth (hems, cuffs).
    int default_resolution() const override { return 1024; }

private:
    std::unique_ptr<Pipeline> pipeline_;
};

}  // namespace

std::unique_ptr<ObjektRunner> CreateObjektRunner(const std::filesystem::path& weights, std::string* error) {
    auto pipeline = Pipeline::Load(weights, error);
    if (!pipeline) return nullptr;
    return std::make_unique<PipelineRunner>(std::move(pipeline));
}

}  // namespace gufo::triposg
