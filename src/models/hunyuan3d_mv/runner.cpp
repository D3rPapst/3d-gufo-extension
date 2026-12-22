// Hunyuan3D-2mv: ObjektRunner on top of Pipeline (HIP library).
// AI-assisted (Claude Code), 2026-12-21.
#include "src/models/hunyuan3d_mv/runner.hpp"

#include "src/models/hunyuan3d_mv/config.hpp"
#include "src/models/hunyuan3d_mv/pipeline.hpp"

namespace gufo::hunyuan3d_mv {
namespace {

class PipelineRunner final : public triposg::ObjektRunner {
public:
    explicit PipelineRunner(std::unique_ptr<Pipeline> pipeline) : pipeline_(std::move(pipeline)) {}
    bool Run(const triposg::ObjektRequest& r, const triposg::ObjektProgress& progress, const std::atomic<bool>* cancel,
             triposg::ObjektResult* out, std::string* error) override {
        std::vector<View> views;
        auto id_of = [&](std::size_t i) {
            return i < r.view_ids.size() ? r.view_ids[i] : static_cast<int>(i);  // default order front, left, back, right
        };
        views.push_back({r.rgba.data(), r.width, r.height, id_of(0)});
        for (std::size_t i = 0; i < r.more_views.size(); ++i) {
            const auto& v = r.more_views[i];
            views.push_back({v.rgba.data(), v.width, v.height, id_of(i + 1)});
        }
        GenerateOptions o;
        o.steps = r.steps;
        o.guidance = r.guidance;
        o.seed = r.seed;
        o.resolution = r.resolution;
        o.max_faces = r.max_faces;
        o.preview = r.preview;
        o.keep_mesh = r.print_ready;
        GenerateResult g;
        if (!pipeline_->Generate(views, o, progress, cancel, &g, error)) return false;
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
        out->resolution = r.resolution;
        out->print_source = std::move(g.mesh);
        std::string tags;
        for (int id : pipeline_->last_stats().view_ids)
            tags += (tags.empty() ? "\"" : ",\"") + std::string(kViewTags[static_cast<std::size_t>(id)]) + "\"";
        out->extra_json = "{\"views\":[" + tags + "],\"model_calls\":" + std::to_string(pipeline_->last_stats().model_calls) +
                          ",\"variant\":\"" + pipeline_->info().variant + "\"" +
                          ",\"inner_parts_removed\":" + std::to_string(pipeline_->last_stats().inner_parts_removed) +
                          ",\"floaters_removed\":" + std::to_string(pipeline_->last_stats().floaters_removed) + "}";
        return true;
    }
    std::size_t weight_bytes() const override { return pipeline_->weight_bytes(); }
    int default_steps() const override {
        return pipeline_->info().turbo() ? Config::default_steps_turbo : Config::default_steps_normal;
    }
    float default_guidance() const override { return Config::default_guidance; }
    std::string capability_note() const override { return "shape"; }
    std::string attribution() const override { return kAttribution; }
    std::string model_id() const override { return pipeline_->info().turbo() ? kModelIdTurbo : kModelIdNormal; }
    std::vector<int> resolutions() const override { return {256, 384, 512}; }
    int max_views() const override { return kMaxViews; }
    int default_resolution() const override { return 512; }
    bool whole_job_progress() const override { return true; }   // config.hpp ProgressWeights

private:
    std::unique_ptr<Pipeline> pipeline_;
};

}  // namespace

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const std::filesystem::path& weights, std::string* error) {
    auto pipeline = Pipeline::Load(weights, error);
    if (!pipeline) return nullptr;
    return std::make_unique<PipelineRunner>(std::move(pipeline));
}

}  // namespace gufo::hunyuan3d_mv
