// Direct3D-V3: ObjektRunner on the HIP path (see runner.hpp, pipeline.hpp). Per job: DINOv3 loads
// for the job and is freed at its end; each stage's transformer loads when the stage starts and
// replaces the previous one (one ~3 GB F16 transformer on the GPU at a time).
// Written with AI assistance (Claude Code), 2026-12-13.
#include "src/models/direct3d_v3/runner.hpp"

#include <algorithm>
#include <map>
#include <mutex>

#include "src/models/direct3d_v3/dino.hpp"
#include "src/models/direct3d_v3/dit.hpp"
#include "src/models/direct3d_v3/pipeline.hpp"
#include "src/models/hi3d/hip_ops.hpp"
#include "src/models/trellis2/glb_writer.hpp"
#include "src/models/trellis2/mesh_post.hpp"
#include "src/models/trellis2/mesh_preview.hpp"
#include "src/models/trellis2/png.hpp"

namespace gufo::direct3d_v3 {
namespace {

namespace fs = std::filesystem;

class HipBackend final : public Backend {
public:
    HipBackend(fs::path dir, fs::path dino) : dir_(std::move(dir)), dino_dir_(std::move(dino)) {}

    bool Encode(const std::vector<float>& pixels, int size, std::vector<float>* features, int* tokens,
                std::string* error) override {
        if (!dino_) {
            dino_ = DinoHip::Create(dino_dir_, error);
            if (!dino_) return false;
        }
        return dino_->Encode(pixels, size, features, tokens, error);
    }
    bool PrepareStage(const StageConfig& stage, std::string* error) override {
        if (dit_ && dit_->stage().resolution == stage.resolution) return true;
        dit_.reset();
        hi3d::gpu::trim_cache();
        dit_ = DitHip::Create(dir_ / ("shape_transformers_" + std::to_string(stage.resolution)) / "model.safetensors",
                              stage, error);
        return dit_ != nullptr;
    }
    bool SetCondition(const std::vector<float>& features, int tokens, std::string* error) override {
        return dit_->SetCondition(features, tokens, error);
    }
    bool SetCoords(const std::vector<PatchCoord>& coords, std::string* error) override {
        return dit_->SetCoords(coords, error);
    }
    bool Predict(const std::vector<float>& x, float t, bool negative, std::vector<float>* x0,
                 std::string* error) override {
        return dit_->Predict(x, t, negative, x0, nullptr, error);
    }
    void EndJob() {
        dit_.reset();
        dino_.reset();
        hi3d::gpu::trim_cache();
    }
    std::size_t bytes() const { return (dit_ ? dit_->device_bytes() : 0) + (dino_ ? dino_->device_bytes() : 0); }

private:
    fs::path dir_, dino_dir_;
    std::unique_ptr<DinoHip> dino_;
    std::unique_ptr<DitHip> dit_;
};

class Direct3dRunner final : public triposg::ObjektRunner {
public:
    Direct3dRunner(fs::path dir, fs::path dino, std::vector<StageConfig> stages)
        : backend_(std::move(dir), std::move(dino)), stages_(std::move(stages)) {}

    bool Run(const triposg::ObjektRequest& r, const triposg::ObjektProgress& progress, const std::atomic<bool>* cancel,
             triposg::ObjektResult* out, std::string* error) override {
        const std::lock_guard<std::mutex> lock(mutex_);
        struct EndOnExit {
            HipBackend* b;
            ~EndOnExit() { b->EndJob(); }
        } end_on_exit{&backend_};
        if (r.mesh_glb.empty()) {
            if (error) *error = "Direct3D-V3 needs a coarse mesh (gufo.mesh, an aligned GLB)";
            return false;
        }
        Mesh coarse;
        std::string glb_error;
        if (!trellis2::read_glb(r.mesh_glb, &coarse, &glb_error)) {
            if (error) *error = "cannot read the coarse mesh: " + glb_error;
            return false;
        }
        if (r.rgba.empty()) {
            if (error) *error = "Direct3D-V3 needs an image of the object";
            return false;
        }
        GenerateOptions o;
        o.resolution = r.resolution;
        o.steps = r.steps;
        o.guidance = r.guidance;
        o.seed = r.seed;
        o.max_tokens = r.max_tokens > 0 ? r.max_tokens : kMaxTokens;
        o.target_faces = r.max_faces;
        o.cancel = cancel;
        o.progress = [&progress](const std::string& phase, int done, int total) {
            if (progress) progress(phase, done, total);
        };
        GenerateResult g;
        if (!generate(backend_, coarse, r.rgba.data(), r.width, r.height, stages_, o, &g, error)) {
            if (cancel && cancel->load() && error && error->empty()) *error = "the job was cancelled";
            return false;
        }
        if (progress) progress("export", 985, 1000);
        Mesh& mesh = g.mesh;
        trellis2::GlbWriteOptions w;
        w.generator = "gufo direct3d-v3";
        w.mesh_name = "direct3d_v3";
        out->glb = trellis2::write_glb(mesh, w);
        if (r.preview) {
            trellis2::PreviewOptions po;
            int pw = 0, ph = 0;
            const auto rgb = trellis2::render_preview(mesh, po, &pw, &ph);
            out->preview_png = trellis2::encode_png_rgb(rgb.data(), pw, ph);
        }
        const auto st = trellis2::mesh_stats(mesh);
        for (int a = 0; a < 3; ++a) {
            out->bbox_min[a] = st.bbox_min[a];
            out->bbox_max[a] = st.bbox_max[a];
        }
        out->volume = st.volume;
        out->closed = st.closed;
        out->vertices = mesh.vertices.size();
        out->faces = mesh.faces.size();
        out->faces_before_decimation = g.faces_before_simplify;
        for (const StageStats& s : g.stages) {
            out->seconds_encode += s.seconds_encode;
            out->seconds_denoise += s.seconds_sample;
            out->seconds_decode += s.seconds_load;   // transformer loading (no separate decoder)
            out->seconds_mesh += s.seconds_mesh + s.seconds_fit;
        }
        out->seconds_mesh += g.seconds_simplify;
        out->resolution = r.resolution;
        out->tokens = g.stages.empty() ? 0 : g.stages.back().tokens;
        if (r.print_ready) {
            gufo::mesh::PrintMesh& pm = out->print_source;
            pm.positions.reserve(mesh.vertices.size() * 3);
            for (const auto& v : mesh.vertices) {
                pm.positions.push_back(v.x);
                pm.positions.push_back(v.y);
                pm.positions.push_back(v.z);
            }
            for (const auto& f : mesh.faces) pm.indices.insert(pm.indices.end(), f.begin(), f.end());
        }
        return true;
    }
    std::size_t weight_bytes() const override { return backend_.bytes(); }
    int default_steps() const override { return stages_.front().steps; }
    float default_guidance() const override { return stages_.front().guidance; }
    std::string capability_note() const override { return "mesh-refine"; }
    std::string attribution() const override {
        return "Direct3D-V3 (DreamTech, MIT). Built with DINOv3 (Meta, DINOv3 License).";
    }
    std::vector<int> resolutions() const override {
        std::vector<int> r;
        for (const auto& s : stages_) r.push_back(s.resolution);
        return r;
    }
    int default_resolution() const override {
        const auto rs = resolutions();
        return std::find(rs.begin(), rs.end(), 1024) != rs.end() ? 1024 : rs.back();
    }
    bool needs_mesh() const override { return true; }
    bool whole_job_progress() const override { return true; }

private:
    HipBackend backend_;
    std::vector<StageConfig> stages_;
    std::mutex mutex_;
};

}  // namespace

std::unique_ptr<triposg::ObjektRunner> CreateObjektRunner(const fs::path& dir, const fs::path& image_encoder,
                                                          std::string* error) {
    const std::vector<int> installed = installed_stages(dir);
    if (installed.empty()) {
        if (error) *error = "Direct3D-V3 snapshot incomplete (shape_transformers_512 missing): " + dir.string();
        return nullptr;
    }
    const fs::path dino = image_encoder.empty() ? find_image_encoder(dir) : image_encoder;
    std::error_code ec;
    if (dino.empty() || !fs::is_regular_file(dino_weights_file(dino), ec)) {
        if (error)
            *error = "Direct3D-V3 needs the DINOv3 ViT-H+/16 encoder (facebook/dinov3-vith16plus-pretrain-lvd1689m, "
                     "gated: accept Meta's terms) next to the snapshot or via --direct3d-image-encoder";
        return nullptr;
    }
    std::vector<StageConfig> stages;
    for (int res : installed) {
        StageConfig s;
        if (!LoadStageConfig(dir / ("shape_transformers_" + std::to_string(res)) / "config.json", &s, nullptr, error))
            return nullptr;
        stages.push_back(s);
    }
    return std::make_unique<Direct3dRunner>(dir, dino, std::move(stages));
}

}  // namespace gufo::direct3d_v3
