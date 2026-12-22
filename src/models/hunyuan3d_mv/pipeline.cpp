// Hunyuan3D-2mv shape: views -> GLB pipeline (see pipeline.hpp). Compiled into the HIP library.
// Decode and mesh stages follow src/models/hunyuan3d/pipeline.cpp (same decoder, grid and clean-up).
// AI-assisted (Claude Code), 2026-12-21.
#include "src/models/hunyuan3d_mv/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string>

#include "src/models/hunyuan3d/config.hpp"
#include "src/models/hunyuan3d/mesh_clean.hpp"
#include "src/models/hunyuan3d/preprocess.hpp"
#include "src/models/hunyuan3d/sampler.hpp"
#include "src/models/hunyuan3d_mv/hip.hpp"
#include "src/models/triposg/glb_writer.hpp"
#include "src/models/triposg/marching_cubes.hpp"
#include "src/models/triposg/mesh_decimate.hpp"
#include "src/models/triposg/mesh_inner.hpp"
#include "src/models/triposg/mesh_preview.hpp"
#include "src/models/triposg/sdf_grid.hpp"
#include "src/models/triposg/vae.hpp"

namespace gufo::hunyuan3d_mv {
namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
bool cancelled(const std::atomic<bool>* cancel) { return cancel != nullptr && cancel->load(); }

}  // namespace

struct Pipeline::Impl {
    FileInfo info;
    std::unique_ptr<NetworksHip> nets;
    std::unique_ptr<triposg::VaeHip> vae;
    std::size_t weight_bytes = 0;
    std::vector<float> latents;
    PipelineStats stats;
};

Pipeline::Pipeline(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Pipeline::~Pipeline() = default;
const FileInfo& Pipeline::info() const { return impl_->info; }
const std::vector<float>& Pipeline::last_latents() const { return impl_->latents; }
const PipelineStats& Pipeline::last_stats() const { return impl_->stats; }
std::size_t Pipeline::weight_bytes() const { return impl_->weight_bytes; }

std::unique_ptr<Pipeline> Pipeline::Load(const std::filesystem::path& weights, std::string* error) {
    auto impl = std::make_unique<Impl>();
    if (!read_file_info(weights, &impl->info, error)) return nullptr;
    if (impl->info.vae_layers != hunyuan3d::vae_shape().layers) {
        if (error) *error = "Hunyuan3D-2mv file without the VAE decoder: " + weights.string();
        return nullptr;
    }
    impl->nets = NetworksHip::Create(weights, impl->info, error);
    if (!impl->nets) return nullptr;
    impl->vae = triposg::VaeHip::Create(weights, error, hunyuan3d::vae_shape());
    if (!impl->vae) return nullptr;
    // Weights upload lazily on first use; report the file size as the expected footprint.
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(weights, ec);
    if (!ec) impl->weight_bytes = static_cast<std::size_t>(bytes);
    return std::unique_ptr<Pipeline>(new Pipeline(std::move(impl)));
}

bool Pipeline::Generate(const std::vector<View>& input, const GenerateOptions& o, const GenerateProgress& progress,
                        const std::atomic<bool>* cancel, GenerateResult* result, std::string* error) {
    Impl& m = *impl_;
    m.stats = {};
    const bool turbo = m.info.turbo();
    std::vector<int> ids, order;
    for (const View& v : input) ids.push_back(v.view_id);
    if (!sort_views(ids, &order, error)) return false;
    const int views = static_cast<int>(order.size());
    const int steps = std::max(turbo ? 1 : 2, o.steps);
    const std::vector<float> sigmas = turbo ? consistency_sigmas(steps, m.info.pcm_timesteps) : flow_sigmas(steps);
    const bool cfg = !turbo && o.guidance != 1.f;
    int calls = 0;
    for (int i = 0; i < steps; ++i)
        if (sigmas[static_cast<std::size_t>(i) + 1] != sigmas[static_cast<std::size_t>(i)]) calls += cfg ? 2 : 1;
    const ProgressWeights weights(calls, views, o.resolution, o.preview);
    auto report = [&](const std::string& phase, ProgressWeights::Stage stage, double fraction) {
        if (progress) progress(phase, weights.PerMille(stage, fraction), 1000);
    };
    auto fail_cancel = [&]() {
        if (error) *error = "cancelled";
        return false;
    };

    // 1. Per view: preprocessing + DINOv2-giant + view embedding, in view order.
    auto t0 = Clock::now();
    report("encode", ProgressWeights::kEncode, 0);
    const int T = m.info.dino.tokens(), W = m.info.dino.width;
    std::vector<float> cond;
    std::vector<int> sorted_ids;
    for (int k = 0; k < views; ++k) {
        const View& v = input[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])];
        hunyuan3d::Preprocessed pre;
        if (!hunyuan3d::preprocess_rgba(v.rgba, v.width, v.height, &pre, error)) {
            if (error) *error = std::string(kViewTags[static_cast<std::size_t>(v.view_id)]) + " view: " + *error;
            return false;
        }
        std::vector<float> tokens;
        if (!m.nets->EncodeView(pre.pixels.data(), &tokens, error)) return false;
        cond.insert(cond.end(), tokens.begin(), tokens.end());
        sorted_ids.push_back(v.view_id);
        report("encode", ProgressWeights::kEncode, static_cast<double>(k + 1) / views);
        if (cancelled(cancel)) return fail_cancel();
    }
    add_view_embedding(&cond, sorted_ids, T, W);
    m.stats.view_ids = sorted_ids;
    const int cond_tokens = T * views;
    if (!m.nets->SetCondition(cond, cond_tokens, error)) return false;
    result->seconds_encode = seconds_since(t0);

    // 2. Sampling. The reference runs in float16: t, the noise and the latents between steps are
    // rounded to half on the host (as for Hunyuan3D-2.1).
    t0 = Clock::now();
    const std::size_t count = static_cast<std::size_t>(Config::latent_tokens) * Config::latent_channels;
    std::vector<float> x = hunyuan3d::torch_randn(count, o.seed, /*half=*/true);
    std::vector<float> v_cond, v_uncond;
    const float guidance = hunyuan3d::round_half(o.guidance);
    for (int i = 0; i < steps; ++i) {
        if (cancelled(cancel)) return fail_cancel();
        if (sigmas[static_cast<std::size_t>(i) + 1] != sigmas[static_cast<std::size_t>(i)]) {
            const float t = hunyuan3d::flow_timestep(sigmas, i);
            if (!m.nets->Forward(x.data(), Config::latent_tokens, false, t, guidance, &v_cond, error)) return false;
            ++m.stats.model_calls;
            if (cfg) {
                if (!m.nets->Forward(x.data(), Config::latent_tokens, true, t, guidance, &v_uncond, error)) return false;
                ++m.stats.model_calls;
                for (std::size_t k = 0; k < count; ++k) {
                    const float u = hunyuan3d::round_half(v_uncond[k]), c = hunyuan3d::round_half(v_cond[k]);
                    v_cond[k] = hunyuan3d::round_half(u + o.guidance * (c - u));
                }
            } else {
                for (auto& e : v_cond) e = hunyuan3d::round_half(e);
            }
            hunyuan3d::euler_step(x, v_cond, sigmas, i);
            for (auto& e : x) e = hunyuan3d::round_half(e);
        }
        report("denoise", ProgressWeights::kDenoise, static_cast<double>(i + 1) / steps);
    }
    result->seconds_denoise = seconds_since(t0);
    m.latents = x;

    // 3. VAE decode on the hierarchical grid.
    t0 = Clock::now();
    std::vector<float> z(count);
    for (std::size_t k = 0; k < count; ++k) z[k] = x[k] / m.info.scale_factor;
    if (!m.vae->Prepare(z.data(), Config::latent_tokens, error)) return false;
    triposg::SdfGridOptions go;
    const int res = o.resolution == 384 || o.resolution == 256 ? o.resolution : 512;
    go.levels = hunyuan3d::grid_levels(res);
    go.bounds = Config::bounds;
    go.band = 0.98f;
    go.chunk = 32768;
    go.progress = [](const std::string&) {};
    const int levels = static_cast<int>(go.levels.size());
    go.progress_points = [&](int level, std::size_t done, std::size_t total) {
        const double f = total > 0 ? static_cast<double>(std::min(done, total)) / static_cast<double>(total) : 1.0;
        report("decode", ProgressWeights::kDecode, (level + f) / levels);
    };
    std::size_t done_points = 0;
    triposg::SdfGridResult grid;
    const triposg::SdfQuery query = [&](const float* p, int n, std::vector<float>* values, std::string* e) {
        if (cancelled(cancel)) {
            if (e) *e = "cancelled";
            return false;
        }
        if (!m.vae->Query(p, n, values, e, 32768)) return false;
        done_points += static_cast<std::size_t>(n);
        return true;
    };
    report("decode", ProgressWeights::kDecode, 0);
    if (!triposg::extract_sdf_grid(query, go, &grid, error)) return false;
    m.stats.grid_points = done_points;
    result->seconds_decode = seconds_since(t0);

    // 4. Marching cubes, floaters, decimation, export.
    t0 = Clock::now();
    report("mesh", ProgressWeights::kMesh, 0);
    triposg::ScalarGrid sg;
    sg.half_values = grid.half.data();
    sg.nx = sg.ny = sg.nz = static_cast<std::size_t>(grid.n);
    for (int a = 0; a < 3; ++a) { sg.min[a] = -Config::bounds; sg.max[a] = Config::bounds; }
    triposg::MarchingCubesOptions mo;
    mo.inside_positive = true;
    // As the original (skimage marching_cubes, method "lewiner"): keeps thin parts attached.
    mo.method = triposg::MarchingCubesMethod::lewiner;
    triposg::Mesh mesh = triposg::marching_cubes(sg, mo);
    grid.half.clear();
    grid.half.shrink_to_fit();
    if (mesh.faces.empty()) {
        if (error) *error = "the decoder found no surface (empty mesh)";
        return false;
    }
    // Enclosed parts first (any size), then small floaters, as in hunyuan3d-2.1;
    // GUFO_HY3D_INNER=0 switches the first off (shared with Hunyuan3D-2.1).
    if (const char* e = std::getenv("GUFO_HY3D_INNER"); !(e && std::string(e) == "0")) {
        const triposg::InnerPartsStats is = triposg::remove_inner_parts(&mesh);
        m.stats.inner_parts_removed = is.removed_parts;
        m.stats.inner_area_removed = is.removed_area_share;
    }
    const hunyuan3d::FloaterStats fs = hunyuan3d::remove_floaters(&mesh, Config::floater_ratio);
    m.stats.floaters_removed = fs.removed_components;
    result->faces_before_decimation = mesh.faces.size();
    report("mesh", ProgressWeights::kMesh, 1.0 / 3);
    if (cancelled(cancel)) return fail_cancel();
    if (o.max_faces > 0 && mesh.faces.size() > static_cast<std::size_t>(o.max_faces)) {
        triposg::DecimateOptions d;
        d.target_faces = static_cast<std::size_t>(o.max_faces);
        mesh = triposg::decimate(mesh, d);
    }
    report("mesh", ProgressWeights::kMesh, 2.0 / 3);
    result->vertices = mesh.vertices.size();
    result->faces = mesh.faces.size();
    result->closed = triposg::count_open_edges(mesh) == 0;
    result->volume = triposg::signed_volume(mesh);
    triposg::bounding_box(mesh, result->bbox_min, result->bbox_max);
    result->seconds_mesh = seconds_since(t0);
    report("export", ProgressWeights::kExport, 0);
    triposg::GlbWriteOptions wo;
    wo.generator = turbo ? "gufo hunyuan3d-2mv-turbo" : "gufo hunyuan3d-2mv";
    wo.mesh_name = "hunyuan3d-2mv";
    result->glb = triposg::write_glb(mesh, wo);
    if (o.keep_mesh) {
        gufo::mesh::PrintMesh& pm = result->mesh;
        pm.positions.resize(mesh.vertices.size() * 3);
        for (std::size_t vi = 0; vi < mesh.vertices.size(); ++vi) {
            pm.positions[vi * 3] = mesh.vertices[vi].x;
            pm.positions[vi * 3 + 1] = mesh.vertices[vi].y;
            pm.positions[vi * 3 + 2] = mesh.vertices[vi].z;
        }
        pm.indices.resize(mesh.faces.size() * 3);
        for (std::size_t f = 0; f < mesh.faces.size(); ++f)
            for (int k = 0; k < 3; ++k) pm.indices[f * 3 + k] = mesh.faces[f][static_cast<std::size_t>(k)];
    }
    if (o.preview) {
        triposg::PreviewOptions po;
        po.size = o.preview_size;
        int pw = 0, ph = 0;
        const auto rgb = triposg::render_preview(mesh, po, &pw, &ph);
        result->preview_png = triposg::encode_png_rgb(rgb.data(), pw, ph);
    }
    report("export", ProgressWeights::kExport, 1);
    return true;
}

}  // namespace gufo::hunyuan3d_mv
