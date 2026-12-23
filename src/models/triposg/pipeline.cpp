// TripoSG: image -> GLB pipeline (see pipeline.hpp). Compiled into the HIP library.
// AI-assisted (Claude Code), 2026-11-12.
#include "pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>

#include "src/models/triposg/dinov2.hpp"
#include "src/models/triposg/dinov2_positions.hpp"
#include "src/models/triposg/dit.hpp"
#include "src/models/triposg/dual_marching_cubes.hpp"
#include "src/models/triposg/glb_writer.hpp"
#include "src/models/triposg/marching_cubes.hpp"
#include "src/models/triposg/mesh_decimate.hpp"
#include "src/models/triposg/mesh_inner.hpp"
#include "src/models/triposg/mesh_preview.hpp"
#include "src/models/triposg/npy.hpp"
#include "src/models/triposg/preprocess.hpp"
#include "src/models/triposg/scheduler.hpp"
#include "src/models/triposg/sdf_grid.hpp"
#include "src/models/triposg/sdf_refine.hpp"
#include "src/models/triposg/vae.hpp"

namespace gufo::triposg {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::vector<float> gaussian_noise(std::size_t count, std::uint64_t seed) {
    std::vector<float> out(count);
    std::uint64_t state = seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL;
    auto uniform = [&]() {
        state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
        return (static_cast<double>((state * 0x2545F4914F6CDD1DULL) >> 11) + 0.5) / 9007199254740992.0;
    };
    for (std::size_t i = 0; i + 1 < count; i += 2) {
        const double u1 = uniform(), u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        out[i] = static_cast<float>(r * std::cos(6.283185307179586 * u2));
        out[i + 1] = static_cast<float>(r * std::sin(6.283185307179586 * u2));
    }
    if (count % 2) out[count - 1] = static_cast<float>(std::sqrt(-2.0 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()));
    return out;
}

bool cancelled(const std::atomic<bool>* cancel) { return cancel != nullptr && cancel->load(); }

// Geometry extraction as the original's hierarchical_extract_geometry (band test in FP16
// sigmoid space, dilation 2, Lewiner marching cubes). Diagnostic switches for A/B runs, read on
// every request (worker environment): GUFO_TRIPOSG_BAND=logit1 (old |logit| < 1 band),
// GUFO_TRIPOSG_DILATE=<n>, GUFO_TRIPOSG_MC=classic|join|lewiner|dmc (dmc = dual marching cubes),
// GUFO_TRIPOSG_DENSE=1 (query the whole final grid, no band: reference; at 1024 about 1.07 G
// queries), GUFO_TRIPOSG_PATH=flash (the original's default flash_extract_geometry: 64 -> 127 ->
// 253 -> 505 points, unqueried points NaN, dual marching cubes), GUFO_TRIPOSG_RES=256|512|1024
// (overrides the request; also 1536, 2048), GUFO_TRIPOSG_ISO=<level> (surface at value = level instead of 0; the
// decoder is negative inside, so a positive level thickens thin parts; band and sign tests follow the
// level), GUFO_TRIPOSG_ISO_LOCAL=<raise> (resolution >= 1024 only: raise the level by up to <raise>
// only on small flat plateaus just above the surface, see RefineOptions::local_iso; default
// kDefaultIsoLocal, 0 = off; GUFO_TRIPOSG_ISO_LOCAL_GRAD / _MAX tune it; GUFO_TRIPOSG_ISO_LOCAL_GUARD=0 turns the
// blob guard off, GUFO_TRIPOSG_ISO_LOCAL_BRIDGE=0 the bridge guard, _BRIDGE_WALL / _BRIDGE_RADIUS tune it, see
// RefineOptions::bridge_guard), GUFO_TRIPOSG_DUMP (field dump, see dump_field).
// Local level on by default: closes rolled hems and jacket flaps whose field hovers just above 0
// (tuned on field dumps, triposg.md "Local level"); only used at resolution >= 1024.
constexpr float kDefaultIsoLocal = 0.45f;

struct GeometryChoice {
    SdfBandTest band_test = SdfBandTest::sigmoid_fp16;
    float band = GeometryConfig::band_threshold;
    int dilate = GeometryConfig::band_dilate;
    MarchingCubesMethod mc = MarchingCubesMethod::lewiner;
    bool dmc = false;
    bool dense = false;
    bool flash = false;
    int resolution = 0;  // 0 = as requested
    float iso = 0.f;
    float iso_local = kDefaultIsoLocal;
};

GeometryChoice geometry_choice() {
    GeometryChoice g;
    if (const char* b = std::getenv("GUFO_TRIPOSG_BAND"); b && std::string(b) == "logit1") g.band_test = SdfBandTest::abs_value;
    if (const char* d = std::getenv("GUFO_TRIPOSG_DILATE"); d && *d) g.dilate = std::max(0, std::atoi(d));
    if (const char* m = std::getenv("GUFO_TRIPOSG_MC")) {
        const std::string v = m;
        if (v == "classic") g.mc = MarchingCubesMethod::classic;
        else if (v == "join") g.mc = MarchingCubesMethod::classic_join_inside;
        else if (v == "dmc") g.dmc = true;
    }
    if (const char* d = std::getenv("GUFO_TRIPOSG_DENSE"); d && std::string(d) == "1") g.dense = true;
    if (const char* p = std::getenv("GUFO_TRIPOSG_PATH"); p && std::string(p) == "flash") g.flash = true;
    if (const char* r = std::getenv("GUFO_TRIPOSG_RES"); r && *r) g.resolution = std::atoi(r);
    if (const char* i = std::getenv("GUFO_TRIPOSG_ISO"); i && *i) g.iso = static_cast<float>(std::atof(i));
    if (const char* i = std::getenv("GUFO_TRIPOSG_ISO_LOCAL"); i && *i) g.iso_local = static_cast<float>(std::atof(i));
    if (const char* i = std::getenv("GUFO_TRIPOSG_ISO_LOKAL"); i && *i) g.iso_local = static_cast<float>(std::atof(i));  // alias
    return g;
}

const char* mc_name(const GeometryChoice& g) {
    if (g.dmc || g.flash) return "dmc";
    return g.mc == MarchingCubesMethod::lewiner ? "lewiner" : g.mc == MarchingCubesMethod::classic ? "classic" : "join";
}

// Field dump for offline analysis: GUFO_TRIPOSG_DUMP="x0,y0,z0,x1,y1,z1[,step]" (several boxes
// separated by ';', decoder/GLB coordinates, default step 2 * 1.005 / 1022 = the 1024 lattice)
// queries the decoder on a regular lattice inside each box and writes
// <GUFO_TRIPOSG_DUMP_DIR or .>/triposg_field_<k>.npy (float32 [nx, ny, nz], decoder values,
// negative inside) and triposg_field_<k>.json (origin, step, shape). At most 400 M points per box.
bool dump_field(const SdfQuery& query, std::string* error) {
    const char* spec = std::getenv("GUFO_TRIPOSG_DUMP");
    if (!spec || !*spec) return true;
    const char* dir_env = std::getenv("GUFO_TRIPOSG_DUMP_DIR");
    const std::filesystem::path dir = dir_env && *dir_env ? std::filesystem::path(dir_env) : std::filesystem::path(".");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::string all = spec;
    std::size_t start = 0;
    int k = 0;
    while (start < all.size()) {
        const std::size_t end = std::min(all.find(';', start), all.size());
        const std::string box = all.substr(start, end - start);
        start = end + 1;
        double v[7] = {0, 0, 0, 0, 0, 0, 2.0 * GeometryConfig::bounds / 1022.0};
        int got = 0;
        std::size_t p = 0;
        while (got < 7 && p < box.size()) {
            char* e = nullptr;
            const double d = std::strtod(box.c_str() + p, &e);
            if (e == box.c_str() + p) break;
            v[got++] = d;
            p = static_cast<std::size_t>(e - box.c_str());
            while (p < box.size() && (box[p] == ',' || box[p] == ' ')) ++p;
        }
        if (got < 6 || v[6] <= 0) {
            std::fprintf(stderr, "triposg: dump box %d ignored: '%s'\n", k, box.c_str());
            ++k;
            continue;
        }
        std::size_t n[3];
        for (int a = 0; a < 3; ++a) n[a] = static_cast<std::size_t>(std::max(1.0, std::floor((v[a + 3] - v[a]) / v[6]) + 1));
        const std::size_t total = n[0] * n[1] * n[2];
        if (total > 400000000ull) {
            std::fprintf(stderr, "triposg: dump box %d too large (%zu points)\n", k, total);
            ++k;
            continue;
        }
        std::vector<float> field(total), pts, vals;
        std::size_t done = 0;
        const std::size_t chunk = 1 << 18;
        while (done < total) {
            const std::size_t m = std::min(chunk, total - done);
            pts.resize(m * 3);
            for (std::size_t i = 0; i < m; ++i) {
                const std::size_t li = done + i;
                const std::size_t ix = li / (n[1] * n[2]), iy = (li / n[2]) % n[1], iz = li % n[2];
                pts[3 * i] = static_cast<float>(v[0] + v[6] * static_cast<double>(ix));
                pts[3 * i + 1] = static_cast<float>(v[1] + v[6] * static_cast<double>(iy));
                pts[3 * i + 2] = static_cast<float>(v[2] + v[6] * static_cast<double>(iz));
            }
            if (!query(pts.data(), static_cast<int>(m), &vals, error)) return false;
            std::copy(vals.begin(), vals.end(), field.begin() + static_cast<std::ptrdiff_t>(done));
            done += m;
        }
        const std::filesystem::path npy_path = dir / ("triposg_field_" + std::to_string(k) + ".npy");
        if (!npy::write_f32(npy_path, field.data(), {n[0], n[1], n[2]}, error)) return false;
        if (FILE* f = std::fopen((dir / ("triposg_field_" + std::to_string(k) + ".json")).string().c_str(), "wb")) {
            std::fprintf(f, "{\"origin\": [%.9g, %.9g, %.9g], \"step\": %.9g, \"shape\": [%zu, %zu, %zu], \"box\": \"%s\", "
                            "\"sign\": \"negative inside\", \"bounds\": %.6g}\n",
                         v[0], v[1], v[2], v[6], n[0], n[1], n[2], box.c_str(), static_cast<double>(GeometryConfig::bounds));
            std::fclose(f);
        }
        std::fprintf(stderr, "triposg: dump box %d: %zu x %zu x %zu points -> %s\n", k, n[0], n[1], n[2], npy_path.string().c_str());
        ++k;
    }
    return true;
}

}  // namespace

// Conditioning size for measurements: GUFO_TRIPOSG_IMAGE_SIZE=224|238|...|518 and GUFO_TRIPOSG_TOKENS=2048|4096
// override the request (read on every request). Other values are an error, not a silent default.
static bool conditioning_choice(const GenerateOptions& o, int* image_size, int* num_tokens, std::string* error) {
    *image_size = o.image_size;
    *num_tokens = o.num_tokens;
    if (const char* e = std::getenv("GUFO_TRIPOSG_IMAGE_SIZE"); e && *e) *image_size = std::atoi(e);
    if (const char* e = std::getenv("GUFO_TRIPOSG_TOKENS"); e && *e) *num_tokens = std::atoi(e);
    if (!valid_image_size(*image_size)) {
        if (error) *error = "triposg: image_size must be a multiple of 14 between 224 and 518 (got " + std::to_string(*image_size) + ")";
        return false;
    }
    if (*num_tokens != 2048 && *num_tokens != 4096) {
        if (error) *error = "triposg: num_tokens must be 2048 or 4096 (got " + std::to_string(*num_tokens) + ")";
        return false;
    }
    return true;
}

struct Pipeline::Impl {
    Dinov2Weights dino_tables;  // position tables only (baked 224 px and trained 518 px), for other input sizes
    std::unique_ptr<Dinov2Hip> dino;
    std::unique_ptr<DitHip> dit;
    std::unique_ptr<VaeHip> vae;
    std::size_t weight_bytes = 0;
};

Pipeline::Pipeline(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Pipeline::~Pipeline() = default;
std::size_t Pipeline::weight_bytes() const { return impl_->weight_bytes; }

std::unique_ptr<Pipeline> Pipeline::Load(const std::filesystem::path& weights, std::string* error) {
    auto impl = std::make_unique<Impl>();
    Dinov2Weights dw;
    if (!Dinov2Weights::Load(weights, &dw, error)) return nullptr;
    impl->dino = Dinov2Hip::Create(dw, error);
    if (!impl->dino) return nullptr;
    impl->weight_bytes += impl->dino->device_bytes();
    impl->dino_tables.grid = dw.grid;
    impl->dino_tables.positions = std::move(dw.positions);
    impl->dino_tables.trained_positions = std::move(dw.trained_positions);
    dw = Dinov2Weights();
    impl->dit = DitHip::Create(weights, error);
    if (!impl->dit) return nullptr;
    impl->vae = VaeHip::Create(weights, error);
    if (!impl->vae) return nullptr;
    return std::unique_ptr<Pipeline>(new Pipeline(std::move(impl)));
}

bool Pipeline::Generate(const std::uint8_t* rgba, int width, int height, const GenerateOptions& o,
                        const GenerateProgress& progress, const std::atomic<bool>* cancel, GenerateResult* result,
                        std::string* error) {
    Impl& m = *impl_;
    auto report = [&](const std::string& phase, int done, int total) {
        if (progress) progress(phase, done, total);
    };
    auto fail_cancel = [&]() {
        if (error) *error = "cancelled";
        return false;
    };
    // 1. Preprocess + DINOv2.
    auto t0 = Clock::now();
    report("encode", 0, 2);
    int image_size = 0, latent_tokens = 0;
    if (!conditioning_choice(o, &image_size, &latent_tokens, error)) return false;
    // Another input size: the same crop at a finer scale and the matching position table. At 224
    // nothing changes (default options, the baked table stays on the device).
    if (image_size / DinoConfig::patch != m.dino->grid()) {
        if (!m.dino_tables.SetGrid(image_size / DinoConfig::patch, error) ||
            !m.dino->SetGrid(m.dino_tables.grid, m.dino_tables.positions, error))
            return false;
    }
    Preprocessed pre;
    if (!preprocess_rgba(rgba, width, height, &pre, error, preprocess_options_for(image_size))) return false;
    report("encode", 1, 2);
    std::vector<float> tokens;
    if (!m.dino->Encode(pre.pixels.data(), &tokens, error)) return false;
    report("encode", 2, 2);
    result->seconds_encode = seconds_since(t0);
    const int image_tokens = static_cast<int>(tokens.size() / DinoConfig::width);
    result->image_size = image_size;
    result->image_tokens = image_tokens;
    result->latent_tokens = latent_tokens;
    std::fprintf(stderr, "triposg: conditioning image_size=%d image_tokens=%d latent_tokens=%d encode_s=%.1f\n", image_size, image_tokens,
                 latent_tokens, result->seconds_encode);
    std::fflush(stderr);
    if (cancelled(cancel)) return fail_cancel();

    // 2. Denoising with CFG (Euler on the host in FP32).
    t0 = Clock::now();
    const int steps = std::max(1, o.steps);
    const std::vector<float> sigmas = flow_sigmas(steps);
    std::vector<float> x = gaussian_noise(static_cast<std::size_t>(latent_tokens) * DitConfig::in_channels, o.seed);
    const std::vector<float> zeros(tokens.size(), 0.f);
    std::vector<float> v_cond, v_uncond;
    const bool cfg = o.guidance > 1.f;
    for (int i = 0; i < steps; ++i) {
        if (cancelled(cancel)) return fail_cancel();
        const float t = flow_timestep(sigmas, i);
        if (!m.dit->Forward(x.data(), latent_tokens, tokens.data(), image_tokens, t, &v_cond, nullptr, error)) return false;
        if (cfg) {
            if (!m.dit->Forward(x.data(), latent_tokens, zeros.data(), image_tokens, t, &v_uncond, nullptr, error)) return false;
            apply_guidance(&v_cond, v_uncond, o.guidance);
        }
        euler_step(x, v_cond, sigmas, i);
        report("denoise", i + 1, steps);
    }
    result->seconds_denoise = seconds_since(t0);

    // 3. VAE decode on the hierarchical grid (or the original's flash grid), 4. surface.
    t0 = Clock::now();
    if (!m.vae->Prepare(x.data(), latent_tokens, error)) return false;
    const GeometryChoice gc = geometry_choice();
    const int resolution = gc.resolution > 0 ? gc.resolution : o.resolution;
    // Points per decoder launch: the cross attention grows with the latent tokens, keep its size.
    const int query_points = static_cast<int>(32768LL * DitConfig::latent_tokens / latent_tokens);
    const SdfQuery query = [&](const float* p, int n, std::vector<float>* values, std::string* e) {
        if (cancelled(cancel)) {
            if (e) *e = "cancelled";
            return false;
        }
        return m.vae->Query(p, n, values, e, query_points);
    };
    if (!dump_field(query, error)) return false;
    report("decode", 0, 1000);
    Mesh mesh;
    std::size_t skipped_quads = 0, near_miss = 0, plateau_parts = 0, plateau_skipped = 0, plateau_parts_bridging = 0;
    std::string path_name;
    double mesh_seconds = 0;
    if (gc.flash) {
        // The original's default: flash_extract_geometry + DiffDMC on 505^3 with NaN holes.
        path_name = "flash505";
        FlashGridOptions fo;
        fo.bounds = GeometryConfig::bounds;
        fo.iso = gc.iso;
        if (resolution < 512) fo.points = {64, 127, 253};
        fo.progress_points = [&](int level, std::size_t done, std::size_t total) {
            const double f = total > 0 ? static_cast<double>(std::min(done, total)) / static_cast<double>(total) : 1.0;
            const double levels = static_cast<double>(fo.points.size());
            report("decode", static_cast<int>((level + f) / levels * 1000.0), 1000);
        };
        SdfGridResult grid;
        if (!extract_flash_grid(query, fo, &grid, error)) return false;
        result->grid_points_per_level = grid.queried_per_level;
        result->seconds_decode = seconds_since(t0);
        t0 = Clock::now();
        report("mesh", 0, 3);
        nudge_off_level(&grid.half, gc.iso);
        ScalarGrid sg;
        sg.half_values = grid.half.data();
        sg.nx = sg.ny = sg.nz = static_cast<std::size_t>(grid.n);
        for (int a = 0; a < 3; ++a) { sg.min[a] = -GeometryConfig::bounds; sg.max[a] = GeometryConfig::bounds; }
        DmcOptions dop;
        dop.iso_level = gc.iso;
        dop.inside_positive = false;
        mesh = dual_marching_cubes(sg, dop, &skipped_quads);
    } else if (resolution >= 1024) {
        // Band 256 -> 512 as below, then one more band level with factor = resolution / 512 fine
        // cells per 512 cell (1024: 1023 points per axis, 1536: 1534, 2048: 2045), meshed block by
        // block (no full fine grid in memory). Dense: every fine point queried.
        const int factor = std::max(2, (resolution + 256) / 512);
        path_name = std::string(gc.dense ? "dense" : "band") + std::to_string(factor * 512);
        SdfGridResult grid;
        if (!gc.dense) {
            SdfGridOptions go;
            go.levels = {256, 512};
            go.band_test = gc.band_test;
            go.band = gc.band;
            go.dilate = gc.dilate;
            go.iso = gc.iso;
            go.chunk = 32768;
            go.progress_points = [&](int level, std::size_t done, std::size_t total) {
                const double f = total > 0 ? static_cast<double>(std::min(done, total)) / static_cast<double>(total) : 1.0;
                report("decode", static_cast<int>((level == 0 ? f * 0.15 : 0.15 + 0.15 * f) * 1000.0), 1000);
            };
            if (!extract_sdf_grid(query, go, &grid, error)) return false;
            result->grid_points_per_level = grid.queried_per_level;
        } else {
            grid.n = 512;
        }
        RefineOptions ro;
        ro.bounds = GeometryConfig::bounds;
        ro.band_test = gc.band_test;
        ro.band = gc.band;
        ro.dilate = gc.dilate;
        ro.dense = gc.dense;
        ro.factor = factor;
        ro.method = gc.dmc ? SurfaceMethod::dmc
                  : gc.mc == MarchingCubesMethod::classic ? SurfaceMethod::mc_classic
                  : gc.mc == MarchingCubesMethod::classic_join_inside ? SurfaceMethod::mc_join : SurfaceMethod::mc_lewiner;
        ro.iso_level = gc.iso;
        ro.local_iso = gc.iso_local;
        if (const char* e = std::getenv("GUFO_TRIPOSG_ISO_LOCAL_GRAD"); e && *e) ro.local_grad = static_cast<float>(std::atof(e));
        if (const char* e = std::getenv("GUFO_TRIPOSG_ISO_LOCAL_MAX"); e && *e) ro.local_max_points = static_cast<std::size_t>(std::atoll(e));
        if (const char* e = std::getenv("GUFO_TRIPOSG_ISO_LOCAL_GUARD"); e && std::string(e) == "0") ro.blob_guard = false;
        if (const char* e = std::getenv("GUFO_TRIPOSG_ISO_LOCAL_BRIDGE"); e && std::string(e) == "0") ro.bridge_guard = false;
        if (const char* e = std::getenv("GUFO_TRIPOSG_ISO_LOCAL_BRIDGE_WALL"); e && *e) ro.bridge_wall = static_cast<float>(std::atof(e));
        if (const char* e = std::getenv("GUFO_TRIPOSG_ISO_LOCAL_BRIDGE_RADIUS"); e && *e) ro.bridge_radius = static_cast<float>(std::atof(e));
        ro.inside_positive = false;
        const double base = gc.dense ? 0.0 : 0.3;
        ro.progress = [&](std::size_t done, std::size_t total) {
            const double f = total > 0 ? static_cast<double>(done) / static_cast<double>(total) : 1.0;
            report("decode", static_cast<int>((base + (1.0 - base) * f) * 1000.0), 1000);
        };
        RefineStats rs;
        const auto t_mesh = Clock::now();
        if (!refine_mesh_blockwise(query, gc.dense ? nullptr : grid.half.data(), grid.n, ro, &mesh, &rs, error)) return false;
        mesh_seconds = seconds_since(t_mesh);
        grid.half.clear();
        grid.half.shrink_to_fit();
        result->grid_points_per_level.push_back(rs.queried);
        skipped_quads = rs.skipped_quads;
        near_miss = rs.near_miss_points;
        plateau_parts = rs.plateau_parts;
        plateau_skipped = rs.plateau_parts_skipped;
        result->blobs_guarded = rs.blobs_guarded;
        result->bridge_points = rs.bridge_points;
        plateau_parts_bridging = rs.plateau_parts_bridging;
        result->seconds_decode = seconds_since(t0);
        t0 = Clock::now();
        report("mesh", 0, 3);
    } else {
        path_name = gc.dense ? "dense" : "band";
        SdfGridOptions go;
        go.levels = resolution >= 512 ? std::vector<int>{256, 512} : std::vector<int>{256};
        if (gc.dense) go.levels = {go.levels.back()};
        go.band_test = gc.band_test;
        go.band = gc.band;
        go.dilate = gc.dilate;
        go.iso = gc.iso;
        go.chunk = 32768;
        // Progress in 1/1000 of the decode. The band size is known only when level 1 starts: until
        // then the coarse grid counts as `coarse_share` (band estimated at 60 % of the coarse
        // points, measured 30-80 % with the original band); level 1 fills the rest by its points.
        const bool refine = go.levels.size() > 1;
        const double coarse_share = refine ? 1.0 / 1.6 : 1.0;
        go.progress_points = [&](int level, std::size_t done, std::size_t total) {
            const double f = total > 0 ? static_cast<double>(std::min(done, total)) / static_cast<double>(total) : 1.0;
            const double share = level == 0 ? f * coarse_share : coarse_share + (1.0 - coarse_share) * f;
            report("decode", static_cast<int>(share * 1000.0), 1000);
        };
        SdfGridResult grid;
        if (!extract_sdf_grid(query, go, &grid, error)) return false;
        result->seconds_decode = seconds_since(t0);
        result->grid_points_per_level = grid.queried_per_level;
        t0 = Clock::now();
        report("mesh", 0, 3);
        nudge_off_level(&grid.half, gc.iso);  // no vertex exactly on a (half-quantised) sample
        ScalarGrid sg;
        sg.half_values = grid.half.data();
        sg.nx = sg.ny = sg.nz = static_cast<std::size_t>(grid.n);
        for (int a = 0; a < 3; ++a) { sg.min[a] = -GeometryConfig::bounds; sg.max[a] = GeometryConfig::bounds; }
        if (gc.dmc) {
            DmcOptions dop;
            dop.iso_level = gc.iso;
            dop.inside_positive = false;
            mesh = dual_marching_cubes(sg, dop, &skipped_quads);
        } else {
            MarchingCubesOptions mo;
            mo.inside_positive = false;   // the decoder output is negative inside (config.hpp VaeConfig)
            mo.iso_level = gc.iso;
            mo.method = gc.mc;
            mesh = marching_cubes(sg, mo);
        }
    }
    report("decode", 1000, 1000);
    // Enclosed bubbles / inner walls / cavity shells inside the largest part (invisible, but parts
    // and faces): removed before decimation unless switched off (GUFO_TRIPOSG_INNER=0).
    bool inner = o.remove_inner_parts;
    if (const char* e = std::getenv("GUFO_TRIPOSG_INNER"); e && std::string(e) == "0") inner = false;
    std::size_t parts_before_inner = 0;
    if (inner) {
        const InnerPartsStats is = remove_inner_parts(&mesh);
        parts_before_inner = is.parts;
        result->inner_parts_removed = is.removed_parts;
        result->inner_area_removed = is.removed_area_share;
    }
    // Loose small parts (floaters: near-zero blobs, broken-off hair bits), as Hunyuan3D-2's
    // FloaterRemover: parts below 0.5 % of the largest part's faces; GUFO_TRIPOSG_FLOATERS=0 keeps them.
    bool floaters = true;
    if (const char* e = std::getenv("GUFO_TRIPOSG_FLOATERS"); e && std::string(e) == "0") floaters = false;
    if (floaters) result->floaters_removed = remove_small_parts(&mesh, 0.005).removed_parts;
    result->faces_before_decimation = mesh.faces.size();
    const std::vector<std::size_t> parts = component_sizes(mesh);
    result->components = parts.size();
    result->largest_component_share = mesh.faces.empty() ? 0.0 : static_cast<double>(parts.front()) / static_cast<double>(mesh.faces.size());
    // Open edges before decimation (skipped above 4 M faces: the check needs ~100 bytes per edge).
    const long long open_before = mesh.faces.size() <= 4000000 ? static_cast<long long>(count_open_edges(mesh)) : -1;
    report("mesh", 1, 3);
    if (cancelled(cancel)) return fail_cancel();
    // The edge collapses (mesh_decimate.cpp) only merge vertices of one component and keep the
    // link condition: no component is split, merged or removed (tests/models/triposg/sdf_grid_test.cpp).
    if (o.max_faces > 0 && mesh.faces.size() > static_cast<std::size_t>(o.max_faces)) {
        DecimateOptions d;
        d.target_faces = static_cast<std::size_t>(o.max_faces);
        mesh = decimate(mesh, d);
    }
    report("mesh", 2, 3);
    {
        std::string q;
        for (std::size_t k : result->grid_points_per_level) q += (q.empty() ? "" : "+") + std::to_string(k);
        std::fprintf(stderr,
                     "triposg: geometry path=%s res=%d band=%s dilate=%d mc=%s dense=%d iso=%g iso_local=%g plateau_points=%zu plateau_parts=%zu plateau_too_large=%zu plateau_parts_bridging=%zu bridge_points=%zu blobs_guarded=%zu floaters_removed=%zu queries=%s faces=%zu components=%zu "
                     "largest=%.4f inner=%d parts_before_inner=%zu inner_parts_removed=%zu inner_area_removed=%.4f open_edges=%lld skipped_quads=%zu decimated_faces=%zu decimated_components=%zu decode_s=%.1f "
                     "blockmesh_s=%.1f mesh_s=%.1f\n",
                     path_name.c_str(), resolution, gc.band_test == SdfBandTest::sigmoid_fp16 ? "sigmoid" : "logit1", gc.dilate, mc_name(gc),
                     gc.dense ? 1 : 0, static_cast<double>(gc.iso), static_cast<double>(gc.iso_local), near_miss, plateau_parts, plateau_skipped, plateau_parts_bridging, result->bridge_points, result->blobs_guarded, result->floaters_removed, q.c_str(), result->faces_before_decimation, result->components,
                     result->largest_component_share, inner ? 1 : 0, parts_before_inner, result->inner_parts_removed, result->inner_area_removed, open_before, skipped_quads, mesh.faces.size(), component_sizes(mesh).size(),
                     result->seconds_decode, mesh_seconds, seconds_since(t0));
        std::fflush(stderr);
    }
    result->vertices = mesh.vertices.size();
    result->faces = mesh.faces.size();
    result->closed = count_open_edges(mesh) == 0;
    result->volume = signed_volume(mesh);
    bounding_box(mesh, result->bbox_min, result->bbox_max);
    result->seconds_mesh = seconds_since(t0);
    report("export", 0, 1);
    result->glb = write_glb(mesh);
    if (o.keep_mesh) {   // print-ready step (src/core/mesh/print_ready.hpp)
        gufo::mesh::PrintMesh& pm = result->mesh;
        pm.positions.resize(mesh.vertices.size() * 3);
        for (std::size_t v = 0; v < mesh.vertices.size(); ++v) {
            pm.positions[v * 3] = mesh.vertices[v].x;
            pm.positions[v * 3 + 1] = mesh.vertices[v].y;
            pm.positions[v * 3 + 2] = mesh.vertices[v].z;
        }
        pm.indices.resize(mesh.faces.size() * 3);
        for (std::size_t f = 0; f < mesh.faces.size(); ++f)
            for (int k = 0; k < 3; ++k) pm.indices[f * 3 + k] = mesh.faces[f][static_cast<std::size_t>(k)];
    }
    if (o.preview) {
        PreviewOptions po;
        po.size = o.preview_size;
        int pw = 0, ph = 0;
        const auto rgb = render_preview(mesh, po, &pw, &ph);
        result->preview_png = encode_png_rgb(rgb.data(), pw, ph);
    }
    report("export", 1, 1);
    return true;
}

}  // namespace gufo::triposg
