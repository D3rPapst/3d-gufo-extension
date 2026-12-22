// Hunyuan3D-2.1 Paint pipeline (textureGenPipeline.Hunyuan3DPaintPipeline without the remesh step):
// GLB in -> xatlas UV -> view selection -> normal / position maps -> VAE / DINOv2 conditions ->
// multiview PBR diffusion (dual-stream UNet2p5D, UniPC 15 steps, three-way CFG 3.0) -> VAE decode ->
// RealESRGAN x4 -> back projection + bake into a 4096 UV map -> vertex + Navier-Stokes inpaint ->
// 2048 baseColor and metallicRoughness textures -> GLB with the unchanged positions / triangles.
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/hy3dpaint/nets.hpp"
#include "src/models/hy3dpaint/paint_cpu.hpp"

namespace gufo::hy3dpaint {

struct PaintModels {
    std::unique_ptr<gpu::Context> ctx;
    std::unique_ptr<Vae> vae;
    std::unique_ptr<Unet> unet;
    std::unique_ptr<Dino> dino;
    std::unique_ptr<Esrgan> esrgan;   // null: views are resized bicubically instead
    std::size_t bytes() const;
};

// dir holds hy3dpaint_{unet,vae,dino,esrgan}.safetensors (tools/hy3dpaint/convert.py).
std::unique_ptr<PaintModels> load_models(const std::filesystem::path& dir, std::string* error);
bool has_weights_dir(const std::filesystem::path& dir);

struct PaintOptions {
    int max_views = 6;         // 6..9 (demo 6, gradio app 8)
    int view_size = 512;       // 512 or 768
    int steps = 15;
    float guidance = 3.f;
    std::uint64_t seed = 0;
    bool super_resolution = true;
    bool pbr = true;           // also bake metallic / roughness
    int texture_size = 4096;   // bake resolution; the GLB gets half of it (save_mesh(downsample=True))
    int render_size = 2048;
    // all reference images go into the reference attention (the original passes only the first);
    // DINOv2 always sees the first one.
    bool all_references = true;
    // texels inside triangles no view covered: filled from the surrounding surface in 3D
    // (Renderer::inpaint_mesh) instead of the original's vertex-texel + UV-space NS inpaint, which
    // pulls colours of unrelated neighbouring charts into them. false = the original's texture_inpaint.
    bool mesh_fill = true;
    const std::atomic<bool>* cancel = nullptr;
    std::function<void(const std::string& phase, int done, int total)> progress;   // permille of the job
    // parity tests: initial latents [2 * views, h, w, 4] (empty = from seed)
    std::vector<float> init_latents;
};

struct PaintResult {
    std::vector<std::uint8_t> glb;
    std::size_t vertices_in = 0, vertices_out = 0, faces = 0, texels = 0;
    std::size_t unseen_texels = 0;   // triangle texels no view covered (filled by inpaint_mesh)
    std::vector<View> views;
    double seconds_prepare = 0, seconds_render = 0, seconds_condition = 0, seconds_diffusion = 0, seconds_decode = 0,
           seconds_upscale = 0, seconds_bake = 0, seconds_inpaint = 0, seconds_export = 0;
    std::size_t gpu_peak_bytes = 0;
    // intermediate images (RGB8) for previews / checks
    std::vector<Image8> mv_images;        // 2 * views at view_size (albedo, then mr)
    std::vector<std::uint8_t> albedo, mr;  // final textures [S, S, 3]
    int texture_out = 0;
};

bool paint_glb(PaintModels& m, std::span<const std::uint8_t> glb, const std::vector<Image8>& refs, const PaintOptions& o,
               PaintResult* out, std::string* error);

// GLB of the painted mesh: positions of `mesh` (bit copies of the input), TEXCOORD_0 = (u, 1 - v),
// smooth normals over the input vertices, baseColor (+ metallicRoughness: G roughness, B metallic) PNG.
std::vector<std::uint8_t> write_painted_glb(const PaintMesh& mesh, const std::vector<std::uint8_t>& albedo,
                                            const std::vector<std::uint8_t>* mr, int size);

}  // namespace gufo::hy3dpaint
