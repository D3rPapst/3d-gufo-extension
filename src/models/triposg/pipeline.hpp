// TripoSG: the whole image -> GLB pipeline on the GPU (HIP build only):
// preprocess -> DINOv2 -> rectified-flow DiT (CFG, Euler) -> VAE decoder on a
// hierarchical SDF grid -> marching cubes -> decimation -> GLB + preview PNG.
// AI-assisted (Claude Code), 2026-11-12.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/core/mesh/print_ready.hpp"

namespace gufo::triposg {

struct GenerateOptions {
    int steps = 50;
    float guidance = 7.f;
    std::uint64_t seed = 42;
    int resolution = 512;      // final grid: 256, 512, 1024, 1536 or 2048 (coarse 256; above 512 a blockwise band level)
    int max_faces = 200000;    // 0 = no decimation (the original never decimates); keeps the parts
    bool preview = true;       // render preview.png (three views)
    int preview_size = 384;
    bool keep_mesh = false;    // hand the exported mesh back in GenerateResult::mesh (print-ready step)
    bool remove_inner_parts = true;  // drop parts enclosed by the largest part before decimation (mesh_inner.hpp)
    // Experimental, not what the model was trained with (docs/models/triposg.md "Input size"):
    int image_size = 224;      // DINOv2 input: 224 (the original's, 257 image tokens) or another multiple of 14 up to 518 (1370)
    int num_tokens = 2048;     // latent tokens: 2048 (the original's default) or 4096
};

struct GenerateResult {
    std::vector<std::uint8_t> glb;
    std::vector<std::uint8_t> preview_png;  // empty unless requested
    std::size_t vertices = 0, faces = 0, faces_before_decimation = 0;
    float bbox_min[3] = {0, 0, 0}, bbox_max[3] = {0, 0, 0};
    double volume = 0;
    bool closed = false;
    double seconds_encode = 0, seconds_denoise = 0, seconds_decode = 0, seconds_mesh = 0;
    std::vector<std::size_t> grid_points_per_level;   // decoder queries per grid level
    std::size_t components = 0;                       // connected parts before decimation
    double largest_component_share = 0;               // faces of the largest part / all faces
    std::size_t inner_parts_removed = 0;              // enclosed parts dropped (mesh_inner.hpp)
    double inner_area_removed = 0;                    // their share of the surface area
    std::size_t floaters_removed = 0;                 // loose parts < 0.5 % of the largest part's faces
    std::size_t blobs_guarded = 0;                    // near-zero blobs kept out of the local level
    std::size_t bridge_points = 0;                    // plateau points in an open gap between two bodies, not raised
    int image_size = 0, image_tokens = 0, latent_tokens = 0;   // conditioning actually used
    gufo::mesh::PrintMesh mesh;      // with keep_mesh: the exported mesh (glTF frame, no colours)
};

// phase: "encode" | "denoise" | "decode" | "mesh" | "export"; completed/total within the phase.
using GenerateProgress = std::function<void(const std::string& phase, int completed, int total)>;

class Pipeline {
public:
    ~Pipeline();
    // Loads DINOv2 (FP32), DiT and VAE (BF16) from the converted triposg.safetensors.
    static std::unique_ptr<Pipeline> Load(const std::filesystem::path& weights, std::string* error);
    // rgba: packed RGBA8 (alpha required for the foreground). Thread-safe for one call at a time.
    bool Generate(const std::uint8_t* rgba, int width, int height, const GenerateOptions& options,
                  const GenerateProgress& progress, const std::atomic<bool>* cancel, GenerateResult* result,
                  std::string* error);
    std::size_t weight_bytes() const;

private:
    struct Impl;
    explicit Pipeline(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::triposg
