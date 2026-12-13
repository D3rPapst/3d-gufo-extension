// Direct3D-V3 (wushuang98/Direct3D-V3-1.1, DreamTechAI/Direct3D-V3, MIT): image + aligned coarse
// mesh -> fine mesh. A cascade of latent-free sparse SDF transformers (512 -> 1024 -> 1536): every
// token is one 8^3 patch of the signed distance field on the surface band of the previous mesh;
// each stage samples the patches from noise (x0 prediction, 15 steps, CFG 4 inside t in (0.1, 0.9)),
// marching cubes turns them into the next mesh.
//
// Code base: DreamTechAI/Direct3D-V3 at 9429fd8 (direct3d/models/sparse_dit.py, decoder.py,
// sparse_atten.py, pipeline.py, schedulers/x0_prediction_sampler.py, utils/voxelization.py,
// utils/sparse_mc.py, utils/fill_holes.py, third_party/*). Weights: Direct3D-V3-1.1 at 3df0baa
// (shape_transformers_<res>/model.safetensors, FP32, read directly) and the image encoder
// facebook/dinov3-vith16plus-pretrain-lvd1689m (DINOv3 License).
// Written with AI assistance (Claude Code), 2026-12-13.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace gufo::direct3d_v3 {

// SparseDiT of the released configs (the same for all three stages but window / shift).
struct DitShape {
    int width = 1536;
    int heads = 16;
    int depth = 22;
    int patch = 8;
    int context = 5120;          // 4 x 1280 (DINOv3 ViT-H+ blocks 4, 8, 16, 32)
    int decoder_channels = 4;    // per-voxel features of the pixel-attention decoder
    int decoder_blocks = 2;
    float time_factor = 1000.f;  // the transformer sees t * 1000
    int head_dim() const { return width / heads; }
    int mlp() const { return 4 * width; }
    int patch_voxels() const { return patch * patch * patch; }
    // Blocks after the middle take a skip input (layer > depth / 2); blocks before it push one.
    int middle() const { return depth / 2; }
};

struct StageConfig {
    int resolution = 1024;       // SDF samples per axis
    int image_size = 1024;       // DINOv3 input side for this stage
    int window = 64;             // window side in patches (regular half of the heads)
    int shift = 32;              // shift of the second window grid (other half of the heads)
    float mc_threshold = 0.f;    // surface level of the stage's SDF
    int steps = 15;
    float guidance = 4.f;
    float cfg_low = 0.1f, cfg_high = 0.9f;   // CFG only where low < t < high (t = 0 noise, 1 data)
    float clamp_lo = -1.f, clamp_hi = 1.f;
};

// The released stage configs (shape_transformers_<res>/config.json of Direct3D-V3-1.1).
StageConfig DefaultStage(int resolution);

// Reads shape_transformers_<res>/config.json; checks that the denoiser matches DitShape.
bool LoadStageConfig(const std::filesystem::path& file, StageConfig* stage, DitShape* shape, std::string* error);

inline constexpr int kStages[3] = {512, 1024, 1536};
inline constexpr int kDinoLayers[4] = {4, 8, 16, 32};   // 1-based block outputs, each through the final norm
inline constexpr int kPrepareSize = 1536;               // the cutout is resized to this first (prepare_image)
inline constexpr int kMaxTokens = 180000;               // DEFAULT_MAX_TOKENS
inline constexpr int kDefaultTargetFaces = 4000000;     // DEFAULT_TARGET_FACES (pyfqmr in the original)
inline constexpr int kMinTargetFaces = 10000;
inline constexpr float kHoleMaxEdge = 0.30f;            // fill_holes_torch(max_edge_length=0.30) on the unit cube
inline constexpr float kFitExtent = 1.9f;               // mesh_patches: longest side -> 1.9, then * 0.5 in voxelize
inline constexpr float kTokenShrink = 0.99f;            // scale step while the tokens exceed max_tokens

// DINOv3 ViT-H+/16 (facebook/dinov3-vith16plus-pretrain-lvd1689m).
struct DinoShape {
    int width = 1280;
    int heads = 20;
    int layers = 32;
    int mlp = 5120;          // SwiGLU: down(silu(gate(x)) * up(x))
    int patch = 16;
    int registers = 4;
    float eps = 1e-5f;
    float rope_theta = 100.f;
    int head_dim() const { return width / heads; }
    int tokens(int image) const { return 1 + registers + (image / patch) * (image / patch); }
};

}  // namespace gufo::direct3d_v3
