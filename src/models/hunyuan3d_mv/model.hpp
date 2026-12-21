// Hunyuan3D-2mv: the converted file (tools/hunyuan3d_mv/convert_to_gufo.py) and the FP32 CPU
// references of its networks - DINOv2-giant with the view embedding (DinoImageEncoderMV) and
// the Flux-like Hunyuan3DDiT. Weights stream from the file block by block. The HIP path
// (hip.hpp) is checked against these, these against the PyTorch modules
// (tests/models/hunyuan3d_mv). The VAE decoder is src/models/triposg/vae.
// AI-assisted (Claude Code), 2026-12-21.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "src/models/gufo3d/tensor_file.hpp"
#include "src/models/hunyuan3d_mv/config.hpp"

namespace gufo::hunyuan3d_mv {

// What a converted file holds: metadata and the network shapes read from the tensors.
struct FileInfo {
    std::string variant;      // "normal" | "turbo"
    std::string scheduler;    // "flow" | "consistency"
    int pcm_timesteps = Config::pcm_timesteps;
    float scale_factor = Config::scale_factor;
    DinoShape dino;
    DitShape dit;
    int vae_layers = 0;       // 0 = no VAE decoder in the file (tests)
    bool turbo() const { return variant == "turbo"; }
};

bool read_file_info(const std::filesystem::path& file, FileInfo* out, std::string* error);
bool read_file_info(const models::gufo3d::TensorFile& file, FileInfo* out, std::string* error);

// One view: pixels [3, S, S] normalised (S = dino.image_size()) -> tokens [dino.tokens(), width]
// after the final LayerNorm (Dinov2Model last_hidden_state).
bool dino_encode_cpu(const models::gufo3d::TensorFile& file, const DinoShape& shape, const float* pixels,
                     std::vector<float>* tokens, std::string* error);

// Adds the view embedding of `view_ids[i]` to rows [i * T, (i + 1) * T) of `tokens` (T per view).
void add_view_embedding(std::vector<float>* tokens, const std::vector<int>& view_ids, int tokens_per_view, int width);

// One velocity prediction. x [tokens, in]; cond [cond_tokens, context]; t = sigma (the DiT
// multiplies by 1000); guidance only for guidance-distilled files (turbo). v [tokens, in].
bool dit_forward_cpu(const models::gufo3d::TensorFile& file, const DitShape& shape, const float* x, int tokens,
                     const float* cond, int cond_tokens, float t, float guidance, std::vector<float>* v,
                     std::string* error);

}  // namespace gufo::hunyuan3d_mv
