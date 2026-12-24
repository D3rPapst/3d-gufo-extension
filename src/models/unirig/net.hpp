// UniRig networks on HIP (gfx1151), FP32 throughout, on the general HIP building blocks of src/core/hip (rocBLAS linear,
// layer norm, attention) plus own kernels (QK norm, sparse gather of k^3 taps, skin head):
//   * Michelangelo point encoder (skeleton condition and skin global latents),
//   * the OPT-350m token decoder with a KV cache shared by the beams (token tree + index lists),
//   * PTv3Object (submanifold sparse conv + serialised patch attention) and the skin head.
// Weights: unirig_skeleton.safetensors / unirig_skin.safetensors from tools/unirig/convert.py.
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "src/models/unirig/prep.hpp"
#include "src/models/unirig/skeleton.hpp"

namespace gufo::unirig {

// Debug taps of the skin network (filled when requested), all row-major float.
struct SkinTaps {
    std::vector<float> global;     // [1024, 768] out_proj(global encoder)
    std::vector<float> ptv3;       // [N, 384]
    std::vector<float> feat_map;   // [N, 768]
    std::vector<float> bone;       // [J, 768]
    std::vector<float> mesh_attn;  // [N, 768] after the last mesh-bone block
};

class SkeletonNet {
public:
    virtual ~SkeletonNet() = default;
    // Michelangelo condition (output_proj applied): [1024, 1024] rows, kept on the device. points /
    // normals: the 65536 samples. cond_out (optional) receives a host copy.
    virtual bool Encode(const std::vector<Vec3>& points, const std::vector<Vec3>& normals, std::vector<float>* cond_out,
                        std::string* error) = 0;
    // Decoder over the last Encode() with the class token; one decode at a time.
    virtual std::unique_ptr<TokenDecoder> Decoder(const std::string& cls) = 0;
    virtual std::size_t device_bytes() const = 0;
};

class SkinNet {
public:
    virtual ~SkinNet() = default;
    // Skin weights [N, J] on the samples (before the voxel mask): softmax over the bones.
    virtual bool Predict(const std::vector<Vec3>& points, const std::vector<Vec3>& normals,
                         const std::vector<float>& voxel_skin, const std::vector<Vec3>& joints,
                         std::vector<float>* skin, SkinTaps* taps, std::string* error) = 0;
    virtual std::size_t device_bytes() const = 0;
};

std::unique_ptr<SkeletonNet> CreateSkeletonNet(const std::filesystem::path& weights, std::string* error);
std::unique_ptr<SkinNet> CreateSkinNet(const std::filesystem::path& weights, std::string* error);

}  // namespace gufo::unirig
