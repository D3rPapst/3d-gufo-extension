// Hunyuan3D-2mv: DINOv2-giant view encoder and Flux-like DiT on the qwen_image_21 HIP runtime
// (BF16 GEMMs, FP32 accumulation), both from one converted file (one weight mapping, uploaded
// through the bounded WeightUpload path on first use). Head dim 64 attention runs on the fused
// 128 kernel with zero-padded heads (q scaled by sqrt(2)) once there are >= 512 keys and >= 128
// queries; GUFO_HY3DMV_PAD_HEADS=0 switches that off (plain GEMM + softmax path).
// AI-assisted (Claude Code), 2026-12-21.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "src/models/hunyuan3d_mv/model.hpp"

namespace gufo::hunyuan3d_mv {

#if GUFO_HUNYUAN3D_MV_HIP
class NetworksHip {
public:
    ~NetworksHip();
    static std::unique_ptr<NetworksHip> Create(const std::filesystem::path& file, const FileInfo& info, std::string* error);
    // One view: pixels [3, S, S] normalised -> tokens [T, width] (no view embedding).
    bool EncodeView(const float* pixels, std::vector<float>* tokens, std::string* error);
    // Keeps the image tokens [tokens, context] on the device for the following Forward calls.
    bool SetCondition(const std::vector<float>& cond, int tokens, std::string* error);
    // One velocity prediction on the stored condition (negative: zero tokens of the same count).
    bool Forward(const float* x, int tokens, bool negative, float t, float guidance, std::vector<float>* v,
                 std::string* error);
    // Tests: zero-padded fused attention on / off (default from GUFO_HY3DMV_PAD_HEADS, on).
    void set_pad_heads(bool on);
    std::size_t weight_bytes() const;

private:
    struct Impl;
    explicit NetworksHip(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace gufo::hunyuan3d_mv
