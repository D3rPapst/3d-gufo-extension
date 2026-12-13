// Direct3D-V3: DINOv3 ViT-H+/16 on HIP (see dino.hpp).
// Written with AI assistance (Claude Code), 2026-12-13.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/models/direct3d_v3/dino.hpp"
#include "src/models/direct3d_v3/ops.hpp"
#include "src/models/gufo3d/tensor_file.hpp"
#include "src/models/hi3d/hip_ops.hpp"
#include "src/models/trellis2/dinov3.hpp"

namespace gufo::direct3d_v3 {

namespace hg = gufo::hi3d::gpu;

std::filesystem::path dino_weights_file(const std::filesystem::path& p) {
    std::error_code ec;
    if (std::filesystem::is_directory(p, ec)) return p / "model.safetensors";
    return p;
}

namespace {

std::vector<float> transpose(const std::vector<float>& m, std::size_t rows, std::size_t cols) {
    std::vector<float> t(m.size());
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c) t[c * rows + r] = m[r * cols + c];
    return t;
}

struct LayerDev {
    hg::F32 ln1_w, ln1_b, ln2_w, ln2_b, ls1, ls2;
    hg::Linear qkv, out, gate_up, down;
};

}  // namespace

struct DinoHip::Impl {
    std::unique_ptr<hg::Context> ctx;
    DinoShape s;
    hg::Linear patch;
    hg::F32 cls, registers, norm_w, norm_b;
    std::vector<LayerDev> layers;
    std::size_t bytes = 0;
};

DinoHip::DinoHip(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DinoHip::~DinoHip() = default;
std::size_t DinoHip::device_bytes() const { return impl_->bytes; }

std::unique_ptr<DinoHip> DinoHip::Create(const std::filesystem::path& file, std::string* error) {
    try {
        models::gufo3d::TensorFile tf;
        if (!tf.Open(dino_weights_file(file), error)) return nullptr;
        auto impl = std::make_unique<Impl>();
        Impl& m = *impl;
        const DinoShape& s = m.s;
        m.ctx = hg::Context::Create(error);
        if (!m.ctx) return nullptr;
        const std::size_t W = static_cast<std::size_t>(s.width), M = static_cast<std::size_t>(s.mlp);
        const std::size_t P = 3 * static_cast<std::size_t>(s.patch) * s.patch;
        auto read = [&](const std::string& name, std::size_t count, std::vector<float>* out) {
            if (!tf.ReadF32(name, count, out, error)) throw std::runtime_error(error ? *error : name);
        };
        std::vector<float> a, b, c, d, e, f;
        read("embeddings.patch_embeddings.weight", W * P, &a);
        read("embeddings.patch_embeddings.bias", W, &b);
        hg::make_linear(&m.patch, transpose(a, W, P), b, static_cast<int>(P), s.width, false);
        read("embeddings.cls_token", W, &a);
        m.cls.upload(a);
        read("embeddings.register_tokens", s.registers * W, &a);
        m.registers.upload(a);
        read("norm.weight", W, &a);
        m.norm_w.upload(a);
        read("norm.bias", W, &a);
        m.norm_b.upload(a);
        m.layers.resize(static_cast<std::size_t>(s.layers));
        for (int l = 0; l < s.layers; ++l) {
            LayerDev& L = m.layers[static_cast<std::size_t>(l)];
            const std::string p = "layer." + std::to_string(l) + ".";
            read(p + "norm1.weight", W, &a);
            L.ln1_w.upload(a);
            read(p + "norm1.bias", W, &a);
            L.ln1_b.upload(a);
            read(p + "norm2.weight", W, &a);
            L.ln2_w.upload(a);
            read(p + "norm2.bias", W, &a);
            L.ln2_b.upload(a);
            read(p + "layer_scale1.lambda1", W, &a);
            L.ls1.upload(a);
            read(p + "layer_scale2.lambda1", W, &a);
            L.ls2.upload(a);
            // q | k | v -> [W, 3W] transposed; k has no bias
            read(p + "attention.q_proj.weight", W * W, &a);
            read(p + "attention.k_proj.weight", W * W, &b);
            read(p + "attention.v_proj.weight", W * W, &c);
            std::vector<float> qkv(3 * W * W);
            std::copy(a.begin(), a.end(), qkv.begin());
            std::copy(b.begin(), b.end(), qkv.begin() + static_cast<std::ptrdiff_t>(W * W));
            std::copy(c.begin(), c.end(), qkv.begin() + static_cast<std::ptrdiff_t>(2 * W * W));
            read(p + "attention.q_proj.bias", W, &d);
            read(p + "attention.v_proj.bias", W, &e);
            std::vector<float> qkv_b(3 * W, 0.f);
            std::copy(d.begin(), d.end(), qkv_b.begin());
            std::copy(e.begin(), e.end(), qkv_b.begin() + static_cast<std::ptrdiff_t>(2 * W));
            hg::make_linear(&L.qkv, transpose(qkv, 3 * W, W), qkv_b, s.width, 3 * s.width, false);
            read(p + "attention.o_proj.weight", W * W, &a);
            read(p + "attention.o_proj.bias", W, &b);
            hg::make_linear(&L.out, transpose(a, W, W), b, s.width, s.width, false);
            read(p + "mlp.gate_proj.weight", M * W, &a);
            read(p + "mlp.up_proj.weight", M * W, &b);
            std::vector<float> gu(2 * M * W);
            std::copy(a.begin(), a.end(), gu.begin());
            std::copy(b.begin(), b.end(), gu.begin() + static_cast<std::ptrdiff_t>(M * W));
            read(p + "mlp.gate_proj.bias", M, &d);
            read(p + "mlp.up_proj.bias", M, &e);
            std::vector<float> gu_b(2 * M);
            std::copy(d.begin(), d.end(), gu_b.begin());
            std::copy(e.begin(), e.end(), gu_b.begin() + static_cast<std::ptrdiff_t>(M));
            hg::make_linear(&L.gate_up, transpose(gu, 2 * M, W), gu_b, s.width, 2 * s.mlp, false);
            read(p + "mlp.down_proj.weight", W * M, &a);
            read(p + "mlp.down_proj.bias", W, &b);
            hg::make_linear(&L.down, transpose(a, W, M), b, s.mlp, s.width, false);
            m.bytes += L.qkv.bytes() + L.out.bytes() + L.gate_up.bytes() + L.down.bytes();
        }
        (void)f;
        hg::synchronize();
        return std::unique_ptr<DinoHip>(new DinoHip(std::move(impl)));
    } catch (const std::exception& ex) {
        if (error && error->empty()) *error = ex.what();
        else if (error) *error = "Direct3D-V3 DINOv3: " + *error;
        return nullptr;
    }
}

bool DinoHip::Encode(const std::vector<float>& pixels, int size, std::vector<float>* features, int* tokens,
                     std::string* error) {
    try {
        Impl& m = *impl_;
        const DinoShape& s = m.s;
        if (size % s.patch != 0 || pixels.size() != 3 * static_cast<std::size_t>(size) * size)
            throw std::runtime_error("DINOv3: bad input size");
        const int grid = size / s.patch, P = grid * grid, prefix = 1 + s.registers, T = prefix + P;
        const std::size_t W = static_cast<std::size_t>(s.width), TW = static_cast<std::size_t>(T) * W;
        std::vector<float> rows, angles;
        trellis2::dinov3_patch_rows(pixels.data(), size, &rows);   // [P, 768] (c, y, x)
        trellis2::dinov3_rope_angles(grid, &angles);              // [P, 32] (16 y, 16 x), theta 100, head 64
        hg::F32 rows_d, ang_d, hidden(TW), normed(TW), qkv(TW * 3), attn(TW), proj(TW),
            gu(static_cast<std::size_t>(T) * 2 * s.mlp), mlp(static_cast<std::size_t>(T) * s.mlp),
            feats(static_cast<std::size_t>(T) * 4 * W);
        rows_d.upload(rows);
        ang_d.upload(angles);
        hg::copy(hidden.data(), m.cls.data(), W);
        hg::copy(hidden.data() + W, m.registers.data(), s.registers * W);
        hg::linear(*m.ctx, rows_d.data(), P, m.patch, hidden.data() + prefix * W);
        int feature = 0;
        for (int l = 0; l < s.layers; ++l) {
            const LayerDev& L = m.layers[static_cast<std::size_t>(l)];
            hg::layer_norm(hidden.data(), T, s.width, L.ln1_w.data(), L.ln1_b.data(), s.eps, normed.data());
            hg::linear(*m.ctx, normed.data(), T, L.qkv, qkv.data());
            gpu::dino_rope(qkv.data(), T, prefix, s.width, s.heads, s.head_dim(), ang_d.data());
            hg::AttentionArgs a;
            a.q = qkv.data();
            a.k = qkv.data() + W;
            a.v = qkv.data() + 2 * W;
            a.q_stride = a.kv_stride = 3 * s.width;
            a.out = attn.data();
            a.out_stride = s.width;
            a.tq = a.tk = T;
            a.heads = s.heads;
            a.d = s.head_dim();
            a.scale = 1.f / std::sqrt(static_cast<float>(s.head_dim()));
            a.half = false;
            hg::attention(*m.ctx, a);
            hg::linear(*m.ctx, attn.data(), T, L.out, proj.data());
            hg::add_gated(hidden.data(), proj.data(), TW, s.width, L.ls1.data());
            hg::layer_norm(hidden.data(), T, s.width, L.ln2_w.data(), L.ln2_b.data(), s.eps, normed.data());
            hg::linear(*m.ctx, normed.data(), T, L.gate_up, gu.data());
            gpu::swiglu(gu.data(), T, s.mlp, mlp.data());
            hg::linear(*m.ctx, mlp.data(), T, L.down, proj.data());
            hg::add_gated(hidden.data(), proj.data(), TW, s.width, L.ls2.data());
            if (feature < 4 && l + 1 == kDinoLayers[feature]) {
                hg::layer_norm(hidden.data(), T, s.width, m.norm_w.data(), m.norm_b.data(), s.eps, normed.data());
                hg::copy_columns(feats.data(), 4 * s.width, feature * s.width, normed.data(), s.width, T);
                ++feature;
            }
        }
        *features = feats.download();
        if (tokens) *tokens = T;
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("Direct3D-V3 DINOv3: ") + e.what();
        return false;
    }
}

}  // namespace gufo::direct3d_v3
