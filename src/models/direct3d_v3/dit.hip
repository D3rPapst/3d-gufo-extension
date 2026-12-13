// Direct3D-V3: SparseDiT + pixel-attention decoder on HIP (see dit.hpp).
// Written with AI assistance (Claude Code), 2026-12-13.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/models/direct3d_v3/dit.hpp"
#include "src/models/direct3d_v3/ops.hpp"
#include "src/models/gufo3d/tensor_file.hpp"
#include "src/models/hi3d/hip_ops.hpp"

namespace gufo::direct3d_v3 {

namespace hg = gufo::hi3d::gpu;

namespace {

constexpr float kNormEps = 1e-6f;
constexpr int kDecoderChunk = 8192;   // tokens per chunk of the decoder modulation (12 288 wide)
constexpr int kMlpChunk = 32768;      // tokens per chunk of the 6144-wide MLP hidden state

std::vector<float> transpose(const std::vector<float>& m, std::size_t rows, std::size_t cols) {
    std::vector<float> t(m.size());
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c) t[c * rows + r] = m[r * cols + c];
    return t;
}

struct Reader {
    models::gufo3d::TensorFile tf;
    std::string* error;
    std::vector<float> Read(const std::string& name, std::size_t count) {
        std::vector<float> v;
        if (!tf.ReadF32(name, count, &v, error)) throw std::runtime_error(error && !error->empty() ? *error : name);
        return v;
    }
    // nn.Linear [out, in] -> hi3d Linear (transposed); `bias` may be absent.
    void Linear(hg::Linear* l, const std::string& name, int in, int out, bool bias, bool half) {
        const auto w = Read(name + ".weight", static_cast<std::size_t>(in) * out);
        std::vector<float> b;
        if (bias) b = Read(name + ".bias", static_cast<std::size_t>(out));
        hg::make_linear(l, transpose(w, static_cast<std::size_t>(out), static_cast<std::size_t>(in)), b, in, out, half);
    }
    // to_q | to_k | to_v (no bias) fused into one [in, 3 out] map.
    void Qkv(hg::Linear* l, const std::string& prefix, int width) {
        const std::size_t WW = static_cast<std::size_t>(width) * width;
        std::vector<float> w(3 * WW);
        const char* parts[3] = {"to_q", "to_k", "to_v"};
        for (int i = 0; i < 3; ++i) {
            const auto p = Read(prefix + parts[i] + ".weight", WW);
            std::copy(p.begin(), p.end(), w.begin() + static_cast<std::ptrdiff_t>(i * WW));
        }
        hg::make_linear(l, transpose(w, 3 * static_cast<std::size_t>(width), static_cast<std::size_t>(width)), {}, width,
                        3 * width, true);
    }
    void Vec(hg::F32* d, const std::string& name, std::size_t count) { d->upload(Read(name, count)); }
};

struct AttnDev {
    hg::Linear qkv, out;
    hg::F32 q_norm, k_norm;
};

struct BlockDev {
    bool skip = false;
    hg::Linear ada, skip_linear;
    hg::F32 skip_norm_w, skip_norm_b, n1w, n1b, n2w, n2b, n3w, n3b;
    AttnDev self;
    hg::Linear cq, ckv, cout;   // cross: to_q, to_k | to_v (5120 -> 2 x 1536), out_proj
    hg::F32 cq_norm, ck_norm;
    hg::Linear fc1, fc2;
    hg::F32 kv_cache;           // [cond_tokens, 3072]: RMS-normed K | V
};

struct DecBlockDev {
    hg::Linear ada, compact_proj, compact_unproj;
    AttnDev attn;
    hg::F32 n1w, n1b, n2w, n2b, fc1, b1, fc2, b2;
};

void load_attn(Reader& r, AttnDev* a, const std::string& prefix, int width, int head_dim) {
    r.Qkv(&a->qkv, prefix, width);
    r.Linear(&a->out, prefix + "out_proj", width, width, true, true);
    r.Vec(&a->q_norm, prefix + "q_norm.weight", static_cast<std::size_t>(head_dim));
    r.Vec(&a->k_norm, prefix + "k_norm.weight", static_cast<std::size_t>(head_dim));
}

}  // namespace

struct DitHip::Impl {
    std::unique_ptr<hg::Context> ctx;
    DitShape s;
    StageConfig stage;
    hg::Linear t0, t2, x_embed;
    std::vector<BlockDev> blocks;
    hg::F32 dec_in_w, dec_in_b, dec_out_w;
    float dec_out_b = 0.f;
    std::vector<DecBlockDev> dec;
    int cond_tokens = 0;
    std::size_t bytes = 0;

    // Per stage: coordinates, partitions and RoPE angles on the device.
    std::vector<PatchCoord> coords;
    hg::I32 order[2];
    std::vector<std::int32_t> starts[2], lengths[2];
    hg::F32 angles;

    // Split-window self-attention of rows `x` [n, W] into `out` [n, W] (out_proj applied).
    void SelfAttention(const AttnDev& a, const float* x, int n, float* out) {
        const int W = s.width, H = s.heads, D = s.head_dim(), half_w = W / 2;
        hg::F32 qkv(static_cast<std::size_t>(n) * 3 * W), attn(static_cast<std::size_t>(n) * W);
        hg::linear(*ctx, x, n, a.qkv, qkv.data());
        gpu::rope_rms_heads(qkv.data(), n, 3 * W, 0, H, D, angles.data(), a.q_norm.data(), kNormEps);
        gpu::rope_rms_heads(qkv.data(), n, 3 * W, W, H, D, angles.data(), a.k_norm.data(), kNormEps);
        hg::F32 gq(static_cast<std::size_t>(n) * half_w), gk(gq.size()), gv(gq.size()), go(gq.size());
        for (int h = 0; h < 2; ++h) {
            const std::int32_t* ord = order[h].data();
            gpu::gather_columns(qkv.data(), 3 * W, h * half_w, half_w, ord, n, gq.data());
            gpu::gather_columns(qkv.data(), 3 * W, W + h * half_w, half_w, ord, n, gk.data());
            gpu::gather_columns(qkv.data(), 3 * W, 2 * W + h * half_w, half_w, ord, n, gv.data());
            for (std::size_t w = 0; w < starts[h].size(); ++w) {
                const std::size_t st = static_cast<std::size_t>(starts[h][w]);
                hg::AttentionArgs args;
                args.q = gq.data() + st * half_w;
                args.k = gk.data() + st * half_w;
                args.v = gv.data() + st * half_w;
                args.q_stride = args.kv_stride = args.out_stride = half_w;
                args.out = go.data() + st * half_w;
                args.tq = args.tk = lengths[h][w];
                args.heads = H / 2;
                args.d = D;
                args.scale = 1.f / std::sqrt(static_cast<float>(D));
                args.half = true;
                hg::attention(*ctx, args);
            }
            gpu::scatter_columns(go.data(), half_w, ord, n, attn.data(), W, h * half_w);
        }
        qkv.reset();
        hg::linear(*ctx, attn.data(), n, a.out, out);
    }

    void Block(const BlockDev& b, const float* mod, float* sd, int n, const float* skip, bool negative) {
        const int W = s.width, H = s.heads, D = s.head_dim();
        const std::size_t NW = static_cast<std::size_t>(n) * W;
        hg::F32 normed(NW), proj(NW);
        if (b.skip) {
            hg::F32 cat(NW * 2);
            hg::copy_columns(cat.data(), 2 * W, 0, skip, W, n);
            hg::copy_columns(cat.data(), 2 * W, W, sd, W, n);
            hg::linear(*ctx, cat.data(), n, b.skip_linear, proj.data());
            cat.reset();
            hg::layer_norm(proj.data(), n, W, b.skip_norm_w.data(), b.skip_norm_b.data(), kNormEps, sd);
        }
        const float* shift_msa = mod;
        const float* scale_msa = mod + W;
        const float* gate_msa = mod + 2 * W;
        const float* shift_mlp = mod + 3 * W;
        const float* scale_mlp = mod + 4 * W;
        const float* gate_mlp = mod + 5 * W;
        hg::layer_norm(sd, n, W, b.n1w.data(), b.n1b.data(), kNormEps, normed.data());
        hg::modulate(normed.data(), n, W, shift_msa, scale_msa);
        SelfAttention(b.self, normed.data(), n, proj.data());
        hg::add_gated(sd, proj.data(), NW, W, gate_msa);
        if (negative) {
            hg::add_vector(sd, b.cout.bias.data(), NW, W);
        } else {
            hg::layer_norm(sd, n, W, b.n2w.data(), b.n2b.data(), kNormEps, normed.data());
            hg::linear(*ctx, normed.data(), n, b.cq, proj.data());
            gpu::rope_rms_heads(proj.data(), n, W, 0, H, D, nullptr, b.cq_norm.data(), kNormEps);
            hg::AttentionArgs c;
            c.q = proj.data();
            c.q_stride = W;
            c.k = b.kv_cache.data();
            c.v = b.kv_cache.data() + W;
            c.kv_stride = 2 * W;
            c.out = normed.data();
            c.out_stride = W;
            c.tq = n;
            c.tk = cond_tokens;
            c.heads = H;
            c.d = D;
            c.scale = 1.f / std::sqrt(static_cast<float>(D));
            c.half = true;
            hg::attention(*ctx, c);
            hg::linear(*ctx, normed.data(), n, b.cout, proj.data());
            hg::add_gated(sd, proj.data(), NW, W, nullptr);
        }
        hg::layer_norm(sd, n, W, b.n3w.data(), b.n3b.data(), kNormEps, normed.data());
        hg::modulate(normed.data(), n, W, shift_mlp, scale_mlp);
        const int M = s.mlp();
        const int chunk = std::min(n, kMlpChunk);
        hg::F32 hid(static_cast<std::size_t>(chunk) * M);
        for (int r0 = 0; r0 < n; r0 += chunk) {
            const int r = std::min(chunk, n - r0);
            hg::linear(*ctx, normed.data() + static_cast<std::size_t>(r0) * W, r, b.fc1, hid.data());
            hg::gelu_erf(hid.data(), static_cast<std::size_t>(r) * M);
            hg::linear(*ctx, hid.data(), r, b.fc2, proj.data() + static_cast<std::size_t>(r0) * W);
        }
        hg::add_gated(sd, proj.data(), NW, W, gate_mlp);
    }

    void Decoder(const float* x, const float* sd, int n, float* out, DitTrace* trace) {
        const int W = s.width, V = s.patch_voxels(), C = s.decoder_channels;
        const std::size_t NV = static_cast<std::size_t>(n) * V;
        hg::F32 vox(NV * C), act(static_cast<std::size_t>(n) * W), compact(static_cast<std::size_t>(n) * W),
            attended(static_cast<std::size_t>(n) * W);
        gpu::decoder_input(x, n, V, C, dec_in_w.data(), dec_in_b.data(), vox.data());
        if (trace) trace->dec_in = vox.download();
        hg::copy(act.data(), sd, act.size());
        hg::silu(act.data(), act.size());
        const int chunk = std::min(n, kDecoderChunk);
        hg::F32 mod(static_cast<std::size_t>(chunk) * V * 6 * C), tmp(static_cast<std::size_t>(chunk) * V * C);
        for (std::size_t bi = 0; bi < dec.size(); ++bi) {
            const DecBlockDev& b = dec[bi];
            for (int r0 = 0; r0 < n; r0 += chunk) {
                const int r = std::min(chunk, n - r0);
                hg::linear(*ctx, act.data() + static_cast<std::size_t>(r0) * W, r, b.ada, mod.data());
                gpu::decoder_premix(vox.data() + static_cast<std::size_t>(r0) * V * C, mod.data(), r, V, C, b.n1w.data(),
                                    b.n1b.data(), kNormEps, tmp.data());
                hg::linear(*ctx, tmp.data(), r, b.compact_proj, compact.data() + static_cast<std::size_t>(r0) * W);
            }
            SelfAttention(b.attn, compact.data(), n, attended.data());
            for (int r0 = 0; r0 < n; r0 += chunk) {
                const int r = std::min(chunk, n - r0);
                hg::linear(*ctx, act.data() + static_cast<std::size_t>(r0) * W, r, b.ada, mod.data());
                hg::linear(*ctx, attended.data() + static_cast<std::size_t>(r0) * W, r, b.compact_unproj, tmp.data());
                gpu::decoder_postmix(vox.data() + static_cast<std::size_t>(r0) * V * C, tmp.data(), mod.data(), r, V, C,
                                     b.n2w.data(), b.n2b.data(), kNormEps, b.fc1.data(), b.b1.data(), 4 * C, b.fc2.data(),
                                     b.b2.data());
            }
            if (trace && bi == 0) trace->dec_rb0 = vox.download();
        }
        gpu::decoder_output(vox.data(), n, V, C, kNormEps, dec_out_w.data(), dec_out_b, stage.clamp_lo, stage.clamp_hi,
                            out);
    }
};

DitHip::DitHip(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DitHip::~DitHip() = default;
std::size_t DitHip::device_bytes() const { return impl_->bytes; }
const StageConfig& DitHip::stage() const { return impl_->stage; }

std::unique_ptr<DitHip> DitHip::Create(const std::filesystem::path& file, const StageConfig& stage, std::string* error) {
    try {
        auto impl = std::make_unique<Impl>();
        Impl& m = *impl;
        m.stage = stage;
        const DitShape& s = m.s;
        Reader r{{}, error};
        if (!r.tf.Open(file, error)) return nullptr;
        m.ctx = hg::Context::Create(error);
        if (!m.ctx) return nullptr;
        const int W = s.width, D = s.head_dim(), V = s.patch_voxels(), C = s.decoder_channels;
        r.Linear(&m.t0, "t_embedder.mlp.0", W, 4 * W, true, false);
        r.Linear(&m.t2, "t_embedder.mlp.2", 4 * W, W, true, false);
        r.Linear(&m.x_embed, "x_embedder", V, W, true, true);
        m.blocks.resize(static_cast<std::size_t>(s.depth));
        for (int l = 0; l < s.depth; ++l) {
            BlockDev& b = m.blocks[static_cast<std::size_t>(l)];
            const std::string p = "blocks." + std::to_string(l) + ".";
            b.skip = l > s.middle();
            r.Linear(&b.ada, p + "adaLN_modulation.1", W, 6 * W, true, true);
            if (b.skip) {
                r.Linear(&b.skip_linear, p + "skip_linear", 2 * W, W, true, true);
                r.Vec(&b.skip_norm_w, p + "skip_norm.weight", static_cast<std::size_t>(W));
                r.Vec(&b.skip_norm_b, p + "skip_norm.bias", static_cast<std::size_t>(W));
            }
            r.Vec(&b.n1w, p + "norm1.weight", static_cast<std::size_t>(W));
            r.Vec(&b.n1b, p + "norm1.bias", static_cast<std::size_t>(W));
            r.Vec(&b.n2w, p + "norm2.weight", static_cast<std::size_t>(W));
            r.Vec(&b.n2b, p + "norm2.bias", static_cast<std::size_t>(W));
            r.Vec(&b.n3w, p + "norm3.weight", static_cast<std::size_t>(W));
            r.Vec(&b.n3b, p + "norm3.bias", static_cast<std::size_t>(W));
            load_attn(r, &b.self, p + "attn1.", W, D);
            r.Linear(&b.cq, p + "attn2.to_q", W, W, false, true);
            {
                const auto k = r.Read(p + "attn2.to_k.weight", static_cast<std::size_t>(W) * s.context);
                const auto v = r.Read(p + "attn2.to_v.weight", static_cast<std::size_t>(W) * s.context);
                std::vector<float> kv(k);
                kv.insert(kv.end(), v.begin(), v.end());
                hg::make_linear(&b.ckv, transpose(kv, 2 * static_cast<std::size_t>(W), static_cast<std::size_t>(s.context)),
                                {}, s.context, 2 * W, true);
            }
            r.Linear(&b.cout, p + "attn2.out_proj", W, W, true, true);
            r.Vec(&b.cq_norm, p + "attn2.q_norm.weight", static_cast<std::size_t>(D));
            r.Vec(&b.ck_norm, p + "attn2.k_norm.weight", static_cast<std::size_t>(D));
            r.Linear(&b.fc1, p + "mlp.fc1", W, s.mlp(), true, true);
            r.Linear(&b.fc2, p + "mlp.fc2", s.mlp(), W, true, true);
            m.bytes += b.ada.bytes() + b.skip_linear.bytes() + b.self.qkv.bytes() + b.self.out.bytes() + b.cq.bytes() +
                       b.ckv.bytes() + b.cout.bytes() + b.fc1.bytes() + b.fc2.bytes();
        }
        r.Vec(&m.dec_in_w, "decoder.input_proj.weight", static_cast<std::size_t>(C));
        r.Vec(&m.dec_in_b, "decoder.input_proj.bias", static_cast<std::size_t>(C));
        r.Vec(&m.dec_out_w, "decoder.final_layer.linear.weight", static_cast<std::size_t>(C));
        m.dec_out_b = r.Read("decoder.final_layer.linear.bias", 1)[0];
        m.dec.resize(static_cast<std::size_t>(s.decoder_blocks));
        for (int l = 0; l < s.decoder_blocks; ++l) {
            DecBlockDev& b = m.dec[static_cast<std::size_t>(l)];
            const std::string p = "decoder.res_blocks." + std::to_string(l) + ".";
            r.Linear(&b.ada, p + "adaLN_modulation.1", W, V * 6 * C, true, true);
            r.Linear(&b.compact_proj, p + "compact_proj", V * C, W, true, true);
            r.Linear(&b.compact_unproj, p + "compact_unproj", W, V * C, true, true);
            load_attn(r, &b.attn, p + "attn1.", W, D);
            r.Vec(&b.n1w, p + "norm1.weight", static_cast<std::size_t>(C));
            r.Vec(&b.n1b, p + "norm1.bias", static_cast<std::size_t>(C));
            r.Vec(&b.n2w, p + "norm2.weight", static_cast<std::size_t>(C));
            r.Vec(&b.n2b, p + "norm2.bias", static_cast<std::size_t>(C));
            r.Vec(&b.fc1, p + "mlp.fc1.weight", static_cast<std::size_t>(4 * C * C));
            r.Vec(&b.b1, p + "mlp.fc1.bias", static_cast<std::size_t>(4 * C));
            r.Vec(&b.fc2, p + "mlp.fc2.weight", static_cast<std::size_t>(4 * C * C));
            r.Vec(&b.b2, p + "mlp.fc2.bias", static_cast<std::size_t>(C));
            m.bytes += b.ada.bytes() + b.compact_proj.bytes() + b.compact_unproj.bytes() + b.attn.qkv.bytes() +
                       b.attn.out.bytes();
        }
        hg::synchronize();
        return std::unique_ptr<DitHip>(new DitHip(std::move(impl)));
    } catch (const std::exception& e) {
        if (error) *error = std::string("Direct3D-V3 transformer: ") + e.what();
        return nullptr;
    }
}

bool DitHip::SetCondition(const std::vector<float>& features, int tokens, std::string* error) {
    try {
        Impl& m = *impl_;
        const int W = m.s.width;
        if (features.size() != static_cast<std::size_t>(tokens) * m.s.context)
            throw std::runtime_error("condition size does not match");
        hg::F32 c;
        c.upload(features);
        for (BlockDev& b : m.blocks) {
            b.kv_cache.resize(static_cast<std::size_t>(tokens) * 2 * W);
            hg::linear(*m.ctx, c.data(), tokens, b.ckv, b.kv_cache.data());
            gpu::rope_rms_heads(b.kv_cache.data(), tokens, 2 * W, 0, m.s.heads, m.s.head_dim(), nullptr, b.ck_norm.data(),
                                kNormEps);
        }
        m.cond_tokens = tokens;
        hg::synchronize();
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("Direct3D-V3 condition: ") + e.what();
        return false;
    }
}

bool DitHip::SetCoords(const std::vector<PatchCoord>& coords, std::string* error) {
    try {
        Impl& m = *impl_;
        m.coords = coords;
        const int shifts[2] = {0, m.stage.shift};
        for (int h = 0; h < 2; ++h) {
            const WindowPartition p = window_partition(coords, m.stage.window, shifts[h]);
            m.order[h].upload(p.order);
            m.starts[h] = p.starts;
            m.lengths[h] = p.lengths;
        }
        m.angles.upload(rope_angles(coords, m.s.head_dim()));
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("Direct3D-V3 coordinates: ") + e.what();
        return false;
    }
}

bool DitHip::Predict(const std::vector<float>& x, float t, bool negative, std::vector<float>* out, DitTrace* trace,
                     std::string* error) {
    try {
        Impl& m = *impl_;
        const DitShape& s = m.s;
        const int n = static_cast<int>(m.coords.size()), W = s.width, V = s.patch_voxels();
        if (n == 0 || x.size() != static_cast<std::size_t>(n) * V) throw std::runtime_error("SetCoords first / bad x");
        if (!negative && m.cond_tokens == 0) throw std::runtime_error("SetCondition first");
        // Time embedding: Timesteps(1536): [sin | cos](t f_j), f_j = exp(-ln(1e4) j / 768).
        std::vector<float> sinus(static_cast<std::size_t>(W));
        const float tt = t * s.time_factor;
        const int half = W / 2;
        for (int j = 0; j < half; ++j) {
            const float e = std::exp(-std::log(10000.f) * static_cast<float>(j) / static_cast<float>(half));
            const float a = tt * e;
            sinus[static_cast<std::size_t>(j)] = std::sin(a);
            sinus[static_cast<std::size_t>(j + half)] = std::cos(a);
        }
        hg::F32 sin_d, h4(static_cast<std::size_t>(4 * W)), temb(static_cast<std::size_t>(W));
        sin_d.upload(sinus);
        hg::linear(*m.ctx, sin_d.data(), 1, m.t0, h4.data());
        hg::gelu_erf(h4.data(), h4.size());
        hg::linear(*m.ctx, h4.data(), 1, m.t2, temb.data());
        if (trace) trace->temb = temb.download();
        hg::silu(temb.data(), temb.size());
        hg::F32 mods(static_cast<std::size_t>(s.depth) * 6 * W);
        for (int l = 0; l < s.depth; ++l)
            hg::linear(*m.ctx, temb.data(), 1, m.blocks[static_cast<std::size_t>(l)].ada,
                       mods.data() + static_cast<std::size_t>(l) * 6 * W);
        hg::F32 xd, sd(static_cast<std::size_t>(n) * W);
        xd.upload(x);
        hg::linear(*m.ctx, xd.data(), n, m.x_embed, sd.data());
        if (trace) trace->embed = sd.download();
        // Skips: outputs of blocks 1 .. middle - 1 (block 0's is pushed but never used).
        const int mid = s.middle();
        std::vector<hg::F32> skips(static_cast<std::size_t>(mid));
        for (int l = 0; l < s.depth; ++l) {
            const float* skip = nullptr;
            if (l > mid) skip = skips[static_cast<std::size_t>(2 * mid - l)].data();   // LIFO: block 12 <- 10, 21 <- 1
            m.Block(m.blocks[static_cast<std::size_t>(l)], mods.data() + static_cast<std::size_t>(l) * 6 * W, sd.data(), n,
                    skip, negative);
            if (l > mid) skips[static_cast<std::size_t>(2 * mid - l)].reset();
            if (l >= 1 && l < mid) {
                auto& k = skips[static_cast<std::size_t>(l)];
                k.resize(sd.size());
                hg::copy(k.data(), sd.data(), sd.size());
            }
            if (trace && l == 0) trace->block0 = sd.download();
            if (trace && l == mid) trace->block_mid = sd.download();
            if (trace && l == s.depth - 1) trace->block_last = sd.download();
        }
        if (trace) trace->hidden = trace->block_last;
        hg::F32 o(static_cast<std::size_t>(n) * V);
        m.Decoder(xd.data(), sd.data(), n, o.data(), trace);
        *out = o.download();
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("Direct3D-V3 transformer: ") + e.what();
        return false;
    }
}

}  // namespace gufo::direct3d_v3
