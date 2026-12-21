// Hunyuan3D-2mv: DINOv2-giant and the Flux-like DiT on the qwen_image_21 HIP runtime (see hip.hpp).
// AI-assisted (Claude Code), 2026-12-21.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <stdexcept>

#include "src/models/gufo3d/qi/hip/bf16.hpp"
#include "src/models/gufo3d/qi/hip/runtime.hpp"
#include "src/models/gufo3d/qi/weights.hpp"
#include "src/models/hunyuan3d_mv/hip.hpp"
#include "src/models/triposg/dinov2.hpp"

namespace gufo::hunyuan3d_mv {
namespace {

using models::gufo3d_qi::SafetensorsSource;
using models::gufo3d_qi::Weights;
using models::gufo3d_qi::hip::Activation;
using models::gufo3d_qi::hip::Bf16;
using models::gufo3d_qi::hip::Matrix;
using models::gufo3d_qi::hip::Norm;
using models::gufo3d_qi::hip::Runtime;
using B = hip_bfloat16;

unsigned Blocks(std::size_t n) { return static_cast<unsigned>((n + 255) / 256); }
const B* In(const Matrix& m) { return reinterpret_cast<const B*>(m.data); }
B* Out(const Matrix& m) { return reinterpret_cast<B*>(m.data); }

void Check(const char* what) {
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
}

// y = (1 + mod[scale + c]) * xn + mod[shift + c]   (xn: LayerNorm without affine; FP32 maths)
__global__ void ModulateKernel(const B* xn, const B* mod, B* y, std::size_t n, int cols, int shift, int scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = static_cast<int>(i % static_cast<std::size_t>(cols));
    y[i] = Bf16((1.f + float(mod[scale + c])) * float(xn[i]) + float(mod[shift + c]));
}

// out = x + mod[gate + c] * y
__global__ void GatedAddKernel(const B* x, const B* y, const B* mod, B* out, std::size_t n, int cols, int gate) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = static_cast<int>(i % static_cast<std::size_t>(cols));
    out[i] = Bf16(float(x[i]) + float(mod[gate + c]) * float(y[i]));
}

// out[r, :ca] = a[r, :], out[r, ca:] = gelu_tanh(b[r, offset : offset + cb]) (b row stride sb)
__global__ void ConcatGeluKernel(const B* a, const B* b, B* out, int rows, int ca, int cb, int sb, int offset) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(ca + cb);
    if (i >= total) return;
    const std::size_t r = i / static_cast<std::size_t>(ca + cb);
    const int c = static_cast<int>(i % static_cast<std::size_t>(ca + cb));
    if (c < ca) {
        out[i] = a[r * static_cast<std::size_t>(ca) + static_cast<std::size_t>(c)];
    } else {
        const float v = float(b[r * static_cast<std::size_t>(sb) + static_cast<std::size_t>(offset + c - ca)]);
        out[i] = Bf16(0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))));
    }
}

// out[r, h * to + d] = d < from ? scale * in[r, h * from + d] : 0 (to >= from), and back (to < from).
__global__ void RepackHeadsKernel(const B* in, B* out, int rows, int heads, int from, int to, float scale) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * to;
    if (i >= total) return;
    const int d = static_cast<int>(i % static_cast<std::size_t>(to));
    const std::size_t rh = i / static_cast<std::size_t>(to);
    out[i] = d < from ? Bf16(scale * float(in[rh * static_cast<std::size_t>(from) + d])) : Bf16(0.f);
}

Matrix modulate(Runtime& rt, const Matrix& x, const Matrix& mod, int shift_part, int scale_part, float eps) {
    Matrix xn = rt.Normalize(x, Norm::kLayer, std::string(), eps);
    Matrix out = rt.New(x.rows, x.cols);
    ModulateKernel<<<Blocks(out.size()), 256, 0, rt.stream()>>>(In(xn), In(mod), Out(out), out.size(), x.cols,
                                                                shift_part * x.cols, scale_part * x.cols);
    Check("modulate");
    return out;
}

Matrix gated_add(Runtime& rt, const Matrix& x, const Matrix& y, const Matrix& mod, int gate_part) {
    if (x.rows != y.rows || x.cols != y.cols) throw std::logic_error("gated_add shape");
    Matrix out = rt.New(x.rows, x.cols);
    GatedAddKernel<<<Blocks(out.size()), 256, 0, rt.stream()>>>(In(x), In(y), In(mod), Out(out), out.size(), x.cols,
                                                                gate_part * x.cols);
    Check("gated_add");
    return out;
}

Matrix repack_heads(Runtime& rt, const Matrix& x, int heads, int from, int to, float scale) {
    Matrix out = rt.New(x.rows, heads * to);
    RepackHeadsKernel<<<Blocks(out.size()), 256, 0, rt.stream()>>>(In(x), Out(out), x.rows, heads, from, to, scale);
    Check("repack_heads");
    return out;
}

// softmax(q k^T / sqrt(D)) v with q/k/v [rows, H * D].
Matrix attend(Runtime& rt, const Matrix& q, const Matrix& k, const Matrix& v, int H, int D, bool pad) {
    if (pad && D < 128 && k.rows >= 512 && q.rows >= 128) {
        Matrix qp = repack_heads(rt, q, H, D, 128, std::sqrt(128.f / static_cast<float>(D)));
        Matrix kp = repack_heads(rt, k, H, D, 128, 1.f);
        Matrix vp = repack_heads(rt, v, H, D, 128, 1.f);
        return repack_heads(rt, rt.Attention(qp, kp, vp, H, H, 128), H, 128, D, 1.f);
    }
    return rt.Attention(q, k, v, H, H, D);
}

// Per-head RMS norm of columns [offset, offset + W) of x (rows of H * D) -> [rows, W].
Matrix qk_norm(Runtime& rt, const Matrix& x, int offset, int W, int H, int D, const std::string& weight, float eps) {
    Matrix part = rt.Columns(x, offset, W);
    return rt.Normalize(part.Reshape(x.rows * H, D), Norm::kRms, weight, eps).Reshape(x.rows, W);
}

bool pad_default() {
    const char* e = std::getenv("GUFO_HY3DMV_PAD_HEADS");
    return !(e && e[0] == '0');
}

}  // namespace

struct NetworksHip::Impl {
    explicit Impl(const std::filesystem::path& file)
        : weights(Weights::FromFiles(std::vector<SafetensorsSource>{{file, ""}})), rt(weights) {}
    Weights weights;
    Runtime rt;
    FileInfo info;
    bool dino_uploaded{false}, dit_uploaded{false};
    bool pad{true};
    Matrix cond, zeros;   // [cond_tokens, context]
    int cond_tokens{0};
};

NetworksHip::NetworksHip(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
NetworksHip::~NetworksHip() = default;
std::size_t NetworksHip::weight_bytes() const { return impl_->rt.WeightBytes(); }
void NetworksHip::set_pad_heads(bool on) { impl_->pad = on; }

std::unique_ptr<NetworksHip> NetworksHip::Create(const std::filesystem::path& file, const FileInfo& info,
                                                 std::string* error) {
    try {
        auto impl = std::make_unique<Impl>(file);
        impl->info = info;
        impl->pad = pad_default();
        if (!impl->weights.Contains("dino.pos") || !impl->weights.Contains("dit.latent_in.weight")) {
            if (error) *error = "not a converted Hunyuan3D-2mv file (dino.* / dit.* missing): " + file.string();
            return nullptr;
        }
        return std::unique_ptr<NetworksHip>(new NetworksHip(std::move(impl)));
    } catch (const std::exception& e) {
        if (error) *error = std::string("Hunyuan3D-2mv: ") + e.what();
        return nullptr;
    }
}

bool NetworksHip::EncodeView(const float* pixels, std::vector<float>* tokens, std::string* error) {
    Impl& m = *impl_;
    Runtime& rt = m.rt;
    const DinoShape& s = m.info.dino;
    const int W = s.width, T = s.tokens(), H = s.heads, D = s.head_dim();
    try {
        if (!m.dino_uploaded) {
            if (!rt.UploadMissing("dino.")) throw std::runtime_error("streamed weight upload unavailable (file not readable)");
            m.dino_uploaded = true;
        }
        std::vector<float> rows;
        triposg::dinov2_patch_rows(pixels, &rows, s.grid);
        Matrix patches = rt.Linear(rt.Upload(rows, T - 1, s.patch_values()), "dino.patch");
        Matrix hidden = rt.New(T, W);
        rt.CopyRows(hidden, 0, rt.Weight("dino.cls").Reshape(1, W));
        rt.CopyRows(hidden, 1, patches);
        hidden = rt.Add(hidden, rt.Weight("dino.pos"));
        for (int l = 0; l < s.layers; ++l) {
            const std::string p = "dino.layers." + std::to_string(l) + ".";
            Matrix n = rt.Normalize(hidden, Norm::kLayer, p + "norm1", s.eps);
            Matrix qkv = rt.Linear(n, p + "attn.qkv");
            Matrix a = attend(rt, rt.Columns(qkv, 0, W), rt.Columns(qkv, W, W), rt.Columns(qkv, 2 * W, W), H, D, m.pad);
            hidden = rt.Add(hidden, rt.Linear(a, p + "attn.proj"));   // layer scale folded in
            n = rt.Normalize(hidden, Norm::kLayer, p + "norm2", s.eps);
            Matrix g = rt.SwiGlu(rt.Linear(n, p + "mlp.gate"), rt.Linear(n, p + "mlp.up"));
            hidden = rt.Add(hidden, rt.Linear(g, p + "mlp.down"));
        }
        *tokens = rt.Download(rt.Normalize(hidden, Norm::kLayer, "dino.norm", s.eps));
        rt.Synchronize();
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("Hunyuan3D-2mv DINOv2: ") + e.what();
        return false;
    }
}

bool NetworksHip::SetCondition(const std::vector<float>& cond, int tokens, std::string* error) {
    Impl& m = *impl_;
    try {
        const int C = m.info.dit.context;
        if (cond.size() != static_cast<std::size_t>(tokens) * static_cast<std::size_t>(C))
            throw std::logic_error("condition size");
        m.cond = m.rt.Upload(cond, tokens, C);
        m.zeros = m.rt.New(tokens, C);
        if (hipMemsetAsync(m.zeros.data, 0, m.zeros.size() * 2, m.rt.stream()) != hipSuccess)
            throw std::runtime_error("memset");
        m.cond_tokens = tokens;
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("Hunyuan3D-2mv condition: ") + e.what();
        return false;
    }
}

bool NetworksHip::Forward(const float* x, int N, bool negative, float t, float guidance, std::vector<float>* v,
                          std::string* error) {
    Impl& m = *impl_;
    Runtime& rt = m.rt;
    const DitShape& s = m.info.dit;
    const int W = s.width, H = s.heads, D = s.head_dim(), M = s.mlp;
    try {
        if (m.cond_tokens == 0) throw std::logic_error("SetCondition first");
        if (!m.dit_uploaded) {
            if (!rt.UploadMissing("dit.")) throw std::runtime_error("streamed weight upload unavailable (file not readable)");
            m.dit_uploaded = true;
        }
        const int C = m.cond_tokens, L = C + N;
        auto embed = [&](const std::string& p, float value) {
            const std::vector<float> sinus = time_embedding(value);
            return rt.Linear(rt.Activate(rt.Linear(rt.Upload(sinus, 1, static_cast<int>(sinus.size())), p + ".in_layer"),
                                         Activation::kSilu),
                             p + ".out_layer");
        };
        Matrix vec = embed("dit.time_in", t);
        if (s.guidance_embed) vec = rt.Add(vec, embed("dit.guidance_in", guidance));
        const Matrix svec = rt.Activate(vec, Activation::kSilu);
        Matrix img = rt.Linear(rt.Upload(std::span<const float>(x, static_cast<std::size_t>(N) * s.in_channels), N, s.in_channels),
                               "dit.latent_in");
        Matrix txt = rt.Linear(negative ? m.zeros : m.cond, "dit.cond_in");
        for (int l = 0; l < s.depth; ++l) {
            const std::string p = "dit.double_blocks." + std::to_string(l) + ".";
            const Matrix mi = rt.Linear(svec, p + "img_mod.lin"), mt = rt.Linear(svec, p + "txt_mod.lin");
            Matrix qkv_t = rt.Linear(modulate(rt, txt, mt, 0, 1, s.eps), p + "txt_attn.qkv");
            Matrix qkv_i = rt.Linear(modulate(rt, img, mi, 0, 1, s.eps), p + "img_attn.qkv");
            const Matrix qs[2] = {qk_norm(rt, qkv_t, 0, W, H, D, p + "txt_attn.norm.query_norm", s.eps),
                                  qk_norm(rt, qkv_i, 0, W, H, D, p + "img_attn.norm.query_norm", s.eps)};
            const Matrix ks[2] = {qk_norm(rt, qkv_t, W, W, H, D, p + "txt_attn.norm.key_norm", s.eps),
                                  qk_norm(rt, qkv_i, W, W, H, D, p + "img_attn.norm.key_norm", s.eps)};
            const Matrix vs[2] = {rt.Columns(qkv_t, 2 * W, W), rt.Columns(qkv_i, 2 * W, W)};
            Matrix att = attend(rt, rt.Concat(qs), rt.Concat(ks), rt.Concat(vs), H, D, m.pad);
            // img stream
            img = gated_add(rt, img, rt.Linear(att.Slice(C, N), p + "img_attn.proj"), mi, 2);
            img = gated_add(rt, img,
                            rt.Linear(rt.Activate(rt.Linear(modulate(rt, img, mi, 3, 4, s.eps), p + "img_mlp.0"),
                                                  Activation::kGeluTanh),
                                      p + "img_mlp.2"),
                            mi, 5);
            // txt stream
            txt = gated_add(rt, txt, rt.Linear(att.Slice(0, C), p + "txt_attn.proj"), mt, 2);
            txt = gated_add(rt, txt,
                            rt.Linear(rt.Activate(rt.Linear(modulate(rt, txt, mt, 3, 4, s.eps), p + "txt_mlp.0"),
                                                  Activation::kGeluTanh),
                                      p + "txt_mlp.2"),
                            mt, 5);
        }
        const Matrix parts[2] = {txt, img};
        Matrix hcat = rt.Concat(parts);
        for (int l = 0; l < s.single; ++l) {
            const std::string p = "dit.single_blocks." + std::to_string(l) + ".";
            const Matrix mod = rt.Linear(svec, p + "modulation.lin");
            Matrix l1 = rt.Linear(modulate(rt, hcat, mod, 0, 1, s.eps), p + "linear1");   // [L, 3W + M]
            Matrix q = qk_norm(rt, l1, 0, W, H, D, p + "norm.query_norm", s.eps);
            Matrix k = qk_norm(rt, l1, W, W, H, D, p + "norm.key_norm", s.eps);
            Matrix att = attend(rt, q, k, rt.Columns(l1, 2 * W, W), H, D, m.pad);
            Matrix cat = rt.New(L, W + M);
            ConcatGeluKernel<<<Blocks(cat.size()), 256, 0, rt.stream()>>>(In(att), In(l1), Out(cat), L, W, M, 3 * W + M, 3 * W);
            Check("concat_gelu");
            hcat = gated_add(rt, hcat, rt.Linear(cat, p + "linear2"), mod, 2);
        }
        const Matrix fm = rt.Linear(svec, "dit.final_layer.adaLN_modulation");
        Matrix out = rt.Linear(modulate(rt, hcat.Slice(C, N), fm, 0, 1, s.eps), "dit.final_layer.linear");
        *v = rt.Download(out);
        rt.Synchronize();
        return true;
    } catch (const std::exception& e) {
        if (error) *error = std::string("Hunyuan3D-2mv DiT: ") + e.what();
        return false;
    }
}

}  // namespace gufo::hunyuan3d_mv
