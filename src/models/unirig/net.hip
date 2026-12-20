// UniRig networks on HIP (see net.hpp). Written with AI assistance (Claude Code), 2026-12-20.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/gufo3d/tensor_file.hpp"
#include "src/models/hi3d/hip_ops.hpp"
#include "src/models/unirig/net.hpp"

namespace gufo::unirig {
namespace {

namespace gpu = hi3d::gpu;
using gpu::F32;
using gpu::I32;
using gpu::Linear;
using models::gufo3d::TensorFile;

constexpr int kThreads = 256;
unsigned blocks_for(std::size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }
void check(hipError_t s, const char* what) {
    if (s != hipSuccess) throw std::runtime_error(std::string("UniRig HIP: ") + what + ": " + hipGetErrorString(s));
}
void launched(const char* what) { check(hipGetLastError(), what); }
void check_blas(rocblas_status s, const char* what) {
    if (s != rocblas_status_success) throw std::runtime_error(std::string("UniRig rocBLAS: ") + what);
}

// ---- kernels ------------------------------------------------------------------------------------
__global__ void ReluKernel(float* x, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fmaxf(x[i], 0.f);
}
__global__ void ScaleKernel(float* x, float s, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}
__global__ void AddKernel(float* x, const float* y, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
// x[r, :] = table[tok[r], :] + pos[(pos0 + r) or pos0, :]
__global__ void EmbedKernel(float* x, const float* table, const std::int32_t* tok, const float* pos, int pos0,
                            int same_pos, int rows, int cols) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(rows) * cols) return;
    const int r = int(i / cols), c = int(i % cols);
    const int p = same_pos ? pos0 : pos0 + r;
    x[i] = table[std::size_t(tok[r]) * cols + c] + pos[std::size_t(p) * cols + c];
}
// Per-head LayerNorm without affine on the q and k parts of qkv rows [n, 3 * H * D] (D <= 32).
__global__ void QkNormKernel(float* qkv, std::size_t rows, int H, int D, float eps) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;   // (row, part 0/1, head)
    if (i >= rows * 2 * H) return;
    const std::size_t r = i / (2 * H);
    const int ph = int(i % (2 * H));
    float* p = qkv + r * 3 * H * D + std::size_t(ph) * D;
    float m = 0;
    for (int k = 0; k < D; ++k) m += p[k];
    m /= D;
    float v = 0;
    for (int k = 0; k < D; ++k) v += (p[k] - m) * (p[k] - m);
    const float inv = rsqrtf(v / D + eps);
    for (int k = 0; k < D; ++k) p[k] = (p[k] - m) * inv;
}
// LayerNorm for narrow rows (cols <= 64), one thread per row.
__global__ void LayerNormSmallKernel(const float* x, std::size_t rows, int cols, const float* w, const float* b, float eps,
                                     float* y) {
    const std::size_t r = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* p = x + r * cols;
    float* q = y + r * cols;
    float m = 0;
    for (int k = 0; k < cols; ++k) m += p[k];
    m /= cols;
    float v = 0;
    for (int k = 0; k < cols; ++k) v += (p[k] - m) * (p[k] - m);
    const float inv = rsqrtf(v / cols + eps);
    for (int k = 0; k < cols; ++k) q[k] = (p[k] - m) * inv * w[k] + b[k];
}
// BatchNorm1d (eval) per column.
__global__ void BatchNormKernel(float* x, std::size_t n, int cols, const float* mean, const float* var, const float* w,
                                const float* b, float eps) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = int(i % cols);
    x[i] = (x[i] - mean[c]) * rsqrtf(var[c] + eps) * w[c] + b[c];
}
// im2col for submanifold conv: col[r, t * ci + c] = x[nbr[(r0 + r) * taps + t], c] or 0.
__global__ void GatherTapsKernel(const float* x, const std::int32_t* nbr, std::size_t r0, int rows, int taps, int ci,
                                 float* col) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t k = std::size_t(taps) * ci;
    if (i >= std::size_t(rows) * k) return;
    const std::size_t r = i / k;
    const int t = int((i % k) / ci), c = int(i % ci);
    const std::int32_t s = nbr[(r0 + r) * taps + t];
    col[i] = s < 0 ? 0.f : x[std::size_t(s) * ci + c];
}
// Softmax over the last axis of [rows, cols] in place (cols small), one thread per row.
__global__ void SoftmaxRowsKernel(float* s, std::size_t rows, int cols) {
    const std::size_t r = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float* p = s + r * cols;
    float m = -INFINITY;
    for (int k = 0; k < cols; ++k) m = fmaxf(m, p[k]);
    float z = 0;
    for (int k = 0; k < cols; ++k) {
        p[k] = expf(p[k] - m);
        z += p[k];
    }
    for (int k = 0; k < cols; ++k) p[k] /= z;
}
// Skin head features: X[(i * J + j), 0:H] = LN(attn[h, i, j]) ; X[.., H:2H] = LN(vs[i, j] * we + be)
__global__ void SkinFeatKernel(const float* attn, const float* vs, int n, int J, int H, const float* an_w,
                               const float* an_b, const float* ve_w, const float* ve_b, const float* vn_w,
                               const float* vn_b, float* X) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= std::size_t(n) * J) return;
    const int i = int(idx / J), j = int(idx % J);
    float a[32], e[32];
    float m = 0;
    for (int h = 0; h < H; ++h) {
        a[h] = attn[(std::size_t(h) * n + i) * J + j];
        m += a[h];
    }
    m /= H;
    float v = 0;
    for (int h = 0; h < H; ++h) v += (a[h] - m) * (a[h] - m);
    float inv = rsqrtf(v / H + 1e-5f);
    float* o = X + idx * 2 * H;
    for (int h = 0; h < H; ++h) o[h] = (a[h] - m) * inv * an_w[h] + an_b[h];
    const float s = vs[std::size_t(i) * J + j];
    m = 0;
    for (int h = 0; h < H; ++h) {
        e[h] = s * ve_w[h] + ve_b[h];
        m += e[h];
    }
    m /= H;
    v = 0;
    for (int h = 0; h < H; ++h) v += (e[h] - m) * (e[h] - m);
    inv = rsqrtf(v / H + 1e-5f);
    for (int h = 0; h < H; ++h) o[H + h] = (e[h] - m) * inv * vn_w[h] + vn_b[h];
}

void relu(float* x, std::size_t n) {
    ReluKernel<<<blocks_for(n), kThreads>>>(x, n);
    launched("relu");
}
void add(float* x, const float* y, std::size_t n) {
    AddKernel<<<blocks_for(n), kThreads>>>(x, y, n);
    launched("add");
}
void ln_small(const float* x, std::size_t rows, int cols, const F32& w, const F32& b, float* y) {
    LayerNormSmallKernel<<<blocks_for(rows), kThreads>>>(x, rows, cols, w.data(), b.data(), 1e-5f, y);
    launched("layer norm small");
}

// ---- weights ------------------------------------------------------------------------------------
struct Norm {
    F32 w, b;
    int n = 0;
};

class Loader {
public:
    bool Open(const std::filesystem::path& p, std::string* error) { return f_.Open(p, error); }
    // name.weight [out, in] (+ name.bias), stored transposed for hi3d::gpu::linear.
    void lin(const std::string& name, Linear* l, bool bias = true) {
        const auto shape = f_.Shape(name + ".weight");
        if (shape.size() != 2) throw std::runtime_error("UniRig weights: " + name + ".weight missing or not 2-D");
        const int out = int(shape[0]), in = int(shape[1]);
        std::vector<float> w, wt(std::size_t(in) * out), b;
        read(name + ".weight", std::size_t(in) * out, &w);
        for (int o = 0; o < out; ++o)
            for (int i = 0; i < in; ++i) wt[std::size_t(i) * out + o] = w[std::size_t(o) * in + i];
        if (bias && f_.Has(name + ".bias")) read(name + ".bias", out, &b);
        gpu::make_linear(l, wt, b, in, out, false);
        bytes_ += l->bytes();
    }
    // spconv SubMConv3d weight (out, k, k, k, in) -> [taps * in, out]
    void conv(const std::string& name, int k, Linear* l) {
        const auto s = f_.Shape(name + ".weight");
        if (s.size() != 5) throw std::runtime_error("UniRig weights: " + name + ".weight is not a sparse conv");
        const int out = int(s[0]), in = int(s[4]), taps = k * k * k;
        std::vector<float> w, wt(std::size_t(taps) * in * out), b;
        read(name + ".weight", wt.size(), &w);
        for (int o = 0; o < out; ++o)
            for (int t = 0; t < taps; ++t)
                for (int c = 0; c < in; ++c)
                    wt[(std::size_t(t) * in + c) * out + o] = w[(std::size_t(o) * taps + t) * in + c];
        if (f_.Has(name + ".bias")) read(name + ".bias", out, &b);
        gpu::make_linear(l, wt, b, taps * in, out, false);
        bytes_ += l->bytes();
    }
    void norm(const std::string& name, Norm* n) {
        std::vector<float> w, b;
        read(name + ".weight", 0, &w);
        read(name + ".bias", w.size(), &b);
        n->w.upload(w);
        n->b.upload(b);
        n->n = int(w.size());
        bytes_ += n->w.bytes() * 2;
    }
    void vec(const std::string& name, F32* v) {
        std::vector<float> x;
        read(name, 0, &x);
        v->upload(x);
        bytes_ += v->bytes();
    }
    std::vector<float> host(const std::string& name) {
        std::vector<float> x;
        read(name, 0, &x);
        return x;
    }
    std::vector<std::int32_t> ints(const std::string& name, std::size_t count) {
        std::vector<float> x;
        read(name, count, &x);   // I32 is not read as float: the converter also stores the list as I32
        std::vector<std::int32_t> o(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) o[i] = static_cast<std::int32_t>(x[i]);
        return o;
    }
    bool has(const std::string& name) const { return f_.Has(name); }
    std::size_t bytes() const { return bytes_; }

private:
    void read(const std::string& name, std::size_t count, std::vector<float>* out) {
        std::string e;
        if (!f_.ReadF32(name, count, out, &e)) throw std::runtime_error("UniRig weights: " + name + ": " + e);
    }
    TensorFile f_;
    std::size_t bytes_ = 0;
};

void layer_norm(const float* x, int rows, const Norm& n, float* y) {
    gpu::layer_norm(x, rows, n.n, n.w.data(), n.b.data(), 1e-5f, y);
}

// ---- Michelangelo point encoder -----------------------------------------------------------------
struct MichBlock {
    Norm ln1, ln2;
    Linear qkv, proj, fc, fc2;
};

class Michelangelo {
public:
    void Load(Loader& L, const std::string& p) {
        L.lin(p + "input_proj", &input_proj_);
        L.norm(p + "cross_attn.ln_1", &c_ln1_);
        L.norm(p + "cross_attn.ln_2", &c_ln2_);
        L.norm(p + "cross_attn.ln_3", &c_ln3_);
        L.lin(p + "cross_attn.attn.c_q", &c_q_);
        L.lin(p + "cross_attn.attn.c_kv", &c_kv_);
        L.lin(p + "cross_attn.attn.c_proj", &c_proj_);
        L.lin(p + "cross_attn.mlp.c_fc", &c_fc_);
        L.lin(p + "cross_attn.mlp.c_proj", &c_fc2_);
        for (int i = 0;; ++i) {
            const std::string b = p + "self_attn.resblocks." + std::to_string(i) + ".";
            if (!L.has(b + "ln_1.weight")) break;
            MichBlock k;
            L.norm(b + "ln_1", &k.ln1);
            L.norm(b + "ln_2", &k.ln2);
            L.lin(b + "attn.c_qkv", &k.qkv);
            L.lin(b + "attn.c_proj", &k.proj);
            L.lin(b + "mlp.c_fc", &k.fc);
            L.lin(b + "mlp.c_proj", &k.fc2);
            blocks_.push_back(std::move(k));
        }
        L.norm(p + "ln_post", &ln_post_);
        width_ = input_proj_.out;
    }
    // feats: [N, 54] of all samples, qfeats: [Q, 54] of the FPS query points. out: [Q, width].
    void Forward(gpu::Context& c, const std::vector<float>& feats, const std::vector<float>& qfeats, F32* out) {
        const int N = int(feats.size() / 54), Q = int(qfeats.size() / 54), W = width_, H = 8, D = W / H;
        F32 f, data, kv, x, h, t, big;
        {
            f.upload(feats);
            data.resize(std::size_t(N) * W);
            gpu::linear(c, f.data(), N, input_proj_, data.data());
            layer_norm(data.data(), N, c_ln2_, data.data());
            kv.resize(std::size_t(N) * 2 * W);
            gpu::linear(c, data.data(), N, c_kv_, kv.data());
            data.reset();
            f.upload(qfeats);
        }
        x.resize(std::size_t(Q) * W);
        gpu::linear(c, f.data(), Q, input_proj_, x.data());
        h.resize(std::size_t(Q) * W);
        t.resize(std::size_t(Q) * 3 * W);
        layer_norm(x.data(), Q, c_ln1_, h.data());
        gpu::linear(c, h.data(), Q, c_q_, t.data());
        attend(c, t.data(), W, kv.data(), kv.data() + W, 2 * W, h.data(), Q, N, H, D);
        gpu::linear(c, h.data(), Q, c_proj_, x.data(), true);
        kv.reset();
        mlp(c, x, h, big, c_ln3_, c_fc_, c_fc2_, Q);
        for (auto& b : blocks_) {
            layer_norm(x.data(), Q, b.ln1, h.data());
            gpu::linear(c, h.data(), Q, b.qkv, t.data());
            attend(c, t.data(), 3 * W, t.data() + W, t.data() + 2 * W, 3 * W, h.data(), Q, Q, H, D);
            gpu::linear(c, h.data(), Q, b.proj, x.data(), true);
            mlp(c, x, h, big, b.ln2, b.fc, b.fc2, Q);
        }
        out->resize(std::size_t(Q) * W);
        layer_norm(x.data(), Q, ln_post_, out->data());
    }
    int width() const { return width_; }

private:
    static void attend(gpu::Context& c, const float* q, int qs, const float* k, const float* v, int kvs, float* o, int tq,
                       int tk, int H, int D) {
        gpu::AttentionArgs a;
        a.q = q;
        a.q_stride = qs;
        a.k = k;
        a.v = v;
        a.kv_stride = kvs;
        a.out = o;
        a.out_stride = H * D;
        a.tq = tq;
        a.tk = tk;
        a.heads = H;
        a.d = D;
        a.scale = 1.f / std::sqrt(float(D));
        gpu::attention(c, a);
    }
    void mlp(gpu::Context& c, F32& x, F32& h, F32& big, const Norm& ln, const Linear& fc, const Linear& fc2, int Q) {
        layer_norm(x.data(), Q, ln, h.data());
        big.reserve(std::size_t(Q) * fc.out);
        gpu::linear(c, h.data(), Q, fc, big.data());
        gpu::gelu_erf(big.data(), std::size_t(Q) * fc.out);
        gpu::linear(c, big.data(), Q, fc2, x.data(), true);
    }
    Linear input_proj_, c_q_, c_kv_, c_proj_, c_fc_, c_fc2_;
    Norm c_ln1_, c_ln2_, c_ln3_, ln_post_;
    std::vector<MichBlock> blocks_;
    int width_ = 512;
};

// Query points of the encoder: pc[choice] (fixed 4096 of N) -> FPS 1/4 -> 1024, features of both.
void encoder_inputs(const std::vector<Vec3>& p, const std::vector<Vec3>& n, const std::vector<std::int32_t>& choice,
                    std::vector<float>* all, std::vector<float>* query) {
    std::vector<Vec3> pp(choice.size()), pn(choice.size());
    for (std::size_t i = 0; i < choice.size(); ++i) {
        pp[i] = p[choice[i]];
        pn[i] = n[choice[i]];
    }
    const auto idx = farthest_points(pp, int((choice.size() + 3) / 4));
    std::vector<Vec3> qp(idx.size()), qn(idx.size());
    for (std::size_t i = 0; i < idx.size(); ++i) {
        qp[i] = pp[idx[i]];
        qn[i] = pn[idx[i]];
    }
    michelangelo_features(p, n, all);
    michelangelo_features(qp, qn, query);
}

// ---- OPT decoder ----------------------------------------------------------------------------------
struct OptLayer {
    Norm ln1, ln2;
    Linear q, k, v, o, fc1, fc2;
};

class SkeletonHip;

class OptDecoder final : public TokenDecoder {
public:
    OptDecoder(SkeletonHip* net, int cls) : net_(net), cls_(cls) {}
    bool Prefill(std::vector<float>* logits, std::string* error) override;
    bool Step(const std::vector<int>& parents, const std::vector<int>& tokens, std::vector<float>* logits,
              std::string* error) override;

private:
    void ensure(std::size_t rows);
    SkeletonHip* net_;
    int cls_;
    std::vector<F32> K_, V_;
    std::size_t cap_ = 0, used_ = 0;
    std::vector<std::vector<std::int32_t>> paths_;
    int cur_ = 0;
};

class SkeletonHip final : public SkeletonNet {
public:
    static std::unique_ptr<SkeletonHip> Create(const std::filesystem::path& w, std::string* error) {
        std::unique_ptr<SkeletonHip> s(new SkeletonHip());
        try {
            s->ctx_ = gpu::Context::Create(error);
            if (!s->ctx_) return nullptr;
            Loader L;
            if (!L.Open(w, error)) return nullptr;
            s->enc_.Load(L, "mesh_encoder.encoder.");
            L.lin("output_proj", &s->out_proj_);
            const std::string d = "transformer.model.decoder.";
            L.vec(d + "embed_tokens.weight", &s->embed_);
            L.vec(d + "embed_positions.weight", &s->pos_);
            s->positions_ = int(s->pos_.size() / 1024);
            for (int i = 0;; ++i) {
                const std::string p = d + "layers." + std::to_string(i) + ".";
                if (!L.has(p + "fc1.weight")) break;
                OptLayer l;
                L.norm(p + "self_attn_layer_norm", &l.ln1);
                L.norm(p + "final_layer_norm", &l.ln2);
                L.lin(p + "self_attn.q_proj", &l.q);
                L.lin(p + "self_attn.k_proj", &l.k);
                L.lin(p + "self_attn.v_proj", &l.v);
                L.lin(p + "self_attn.out_proj", &l.o);
                L.lin(p + "fc1", &l.fc1);
                L.lin(p + "fc2", &l.fc2);
                s->layers_.push_back(std::move(l));
            }
            L.norm(d + "final_layer_norm", &s->final_ln_);
            L.lin("transformer.lm_head", &s->lm_head_, false);
            s->choice_ = L.ints("fixed.choice_65536", 4096);
            s->bytes_ = L.bytes();
        } catch (const std::exception& e) {
            if (error) *error = e.what();
            return nullptr;
        }
        return s;
    }
    bool Encode(const std::vector<Vec3>& p, const std::vector<Vec3>& n, std::vector<float>* cond_out,
                std::string* error) override {
        try {
            if (p.size() != 65536) throw std::runtime_error("UniRig skeleton: expected 65536 samples");
            std::vector<float> all, query;
            encoder_inputs(p, n, choice_, &all, &query);
            F32 lat;
            enc_.Forward(*ctx_, all, query, &lat);
            cond_rows_ = int(query.size() / 54);
            cond_.resize(std::size_t(cond_rows_) * 1024);
            gpu::linear(*ctx_, lat.data(), cond_rows_, out_proj_, cond_.data());
            if (cond_out) *cond_out = cond_.download();
        } catch (const std::exception& e) {
            if (error) *error = e.what();
            return false;
        }
        return true;
    }
    std::unique_ptr<TokenDecoder> Decoder(const std::string& cls) override {
        return std::make_unique<OptDecoder>(this, class_token(cls));
    }
    std::size_t device_bytes() const override { return bytes_; }

    // One decoder pass over `rows` new hidden rows x (positions given), keys of row r: k_index lists.
    void layers(F32& x, int rows, std::vector<F32>& K, std::vector<F32>& V, std::size_t row0, const I32& kbeg,
                const I32& kcnt, const I32* kidx) {
        gpu::Context& c = *ctx_;
        F32& h = h_;
        F32& q = q_;
        F32& big = big_;
        h.reserve(std::size_t(rows) * 1024);
        q.reserve(std::size_t(rows) * 1024);
        big.reserve(std::size_t(rows) * 4096);
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const OptLayer& L = layers_[l];
            layer_norm(x.data(), rows, L.ln1, h.data());
            gpu::linear(c, h.data(), rows, L.q, q.data());
            ScaleKernel<<<blocks_for(std::size_t(rows) * 1024), kThreads>>>(q.data(), 0.125f, std::size_t(rows) * 1024);
            launched("scale q");
            gpu::linear(c, h.data(), rows, L.k, K[l].data() + row0 * 1024);
            gpu::linear(c, h.data(), rows, L.v, V[l].data() + row0 * 1024);
            gpu::AttentionArgs a;
            a.q = q.data();
            a.q_stride = 1024;
            a.k = K[l].data();
            a.v = V[l].data();
            a.kv_stride = 1024;
            a.out = h.data();
            a.out_stride = 1024;
            a.tq = rows;
            a.tk = 0;
            a.heads = 16;
            a.d = 64;
            a.scale = 1.f;
            a.k_begin = kbeg.data();
            a.k_count = kcnt.data();
            a.k_index = kidx ? kidx->data() : nullptr;
            gpu::attention(a);
            gpu::linear(c, h.data(), rows, L.o, x.data(), true);
            layer_norm(x.data(), rows, L.ln2, h.data());
            gpu::linear(c, h.data(), rows, L.fc1, big.data());
            relu(big.data(), std::size_t(rows) * 4096);
            gpu::linear(c, big.data(), rows, L.fc2, x.data(), true);
        }
    }
    // logits [rows, V] of the hidden rows x (final LN + lm_head).
    std::vector<float> logits(F32& x, int rows) {
        h_.reserve(std::size_t(rows) * 1024);
        layer_norm(x.data(), rows, final_ln_, h_.data());
        F32 lg(std::size_t(rows) * lm_head_.out);
        gpu::linear(*ctx_, h_.data(), rows, lm_head_, lg.data());
        return lg.download();
    }

    gpu::Context& ctx() { return *ctx_; }
    int prefix_rows() const { return cond_rows_ + 2; }
    std::size_t layer_count() const { return layers_.size(); }
    F32 cond_, embed_, pos_;
    int cond_rows_ = 0, positions_ = 0;

private:
    SkeletonHip() = default;
    std::unique_ptr<gpu::Context> ctx_;
    Michelangelo enc_;
    Linear out_proj_, lm_head_;
    std::vector<OptLayer> layers_;
    Norm final_ln_;
    std::vector<std::int32_t> choice_;
    std::size_t bytes_ = 0;
    F32 h_, q_, big_;
};

void OptDecoder::ensure(std::size_t rows) {
    if (rows <= cap_) return;
    std::size_t cap = std::max<std::size_t>(rows, cap_ ? cap_ * 2 : rows + 15 * 256);
    const std::size_t L = net_->layer_count();
    if (K_.empty()) {
        K_.resize(L);
        V_.resize(L);
    }
    for (std::size_t l = 0; l < L; ++l)
        for (F32* a : {&K_[l], &V_[l]}) {
            F32 n(cap * 1024);
            if (used_) gpu::copy(n.data(), a->data(), used_ * 1024);
            *a = std::move(n);
        }
    cap_ = cap;
}

bool OptDecoder::Prefill(std::vector<float>* logits, std::string* error) {
    try {
        const int P = net_->prefix_rows();
        if (P + 2 > net_->positions_) throw std::runtime_error("UniRig: prefix longer than the position table");
        ensure(std::size_t(P));
        F32 x(std::size_t(P) * 1024);
        gpu::copy(x.data(), net_->cond_.data(), std::size_t(net_->cond_rows_) * 1024);
        I32 tok;
        tok.upload(std::vector<std::int32_t>{kTokBos, cls_});
        EmbedKernel<<<blocks_for(2 * 1024), kThreads>>>(x.data() + std::size_t(net_->cond_rows_) * 1024, net_->embed_.data(),
                                                         tok.data(), net_->pos_.data(), 2 + net_->cond_rows_, 0, 2, 1024);
        launched("embed prefix");
        // condition rows: + positions 2 .. 2 + cond_rows
        add(x.data(), net_->pos_.data() + 2 * 1024, std::size_t(net_->cond_rows_) * 1024);
        std::vector<std::int32_t> cnt(P), beg(P, 0);
        for (int i = 0; i < P; ++i) cnt[i] = i + 1;
        I32 kb, kc;
        kb.upload(beg);
        kc.upload(cnt);
        net_->layers(x, P, K_, V_, 0, kb, kc, nullptr);
        used_ = std::size_t(P);
        F32 last(1024);
        gpu::copy(last.data(), x.data() + std::size_t(P - 1) * 1024, 1024);
        *logits = net_->logits(last, 1);
        paths_.assign(1, {});
        cur_ = 0;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
    return true;
}

bool OptDecoder::Step(const std::vector<int>& parents, const std::vector<int>& tokens, std::vector<float>* logits,
                      std::string* error) {
    try {
        const int B = int(tokens.size()), P = net_->prefix_rows();
        const int pos = 2 + P + cur_;
        if (pos >= net_->positions_) throw std::runtime_error("UniRig: sequence longer than the position table");
        ensure(used_ + std::size_t(B));
        std::vector<std::vector<std::int32_t>> np(B);
        std::vector<std::int32_t> idx, beg(B), cnt(B);
        for (int b = 0; b < B; ++b) {
            np[b] = paths_[std::size_t(parents[b]) < paths_.size() ? parents[b] : 0];
            np[b].push_back(std::int32_t(used_ + b));
            beg[b] = std::int32_t(idx.size());
            for (int r = 0; r < P; ++r) idx.push_back(r);
            idx.insert(idx.end(), np[b].begin(), np[b].end());
            cnt[b] = std::int32_t(P + np[b].size());
        }
        F32 x(std::size_t(B) * 1024);
        I32 tok, kb, kc, ki;
        tok.upload(std::vector<std::int32_t>(tokens.begin(), tokens.end()));
        EmbedKernel<<<blocks_for(std::size_t(B) * 1024), kThreads>>>(x.data(), net_->embed_.data(), tok.data(),
                                                                      net_->pos_.data(), pos, 1, B, 1024);
        launched("embed step");
        kb.upload(beg);
        kc.upload(cnt);
        ki.upload(idx);
        net_->layers(x, B, K_, V_, used_, kb, kc, &ki);
        used_ += std::size_t(B);
        paths_ = std::move(np);
        ++cur_;
        *logits = net_->logits(x, B);
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
    return true;
}

// ---- PTv3Object + skin head -----------------------------------------------------------------------
struct PtBlock {
    Linear conv, cpe_lin, qkv, proj, fc1, fc2;
    Norm cpe_ln, norm1, norm2;
    int C = 0, H = 0;
};
struct XAttn {   // ResidualCrossAttn (flash_attn MHA cross: Wq, Wkv, out_proj; post-norm)
    Linear wq, wkv, out, ffn0, ffn2;
    Norm n1, n2;
};

class SkinHip final : public SkinNet {
public:
    static std::unique_ptr<SkinHip> Create(const std::filesystem::path& w, std::string* error) {
        std::unique_ptr<SkinHip> s(new SkinHip());
        try {
            s->ctx_ = gpu::Context::Create(error);
            if (!s->ctx_) return nullptr;
            Loader L;
            if (!L.Open(w, error)) return nullptr;
            const std::string e = "mesh_encoder.";
            L.conv(e + "embedding.stem.conv", 5, &s->stem_);
            L.vec(e + "embedding.stem.norm.weight", &s->bn_w_);
            L.vec(e + "embedding.stem.norm.bias", &s->bn_b_);
            L.vec(e + "embedding.stem.norm.running_mean", &s->bn_m_);
            L.vec(e + "embedding.stem.norm.running_var", &s->bn_v_);
            L.lin(e + "embedding.res_linear", &s->res_);
            static const int heads[5] = {2, 4, 8, 16, 24};
            for (int st = 0; st < 5; ++st) {
                const std::string sp = e + "enc.enc" + std::to_string(st) + ".";
                Linear tr;
                if (st > 0) L.lin(sp + "0", &tr);
                s->stage_lin_.push_back(std::move(tr));
                std::vector<PtBlock> bl;
                for (int i = 0;; ++i) {
                    const std::string b = sp + "block" + std::to_string(i) + ".";
                    if (!L.has(b + "attn.qkv.weight")) break;
                    PtBlock k;
                    L.conv(b + "cpe.0", 3, &k.conv);
                    L.lin(b + "cpe.1", &k.cpe_lin);
                    L.norm(b + "cpe.2", &k.cpe_ln);
                    L.norm(b + "norm1.0", &k.norm1);
                    L.lin(b + "attn.qkv", &k.qkv);
                    L.lin(b + "attn.proj", &k.proj);
                    L.norm(b + "norm2.0", &k.norm2);
                    L.lin(b + "mlp.0.fc1", &k.fc1);
                    L.lin(b + "mlp.0.fc2", &k.fc2);
                    k.C = k.cpe_lin.out;
                    k.H = heads[st];
                    bl.push_back(std::move(k));
                }
                s->stages_.push_back(std::move(bl));
            }
            L.lin("feat_map.0", &s->feat_map_);
            L.norm("feat_map.1", &s->feat_map_ln_);
            s->glob_.Load(L, "global_encoder.encoder.");
            L.lin("out_proj.0", &s->out_proj_);
            L.norm("out_proj.1", &s->out_proj_ln_);
            const std::string be = "bone_encoder.bone_encoder.";
            L.lin(be + "1", &s->be1_);
            L.norm(be + "2", &s->be1n_);
            L.lin(be + "4", &s->be2_);
            L.norm(be + "5", &s->be2n_);
            L.lin(be + "7", &s->be3_);
            L.norm(be + "8", &s->be3n_);
            auto xattn = [&](const std::string& p, std::vector<XAttn>* v) {
                for (int i = 0;; ++i) {
                    const std::string b = p + std::to_string(i) + ".";
                    if (!L.has(b + "attention.Wq.weight")) break;
                    XAttn a;
                    L.lin(b + "attention.Wq", &a.wq);
                    L.lin(b + "attention.Wkv", &a.wkv);
                    L.lin(b + "attention.out_proj", &a.out);
                    L.lin(b + "ffn.0", &a.ffn0);
                    L.lin(b + "ffn.2", &a.ffn2);
                    L.norm(b + "norm1", &a.n1);
                    L.norm(b + "norm2", &a.n2);
                    v->push_back(std::move(a));
                }
            };
            xattn("bone_encoder.attn.", &s->bone_attn_);
            xattn("mesh_bone_attn.", &s->mesh_attn_);
            L.lin("qmesh", &s->qmesh_);
            L.lin("kmesh", &s->kmesh_);
            L.vec("voxel_skin_embed.weight", &s->ve_w_);
            L.vec("voxel_skin_embed.bias", &s->ve_b_);
            L.norm("voxel_skin_norm", &s->vn_);
            L.norm("attn_skin_norm", &s->an_);
            L.lin("downscale.0", &s->down_);
            L.norm("downscale.1", &s->down_ln_);
            for (int i : {0, 3, 6, 9}) {
                Linear l;
                Norm n;
                L.lin("skinweight_pred.net." + std::to_string(i), &l);
                L.norm("skinweight_pred.net." + std::to_string(i + 1), &n);
                s->mlp_.push_back(std::move(l));
                s->mlp_ln_.push_back(std::move(n));
            }
            L.lin("skinweight_pred.net.12", &s->mlp_out_);
            s->choice_ = L.ints("fixed.choice_32768", 4096);
            s->bytes_ = L.bytes();
        } catch (const std::exception& e) {
            if (error) *error = e.what();
            return nullptr;
        }
        return s;
    }

    bool Predict(const std::vector<Vec3>& p, const std::vector<Vec3>& nrm, const std::vector<float>& vs,
                 const std::vector<Vec3>& joints, std::vector<float>* skin, SkinTaps* taps, std::string* error) override {
        try {
            run(p, nrm, vs, joints, skin, taps);
        } catch (const std::exception& e) {
            if (error) *error = e.what();
            return false;
        }
        return true;
    }
    std::size_t device_bytes() const override { return bytes_; }

private:
    SkinHip() = default;

    void sparse_conv(const float* x, int n, int ci, const I32& nbr, int taps, const Linear& l, float* y) {
        gpu::Context& c = *ctx_;
        const std::size_t k = std::size_t(taps) * ci;
        const std::size_t rows = std::max<std::size_t>(64, (std::size_t(256) << 20) / (k * 4));
        col_.reserve(std::min(rows, std::size_t(n)) * k);
        for (std::size_t r0 = 0; r0 < std::size_t(n); r0 += rows) {
            const int r = int(std::min(rows, std::size_t(n) - r0));
            GatherTapsKernel<<<blocks_for(std::size_t(r) * k), kThreads>>>(x, nbr.data(), r0, r, taps, ci, col_.data());
            launched("gather taps");
            gpu::linear(c, col_.data(), r, l, y + r0 * l.out);
        }
    }
    void xattn(const XAttn& a, F32& x, int n, const float* kv_src, int m) {
        gpu::Context& c = *ctx_;
        const int W = 768, H = 16, D = 48;
        F32 q(std::size_t(n) * W), kv(std::size_t(m) * 2 * W), o(std::size_t(n) * W), big(std::size_t(n) * 4 * W);
        gpu::linear(c, x.data(), n, a.wq, q.data());
        gpu::linear(c, kv_src, m, a.wkv, kv.data());
        gpu::AttentionArgs at;
        at.q = q.data();
        at.q_stride = W;
        at.k = kv.data();
        at.v = kv.data() + W;
        at.kv_stride = 2 * W;
        at.out = o.data();
        at.out_stride = W;
        at.tq = n;
        at.tk = m;
        at.heads = H;
        at.d = D;
        at.scale = 1.f / std::sqrt(float(D));
        gpu::attention(c, at);
        gpu::linear(c, o.data(), n, a.out, x.data(), true);
        layer_norm(x.data(), n, a.n1, x.data());
        gpu::linear(c, x.data(), n, a.ffn0, big.data());
        gpu::gelu_erf(big.data(), big.size());
        gpu::linear(c, big.data(), n, a.ffn2, x.data(), true);
        layer_norm(x.data(), n, a.n2, x.data());
    }
    void lin_ln_gelu(const float* x, int n, const Linear& l, const Norm& ln, F32* y) {
        y->resize(std::size_t(n) * l.out);
        gpu::linear(*ctx_, x, n, l, y->data());
        layer_norm(y->data(), n, ln, y->data());
        gpu::gelu_erf(y->data(), y->size());
    }

    void run(const std::vector<Vec3>& p, const std::vector<Vec3>& nrm, const std::vector<float>& vs,
             const std::vector<Vec3>& joints, std::vector<float>* skin, SkinTaps* taps) {
        gpu::Context& c = *ctx_;
        const int N = int(p.size()), J = int(joints.size());
        if (N != 32768) throw std::runtime_error("UniRig skin: expected 32768 samples");
        // ---- PTv3
        const PointGrid g = build_point_grid(p, 0.005f);
        I32 nbr5, nbr3;
        nbr5.upload(g.nbr5);
        nbr3.upload(g.nbr3);
        std::array<I32, 4> order;
        for (int o = 0; o < 4; ++o) order[o].upload(g.order[o]);
        constexpr int kPatch = 1024;
        std::vector<std::int32_t> kb(N), kc(N);
        for (int i = 0; i < N; ++i) {
            const int pb = N <= kPatch ? 0 : std::min((i / kPatch) * kPatch, N - kPatch);
            kb[i] = pb;
            kc[i] = std::min(kPatch, N);
        }
        I32 kbeg, kcnt;
        kbeg.upload(kb);
        kcnt.upload(kc);
        F32 f9;
        {
            std::vector<float> h(std::size_t(N) * 9, 0.f);
            for (int i = 0; i < N; ++i)
                for (int a = 0; a < 3; ++a) {
                    h[std::size_t(i) * 9 + a] = p[i][a];
                    h[std::size_t(i) * 9 + 3 + a] = nrm[i][a];
                }
            f9.upload(h);
        }
        F32 x(std::size_t(N) * 32), t;
        sparse_conv(f9.data(), N, 9, nbr5, 125, stem_, x.data());
        BatchNormKernel<<<blocks_for(x.size()), kThreads>>>(x.data(), x.size(), 32, bn_m_.data(), bn_v_.data(), bn_w_.data(),
                                                            bn_b_.data(), 1e-3f);
        launched("batch norm");
        gpu::gelu_erf(x.data(), x.size());
        gpu::linear(c, f9.data(), N, res_, x.data(), true);
        f9.reset();
        F32 h, qkv, att, big;
        for (std::size_t st = 0; st < stages_.size(); ++st) {
            if (st > 0) {
                const Linear& tr = stage_lin_[st];
                t.resize(std::size_t(N) * tr.out);
                gpu::linear(c, x.data(), N, tr, t.data());
                std::swap(x, t);
            }
            int bi = 0;
            for (const PtBlock& b : stages_[st]) {
                const int C = b.C;
                const std::size_t NC = std::size_t(N) * C;
                h.resize(NC);
                t.resize(NC);
                // cpe
                sparse_conv(x.data(), N, C, nbr3, 27, b.conv, h.data());
                gpu::linear(c, h.data(), N, b.cpe_lin, t.data());
                layer_norm(t.data(), N, b.cpe_ln, t.data());
                add(x.data(), t.data(), NC);
                // serialised attention (order index = block % 4; orders fixed, no shuffle)
                layer_norm(x.data(), N, b.norm1, h.data());
                qkv.resize(NC * 3);
                gpu::linear(c, h.data(), N, b.qkv, qkv.data());
                QkNormKernel<<<blocks_for(std::size_t(N) * 2 * b.H), kThreads>>>(qkv.data(), std::size_t(N), b.H, C / b.H,
                                                                                 1e-5f);
                launched("qk norm");
                const I32& ord = order[bi % 4];
                gpu::AttentionArgs a;
                a.q = qkv.data();
                a.q_stride = 3 * C;
                a.k = qkv.data() + C;
                a.v = qkv.data() + 2 * C;
                a.kv_stride = 3 * C;
                a.out = h.data();
                a.out_stride = C;
                a.tq = N;
                a.tk = 0;
                a.heads = b.H;
                a.d = C / b.H;
                a.scale = 1.f / std::sqrt(float(C / b.H));
                a.q_index = ord.data();
                a.k_index = ord.data();
                a.k_begin = kbeg.data();
                a.k_count = kcnt.data();
                gpu::attention(a);
                gpu::linear(c, h.data(), N, b.proj, x.data(), true);
                // mlp
                layer_norm(x.data(), N, b.norm2, h.data());
                big.resize(NC * 4);
                gpu::linear(c, h.data(), N, b.fc1, big.data());
                gpu::gelu_erf(big.data(), big.size());
                gpu::linear(c, big.data(), N, b.fc2, x.data(), true);
                ++bi;
            }
        }
        qkv.reset();
        big.reset();
        t.reset();
        h.reset();
        if (taps) taps->ptv3 = x.download();
        F32 mesh;
        lin_ln_gelu(x.data(), N, feat_map_, feat_map_ln_, &mesh);
        x.reset();
        if (taps) taps->feat_map = mesh.download();
        // ---- global latents
        std::vector<float> all, query;
        encoder_inputs(p, nrm, choice_, &all, &query);
        F32 lat, glob;
        glob_.Forward(c, all, query, &lat);
        const int G = int(query.size() / 54);
        lin_ln_gelu(lat.data(), G, out_proj_, out_proj_ln_, &glob);
        lat.reset();
        if (taps) taps->global = glob.download();
        // ---- bones
        float mn[3] = {INFINITY, INFINITY, INFINITY};
        for (const auto& q : p)
            for (int a = 0; a < 3; ++a) mn[a] = std::min(mn[a], q[a]);
        std::vector<float> pe(std::size_t(J) * 39);
        for (int j = 0; j < J; ++j) {
            float* o = pe.data() + std::size_t(j) * 39;
            for (int a = 0; a < 3; ++a) o[a] = joints[j][a] - mn[a];
            for (int a = 0; a < 3; ++a)
                for (int k = 0; k < 6; ++k) {
                    const float f = static_cast<float>(1 << k) * 3.14159265358979323846f;
                    const float e = o[a] * f;
                    o[3 + a * 6 + k] = std::sin(e);
                    o[21 + a * 6 + k] = std::cos(e);
                }
        }
        F32 b0, b1, b2, bone;
        b0.upload(pe);
        lin_ln_gelu(b0.data(), J, be1_, be1n_, &b1);
        lin_ln_gelu(b1.data(), J, be2_, be2n_, &b2);
        lin_ln_gelu(b2.data(), J, be3_, be3n_, &bone);
        const int M = J + G;
        F32 latents(std::size_t(M) * 768);
        gpu::copy(latents.data(), bone.data(), std::size_t(J) * 768);
        gpu::copy(latents.data() + std::size_t(J) * 768, glob.data(), std::size_t(G) * 768);
        for (const XAttn& a : bone_attn_) xattn(a, bone, J, latents.data(), M);
        if (taps) taps->bone = bone.download();
        gpu::copy(latents.data(), bone.data(), std::size_t(J) * 768);
        // ---- mesh-bone attention in point chunks (rows are independent)
        constexpr int kChunk = 8192;
        for (int i0 = 0; i0 < N; i0 += kChunk) {
            const int n = std::min(kChunk, N - i0);
            F32 part(std::size_t(n) * 768);
            gpu::copy(part.data(), mesh.data() + std::size_t(i0) * 768, part.size());
            for (const XAttn& a : mesh_attn_) xattn(a, part, n, latents.data(), M);
            gpu::copy(mesh.data() + std::size_t(i0) * 768, part.data(), part.size());
        }
        if (taps) taps->mesh_attn = mesh.download();
        // ---- skin head
        const int H = 16, W = 768;
        F32 kmat(std::size_t(J) * H * W);
        gpu::linear(c, bone.data(), J, kmesh_, kmat.data());
        F32 vsd;
        vsd.upload(vs);
        skin->assign(std::size_t(N) * J, 0.f);
        const int chunk = std::max(64, std::min(N, 262144 / std::max(J, 1)));
        F32 qm, sc, X, y1, y2, lg;
        for (int i0 = 0; i0 < N; i0 += chunk) {
            const int n = std::min(chunk, N - i0);
            qm.resize(std::size_t(n) * H * W);
            gpu::linear(c, mesh.data() + std::size_t(i0) * W, n, qmesh_, qm.data());
            sc.resize(std::size_t(H) * n * J);
            const float alpha = 1.f / std::sqrt(float(W)), zero = 0.f;
            check_blas(rocblas_sgemm_strided_batched(static_cast<rocblas_handle>(c.blas()), rocblas_operation_transpose,
                                                     rocblas_operation_none, J, n, W, &alpha, kmat.data(), H * W, W,
                                                     qm.data(), H * W, W, &zero, sc.data(), J,
                                                     static_cast<rocblas_stride>(n) * J, H),
                       "skin scores");
            SoftmaxRowsKernel<<<blocks_for(std::size_t(H) * n), kThreads>>>(sc.data(), std::size_t(H) * n, J);
            launched("skin softmax");
            const std::size_t R = std::size_t(n) * J;
            X.resize(R * 2 * H);
            SkinFeatKernel<<<blocks_for(R), kThreads>>>(sc.data(), vsd.data() + std::size_t(i0) * J, n, J, H, an_.w.data(),
                                                        an_.b.data(), ve_w_.data(), ve_b_.data(), vn_.w.data(), vn_.b.data(),
                                                        X.data());
            launched("skin features");
            y1.resize(R * H);
            gpu::linear(c, X.data(), int(R), down_, y1.data());
            ln_small(y1.data(), R, H, down_ln_.w, down_ln_.b, y1.data());
            gpu::gelu_erf(y1.data(), y1.size());
            const float* in = y1.data();
            F32* cur = &y2;
            for (std::size_t k = 0; k < mlp_.size(); ++k) {
                cur->resize(R * mlp_[k].out);
                gpu::linear(c, in, int(R), mlp_[k], cur->data());
                layer_norm(cur->data(), int(R), mlp_ln_[k], cur->data());
                gpu::gelu_erf(cur->data(), cur->size());
                in = cur->data();
                cur = cur == &y2 ? &X : &y2;
            }
            lg.resize(R);
            gpu::linear(c, in, int(R), mlp_out_, lg.data());
            SoftmaxRowsKernel<<<blocks_for(std::size_t(n)), kThreads>>>(lg.data(), std::size_t(n), J);
            launched("skin softmax bones");
            const auto host = lg.download();
            std::copy(host.begin(), host.end(), skin->begin() + std::size_t(i0) * J);
        }
        gpu::synchronize();
    }

    std::unique_ptr<gpu::Context> ctx_;
    Linear stem_, res_, feat_map_, out_proj_, be1_, be2_, be3_, qmesh_, kmesh_, down_, mlp_out_;
    F32 bn_w_, bn_b_, bn_m_, bn_v_, ve_w_, ve_b_;
    Norm feat_map_ln_, out_proj_ln_, be1n_, be2n_, be3n_, vn_, an_, down_ln_;
    std::vector<Linear> stage_lin_, mlp_;
    std::vector<Norm> mlp_ln_;
    std::vector<std::vector<PtBlock>> stages_;
    std::vector<XAttn> bone_attn_, mesh_attn_;
    Michelangelo glob_;
    std::vector<std::int32_t> choice_;
    std::size_t bytes_ = 0;
    F32 col_;
};

}  // namespace

std::unique_ptr<SkeletonNet> CreateSkeletonNet(const std::filesystem::path& weights, std::string* error) {
    return SkeletonHip::Create(weights, error);
}
std::unique_ptr<SkinNet> CreateSkinNet(const std::filesystem::path& weights, std::string* error) {
    return SkinHip::Create(weights, error);
}

}  // namespace gufo::unirig
