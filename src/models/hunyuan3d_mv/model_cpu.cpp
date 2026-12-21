// Hunyuan3D-2mv: file info and FP32 CPU references (see model.hpp).
// AI-assisted (Claude Code), 2026-12-21.
#include "src/models/hunyuan3d_mv/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>

#include "src/models/hunyuan3d_mv/pipeline.hpp"
#include "src/models/triposg/dinov2.hpp"

namespace gufo::hunyuan3d_mv {
namespace {

using models::gufo3d::TensorFile;

std::size_t Z(int v) { return static_cast<std::size_t>(v); }

// y[T, R] = x[T, C] W[R, C]^T + b
void linear(const float* x, int T, const std::vector<float>& w, const std::vector<float>* b, int R, int C, float* y) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float* xr = x + Z(t) * Z(C);
        float* yr = y + Z(t) * Z(R);
        for (int r = 0; r < R; ++r) {
            const float* wr = w.data() + Z(r) * Z(C);
            double acc = 0;
            for (int c = 0; c < C; ++c) acc += static_cast<double>(xr[c]) * wr[c];
            yr[r] = static_cast<float>(acc) + (b ? (*b)[Z(r)] : 0.f);
        }
    }
}

void layer_norm(const float* x, int T, int W, float eps, const float* w, const float* b, float* y) {
    for (int t = 0; t < T; ++t) {
        const float* r = x + Z(t) * Z(W);
        float* o = y + Z(t) * Z(W);
        double s = 0;
        for (int c = 0; c < W; ++c) s += r[c];
        const double mean = s / W;
        double q = 0;
        for (int c = 0; c < W; ++c) q += (r[c] - mean) * (r[c] - mean);
        const float rstd = static_cast<float>(1.0 / std::sqrt(q / W + eps));
        for (int c = 0; c < W; ++c) {
            const float n = static_cast<float>(r[c] - mean) * rstd;
            o[c] = w ? n * w[c] + (b ? b[c] : 0.f) : n;
        }
    }
}

void rms_heads(float* x, int T, int stride, int offset, int heads, int D, const std::vector<float>& w, float eps) {
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < heads; ++h) {
            float* v = x + Z(t) * Z(stride) + Z(offset) + Z(h) * Z(D);
            double q = 0;
            for (int d = 0; d < D; ++d) q += static_cast<double>(v[d]) * v[d];
            const float r = static_cast<float>(1.0 / std::sqrt(q / D + eps));
            for (int d = 0; d < D; ++d) v[d] = v[d] * r * w[Z(d)];
        }
}

// out[T, H*D] = softmax(q k^T / sqrt(D)) v; q/k/v rows with their own strides and offsets.
void attention(const float* q, int qs, const float* k, int ks, const float* v, int vs, int T, int S, int H, int D,
               float* out) {
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
#pragma omp parallel for schedule(static)
    for (int i = 0; i < T * H; ++i) {
        const int t = i / H, h = i % H;
        std::vector<double> s(Z(S));
        const float* qi = q + Z(t) * Z(qs) + Z(h) * Z(D);
        double m = -1e300;
        for (int j = 0; j < S; ++j) {
            const float* kj = k + Z(j) * Z(ks) + Z(h) * Z(D);
            double a = 0;
            for (int d = 0; d < D; ++d) a += static_cast<double>(qi[d]) * kj[d];
            s[Z(j)] = a * scale;
            m = std::max(m, s[Z(j)]);
        }
        double sum = 0;
        for (auto& e : s) { e = std::exp(e - m); sum += e; }
        float* o = out + Z(t) * Z(H * D) + Z(h) * Z(D);
        for (int d = 0; d < D; ++d) {
            double a = 0;
            for (int j = 0; j < S; ++j) a += s[Z(j)] * v[Z(j) * Z(vs) + Z(h) * Z(D) + Z(d)];
            o[d] = static_cast<float>(a / sum);
        }
    }
}

float silu(float x) { return x / (1.f + std::exp(-x)); }
float gelu_tanh(float a) { return 0.5f * a * (1.f + std::tanh(0.7978845608028654f * (a + 0.044715f * a * a * a))); }

struct Reader {
    const TensorFile& f;
    std::string* error;
    bool ok = true;
    std::vector<float> operator()(const std::string& name, std::size_t count = 0) {
        std::vector<float> v;
        if (ok && !f.ReadF32(name, count, &v, error)) ok = false;
        return v;
    }
};

int meta_int(const TensorFile& f, const std::string& key, int fallback) {
    const std::string v = f.Metadata(key);
    return v.empty() ? fallback : std::atoi(v.c_str());
}

int count_blocks(const TensorFile& f, const std::string& prefix, const std::string& suffix) {
    int n = 0;
    while (f.Has(prefix + std::to_string(n) + suffix)) ++n;
    return n;
}

}  // namespace

bool sort_views(const std::vector<int>& ids, std::vector<int>* order, std::string* error) {
    auto fail = [&](const std::string& m) {
        if (error) *error = m;
        return false;
    };
    if (ids.empty()) return fail("Hunyuan3D-2mv needs at least one view");
    if (ids.size() > static_cast<std::size_t>(kMaxViews)) return fail("Hunyuan3D-2mv takes at most 4 views");
    bool seen[kMaxViews] = {};
    for (int id : ids) {
        if (id < 0 || id >= kMaxViews) return fail("view id " + std::to_string(id) + " outside 0..3");
        if (seen[id]) return fail(std::string("the ") + std::string(kViewTags[static_cast<std::size_t>(id)]) + " view is given twice");
        seen[id] = true;
    }
    order->resize(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) (*order)[i] = static_cast<int>(i);
    std::sort(order->begin(), order->end(), [&](int a, int b) { return ids[Z(a)] < ids[Z(b)]; });
    return true;
}

bool read_file_info(const std::filesystem::path& file, FileInfo* out, std::string* error) {
    TensorFile f;
    if (!f.Open(file, error)) return false;
    return read_file_info(f, out, error);
}

bool read_file_info(const TensorFile& f, FileInfo* out, std::string* error) {
    auto fail = [&](const std::string& m) {
        if (error) *error = "Hunyuan3D-2mv file: " + m;
        return false;
    };
    if (f.Metadata("gufo.hunyuan3d_mv.format") != "1") return fail("not a converted Hunyuan3D-2mv file (metadata gufo.hunyuan3d_mv.format)");
    FileInfo i;
    i.variant = f.Metadata("gufo.hunyuan3d_mv.variant");
    i.scheduler = f.Metadata("gufo.hunyuan3d_mv.scheduler");
    if (i.variant != "normal" && i.variant != "turbo") return fail("unknown variant '" + i.variant + "'");
    if (i.scheduler != (i.turbo() ? "consistency" : "flow")) return fail("scheduler '" + i.scheduler + "' does not fit the variant");
    i.pcm_timesteps = meta_int(f, "gufo.hunyuan3d_mv.pcm_timesteps", Config::pcm_timesteps);
    if (const std::string s = f.Metadata("gufo.hunyuan3d_mv.scale_factor"); !s.empty()) i.scale_factor = std::strtof(s.c_str(), nullptr);
    // DINO
    const auto cls = f.Shape("dino.cls"), patch = f.Shape("dino.patch.weight"), pos = f.Shape("dino.pos"),
               gate = f.Shape("dino.layers.0.mlp.gate.weight");
    if (cls.size() != 1 || patch.size() != 2 || pos.size() != 2 || gate.size() != 2) return fail("dino.* tensors missing");
    i.dino.width = static_cast<int>(cls[0]);
    i.dino.heads = meta_int(f, "gufo.hunyuan3d_mv.dino_heads", 24);
    i.dino.layers = count_blocks(f, "dino.layers.", ".attn.qkv.weight");
    i.dino.mlp = static_cast<int>(gate[0]);
    i.dino.patch = static_cast<int>(std::lround(std::sqrt(static_cast<double>(patch[1]) / 3.0)));
    i.dino.grid = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pos[0] - 1))));
    if (i.dino.patch != 14 || 3 * 14 * 14 != static_cast<int>(patch[1]) || i.dino.tokens() != static_cast<int>(pos[0]) ||
        i.dino.heads <= 0 || i.dino.width % i.dino.heads != 0)
        return fail("unexpected DINO shapes");
    // DiT
    const auto lat = f.Shape("dit.latent_in.weight"), cin = f.Shape("dit.cond_in.weight"),
               qn = f.Shape("dit.double_blocks.0.img_attn.norm.query_norm.weight"), mlp = f.Shape("dit.double_blocks.0.img_mlp.0.weight");
    if (lat.size() != 2 || cin.size() != 2 || qn.size() != 1 || mlp.size() != 2) return fail("dit.* tensors missing");
    i.dit.width = static_cast<int>(lat[0]);
    i.dit.in_channels = static_cast<int>(lat[1]);
    i.dit.context = static_cast<int>(cin[1]);
    i.dit.heads = i.dit.width / static_cast<int>(qn[0]);
    i.dit.mlp = static_cast<int>(mlp[0]);
    i.dit.depth = count_blocks(f, "dit.double_blocks.", ".img_attn.qkv.weight");
    i.dit.single = count_blocks(f, "dit.single_blocks.", ".linear1.weight");
    i.dit.guidance_embed = f.Has("dit.guidance_in.in_layer.weight");
    if (i.dit.guidance_embed != i.turbo()) return fail("guidance embedder does not fit the variant");
    if (i.dit.context != i.dino.width) return fail("DiT context width != DINO width");
    i.vae_layers = count_blocks(f, "vae.decoder.blocks.", ".norm1.weight");
    *out = i;
    return true;
}

bool dino_encode_cpu(const TensorFile& f, const DinoShape& s, const float* pixels, std::vector<float>* tokens,
                     std::string* error) {
    Reader rd{f, error};
    const int W = s.width, T = s.tokens(), H = s.heads, D = s.head_dim(), M = s.mlp, P = s.patch_values();
    std::vector<float> rows;
    triposg::dinov2_patch_rows(pixels, &rows, s.grid);  // [g*g, 3*14*14] (c, y, x)
    std::vector<float> h(Z(T) * Z(W));
    const auto cls = rd("dino.cls", Z(W)), pw = rd("dino.patch.weight", Z(W) * Z(P)), pb = rd("dino.patch.bias", Z(W)),
               pos = rd("dino.pos", Z(T) * Z(W));
    if (!rd.ok) return false;
    std::copy(cls.begin(), cls.end(), h.begin());
    linear(rows.data(), T - 1, pw, &pb, W, P, h.data() + W);
    for (std::size_t k = 0; k < h.size(); ++k) h[k] += pos[k];
    std::vector<float> n(h.size()), qkv(Z(T) * Z(3 * W)), a(h.size()), y(h.size()), g(Z(T) * Z(M)), u(Z(T) * Z(M));
    for (int l = 0; l < s.layers; ++l) {
        const std::string p = "dino.layers." + std::to_string(l) + ".";
        const auto n1w = rd(p + "norm1.weight"), n1b = rd(p + "norm1.bias"), qw = rd(p + "attn.qkv.weight"),
                   qb = rd(p + "attn.qkv.bias"), ow = rd(p + "attn.proj.weight"), ob = rd(p + "attn.proj.bias"),
                   n2w = rd(p + "norm2.weight"), n2b = rd(p + "norm2.bias"), gw = rd(p + "mlp.gate.weight"),
                   gb = rd(p + "mlp.gate.bias"), uw = rd(p + "mlp.up.weight"), ub = rd(p + "mlp.up.bias"),
                   dw = rd(p + "mlp.down.weight"), db = rd(p + "mlp.down.bias");
        if (!rd.ok) return false;
        layer_norm(h.data(), T, W, s.eps, n1w.data(), n1b.data(), n.data());
        linear(n.data(), T, qw, &qb, 3 * W, W, qkv.data());
        attention(qkv.data(), 3 * W, qkv.data() + W, 3 * W, qkv.data() + 2 * W, 3 * W, T, T, H, D, a.data());
        linear(a.data(), T, ow, &ob, W, W, y.data());  // layer scale folded in by the converter
        for (std::size_t k = 0; k < h.size(); ++k) h[k] += y[k];
        layer_norm(h.data(), T, W, s.eps, n2w.data(), n2b.data(), n.data());
        linear(n.data(), T, gw, &gb, M, W, g.data());
        linear(n.data(), T, uw, &ub, M, W, u.data());
        for (std::size_t k = 0; k < g.size(); ++k) g[k] = silu(g[k]) * u[k];
        linear(g.data(), T, dw, &db, W, M, y.data());
        for (std::size_t k = 0; k < h.size(); ++k) h[k] += y[k];
    }
    const auto fw = rd("dino.norm.weight"), fb = rd("dino.norm.bias");
    if (!rd.ok) return false;
    tokens->resize(h.size());
    layer_norm(h.data(), T, W, s.eps, fw.data(), fb.data(), tokens->data());
    return true;
}

void add_view_embedding(std::vector<float>* tokens, const std::vector<int>& view_ids, int T, int W) {
    for (std::size_t i = 0; i < view_ids.size(); ++i) {
        const std::vector<float> e = view_embedding(view_ids[i], W);
        float* base = tokens->data() + i * Z(T) * Z(W);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < W; ++c) base[Z(t) * Z(W) + Z(c)] += e[Z(c)];
    }
}

bool dit_forward_cpu(const TensorFile& f, const DitShape& s, const float* x, int N, const float* cond, int C, float t,
                     float guidance, std::vector<float>* v, std::string* error) {
    Reader rd{f, error};
    const int W = s.width, H = s.heads, D = s.head_dim(), M = s.mlp;
    auto mlp_embed = [&](const std::string& p, const std::vector<float>& in, std::vector<float>* out) {
        const auto w1 = rd(p + ".in_layer.weight"), b1 = rd(p + ".in_layer.bias"), w2 = rd(p + ".out_layer.weight"),
                   b2 = rd(p + ".out_layer.bias");
        if (!rd.ok) return false;
        std::vector<float> h(Z(W));
        linear(in.data(), 1, w1, &b1, W, static_cast<int>(in.size()), h.data());
        for (auto& e : h) e = silu(e);
        out->resize(Z(W));
        linear(h.data(), 1, w2, &b2, W, W, out->data());
        return true;
    };
    // vec = time_in(sin(t)) [+ guidance_in(sin(g))]
    std::vector<float> vec, gvec;
    if (!mlp_embed("dit.time_in", time_embedding(t), &vec)) return false;
    if (s.guidance_embed) {
        if (!mlp_embed("dit.guidance_in", time_embedding(guidance), &gvec)) return false;
        for (int c = 0; c < W; ++c) vec[Z(c)] += gvec[Z(c)];
    }
    std::vector<float> svec(vec);
    for (auto& e : svec) e = silu(e);
    auto modulation = [&](const std::string& name, int parts, std::vector<float>* out) {
        const auto w = rd(name + ".weight", Z(parts) * Z(W) * Z(W)), b = rd(name + ".bias", Z(parts) * Z(W));
        if (!rd.ok) return false;
        out->resize(Z(parts) * Z(W));
        linear(svec.data(), 1, w, &b, parts * W, W, out->data());
        return true;
    };
    // (1 + scale) * LN(x) + shift
    auto modulate = [&](const float* in, int T, const float* shift, const float* scale, float* out) {
        layer_norm(in, T, W, s.eps, nullptr, nullptr, out);
        for (int r = 0; r < T; ++r)
            for (int c = 0; c < W; ++c) {
                float& o = out[Z(r) * Z(W) + Z(c)];
                o = (1.f + scale[c]) * o + shift[c];
            }
    };
    std::vector<float> img(Z(N) * Z(W)), txt(Z(C) * Z(W));
    {
        const auto lw = rd("dit.latent_in.weight"), lb = rd("dit.latent_in.bias"), cw = rd("dit.cond_in.weight"),
                   cb = rd("dit.cond_in.bias");
        if (!rd.ok) return false;
        linear(x, N, lw, &lb, W, s.in_channels, img.data());
        linear(cond, C, cw, &cb, W, s.context, txt.data());
    }
    const int L = C + N;
    std::vector<float> q(Z(L) * Z(W)), k(q.size()), vv(q.size()), att(q.size());
    for (int l = 0; l < s.depth; ++l) {
        const std::string p = "dit.double_blocks." + std::to_string(l) + ".";
        std::vector<float> mi, mt;
        if (!modulation(p + "img_mod.lin", 6, &mi) || !modulation(p + "txt_mod.lin", 6, &mt)) return false;
        // Rows [0, C) txt, [C, L) img in q/k/v.
        auto qkv_stream = [&](const std::string& st, const std::vector<float>& xs, int T, const std::vector<float>& m,
                              int row0) {
            const auto w = rd(p + st + "_attn.qkv.weight"), b = rd(p + st + "_attn.qkv.bias"),
                       qn = rd(p + st + "_attn.norm.query_norm.weight"), kn = rd(p + st + "_attn.norm.key_norm.weight");
            if (!rd.ok) return false;
            std::vector<float> mod(xs.size()), qkv(Z(T) * Z(3 * W));
            modulate(xs.data(), T, m.data(), m.data() + W, mod.data());
            linear(mod.data(), T, w, &b, 3 * W, W, qkv.data());
            rms_heads(qkv.data(), T, 3 * W, 0, H, D, qn, s.eps);
            rms_heads(qkv.data(), T, 3 * W, W, H, D, kn, s.eps);
            for (int r = 0; r < T; ++r)
                for (int c = 0; c < W; ++c) {
                    const std::size_t src = Z(r) * Z(3 * W) + Z(c), dst = Z(row0 + r) * Z(W) + Z(c);
                    q[dst] = qkv[src];
                    k[dst] = qkv[src + Z(W)];
                    vv[dst] = qkv[src + Z(2 * W)];
                }
            return true;
        };
        if (!qkv_stream("txt", txt, C, mt, 0) || !qkv_stream("img", img, N, mi, C)) return false;
        attention(q.data(), W, k.data(), W, vv.data(), W, L, L, H, D, att.data());
        auto finish = [&](const std::string& st, std::vector<float>& xs, int T, const std::vector<float>& m, int row0) {
            const auto pw = rd(p + st + "_attn.proj.weight"), pb = rd(p + st + "_attn.proj.bias"),
                       w0 = rd(p + st + "_mlp.0.weight"), b0 = rd(p + st + "_mlp.0.bias"), w2 = rd(p + st + "_mlp.2.weight"),
                       b2 = rd(p + st + "_mlp.2.bias");
            if (!rd.ok) return false;
            std::vector<float> y(xs.size()), mod(xs.size()), hmid(Z(T) * Z(M));
            linear(att.data() + Z(row0) * Z(W), T, pw, &pb, W, W, y.data());
            const float* gate1 = m.data() + 2 * W;
            for (int r = 0; r < T; ++r)
                for (int c = 0; c < W; ++c) xs[Z(r) * Z(W) + Z(c)] += gate1[c] * y[Z(r) * Z(W) + Z(c)];
            modulate(xs.data(), T, m.data() + 3 * W, m.data() + 4 * W, mod.data());
            linear(mod.data(), T, w0, &b0, M, W, hmid.data());
            for (auto& e : hmid) e = gelu_tanh(e);
            linear(hmid.data(), T, w2, &b2, W, M, y.data());
            const float* gate2 = m.data() + 5 * W;
            for (int r = 0; r < T; ++r)
                for (int c = 0; c < W; ++c) xs[Z(r) * Z(W) + Z(c)] += gate2[c] * y[Z(r) * Z(W) + Z(c)];
            return true;
        };
        if (!finish("img", img, N, mi, C) || !finish("txt", txt, C, mt, 0)) return false;
    }
    // Single stream over cat(txt, img).
    std::vector<float> hcat(Z(L) * Z(W));
    std::copy(txt.begin(), txt.end(), hcat.begin());
    std::copy(img.begin(), img.end(), hcat.begin() + static_cast<std::ptrdiff_t>(txt.size()));
    std::vector<float> mod(hcat.size()), l1(Z(L) * Z(3 * W + M)), cat(Z(L) * Z(W + M)), y(hcat.size());
    for (int l = 0; l < s.single; ++l) {
        const std::string p = "dit.single_blocks." + std::to_string(l) + ".";
        std::vector<float> m;
        if (!modulation(p + "modulation.lin", 3, &m)) return false;
        const auto w1 = rd(p + "linear1.weight"), b1 = rd(p + "linear1.bias"), w2 = rd(p + "linear2.weight"),
                   b2 = rd(p + "linear2.bias"), qn = rd(p + "norm.query_norm.weight"), kn = rd(p + "norm.key_norm.weight");
        if (!rd.ok) return false;
        modulate(hcat.data(), L, m.data(), m.data() + W, mod.data());
        linear(mod.data(), L, w1, &b1, 3 * W + M, W, l1.data());
        rms_heads(l1.data(), L, 3 * W + M, 0, H, D, qn, s.eps);
        rms_heads(l1.data(), L, 3 * W + M, W, H, D, kn, s.eps);
        attention(l1.data(), 3 * W + M, l1.data() + W, 3 * W + M, l1.data() + 2 * W, 3 * W + M, L, L, H, D, att.data());
        for (int r = 0; r < L; ++r) {
            for (int c = 0; c < W; ++c) cat[Z(r) * Z(W + M) + Z(c)] = att[Z(r) * Z(W) + Z(c)];
            for (int c = 0; c < M; ++c) cat[Z(r) * Z(W + M) + Z(W + c)] = gelu_tanh(l1[Z(r) * Z(3 * W + M) + Z(3 * W + c)]);
        }
        linear(cat.data(), L, w2, &b2, W, W + M, y.data());
        const float* gate = m.data() + 2 * W;
        for (int r = 0; r < L; ++r)
            for (int c = 0; c < W; ++c) hcat[Z(r) * Z(W) + Z(c)] += gate[c] * y[Z(r) * Z(W) + Z(c)];
    }
    // Final layer on the latent rows: shift, scale = adaLN(vec).chunk(2).
    std::vector<float> fm;
    if (!modulation("dit.final_layer.adaLN_modulation", 2, &fm)) return false;
    const auto fw = rd("dit.final_layer.linear.weight"), fb = rd("dit.final_layer.linear.bias");
    if (!rd.ok) return false;
    std::vector<float> out(Z(N) * Z(W));
    modulate(hcat.data() + Z(C) * Z(W), N, fm.data(), fm.data() + W, out.data());
    v->resize(Z(N) * Z(s.in_channels));
    linear(out.data(), N, fw, &fb, s.in_channels, W, v->data());
    return true;
}

}  // namespace gufo::hunyuan3d_mv
