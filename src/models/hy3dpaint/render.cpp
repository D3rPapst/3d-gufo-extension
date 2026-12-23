// Hunyuan3D-2.1 Paint: MeshRender port (see paint_cpu.hpp). The rasteriser is
// custom_rasterizer's CPU variant (rasterizeTriangleCPU / barycentricFromImgcoordCPU) with the same
// float expressions; OpenMP runs faces in parallel with an atomic-free per-row z-buffer pass.
// Written with AI assistance (Claude Code), 2026-12-20.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>

#include "src/models/hy3dpaint/paint_cpu.hpp"
#include "xatlas.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gufo::hy3dpaint {

namespace {

using u64 = unsigned long long;
constexpr u64 kMaxInt = 2147483647ull;
constexpr double kPi = 3.14159265358979323846;

inline float area2(const float* a, const float* b, const float* c) {
    return ((c[0] - a[0]) * (b[1] - a[1]) - (b[0] - a[0]) * (c[1] - a[1]));
}
inline void bary(const float* a, const float* b, const float* c, const float* p, float* out) {
    const float beta_tri = area2(a, p, c);
    const float gamma_tri = area2(a, b, p);
    const float area = area2(a, b, c);
    if (area == 0) {
        out[0] = out[1] = out[2] = -1.0f;
        return;
    }
    const float tri_inv = 1.0 / area;
    const float beta = beta_tri * tri_inv;
    const float gamma = gamma_tri * tri_inv;
    const float alpha = 1.0 - beta - gamma;
    out[0] = alpha;
    out[1] = beta;
    out[2] = gamma;
}
inline bool in_bounds(const float* b) {
    return b[0] >= 0.0 && b[0] <= 1.0 && b[1] >= 0.0 && b[1] <= 1.0 && b[2] >= 0.0 && b[2] <= 1.0;
}

// V: [N, 4] clip positions, F: [F, 3]. findices (0 = none, f + 1) and barycentrics per pixel.
void rasterize(const std::vector<float>& V, const std::int32_t* F, int nf, int width, int height,
               std::vector<std::int32_t>* findices, std::vector<float>* barys) {
    const u64 maxint = kMaxInt * kMaxInt + (kMaxInt - 1);
    std::vector<u64> z(std::size_t(width) * height, maxint);
    auto screen = [&](int vi, float* o) {
        const float* p = &V[std::size_t(vi) * 4];
        o[0] = (p[0] / p[3] * 0.5f + 0.5f) * (width - 1) + 0.5f;
        o[1] = (0.5f + 0.5f * p[1] / p[3]) * (height - 1) + 0.5f;
        o[2] = p[2] / p[3] * 0.49999f + 0.5f;
    };
    // faces in parallel; each thread owns a band of rows (no atomics, the min is order independent)
#pragma omp parallel
    {
#ifdef _OPENMP
        const int nt = omp_get_num_threads();
        const int tid = omp_get_thread_num();
#else
        const int nt = 1, tid = 0;
#endif
        const int y0 = int(std::size_t(height) * tid / nt), y1 = int(std::size_t(height) * (tid + 1) / nt);
        for (int f = 0; f < nf; ++f) {
            float vt0[3], vt1[3], vt2[3];
            screen(F[f * 3], vt0);
            screen(F[f * 3 + 1], vt1);
            screen(F[f * 3 + 2], vt2);
            const float x_min = std::min(vt0[0], std::min(vt1[0], vt2[0]));
            const float x_max = std::max(vt0[0], std::max(vt1[0], vt2[0]));
            const float y_min = std::min(vt0[1], std::min(vt1[1], vt2[1]));
            const float y_max = std::max(vt0[1], std::max(vt1[1], vt2[1]));
            if (y_max + 1 < y0 || y_min >= y1) continue;
            // start at 0 and stop at the edge (pixels outside were skipped anyway): no float -> int
            // conversion of a coordinate far outside the image, no long empty loop
            const int px0 = x_min > 0 ? (x_min < float(width) ? int(x_min) : width) : 0;
            const int py0 = y_min > 0 ? (y_min < float(height) ? int(y_min) : height) : 0;
            for (int px = px0; px < width && px < x_max + 1; ++px) {
                if (px < 0 || px >= width) continue;
                for (int py = py0; py < height && py < y_max + 1; ++py) {
                    if (py < 0 || py >= height || py < y0 || py >= y1) continue;
                    const float vt[2] = {float(px + 0.5), float(py + 0.5)};
                    float b[3];
                    bary(vt0, vt1, vt2, vt, b);
                    if (!in_bounds(b)) continue;
                    const int pixel = py * width + px;
                    const float depth = b[0] * vt0[2] + b[1] * vt1[2] + b[2] * vt2[2];
                    const float depth_thres = 0;
                    const int z_quantize = int(depth * (2 << 17));
                    const u64 token = (u64)z_quantize * kMaxInt + (u64)(f + 1);
                    if (depth < depth_thres) continue;
                    z[pixel] = std::min(z[pixel], token);
                }
            }
        }
    }
    findices->assign(std::size_t(width) * height, 0);
    barys->assign(std::size_t(width) * height * 3, 0.f);
#pragma omp parallel for schedule(static)
    for (int pix = 0; pix < width * height; ++pix) {
        long long f = (long long)(z[pix] % kMaxInt);
        if (f == (long long)(kMaxInt - 1)) continue;
        (*findices)[pix] = int(f);
        f -= 1;
        if (f < 0) continue;
        const float vt[2] = {float(pix % width) + 0.5f, float(pix / width) + 0.5f};
        const float* p0 = &V[std::size_t(F[f * 3]) * 4];
        const float* p1 = &V[std::size_t(F[f * 3 + 1]) * 4];
        const float* p2 = &V[std::size_t(F[f * 3 + 2]) * 4];
        const float vt0[2] = {(p0[0] / p0[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * p0[1] / p0[3]) * (height - 1) + 0.5f};
        const float vt1[2] = {(p1[0] / p1[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * p1[1] / p1[3]) * (height - 1) + 0.5f};
        const float vt2[2] = {(p2[0] / p2[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * p2[1] / p2[3]) * (height - 1) + 0.5f};
        float b[3];
        bary(vt0, vt1, vt2, vt, b);
        b[0] = b[0] / p0[3];
        b[1] = b[1] / p1[3];
        b[2] = b[2] / p2[3];
        const float w = 1.0f / (b[0] + b[1] + b[2]);
        (*barys)[std::size_t(pix) * 3] = b[0] * w;
        (*barys)[std::size_t(pix) * 3 + 1] = b[1] * w;
        (*barys)[std::size_t(pix) * 3 + 2] = b[2] * w;
    }
}

// camera_utils.get_mv_matrix (float64, then float32) and the orthographic projection.
std::array<float, 16> mv_matrix(float elev_deg, float azim_deg, double dist) {
    const double elev = -double(elev_deg), azim = double(azim_deg) + 90;
    const double er = elev * kPi / 180.0, ar = azim * kPi / 180.0;
    const double cp[3] = {dist * std::cos(er) * std::cos(ar), dist * std::cos(er) * std::sin(ar), dist * std::sin(er)};
    double look[3] = {-cp[0], -cp[1], -cp[2]};
    double n = std::sqrt(look[0] * look[0] + look[1] * look[1] + look[2] * look[2]);
    for (double& v : look) v /= n;
    const double up0[3] = {0, 0, 1};
    double right[3] = {look[1] * up0[2] - look[2] * up0[1], look[2] * up0[0] - look[0] * up0[2], look[0] * up0[1] - look[1] * up0[0]};
    n = std::sqrt(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]);
    for (double& v : right) v /= n;
    double up[3] = {right[1] * look[2] - right[2] * look[1], right[2] * look[0] - right[0] * look[2], right[0] * look[1] - right[1] * look[0]};
    n = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
    for (double& v : up) v /= n;
    // c2w rotation columns: right, up, -look; w2c = R^T, t = -R^T cp
    const double R[3][3] = {{right[0], up[0], -look[0]}, {right[1], up[1], -look[1]}, {right[2], up[2], -look[2]}};
    std::array<float, 16> m{};
    for (int r = 0; r < 3; ++r) {
        double t = 0;
        for (int c = 0; c < 3; ++c) {
            m[r * 4 + c] = float(R[c][r]);
            t += R[c][r] * cp[c];
        }
        m[r * 4 + 3] = float(-t);
    }
    m[15] = 1.f;
    return m;
}

std::array<float, 16> ortho_matrix(double s) {
    const double l = -s * 0.5, r = s * 0.5, b = -s * 0.5, t = s * 0.5, nr = 0.1, fr = 100;
    std::array<float, 16> m{};
    m[0] = float(2 / (r - l));
    m[5] = float(2 / (t - b));
    m[10] = float(-2 / (fr - nr));
    m[3] = float(-(r + l) / (r - l));
    m[7] = float(-(t + b) / (t - b));
    m[11] = float(-(fr + nr) / (fr - nr));
    m[15] = 1.f;
    return m;
}

// row vector p (4) times M^T, F32 result of an F64 dot product
inline void xform(const std::array<float, 16>& M, const float* p, float* o) {
    for (int r = 0; r < 4; ++r)
        o[r] = float(double(p[0]) * M[r * 4] + double(p[1]) * M[r * 4 + 1] + double(p[2]) * M[r * 4 + 2] + double(p[3]) * M[r * 4 + 3]);
}

void normalize3(float* v) {
    const float n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    const float d = std::max(n, 1e-12f);
    v[0] /= d;
    v[1] /= d;
    v[2] /= d;
}

void face_normals(const std::vector<float>& vtx, const std::vector<std::int32_t>& F, std::vector<float>* out) {
    const std::size_t nf = F.size() / 3;
    out->resize(nf * 3);
    for (std::size_t f = 0; f < nf; ++f) {
        const float* a = &vtx[std::size_t(F[f * 3]) * 3];
        const float* b = &vtx[std::size_t(F[f * 3 + 1]) * 3];
        const float* c = &vtx[std::size_t(F[f * 3 + 2]) * 3];
        const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        float n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        normalize3(n);
        std::memcpy(&(*out)[f * 3], n, 12);
    }
}

}  // namespace

// ---- UV unwrap --------------------------------------------------------------------------------------
bool unwrap_uv(const std::vector<float>& pos, const std::vector<std::int32_t>& faces, PaintMesh* out, std::string* error) {
    xatlas::Atlas* atlas = xatlas::Create();
    xatlas::MeshDecl decl;
    decl.vertexCount = std::uint32_t(pos.size() / 3);
    decl.vertexPositionData = pos.data();
    decl.vertexPositionStride = sizeof(float) * 3;
    decl.indexCount = std::uint32_t(faces.size());
    decl.indexData = faces.data();
    decl.indexFormat = xatlas::IndexFormat::UInt32;
    const xatlas::AddMeshError e = xatlas::AddMesh(atlas, decl, 1);
    if (e != xatlas::AddMeshError::Success) {
        if (error) *error = std::string("xatlas: ") + xatlas::StringForEnum(e);
        xatlas::Destroy(atlas);
        return false;
    }
    xatlas::Generate(atlas, xatlas::ChartOptions(), xatlas::PackOptions());
    if (atlas->meshCount != 1 || atlas->width == 0 || atlas->height == 0) {
        if (error) *error = "xatlas produced no atlas";
        xatlas::Destroy(atlas);
        return false;
    }
    const xatlas::Mesh& m = atlas->meshes[0];
    if (m.indexCount != faces.size()) {
        if (error) *error = "xatlas changed the triangle count";
        xatlas::Destroy(atlas);
        return false;
    }
    out->pos.resize(std::size_t(m.vertexCount) * 3);
    out->uv.resize(std::size_t(m.vertexCount) * 2);
    out->xref.resize(m.vertexCount);
    for (std::uint32_t i = 0; i < m.vertexCount; ++i) {
        const xatlas::Vertex& v = m.vertexArray[i];
        out->xref[i] = std::int32_t(v.xref);
        std::memcpy(&out->pos[std::size_t(i) * 3], &pos[std::size_t(v.xref) * 3], 12);
        out->uv[std::size_t(i) * 2] = v.uv[0] / float(atlas->width);
        out->uv[std::size_t(i) * 2 + 1] = v.uv[1] / float(atlas->height);
    }
    out->faces.assign(m.indexArray, m.indexArray + m.indexCount);
    xatlas::Destroy(atlas);
    return true;
}

// ---- Renderer ---------------------------------------------------------------------------------------
Renderer::Renderer(const PaintMesh& mesh, int render_size, int texture_size) : m_(mesh), R_(render_size), T_(texture_size) {
    const std::size_t V = mesh.pos.size() / 3;
    vtx_.resize(V * 3);
    float mx[3] = {-INFINITY, -INFINITY, -INFINITY}, mn[3] = {INFINITY, INFINITY, INFINITY};
    for (std::size_t i = 0; i < V; ++i) {
        const float x = mesh.pos[i * 3], y = mesh.pos[i * 3 + 1], z = mesh.pos[i * 3 + 2];
        const float p[3] = {-x, z, -y};
        for (int k = 0; k < 3; ++k) {
            vtx_[i * 3 + k] = p[k];
            mx[k] = std::max(mx[k], p[k]);
            mn[k] = std::min(mn[k], p[k]);
        }
    }
    float center[3];
    for (int k = 0; k < 3; ++k) center[k] = (mx[k] + mn[k]) / 2;
    float scale = 0;
    for (std::size_t i = 0; i < V; ++i) {
        const float d0 = vtx_[i * 3] - center[0], d1 = vtx_[i * 3 + 1] - center[1], d2 = vtx_[i * 3 + 2] - center[2];
        scale = std::max(scale, std::sqrt(d0 * d0 + d1 * d1 + d2 * d2));
    }
    scale *= 2.0f;
    const float factor = float(1.15 / double(scale));
    for (std::size_t i = 0; i < V; ++i)
        for (int k = 0; k < 3; ++k) vtx_[i * 3 + k] = (vtx_[i * 3 + k] - center[k]) * factor;
    face_normals(vtx_, mesh.faces, &fnormal_);
    // extract_textiles: rasterise the UV layout (v flipped) at the texture size
    std::vector<float> clip(V * 4);
    for (std::size_t i = 0; i < V; ++i) {
        clip[i * 4] = mesh.uv[i * 2] * 2 - 1;
        clip[i * 4 + 1] = (1.0f - mesh.uv[i * 2 + 1]) * 2 - 1;
        clip[i * 4 + 2] = 0.f * 2 - 1;   // vtx_uv.view(1, vnum, 4) * 2 - 1: z 0 -> -1, w 1 -> 1
        clip[i * 4 + 3] = 1.f * 2 - 1;
    }
    std::vector<std::int32_t> fi;
    std::vector<float> b;
    rasterize(clip, mesh.faces.data(), int(mesh.faces.size() / 3), T_, T_, &fi, &b);
    for (std::size_t p = 0; p < fi.size(); ++p) {
        if (fi[p] <= 0) continue;
        tex_grid_.push_back(std::int32_t(p));
        const std::int32_t f = fi[p] - 1;
        tex_face_.push_back(f);
        float o[3];
        for (int k = 0; k < 3; ++k) {
            const float r0 = b[p * 3] * vtx_[std::size_t(mesh.faces[f * 3]) * 3 + k];
            const float r1 = b[p * 3 + 1] * vtx_[std::size_t(mesh.faces[f * 3 + 1]) * 3 + k];
            const float r2 = b[p * 3 + 2] * vtx_[std::size_t(mesh.faces[f * 3 + 2]) * 3 + k];
            o[k] = (r0 + r1) + r2;
        }
        tex_pos_.insert(tex_pos_.end(), o, o + 3);
    }
}

Renderer::Raster Renderer::rasterize_view(const View& v, int res, std::vector<float>* pos_camera) const {
    const auto mv = mv_matrix(v.elev, v.azim, 1.45);
    const auto pj = ortho_matrix(1.2);
    const std::size_t V = vtx_.size() / 3;
    std::vector<float> clip(V * 4);
    if (pos_camera) pos_camera->resize(V * 4);
    for (std::size_t i = 0; i < V; ++i) {
        const float p[4] = {vtx_[i * 3], vtx_[i * 3 + 1], vtx_[i * 3 + 2], 1.f};
        float cam[4];
        xform(mv, p, cam);
        xform(pj, cam, &clip[i * 4]);
        if (pos_camera) std::memcpy(&(*pos_camera)[i * 4], cam, 16);
    }
    Raster r;
    rasterize(clip, m_.faces.data(), int(m_.faces.size() / 3), res, res, &r.face, &r.bary);
    return r;
}

Image8 Renderer::normal_map(const View& v, int res) const {
    const Raster r = rasterize_view(v, res, nullptr);
    Image8 im{res, res, 3, std::vector<std::uint8_t>(std::size_t(res) * res * 3)};
    for (std::size_t p = 0; p < r.face.size(); ++p)
        for (int k = 0; k < 3; ++k) {
            float val = 1.f;
            if (r.face[p] > 0) val = fnormal_[std::size_t(r.face[p] - 1) * 3 + k];
            const float rgb = (val + 1) * 0.5f;
            im.px[p * 3 + k] = std::uint8_t(rgb * 255.f);
        }
    return im;
}

Image8 Renderer::position_map(const View& v, int res) const {
    const Raster r = rasterize_view(v, res, nullptr);
    Image8 im{res, res, 3, std::vector<std::uint8_t>(std::size_t(res) * res * 3)};
    for (std::size_t p = 0; p < r.face.size(); ++p) {
        if (r.face[p] <= 0) {
            for (int k = 0; k < 3; ++k) im.px[p * 3 + k] = 255;
            continue;
        }
        const std::int32_t f = r.face[p] - 1;
        for (int k = 0; k < 3; ++k) {
            float t[3];
            for (int j = 0; j < 3; ++j) t[j] = 0.5f - vtx_[std::size_t(m_.faces[f * 3 + j]) * 3 + k] / scale_factor_;
            const float val = (r.bary[p * 3] * t[0] + r.bary[p * 3 + 1] * t[1]) + r.bary[p * 3 + 2] * t[2];
            im.px[p * 3 + k] = std::uint8_t(std::max(0.f, val * 255.f));
        }
    }
    return im;
}

std::vector<View> Renderer::select_views(int max_views) const {
    std::vector<View> cand = {{0, 0, 1}, {0, 90, 0.1f}, {0, 180, 0.5f}, {0, 270, 0.1f}, {90, 0, 0.05f}, {-90, 180, 0.05f}};
    for (int az = 0; az < 360; az += 30) {
        cand.push_back({20, float(az), 0.01f});
        cand.push_back({-20, float(az), 0.01f});
    }
    std::vector<View> sel(cand.begin(), cand.begin() + 6);
    if (max_views <= 6) return sel;
    // face area ratios
    const std::size_t nf = m_.faces.size() / 3;
    std::vector<double> area(nf + 1, 0.0);
    double total = 0;
    for (std::size_t f = 0; f < nf; ++f) {
        const float* a = &vtx_[std::size_t(m_.faces[f * 3]) * 3];
        const float* b = &vtx_[std::size_t(m_.faces[f * 3 + 1]) * 3];
        const float* c = &vtx_[std::size_t(m_.faces[f * 3 + 2]) * 3];
        const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const float n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        area[f + 1] = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) * 0.5f;
        total += area[f + 1];
    }
    std::vector<std::vector<std::int32_t>> seen(cand.size());
    for (std::size_t i = 0; i < cand.size(); ++i) {
        const Raster r = rasterize_view(cand[i], 1024, nullptr);
        std::set<std::int32_t> s(r.face.begin(), r.face.end());
        seen[i].assign(s.begin(), s.end());
    }
    std::vector<char> used(nf + 1, 0), is_sel(cand.size(), 0);
    for (int i = 0; i < 6; ++i) {
        is_sel[i] = 1;
        for (auto f : seen[i]) used[f] = 1;
    }
    for (int it = 0; it < max_views - 6; ++it) {
        double best = 0;
        int bi = -1;
        for (std::size_t i = 0; i < cand.size(); ++i) {
            if (is_sel[i]) continue;
            double inc = 0;
            for (auto f : seen[i])
                if (!used[f]) inc += area[f] / total;
            if (inc > best) {
                best = inc;
                bi = int(i);
            }
        }
        if (best > 0.01 && bi >= 0) {
            is_sel[bi] = 1;
            sel.push_back(cand[bi]);
            for (auto f : seen[bi]) used[f] = 1;
        } else {
            break;
        }
    }
    return sel;
}

void Renderer::back_project(const std::vector<float>& image, int res, const View& v, std::vector<float>* texture,
                            std::vector<float>* cos_out) const {
    std::vector<float> cam;
    const Raster r = rasterize_view(v, res, &cam);
    const std::size_t P = std::size_t(res) * res;
    // camera-space face normals and depth
    const std::size_t V = vtx_.size() / 3, nf = m_.faces.size() / 3;
    std::vector<float> pc(V * 3);
    for (std::size_t i = 0; i < V; ++i)
        for (int k = 0; k < 3; ++k) pc[i * 3 + k] = cam[i * 4 + k] / cam[i * 4 + 3];
    std::vector<float> fn;
    face_normals(pc, m_.faces, &fn);
    std::vector<float> depth(P, 0.f), cosv(P, 0.f);
    std::vector<std::uint8_t> visible(P, 0);
    float dmax = -INFINITY, dmin = INFINITY;
    for (std::size_t p = 0; p < P; ++p) {
        const std::int32_t fi = r.face[p];
        // interpolate with face index (f - 1 + (f == 0)) like custom_rasterizer.interpolate
        const std::int32_t f = fi - 1 + (fi == 0);
        const float d = (r.bary[p * 3] * pc[std::size_t(m_.faces[f * 3]) * 3 + 2] + r.bary[p * 3 + 1] * pc[std::size_t(m_.faces[f * 3 + 1]) * 3 + 2]) +
                        r.bary[p * 3 + 2] * pc[std::size_t(m_.faces[f * 3 + 2]) * 3 + 2];
        depth[p] = d;
        if (fi > 0) {
            visible[p] = 1;
            dmax = std::max(dmax, d);
            dmin = std::min(dmin, d);
            const float* n = &fn[std::size_t(fi - 1) * 3];
            const float w2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            cosv[p] = -n[2] / std::sqrt(std::max(w2, 1e-16f));
        }
    }
    (void)nf;
    // depth edges
    std::vector<std::uint8_t> d8(P, 0);
    for (std::size_t p = 0; p < P; ++p) {
        const float dn = (depth[p] - dmin) / (dmax - dmin);
        const float di = dn * float(visible[p]);
        d8[p] = std::uint8_t(std::max(0.f, di * 255.f));
    }
    const std::vector<std::uint8_t> sketch = canny(d8, res, res, 30, 80);
    const float cos_thres = float(std::cos(75.0 / 180.0 * kPi));
    for (std::size_t p = 0; p < P; ++p)
        if (cosv[p] < cos_thres) cosv[p] = 0;
    // erode the visible mask and dilate the edges with a (2k + 1)^2 box (zero padding)
    const int k = unreliable_;
    std::vector<std::uint8_t> mask(P, 0);
    if (k > 0) {
        auto box_any = [&](const std::vector<std::uint8_t>& src, std::vector<std::uint8_t>& dst) {
            // separable "any non-zero in the window"
            std::vector<std::uint8_t> tmp(P, 0);
            dst.assign(P, 0);
            for (int y = 0; y < res; ++y) {
                int cnt = 0;
                for (int x = -k; x < res + k; ++x) {
                    if (x + k < res && x + k >= 0) cnt += src[std::size_t(y) * res + x + k] != 0;
                    if (x - k - 1 >= 0 && x - k - 1 < res) cnt -= src[std::size_t(y) * res + x - k - 1] != 0;
                    if (x >= 0 && x < res) tmp[std::size_t(y) * res + x] = cnt > 0;
                }
            }
            for (int x = 0; x < res; ++x) {
                int cnt = 0;
                for (int y = -k; y < res + k; ++y) {
                    if (y + k < res && y + k >= 0) cnt += tmp[std::size_t(y + k) * res + x];
                    if (y - k - 1 >= 0 && y - k - 1 < res) cnt -= tmp[std::size_t(y - k - 1) * res + x];
                    if (y >= 0 && y < res) dst[std::size_t(y) * res + x] = cnt > 0;
                }
            }
        };
        std::vector<std::uint8_t> inv(P), bg, edge;
        for (std::size_t p = 0; p < P; ++p) inv[p] = !visible[p];
        box_any(inv, bg);
        box_any(sketch, edge);
        for (std::size_t p = 0; p < P; ++p) mask[p] = !bg[p] && !edge[p];
    } else {
        for (std::size_t p = 0; p < P; ++p) mask[p] = visible[p];
    }
    for (std::size_t p = 0; p < P; ++p)
        if (!mask[p]) cosv[p] = 0;
    // back_sample over the texels
    const auto mv = mv_matrix(v.elev, v.azim, 1.45);
    const auto pj = ortho_matrix(1.2);
    const std::size_t T2 = std::size_t(T_) * T_;
    texture->assign(T2 * 3, 0.f);
    cos_out->assign(T2, 0.f);
    const std::size_t N = tex_grid_.size();
#pragma omp parallel for schedule(static)
    for (long long ti = 0; ti < (long long)N; ++ti) {
        const float p4[4] = {tex_pos_[ti * 3], tex_pos_[ti * 3 + 1], tex_pos_[ti * 3 + 2], 1.f};
        float c4[4];
        xform(mv, p4, c4);
        const float vx = c4[0] * pj[0], vy = c4[1] * pj[5], vz = c4[2];
        const bool inner = vx <= 1.0f && vx >= -1.0f && vy <= 1.0f && vy >= -1.0f;
        if (!inner) continue;
        const int ix = std::min(std::max(int((std::min(std::max(vx, -1.f), 1.f) * 0.5f + 0.5f) * float(res)), 0), res - 1);
        const int iy = std::min(std::max(int((std::min(std::max(vy, -1.f), 1.f) * 0.5f + 0.5f) * float(res)), 0), res - 1);
        const std::size_t idx = std::size_t(iy) * res + ix;
        const float sz = depth[idx];
        const float sm = float(mask[idx]), sw = cosv[idx];
        if (!(std::fabs(vz - sz) < 3e-3f && sm * sw > 0)) continue;
        const float wx = (vx * 0.5f + 0.5f) * float(res) - float(ix);
        const float wy = (vy * 0.5f + 0.5f) * float(res) - float(iy);
        const int ixr = std::min(ix + 1, res - 1), iyr = std::min(iy + 1, res - 1);
        const std::size_t i_lr = std::size_t(iy) * res + ixr, i_rl = std::size_t(iyr) * res + ix, i_rr = std::size_t(iyr) * res + ixr;
        const std::size_t t = std::size_t(tex_grid_[ti]);
        for (int c = 0; c < 3; ++c) {
            const float a = image[idx * 3 + c], b = image[i_lr * 3 + c], d = image[i_rl * 3 + c], e = image[i_rr * 3 + c];
            (*texture)[t * 3 + c] = (a * (1 - wx) + b * wx) * (1 - wy) + (d * (1 - wx) + e * wx) * wy;
        }
        (*cos_out)[t] = sw;
    }
}

void Renderer::bake(const std::vector<std::vector<float>>& views, int res, const std::vector<View>& cams,
                    std::vector<float>* texture, std::vector<std::uint8_t>* mask) const {
    const std::size_t T2 = std::size_t(T_) * T_;
    std::vector<float> merge(T2 * 3, 0.f), trust(T2, 0.f), tex, cosm;
    for (std::size_t i = 0; i < views.size(); ++i) {
        back_project(views[i], res, cams[i], &tex, &cosm);
        // weight * cos^bake_exp (4)
        long long view_sum = 0, painted = 0;
        for (std::size_t p = 0; p < T2; ++p) {
            const float c = cosm[p];
            cosm[p] = cams[i].weight * (c * c * c * c);
            if (cosm[p] > 0) {
                ++view_sum;
                painted += trust[p] > 0;
            }
        }
        if (view_sum > 0 && double(painted) / double(view_sum) > 0.99) continue;
        for (std::size_t p = 0; p < T2; ++p) {
            if (cosm[p] == 0) continue;
            for (int c = 0; c < 3; ++c) merge[p * 3 + c] += tex[p * 3 + c] * cosm[p];
            trust[p] += cosm[p];
        }
    }
    texture->assign(T2 * 3, 0.f);
    mask->assign(T2, 0);
    for (std::size_t p = 0; p < T2; ++p) {
        const float d = std::max(trust[p], 1e-8f);
        for (int c = 0; c < 3; ++c) (*texture)[p * 3 + c] = merge[p * 3 + c] / d;
        (*mask)[p] = trust[p] > 1e-8f ? 255 : 0;
    }
}

// mesh_inpaint_processor.cpp meshVerticeInpaint_smooth (positions: the render frame, same distances)
std::vector<std::uint8_t> Renderer::inpaint(const std::vector<float>& texture, const std::vector<std::uint8_t>& mask_in,
                                            std::vector<float>* vertex_inpainted, std::vector<std::uint8_t>* vertex_mask) const {
    const int H = T_, W = T_, C = 3;
    const std::size_t V = vtx_.size() / 3, nf = m_.faces.size() / 3;
    auto uvc = [&](std::int32_t vi) {
        const int uv_v = int(std::round(m_.uv[std::size_t(vi) * 2] * (W - 1)));
        const int uv_u = int(std::round((1.0 - (1.0f - (1.0f - m_.uv[std::size_t(vi) * 2 + 1]))) * (H - 1)));
        return std::pair<int, int>(uv_u, uv_v);
    };
    std::vector<float> vtx_mask(V, 0.f);
    std::vector<float> vtx_color(V * C, 0.f);
    std::vector<std::int32_t> uncolored;
    for (std::size_t i = 0; i < nf; ++i)
        for (int k = 0; k < 3; ++k) {
            const std::int32_t vi = m_.faces[i * 3 + k];
            const auto [u, vv] = uvc(vi);
            const std::size_t px = std::size_t(u) * W + vv;
            if (mask_in[px] > 0) {
                vtx_mask[vi] = 1.f;
                for (int c = 0; c < C; ++c) vtx_color[std::size_t(vi) * C + c] = texture[px * C + c];
            } else {
                uncolored.push_back(vi);
            }
        }
    std::vector<std::vector<std::int32_t>> G(V);
    for (std::size_t i = 0; i < nf; ++i)
        for (int k = 0; k < 3; ++k) G[m_.faces[i * 3 + k]].push_back(m_.faces[i * 3 + (k + 1) % 3]);
    // getMesh() positions (normalised, axes swapped back) have the same distances as vtx_
    auto dist_w = [&](std::int32_t a, std::int32_t b) {
        const float* p = &vtx_[std::size_t(a) * 3];
        const float* q = &vtx_[std::size_t(b) * 3];
        const double d = std::max(std::sqrt(std::pow(p[0] - q[0], 2) + std::pow(p[1] - q[1], 2) + std::pow(p[2] - q[2], 2)), 1E-4);
        const float w = float(1.0f / d);
        return w * w;
    };
    int smooth_count = 2, last_uncolored = 0;
    while (smooth_count > 0) {
        int unc = 0;
        for (std::int32_t vi : uncolored) {
            float sum[3] = {0, 0, 0}, tw = 0;
            for (std::int32_t ci : G[vi])
                if (vtx_mask[ci] > 0) {
                    const float w = dist_w(vi, ci);
                    for (int c = 0; c < C; ++c) sum[c] += vtx_color[std::size_t(ci) * C + c] * w;
                    tw += w;
                }
            if (tw > 0.0f) {
                for (int c = 0; c < C; ++c) vtx_color[std::size_t(vi) * C + c] = sum[c] / tw;
                vtx_mask[vi] = 1.0f;
            } else {
                ++unc;
            }
        }
        if (last_uncolored == unc) --smooth_count;
        else ++smooth_count;
        last_uncolored = unc;
    }
    std::vector<float> tex = texture;
    std::vector<std::uint8_t> mask = mask_in;
    for (std::size_t i = 0; i < nf; ++i)
        for (int k = 0; k < 3; ++k) {
            const std::int32_t vi = m_.faces[i * 3 + k];
            if (vtx_mask[vi] == 1.0f) {
                const auto [u, vv] = uvc(vi);
                const std::size_t px = std::size_t(u) * W + vv;
                for (int c = 0; c < C; ++c) tex[px * C + c] = vtx_color[std::size_t(vi) * C + c];
                mask[px] = 255;
            }
        }
    if (vertex_inpainted) *vertex_inpainted = tex;
    if (vertex_mask) *vertex_mask = mask;
    // cv2.inpaint((tex * 255).astype(uint8), 255 - mask, 3, INPAINT_NS)
    std::vector<std::uint8_t> rgb(tex.size()), inv(mask.size());
    for (std::size_t i = 0; i < tex.size(); ++i) rgb[i] = std::uint8_t(std::min(255.f, std::max(0.f, tex[i] * 255.f)));
    for (std::size_t i = 0; i < mask.size(); ++i) inv[i] = std::uint8_t(255 - mask[i]);
    inpaint_ns(rgb, inv, W, H, 3);
    return rgb;
}


// Mesh-aware fill of the triangle texels no view covered (see paint_cpu.hpp). The original's
// meshVerticeInpaint writes one texel per vertex only, so the interior of every unseen triangle is
// left to cv2.inpaint in UV space, which pulls colours across the gutter from unrelated charts
// (grey patches under the arms, light specks in small hair charts).
std::vector<std::uint8_t> Renderer::inpaint_mesh(const std::vector<float>& texture, const std::vector<std::uint8_t>& mask_in,
                                                 std::size_t* filled) const {
    const std::size_t T2 = std::size_t(T_) * T_;
    const int C = int(texture.size() / T2);
    if (C != 3 || texture.size() != T2 * 3 || mask_in.size() != T2) throw std::runtime_error("inpaint_mesh: [T, T, 3] texture expected");
    const std::size_t V = m_.pos.size() / 3, nf = m_.faces.size() / 3, N = tex_grid_.size();
    if (filled) *filled = 0;
    // welded vertex ids: equal input positions (seam copies share the bits, see unwrap_uv)
    std::vector<std::int32_t> weld(V);
    std::size_t W = 0;
    {
        std::vector<std::int32_t> order(V);
        std::iota(order.begin(), order.end(), 0);
        auto key = [&](std::int32_t i) {
            std::array<std::uint32_t, 3> k{};
            std::memcpy(k.data(), &m_.pos[std::size_t(i) * 3], 12);
            return k;
        };
        std::sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
            const auto ka = key(a), kb = key(b);
            return ka != kb ? ka < kb : a < b;
        });
        for (std::size_t j = 0; j < V; ++j) {
            if (j > 0 && key(order[j]) != key(order[j - 1])) ++W;
            weld[order[j]] = std::int32_t(W);
        }
        if (V > 0) ++W;
    }
    // barycentrics of a texel from its 3D position on its face
    auto texel_bary = [&](std::size_t i, float* b) {
        const std::int32_t f = tex_face_[i];
        const float* a = &vtx_[std::size_t(m_.faces[f * 3]) * 3];
        const float* p1 = &vtx_[std::size_t(m_.faces[f * 3 + 1]) * 3];
        const float* p2 = &vtx_[std::size_t(m_.faces[f * 3 + 2]) * 3];
        const float* p = &tex_pos_[i * 3];
        double v0[3], v1[3], v2[3];
        for (int k = 0; k < 3; ++k) {
            v0[k] = double(p1[k]) - a[k];
            v1[k] = double(p2[k]) - a[k];
            v2[k] = double(p[k]) - a[k];
        }
        const double d00 = v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2], d01 = v0[0] * v1[0] + v0[1] * v1[1] + v0[2] * v1[2];
        const double d11 = v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2], d20 = v2[0] * v0[0] + v2[1] * v0[1] + v2[2] * v0[2];
        const double d21 = v2[0] * v1[0] + v2[1] * v1[1] + v2[2] * v1[2], den = d00 * d11 - d01 * d01;
        if (!(std::fabs(den) > 1e-30)) {
            b[0] = b[1] = b[2] = 1.f / 3.f;
            return;
        }
        double bb = (d11 * d20 - d01 * d21) / den, bc = (d00 * d21 - d01 * d20) / den;
        bb = std::clamp(bb, 0.0, 1.0);
        bc = std::clamp(bc, 0.0, 1.0 - bb);
        b[0] = float(1.0 - bb - bc);
        b[1] = float(bb);
        b[2] = float(bc);
    };
    // seed vertex colours from the covered texels
    std::vector<double> acc(W * C, 0.0), wsum(W, 0.0), mean(C, 0.0);
    std::size_t covered = 0, uncovered = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const std::size_t t = std::size_t(tex_grid_[i]);
        if (mask_in[t] == 0) {
            ++uncovered;
            continue;
        }
        ++covered;
        float b[3];
        texel_bary(i, b);
        const std::int32_t f = tex_face_[i];
        for (int k = 0; k < 3; ++k) {
            const std::size_t w = std::size_t(weld[m_.faces[f * 3 + k]]);
            for (int c = 0; c < C; ++c) acc[w * C + c] += double(b[k]) * texture[t * C + c];
            wsum[w] += b[k];
        }
        for (int c = 0; c < C; ++c) mean[c] += texture[t * C + c];
    }
    std::vector<float> tex = texture;
    std::vector<std::uint8_t> mask = mask_in;
    if (covered > 0 && uncovered > 0) {
        for (int c = 0; c < C; ++c) mean[c] /= double(covered);
        std::vector<float> vcol(W * C, 0.f), vpos(W * 3, 0.f);
        std::vector<char> known(W, 0);
        for (std::size_t v = 0; v < V; ++v)
            for (int k = 0; k < 3; ++k) vpos[std::size_t(weld[v]) * 3 + k] = vtx_[v * 3 + k];
        for (std::size_t w = 0; w < W; ++w)
            if (wsum[w] > 1e-6) {
                known[w] = 1;
                for (int c = 0; c < C; ++c) vcol[w * C + c] = float(acc[w * C + c] / wsum[w]);
            }
        // welded edge graph (sorted, unique neighbours)
        std::vector<std::vector<std::int32_t>> G(W);
        for (std::size_t f = 0; f < nf; ++f)
            for (int k = 0; k < 3; ++k) {
                const std::int32_t a = weld[m_.faces[f * 3 + k]], b = weld[m_.faces[f * 3 + (k + 1) % 3]];
                if (a == b) continue;
                G[a].push_back(b);
                G[b].push_back(a);
            }
        for (auto& g : G) {
            std::sort(g.begin(), g.end());
            g.erase(std::unique(g.begin(), g.end()), g.end());
        }
        // ring by ring: a vertex takes the inverse squared distance mean of its known neighbours
        // of the previous rings (order independent)
        std::vector<std::int32_t> front;
        for (std::size_t w = 0; w < W; ++w)
            if (!known[w])
                for (std::int32_t n : G[w])
                    if (known[n]) {
                        front.push_back(std::int32_t(w));
                        break;
                    }
        std::vector<char> queued(W, 0);
        while (!front.empty()) {
            std::vector<float> nc(front.size() * C, 0.f);
            for (std::size_t j = 0; j < front.size(); ++j) {
                const std::int32_t w = front[j];
                double s[3] = {0, 0, 0}, tw = 0;
                for (std::int32_t n : G[w]) {
                    if (!known[n]) continue;
                    double d2 = 0;
                    for (int k = 0; k < 3; ++k) {
                        const double d = double(vpos[std::size_t(w) * 3 + k]) - vpos[std::size_t(n) * 3 + k];
                        d2 += d * d;
                    }
                    const double wt = 1.0 / std::max(d2, 1e-8);
                    for (int c = 0; c < 3; ++c) s[c] += wt * vcol[std::size_t(n) * C + c];
                    tw += wt;
                }
                for (int c = 0; c < 3; ++c) nc[j * C + c] = float(s[c] / tw);
            }
            std::vector<std::int32_t> next;
            for (std::size_t j = 0; j < front.size(); ++j) {
                const std::int32_t w = front[j];
                known[w] = 1;
                for (int c = 0; c < C; ++c) vcol[std::size_t(w) * C + c] = nc[j * C + c];
            }
            for (std::int32_t w : front)
                for (std::int32_t n : G[w])
                    if (!known[n] && !queued[n]) {
                        queued[n] = 1;
                        next.push_back(n);
                    }
            for (std::int32_t n : next) queued[n] = 0;
            front.swap(next);
        }
        for (std::size_t w = 0; w < W; ++w)
            if (!known[w])
                for (int c = 0; c < C; ++c) vcol[w * C + c] = float(mean[c]);
        // interpolate into the uncovered triangle texels
        std::size_t nfill = 0;
        for (std::size_t i = 0; i < N; ++i) {
            const std::size_t t = std::size_t(tex_grid_[i]);
            if (mask_in[t] != 0) continue;
            float b[3];
            texel_bary(i, b);
            const std::int32_t f = tex_face_[i];
            for (int c = 0; c < C; ++c) {
                float v = 0;
                for (int k = 0; k < 3; ++k) v += b[k] * vcol[std::size_t(weld[m_.faces[f * 3 + k]]) * C + c];
                tex[t * C + c] = v;
            }
            mask[t] = 255;
            ++nfill;
        }
        if (filled) *filled = nfill;
    }
    // the gutter between the charts: cv2.inpaint((tex * 255).astype(uint8), 255 - mask, 3, INPAINT_NS)
    std::vector<std::uint8_t> rgb(tex.size()), inv(mask.size());
    for (std::size_t i = 0; i < tex.size(); ++i) rgb[i] = std::uint8_t(std::min(255.f, std::max(0.f, tex[i] * 255.f)));
    for (std::size_t i = 0; i < mask.size(); ++i) inv[i] = std::uint8_t(255 - mask[i]);
    inpaint_ns(rgb, inv, T_, T_, 3);
    return rgb;
}

}  // namespace gufo::hy3dpaint
