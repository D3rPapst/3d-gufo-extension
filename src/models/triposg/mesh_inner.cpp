// Removes parts enclosed by the largest part (see mesh_inner.hpp).
// AI-assisted (Claude Code), 2026-12-22.
#include "mesh_inner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "src/models/triposg/mesh_decimate.hpp"

namespace gufo::triposg {
namespace {

// Triangles of one part binned on the plane orthogonal to `axis` (2D grid, CSR lists) for ray
// parity along +axis.
class AxisRays {
public:
    AxisRays(const Mesh& m, const std::vector<std::uint32_t>& faces, int axis) : m_(m), a_(axis) {
        u_ = (axis + 1) % 3;
        v_ = (axis + 2) % 3;
        lo_[0] = lo_[1] = 1e30f;
        float hi[2] = {-1e30f, -1e30f};
        for (std::uint32_t f : faces)
            for (int k = 0; k < 3; ++k) {
                const float p[2] = {c(m.faces[f][static_cast<std::size_t>(k)], u_), c(m.faces[f][static_cast<std::size_t>(k)], v_)};
                for (int d = 0; d < 2; ++d) { lo_[d] = std::min(lo_[d], p[d]); hi[d] = std::max(hi[d], p[d]); }
            }
        n_ = static_cast<int>(std::clamp(std::sqrt(static_cast<double>(faces.size()) / 2.0), 16.0, 2048.0));
        for (int d = 0; d < 2; ++d) cell_[d] = std::max(1e-9f, (hi[d] - lo_[d]) / static_cast<float>(n_));
        start_.assign(static_cast<std::size_t>(n_) * n_ + 1, 0);
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<std::uint32_t> fill;
            if (pass == 1) {
                std::partial_sum(start_.begin(), start_.end(), start_.begin());
                list_.resize(start_.back());
                fill.assign(start_.begin(), start_.end() - 1);
            }
            for (std::uint32_t f : faces) {
                int b[2][2];
                bbox(f, b);
                for (int i = b[0][0]; i <= b[0][1]; ++i)
                    for (int j = b[1][0]; j <= b[1][1]; ++j) {
                        const std::size_t bin = static_cast<std::size_t>(i) * n_ + static_cast<std::size_t>(j);
                        if (pass == 0) ++start_[bin + 1];
                        else list_[fill[bin]++] = f;
                    }
            }
        }
    }
    // 1 inside (odd crossings beyond p along +axis), 0 outside.
    int inside(const MeshVertex& p) const {
        const float pu = c3(p, u_), pv = c3(p, v_), pa = c3(p, a_);
        const int i = static_cast<int>(std::floor((pu - lo_[0]) / cell_[0])), j = static_cast<int>(std::floor((pv - lo_[1]) / cell_[1]));
        if (i < 0 || j < 0 || i >= n_ || j >= n_) return 0;
        const std::size_t bin = static_cast<std::size_t>(i) * n_ + static_cast<std::size_t>(j);
        int crossings = 0;
        for (std::size_t k = start_[bin]; k < start_[bin + 1]; ++k) {
            const auto& f = m_.faces[list_[k]];
            const double x0 = c(f[0], u_), y0 = c(f[0], v_), x1 = c(f[1], u_), y1 = c(f[1], v_), x2 = c(f[2], u_), y2 = c(f[2], v_);
            const double d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
            if (std::fabs(d) < 1e-30) continue;
            const double l0 = ((y1 - y2) * (pu - x2) + (x2 - x1) * (pv - y2)) / d;
            const double l1 = ((y2 - y0) * (pu - x2) + (x0 - x2) * (pv - y2)) / d;
            const double l2 = 1.0 - l0 - l1;
            if (l0 < 0 || l1 < 0 || l2 < 0) continue;
            const double z = l0 * c(f[0], a_) + l1 * c(f[1], a_) + l2 * c(f[2], a_);
            if (z > pa) ++crossings;
        }
        return crossings & 1;
    }

private:
    float c(std::uint32_t vtx, int axis) const { return c3(m_.vertices[vtx], axis); }
    static float c3(const MeshVertex& p, int axis) { return axis == 0 ? p.x : axis == 1 ? p.y : p.z; }
    void bbox(std::uint32_t f, int b[2][2]) const {
        for (int d = 0; d < 2; ++d) {
            const int ax = d == 0 ? u_ : v_;
            float mn = 1e30f, mx = -1e30f;
            for (int k = 0; k < 3; ++k) {
                const float x = c(m_.faces[f][static_cast<std::size_t>(k)], ax);
                mn = std::min(mn, x); mx = std::max(mx, x);
            }
            b[d][0] = std::clamp(static_cast<int>(std::floor((mn - lo_[d]) / cell_[d])), 0, n_ - 1);
            b[d][1] = std::clamp(static_cast<int>(std::floor((mx - lo_[d]) / cell_[d])), 0, n_ - 1);
        }
    }
    const Mesh& m_;
    int a_, u_, v_, n_ = 16;
    float lo_[2], cell_[2];
    std::vector<std::size_t> start_;
    std::vector<std::uint32_t> list_;
};

double tri_area(const Mesh& m, const std::array<std::uint32_t, 3>& f) {
    const MeshVertex &a = m.vertices[f[0]], &b = m.vertices[f[1]], &c = m.vertices[f[2]];
    const double ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z, vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
    const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    return 0.5 * std::sqrt(nx * nx + ny * ny + nz * nz);
}

}  // namespace

InnerPartsStats remove_inner_parts(Mesh* mesh, const InnerPartsOptions& o) {
    InnerPartsStats st;
    Mesh& m = *mesh;
    if (m.faces.empty()) return st;
    // Components through shared vertices.
    std::vector<std::uint32_t> parent(m.vertices.size());
    std::iota(parent.begin(), parent.end(), 0u);
    auto find = [&](std::uint32_t v) {
        while (parent[v] != v) v = parent[v] = parent[parent[v]];
        return v;
    };
    for (const auto& f : m.faces)
        for (int k = 1; k < 3; ++k) {
            const std::uint32_t a = find(f[0]), b = find(f[static_cast<std::size_t>(k)]);
            if (a != b) parent[std::max(a, b)] = std::min(a, b);
        }
    std::vector<std::uint32_t> comp_of_root(m.vertices.size(), UINT32_MAX);
    std::vector<std::vector<std::uint32_t>> faces_of;
    std::vector<std::uint32_t> face_comp(m.faces.size());
    for (std::size_t i = 0; i < m.faces.size(); ++i) {
        const std::uint32_t r = find(m.faces[i][0]);
        if (comp_of_root[r] == UINT32_MAX) {
            comp_of_root[r] = static_cast<std::uint32_t>(faces_of.size());
            faces_of.emplace_back();
        }
        face_comp[i] = comp_of_root[r];
        faces_of[comp_of_root[r]].push_back(static_cast<std::uint32_t>(i));
    }
    st.parts = faces_of.size();
    if (faces_of.size() < 2) return st;
    std::size_t largest = 0;
    for (std::size_t c = 1; c < faces_of.size(); ++c)
        if (faces_of[c].size() > faces_of[largest].size()) largest = c;
    const AxisRays rays[3] = {AxisRays(m, faces_of[largest], 0), AxisRays(m, faces_of[largest], 1), AxisRays(m, faces_of[largest], 2)};
    float bmin[3], bmax[3];
    bounding_box(m, bmin, bmax);
    const float jitter = 1e-5f * std::sqrt((bmax[0] - bmin[0]) * (bmax[0] - bmin[0]) + (bmax[1] - bmin[1]) * (bmax[1] - bmin[1]) +
                                           (bmax[2] - bmin[2]) * (bmax[2] - bmin[2]));
    std::vector<std::uint8_t> remove(faces_of.size(), 0);
    for (std::size_t c = 0; c < faces_of.size(); ++c) {
        if (c == largest) continue;
        // Samples: face centroids moved by a tiny irrational offset. Marching-cubes vertices lie on
        // lattice lines, so axis rays from them would run exactly along the edges of the largest
        // part's triangles and count hits twice.
        const auto& fs = faces_of[c];
        const std::size_t n = std::min(fs.size(), o.samples);
        std::size_t in = 0;
        for (std::size_t k = 0; k < n; ++k) {
            const auto& f = m.faces[fs[k * fs.size() / n]];
            const MeshVertex &a = m.vertices[f[0]], &b = m.vertices[f[1]], &d = m.vertices[f[2]];
            const MeshVertex p{(a.x + b.x + d.x) / 3 + jitter * 0.6180340f, (a.y + b.y + d.y) / 3 + jitter * 0.4142136f,
                               (a.z + b.z + d.z) / 3 + jitter * 0.7320508f};
            const int votes = rays[0].inside(p) + rays[1].inside(p) + rays[2].inside(p);
            if (votes >= 2) ++in;
        }
        if (n > 0 && static_cast<double>(in) >= o.inside_share * static_cast<double>(n)) remove[c] = 1;
    }
    double area = 0, removed_area = 0;
    Mesh out;
    std::vector<std::uint32_t> remap(m.vertices.size(), UINT32_MAX);
    for (std::size_t i = 0; i < m.faces.size(); ++i) {
        const double a = tri_area(m, m.faces[i]);
        area += a;
        if (remove[face_comp[i]]) {
            removed_area += a;
            ++st.removed_faces;
            continue;
        }
        std::array<std::uint32_t, 3> f{};
        for (int k = 0; k < 3; ++k) {
            std::uint32_t& r = remap[m.faces[i][static_cast<std::size_t>(k)]];
            if (r == UINT32_MAX) {
                r = static_cast<std::uint32_t>(out.vertices.size());
                out.vertices.push_back(m.vertices[m.faces[i][static_cast<std::size_t>(k)]]);
            }
            f[static_cast<std::size_t>(k)] = r;
        }
        out.faces.push_back(f);
    }
    for (std::uint8_t r : remove) st.removed_parts += r;
    st.removed_area_share = area > 0 ? removed_area / area : 0.0;
    if (st.removed_parts) m = std::move(out);
    return st;
}

SmallPartsStats remove_small_parts(Mesh* mesh, double ratio) {
    SmallPartsStats st;
    const std::size_t nv = mesh->vertices.size();
    if (mesh->faces.empty() || ratio <= 0.0) return st;
    std::vector<std::uint32_t> parent(nv);
    std::iota(parent.begin(), parent.end(), 0u);
    auto find = [&](std::uint32_t a) {
        while (parent[a] != a) a = parent[a] = parent[parent[a]];
        return a;
    };
    for (const auto& f : mesh->faces)
        for (int k = 1; k < 3; ++k) {
            const std::uint32_t a = find(f[0]), b = find(f[static_cast<std::size_t>(k)]);
            if (a != b) parent[std::max(a, b)] = std::min(a, b);
        }
    std::vector<std::size_t> faces_of(nv, 0);
    for (const auto& f : mesh->faces) ++faces_of[find(f[0])];
    const std::size_t largest = *std::max_element(faces_of.begin(), faces_of.end());
    const double limit = ratio * static_cast<double>(largest);
    std::vector<std::array<std::uint32_t, 3>> kept;
    kept.reserve(mesh->faces.size());
    std::vector<char> counted(nv, 0);
    for (const auto& f : mesh->faces) {
        const std::uint32_t r = find(f[0]);
        if (static_cast<double>(faces_of[r]) < limit) {
            ++st.removed_faces;
            if (!counted[r]) { counted[r] = 1; ++st.removed_parts; }
        } else {
            kept.push_back(f);
        }
    }
    if (st.removed_faces == 0) return st;
    mesh->faces = std::move(kept);
    *mesh = compact(*mesh);
    return st;
}

}  // namespace gufo::triposg
