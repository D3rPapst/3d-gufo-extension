// TripoSG: dual marching cubes (see dual_marching_cubes.hpp).
// AI-assisted (Claude Code), 2026-12-21.
#include "dual_marching_cubes.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace gufo::triposg {
namespace {

constexpr std::uint32_t kInvalid = std::numeric_limits<std::uint32_t>::max();

// Local edge id of the cell edge along `axis` whose start corner has offsets `pos` (pos[axis] = 0).
inline int edge_id(int axis, const int pos[3]) { return axis * 4 + pos[(axis + 1) % 3] + 2 * pos[(axis + 2) % 3]; }
inline int corner_id(const int pos[3]) { return pos[0] + 2 * pos[1] + 4 * pos[2]; }

struct EdgeInfo {
    int axis;
    int c0, c1;  // start / end corner
    int pos[3];  // start corner offsets
};

std::array<EdgeInfo, 12> make_edges() {
    std::array<EdgeInfo, 12> e{};
    for (int a = 0; a < 3; ++a)
        for (int bu = 0; bu < 2; ++bu)
            for (int bv = 0; bv < 2; ++bv) {
                int p[3] = {0, 0, 0};
                p[(a + 1) % 3] = bu;
                p[(a + 2) % 3] = bv;
                EdgeInfo& ei = e[static_cast<std::size_t>(edge_id(a, p))];
                ei.axis = a;
                for (int k = 0; k < 3; ++k) ei.pos[k] = p[k];
                ei.c0 = corner_id(p);
                p[a] = 1;
                ei.c1 = corner_id(p);
            }
    return e;
}

// Faces: for axis f and side s, the four corners in cyclic order in the (g, h) plane and the
// four edges between them: E0 = C0-C1, E1 = C1-C2, E2 = C3-C2, E3 = C0-C3.
struct FaceInfo {
    int corner[4];
    int edge[4];
};

std::array<FaceInfo, 6> make_faces() {
    std::array<FaceInfo, 6> faces{};
    for (int f = 0; f < 3; ++f)
        for (int s = 0; s < 2; ++s) {
            const int g = (f + 1) % 3, h = (f + 2) % 3;
            FaceInfo& fi = faces[static_cast<std::size_t>(f * 2 + s)];
            const int gh[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
            int p[3];
            for (int k = 0; k < 4; ++k) {
                p[f] = s; p[g] = gh[k][0]; p[h] = gh[k][1];
                fi.corner[k] = corner_id(p);
            }
            p[f] = s; p[g] = 0; p[h] = 0; fi.edge[0] = edge_id(g, p);  // C0-C1 along g at h = 0
            p[f] = s; p[g] = 1; p[h] = 0; fi.edge[1] = edge_id(h, p);  // C1-C2 along h at g = 1
            p[f] = s; p[g] = 0; p[h] = 1; fi.edge[2] = edge_id(g, p);  // C3-C2 along g at h = 1
            p[f] = s; p[g] = 0; p[h] = 0; fi.edge[3] = edge_id(h, p);  // C0-C3 along h at g = 0
        }
    return faces;
}

const std::array<EdgeInfo, 12> kEdges = make_edges();
const std::array<FaceInfo, 6> kFaces = make_faces();

inline std::uint64_t cell_key(long x, long y, long z) {
    return (static_cast<std::uint64_t>(x) << 42) | (static_cast<std::uint64_t>(y) << 21) | static_cast<std::uint64_t>(z);
}

}  // namespace

DmcBuilder::DmcBuilder(const DmcOptions& options, const long points[3], const float min[3], const float max[3]) : o_(options) {
    for (int a = 0; a < 3; ++a) {
        n_[a] = points[a];
        min_[a] = min[a];
        step_[a] = points[a] > 1 ? (max[a] - min[a]) / static_cast<float>(points[a] - 1) : 0.f;
    }
}

// Field relative to the level, negative inside.
float DmcBuilder::value(const DmcBlockView& view, long x, long y, long z) const {
    const float v = view.at(x, y, z);
    return (o_.inside_positive ? -v : v) - o_.iso_level;
}

const DmcBuilder::CellInfo& DmcBuilder::cell(const DmcBlockView& view, long x, long y, long z) {
    const std::uint64_t key = cell_key(x, y, z);
    auto it = cells_.find(key);
    if (it != cells_.end()) return it->second;
    CellInfo info;
    for (auto& p : info.edge_patch) p = 255;
    float f[8];
    bool valid = true;
    for (int c = 0; c < 8; ++c) {
        f[c] = value(view, x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1));
        if (std::isnan(f[c])) valid = false;
    }
    if (!valid) {
        info.first_vertex = kInvalid;
        return cells_.emplace(key, info).first->second;
    }
    bool crossing[12];
    int parent[12];
    for (int e = 0; e < 12; ++e) {
        const EdgeInfo& ei = kEdges[static_cast<std::size_t>(e)];
        crossing[e] = (f[ei.c0] < 0.f) != (f[ei.c1] < 0.f);
        parent[e] = e;
    }
    auto find = [&](int e) {
        while (parent[e] != e) e = parent[e] = parent[parent[e]];
        return e;
    };
    auto join = [&](int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[b] = a;
    };
    for (const FaceInfo& fi : kFaces) {
        int cross[4], nc = 0;
        for (int k = 0; k < 4; ++k)
            if (crossing[fi.edge[k]]) cross[nc++] = fi.edge[k];
        if (nc == 2) {
            join(cross[0], cross[1]);
        } else if (nc == 4) {
            // Ambiguous face (corners alternate): bilinear saddle value (asymptotic decider).
            const float F0 = f[fi.corner[0]], F1 = f[fi.corner[1]], F2 = f[fi.corner[2]], F3 = f[fi.corner[3]];
            const float den = F0 + F2 - F1 - F3;
            const float saddle = std::fabs(den) > 1e-30f ? (F0 * F2 - F1 * F3) / den : 0.25f * (F0 + F1 + F2 + F3);
            // Inside saddle: the inside corners connect across the face and the two curves cut off
            // the outside corners (pair the two edges at each outside corner); otherwise the
            // curves cut off the inside corners.
            const bool cut_outside = saddle < 0.f;
            // Corner k touches edges (k + 3) % 4 and k.
            for (int k = 0; k < 4; ++k) {
                const bool outside = f[fi.corner[k]] >= 0.f;
                if (outside == cut_outside) join(fi.edge[(k + 3) % 4], fi.edge[k]);
            }
        }
    }
    int patch_of_root[12];
    for (int& p : patch_of_root) p = -1;
    double sum[12][3] = {};
    int count[12] = {};
    int patches = 0;
    const long base[3] = {x, y, z};
    for (int e = 0; e < 12; ++e) {
        if (!crossing[e]) continue;
        const int r = find(e);
        if (patch_of_root[r] < 0) patch_of_root[r] = patches++;
        const int p = patch_of_root[r];
        info.edge_patch[e] = static_cast<std::uint8_t>(p);
        const EdgeInfo& ei = kEdges[static_cast<std::size_t>(e)];
        const double f0 = f[ei.c0], f1 = f[ei.c1];
        const double t = f0 / (f0 - f1);
        for (int a = 0; a < 3; ++a) sum[p][a] += static_cast<double>(base[a] + ei.pos[a]) + (a == ei.axis ? t : 0.0);
        ++count[p];
    }
    info.first_vertex = static_cast<std::uint32_t>(mesh_.vertices.size());
    for (int p = 0; p < patches; ++p) {
        MeshVertex v;
        v.x = min_[0] + static_cast<float>(sum[p][0] / count[p]) * step_[0];
        v.y = min_[1] + static_cast<float>(sum[p][1] / count[p]) * step_[1];
        v.z = min_[2] + static_cast<float>(sum[p][2] / count[p]) * step_[2];
        mesh_.vertices.push_back(v);
    }
    return cells_.emplace(key, info).first->second;
}

void DmcBuilder::add_block(const DmcBlockView& view, const long lo[3], const long hi[3]) {
    const int du[4] = {1, 0, 0, 1}, dv[4] = {1, 1, 0, 0};
    for (long x = lo[0]; x < hi[0]; ++x)
        for (long y = lo[1]; y < hi[1]; ++y)
            for (long z = lo[2]; z < hi[2]; ++z) {
                const long p[3] = {x, y, z};
                const float f0 = value(view, x, y, z);
                if (std::isnan(f0)) continue;
                for (int a = 0; a < 3; ++a) {
                    if (p[a] + 1 >= n_[a]) continue;
                    long q[3] = {x, y, z};
                    ++q[a];
                    const float f1 = value(view, q[0], q[1], q[2]);
                    if (std::isnan(f1) || ((f0 < 0.f) == (f1 < 0.f))) continue;
                    const int u = (a + 1) % 3, v = (a + 2) % 3;
                    // Cells around the edge, counter-clockwise around +a: (-u,-v), (+u,-v), (+u,+v), (-u,+v).
                    std::uint32_t vid[4];
                    bool ok = true;
                    for (int k = 0; k < 4 && ok; ++k) {
                        long c[3] = {x, y, z};
                        c[u] -= du[k];
                        c[v] -= dv[k];
                        if (c[u] < 0 || c[v] < 0 || c[u] + 1 >= n_[u] || c[v] + 1 >= n_[v]) { ok = false; break; }
                        const CellInfo& ci = cell(view, c[0], c[1], c[2]);
                        if (ci.first_vertex == kInvalid) { ok = false; break; }
                        int pos[3] = {0, 0, 0};
                        pos[u] = du[k];
                        pos[v] = dv[k];
                        const std::uint8_t patch = ci.edge_patch[edge_id(a, pos)];
                        if (patch == 255) { ok = false; break; }
                        vid[k] = ci.first_vertex + patch;
                    }
                    if (!ok) {
                        ++skipped_;
                        continue;
                    }
                    // Start inside -> outward is +a -> keep the counter-clockwise order.
                    if (!(f0 < 0.f)) std::swap(vid[1], vid[3]);
                    const MeshVertex A = mesh_.vertices[vid[0]], B = mesh_.vertices[vid[1]];
                    const MeshVertex C = mesh_.vertices[vid[2]], D = mesh_.vertices[vid[3]];
                    auto d2 = [](const MeshVertex& s, const MeshVertex& t) {
                        const float dx = s.x - t.x, dy = s.y - t.y, dz = s.z - t.z;
                        return dx * dx + dy * dy + dz * dz;
                    };
                    if (d2(A, C) <= d2(B, D)) {
                        mesh_.faces.push_back({vid[0], vid[1], vid[2]});
                        mesh_.faces.push_back({vid[0], vid[2], vid[3]});
                    } else {
                        mesh_.faces.push_back({vid[0], vid[1], vid[3]});
                        mesh_.faces.push_back({vid[1], vid[2], vid[3]});
                    }
                }
            }
}

Mesh DmcBuilder::take() {
    Mesh m = std::move(mesh_);
    mesh_ = Mesh{};
    cells_.clear();
    return m;
}

Mesh dual_marching_cubes(const ScalarGrid& grid, const DmcOptions& options, std::size_t* skipped_quads) {
    const long n[3] = {static_cast<long>(grid.nx), static_cast<long>(grid.ny), static_cast<long>(grid.nz)};
    DmcBuilder b(options, n, grid.min, grid.max);
    DmcBlockView view;
    view.values = grid.values;
    view.half_values = grid.half_values;
    for (int a = 0; a < 3; ++a) view.size[a] = n[a];
    const long lo[3] = {0, 0, 0};
    b.add_block(view, lo, n);
    if (skipped_quads) *skipped_quads = b.skipped_quads();
    return b.take();
}

}  // namespace gufo::triposg
