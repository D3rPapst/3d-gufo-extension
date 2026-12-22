// TripoSG: flash grid and blockwise band refinement (see sdf_refine.hpp).
// AI-assisted (Claude Code), 2026-12-21.
#include "sdf_refine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/models/triposg/dual_marching_cubes.hpp"

namespace gufo::triposg {
namespace {

constexpr float kSentinel = -10000.f;  // the original's "not queried" value on intermediate levels
constexpr float kLevelMargin = 1e-2f;  // samples closer to the level are moved off it

inline std::size_t idx3(std::size_t n, std::size_t x, std::size_t y, std::size_t z) { return (x * n + y) * n + z; }

inline float coord(float b, std::size_t n, std::size_t i) { return -b + 2 * b * static_cast<float>(i) / static_cast<float>(n - 1); }

int sign_of(float v) { return v > 0.f ? 1 : v < 0.f ? -1 : 0; }

// extract_near_surface_volume_fn (mc_level 0) + |v| < near: invalid points (sentinel) are never
// marked, invalid neighbours count as the point itself, the border replicates.
std::vector<std::uint8_t> flash_near(const std::vector<float>& g, std::size_t n, float near, float iso) {
    std::vector<std::uint8_t> m(g.size(), 0);
    for (std::size_t x = 0; x < n; ++x)
        for (std::size_t y = 0; y < n; ++y)
            for (std::size_t z = 0; z < n; ++z) {
                const float raw = g[idx3(n, x, y, z)];
                if (!(raw > -9000.f)) continue;
                const float v = raw - iso;
                if (std::fabs(v) < near) { m[idx3(n, x, y, z)] = 1; continue; }
                const int s = sign_of(v);
                const std::size_t c[3] = {x, y, z};
                bool differs = false;
                for (int a = 0; a < 3 && !differs; ++a)
                    for (int d = -1; d <= 1 && !differs; d += 2) {
                        std::size_t q[3] = {c[0], c[1], c[2]};
                        if (d < 0 && q[a] == 0) continue;
                        if (d > 0 && q[a] + 1 >= n) continue;
                        q[a] = d < 0 ? q[a] - 1 : q[a] + 1;
                        const float wr = g[idx3(n, q[0], q[1], q[2])];
                        const float w = wr > -9000.f ? wr - iso : v;
                        if (sign_of(w) != s) differs = true;
                    }
                if (differs) m[idx3(n, x, y, z)] = 1;
            }
    return m;
}

bool query_points(const SdfQuery& query, std::vector<float>& points, std::vector<float>* values, std::size_t chunk,
                  std::string* error) {
    values->clear();
    const std::size_t total = points.size() / 3;
    std::vector<float> part;
    for (std::size_t s = 0; s < total; s += chunk) {
        const std::size_t e = std::min(total, s + chunk);
        if (!query(points.data() + 3 * s, static_cast<int>(e - s), &part, error)) return false;
        values->insert(values->end(), part.begin(), part.end());
    }
    return true;
}

// Local level, blob guard (see RefineOptions::blob_guard). value(i): coarse value relative to the base
// level (negative inside); lw: local level weights 0..255 (raised level = local_iso * lw / 255).
// Finds small, shallow, compact inside parts near raised points and fades the weights out around each
// (0 within radius R, rising to full over kRamp cells), with the smallest R that keeps the part
// separate on the coarse grid, plus one cell. Returns the number of guarded parts.
constexpr float kGuardRamp = 3.f;  // coarse cells over which the weight returns around a guarded blob

template <class Value>
std::size_t guard_blobs(std::size_t nc, const Value& value, float local_iso, std::size_t max_points, float min_value, float min_ratio,
                        int max_radius, std::vector<std::uint8_t>* lw_ptr) {
    std::vector<std::uint8_t>& lw = *lw_ptr;
    const long n = static_cast<long>(nc);
    auto id = [&](long x, long y, long z) { return idx3(nc, static_cast<std::size_t>(x), static_cast<std::size_t>(y), static_cast<std::size_t>(z)); };
    std::unordered_set<std::uint64_t> large;  // inside points of parts above max_points (or already handled)
    std::size_t guarded = 0;
    std::vector<std::uint64_t> part, queue;
    std::unordered_set<std::uint64_t> seen;
    for (std::size_t i = 0; i < lw.size(); ++i) {
        if (lw[i] == 0 || !(value(i) < 0.f) || large.count(i)) continue;
        // Capped flood fill of the inside part through point i (26-neighbourhood).
        part.clear(); seen.clear(); part.push_back(i); seen.insert(i);
        bool big = false;
        for (std::size_t q = 0; q < part.size() && !big; ++q) {
            const long x = static_cast<long>(part[q] / (nc * nc)), y = static_cast<long>((part[q] / nc) % nc), z = static_cast<long>(part[q] % nc);
            for (int d = 0; d < 27 && !big; ++d) {
                const long xx = x + d / 9 - 1, yy = y + (d / 3) % 3 - 1, zz = z + d % 3 - 1;
                if (xx < 0 || yy < 0 || zz < 0 || xx >= n || yy >= n || zz >= n) continue;
                const std::uint64_t j = id(xx, yy, zz);
                if (seen.count(j) || !(value(j) < 0.f)) continue;
                if (large.count(j) || part.size() >= max_points) { big = true; break; }
                seen.insert(j); part.push_back(j);
            }
        }
        for (std::uint64_t j : part) large.insert(j);  // handled either way
        if (big) continue;
        // Shallow (a blob just below the surface, not solid body) and compact (not a sheet or strand).
        float vmin = 0.f;
        double mean[3] = {0, 0, 0}, cov[3][3] = {{0}};
        long lo[3] = {n, n, n}, hi[3] = {-1, -1, -1};
        for (std::uint64_t j : part) {
            vmin = std::min(vmin, value(j));
            const long c[3] = {static_cast<long>(j / (nc * nc)), static_cast<long>((j / nc) % nc), static_cast<long>(j % nc)};
            for (int a = 0; a < 3; ++a) { mean[a] += static_cast<double>(c[a]); lo[a] = std::min(lo[a], c[a]); hi[a] = std::max(hi[a], c[a]); }
        }
        if (vmin < min_value) continue;
        const double cnt = static_cast<double>(part.size());
        for (double& m : mean) m /= cnt;
        for (std::uint64_t j : part) {
            const double c[3] = {static_cast<double>(j / (nc * nc)) - mean[0], static_cast<double>((j / nc) % nc) - mean[1], static_cast<double>(j % nc) - mean[2]};
            for (int a = 0; a < 3; ++a)
                for (int b2 = 0; b2 < 3; ++b2) cov[a][b2] += c[a] * c[b2] / cnt;
        }
        for (int a = 0; a < 3; ++a) cov[a][a] += 1.0 / 12.0;  // a point is a voxel, not a dimensionless sample
        // Eigenvalues of the symmetric 3x3 covariance (closed form).
        const double p1 = cov[0][1] * cov[0][1] + cov[0][2] * cov[0][2] + cov[1][2] * cov[1][2];
        const double qm = (cov[0][0] + cov[1][1] + cov[2][2]) / 3.0;
        const double p2 = (cov[0][0] - qm) * (cov[0][0] - qm) + (cov[1][1] - qm) * (cov[1][1] - qm) + (cov[2][2] - qm) * (cov[2][2] - qm) + 2 * p1;
        double emax = qm, emin = qm;
        if (p2 > 1e-12) {
            const double pp = std::sqrt(p2 / 6.0);
            double B[3][3];
            for (int a = 0; a < 3; ++a)
                for (int b2 = 0; b2 < 3; ++b2) B[a][b2] = (cov[a][b2] - (a == b2 ? qm : 0.0)) / pp;
            const double det = B[0][0] * (B[1][1] * B[2][2] - B[1][2] * B[2][1]) - B[0][1] * (B[1][0] * B[2][2] - B[1][2] * B[2][0]) +
                               B[0][2] * (B[1][0] * B[2][1] - B[1][1] * B[2][0]);
            const double r = std::clamp(det / 2.0, -1.0, 1.0);
            const double phi = std::acos(r) / 3.0;
            emax = qm + 2 * pp * std::cos(phi);
            emin = qm + 2 * pp * std::cos(phi + 2.0 * 3.14159265358979323846 / 3.0);
        }
        if (!(emax > 0) || std::sqrt(std::max(0.0, emin) / emax) < static_cast<double>(min_ratio)) continue;
        // Local box: the part plus room for max_radius, the weight fade and a margin.
        const long pad = max_radius + static_cast<long>(kGuardRamp) + 6;
        long b0[3], b1[3], bn[3];
        for (int a = 0; a < 3; ++a) { b0[a] = std::max(0L, lo[a] - pad); b1[a] = std::min(n - 1, hi[a] + pad); bn[a] = b1[a] - b0[a] + 1; }
        const std::size_t bsz = static_cast<std::size_t>(bn[0] * bn[1] * bn[2]);
        auto bid = [&](long x, long y, long z) { return static_cast<std::size_t>(((x - b0[0]) * bn[1] + (y - b0[1])) * bn[2] + (z - b0[2])); };
        std::vector<float> dist(bsz, 1e9f);
        std::vector<std::uint8_t> in_part(bsz, 0);
        for (std::uint64_t j : part) in_part[bid(static_cast<long>(j / (nc * nc)), static_cast<long>((j / nc) % nc), static_cast<long>(j % nc))] = 1;
        for (long x = b0[0]; x <= b1[0]; ++x)
            for (long y = b0[1]; y <= b1[1]; ++y)
                for (long z = b0[2]; z <= b1[2]; ++z) {
                    float best = 1e9f;
                    for (std::uint64_t j : part) {
                        const float dx = static_cast<float>(x - static_cast<long>(j / (nc * nc))), dy = static_cast<float>(y - static_cast<long>((j / nc) % nc)),
                                    dz = static_cast<float>(z - static_cast<long>(j % nc));
                        best = std::min(best, dx * dx + dy * dy + dz * dz);
                    }
                    dist[bid(x, y, z)] = std::sqrt(best);
                }
        // Smallest radius R that keeps the part separate from every other inside point (and from the
        // box border) on the coarse grid at the raised level.
        std::vector<std::uint8_t> vis(bsz);
        std::vector<long> bq;
        int radius = max_radius;
        for (int R = 1; R <= max_radius; ++R) {
            std::fill(vis.begin(), vis.end(), 0);
            bq.clear();
            auto inside_raised = [&](long x, long y, long z) {
                const std::size_t k = bid(x, y, z);
                const float fade = std::clamp((dist[k] - static_cast<float>(R)) / kGuardRamp, 0.f, 1.f);
                const float w = fade * static_cast<float>(lw[id(x, y, z)]) / 255.f;
                return value(id(x, y, z)) - local_iso * w < 0.f;
            };
            bool joined = false;
            for (std::uint64_t j : part) {
                const long x = static_cast<long>(j / (nc * nc)), y = static_cast<long>((j / nc) % nc), z = static_cast<long>(j % nc);
                vis[bid(x, y, z)] = 1; bq.push_back(x); bq.push_back(y); bq.push_back(z);
            }
            for (std::size_t q = 0; q < bq.size() && !joined; q += 3) {
                for (int d = 0; d < 27 && !joined; ++d) {
                    const long xx = bq[q] + d / 9 - 1, yy = bq[q + 1] + (d / 3) % 3 - 1, zz = bq[q + 2] + d % 3 - 1;
                    if (xx < b0[0] || yy < b0[1] || zz < b0[2] || xx > b1[0] || yy > b1[1] || zz > b1[2]) continue;
                    const std::size_t k = bid(xx, yy, zz);
                    if (vis[k] || !inside_raised(xx, yy, zz)) continue;
                    vis[k] = 1;
                    if ((value(id(xx, yy, zz)) < 0.f && !in_part[k]) || xx == b0[0] || yy == b0[1] || zz == b0[2] || xx == b1[0] || yy == b1[1] || zz == b1[2]) {
                        joined = true;
                        break;
                    }
                    bq.push_back(xx); bq.push_back(yy); bq.push_back(zz);
                }
            }
            if (!joined) { radius = R; break; }
        }
        const float clear_r = static_cast<float>(radius + 1);
        for (long x = b0[0]; x <= b1[0]; ++x)
            for (long y = b0[1]; y <= b1[1]; ++y)
                for (long z = b0[2]; z <= b1[2]; ++z) {
                    const float fade = std::clamp((dist[bid(x, y, z)] - clear_r) / kGuardRamp, 0.f, 1.f);
                    std::uint8_t& w = lw[id(x, y, z)];
                    w = static_cast<std::uint8_t>(std::lround(fade * static_cast<float>(w)));
                }
        ++guarded;
    }
    return guarded;
}

// Local level, bridge guard (see RefineOptions::bridge_guard): true if the coarse point lies in a
// narrow gap between two solid walls that is open to the outside on two opposite sides. value(i):
// coarse value relative to the base level (negative inside). Points off the grid count as outside.
constexpr float kBridgeRamp = 2.f;  // coarse cells over which the weight returns around a bridging point

template <class Value>
bool bridges_gap(std::size_t nc, const Value& value, std::size_t x, std::size_t y, std::size_t z, int gap, float wall, float open, int reach) {
    static const int dirs[13][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {1, -1, 0}, {1, 0, 1}, {1, 0, -1},
                                    {0, 1, 1}, {0, 1, -1}, {1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {-1, 1, 1}};
    const long n = static_cast<long>(nc);
    const int steps = std::max(reach, gap + 2);
    bool walled = false, through = false;
    for (const auto& d : dirs) {
        bool deep[2] = {false, false}, out[2] = {false, false};
        for (int s = 0; s < 2; ++s) {
            const long sg = s ? -1 : 1;
            bool hit = false, blocked = false;
            for (int k = 1; k <= steps; ++k) {
                const long xx = static_cast<long>(x) + sg * k * d[0], yy = static_cast<long>(y) + sg * k * d[1], zz = static_cast<long>(z) + sg * k * d[2];
                if (xx < 0 || yy < 0 || zz < 0 || xx >= n || yy >= n || zz >= n) {
                    if (!blocked && k <= reach) out[s] = true;
                    break;
                }
                const float v = value(idx3(nc, static_cast<std::size_t>(xx), static_cast<std::size_t>(yy), static_cast<std::size_t>(zz)));
                if (v < 0.f) {
                    blocked = true;
                    if (k <= gap) hit = true;
                }
                if (hit && k <= gap + 2 && v < -wall) deep[s] = true;
                if (!blocked && k <= reach && v > open) out[s] = true;
                if (k >= gap + 2 && (blocked || out[s])) break;
            }
        }
        walled |= deep[0] && deep[1];
        through |= out[0] && out[1];
        if (walled && through) return true;
    }
    return false;
}

}  // namespace

void nudge_off_level(std::vector<std::uint16_t>* half, float level, float margin) {
    const std::uint16_t up = ScalarGrid::float_to_half(level + margin), down = ScalarGrid::float_to_half(level - margin);
    for (std::uint16_t& h : *half) {
        const float v = ScalarGrid::half_to_float(h);
        if (std::isnan(v) || std::fabs(v - level) >= margin) continue;
        h = v < level ? down : up;
    }
}

void dilate_box(std::vector<std::uint8_t>* mask, std::size_t n, int r) {
    if (r <= 0 || n == 0) return;
    std::vector<std::uint8_t>& m = *mask;
    std::vector<std::uint8_t> line(n), out(n);
    const std::size_t R = static_cast<std::size_t>(r);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t b = 0; b < n; ++b) {
                auto at = [&](std::size_t i) -> std::uint8_t& {
                    return axis == 0 ? m[idx3(n, i, a, b)] : axis == 1 ? m[idx3(n, a, i, b)] : m[idx3(n, a, b, i)];
                };
                bool any = false;
                for (std::size_t i = 0; i < n; ++i) { line[i] = at(i); any |= line[i] != 0; }
                if (!any) continue;
                // Distance to the last set entry from the left and the next from the right.
                std::size_t last = static_cast<std::size_t>(-1);
                for (std::size_t i = 0; i < n; ++i) {
                    if (line[i]) last = i;
                    out[i] = (last != static_cast<std::size_t>(-1) && i - last <= R) ? 1 : 0;
                }
                std::size_t next = static_cast<std::size_t>(-1);
                for (std::size_t i = n; i-- > 0;) {
                    if (line[i]) next = i;
                    if (next != static_cast<std::size_t>(-1) && next - i <= R) out[i] = 1;
                }
                for (std::size_t i = 0; i < n; ++i) at(i) = out[i];
            }
    }
}

bool extract_flash_grid(const SdfQuery& query, const FlashGridOptions& o, SdfGridResult* out, std::string* error) {
    if (o.points.empty() || o.points[0] < 2) {
        if (error) *error = "flash grid: no levels";
        return false;
    }
    for (std::size_t i = 1; i < o.points.size(); ++i)
        if (o.points[i] != 2 * (o.points[i - 1] - 1) + 1) {
            if (error) *error = "flash grid: each level must have 2 * (n - 1) + 1 points";
            return false;
        }
    const float b = o.bounds;
    out->queried_per_level.assign(o.points.size(), 0);
    // Level 0: dense.
    std::size_t nc = static_cast<std::size_t>(o.points[0]);
    std::vector<float> grid(nc * nc * nc), points, values;
    points.reserve(grid.size() * 3);
    for (std::size_t x = 0; x < nc; ++x)
        for (std::size_t y = 0; y < nc; ++y)
            for (std::size_t z = 0; z < nc; ++z) {
                points.push_back(coord(b, nc, x));
                points.push_back(coord(b, nc, y));
                points.push_back(coord(b, nc, z));
            }
    if (!query_points(query, points, &values, o.chunk, error)) return false;
    std::copy(values.begin(), values.end(), grid.begin());
    out->queried_per_level[0] = grid.size();
    if (o.progress_points) o.progress_points(0, grid.size(), grid.size());

    for (std::size_t level = 1; level < o.points.size(); ++level) {
        const bool last = level + 1 == o.points.size();
        const std::size_t nf = static_cast<std::size_t>(o.points[level]);
        std::vector<std::uint8_t> near = flash_near(grid, nc, o.near, o.iso);
        if (!last) dilate_box(&near, nc, 2);  // two 3^3 dilations on the coarse level
        std::vector<std::uint8_t> mark(nf * nf * nf, 0);
        for (std::size_t x = 0; x < nc; ++x)
            for (std::size_t y = 0; y < nc; ++y)
                for (std::size_t z = 0; z < nc; ++z)
                    if (near[idx3(nc, x, y, z)]) mark[idx3(nf, 2 * x, 2 * y, 2 * z)] = 1;
        std::vector<std::uint8_t>().swap(near);
        dilate_box(&mark, nf, last ? 2 : 1);
        std::vector<float>().swap(grid);
        std::vector<std::uint16_t> half;
        if (last) half.assign(nf * nf * nf, kHalfNaN);
        else grid.assign(nf * nf * nf, kSentinel);
        std::size_t total = 0;
        for (std::uint8_t v : mark) total += v;
        // Query in slabs of x so the point list stays small.
        std::size_t done = 0;
        std::vector<std::size_t> where;
        auto flush = [&]() -> bool {
            if (where.empty()) return true;
            if (!query_points(query, points, &values, o.chunk, error)) return false;
            for (std::size_t i = 0; i < where.size(); ++i) {
                if (last) half[where[i]] = ScalarGrid::float_to_half(values[i]);
                else grid[where[i]] = values[i];
            }
            done += where.size();
            if (o.progress_points) o.progress_points(static_cast<int>(level), done, total);
            points.clear();
            where.clear();
            return true;
        };
        points.clear();
        for (std::size_t x = 0; x < nf; ++x)
            for (std::size_t y = 0; y < nf; ++y)
                for (std::size_t z = 0; z < nf; ++z) {
                    const std::size_t i = idx3(nf, x, y, z);
                    if (!mark[i]) continue;
                    points.push_back(coord(b, nf, x));
                    points.push_back(coord(b, nf, y));
                    points.push_back(coord(b, nf, z));
                    where.push_back(i);
                    if (where.size() >= o.chunk * 4 && !flush()) return false;
                }
        if (!flush()) return false;
        out->queried_per_level[level] = done;
        nc = nf;
        if (last) out->half.swap(half);
    }
    if (o.points.size() == 1) {
        out->half.resize(grid.size());
        for (std::size_t i = 0; i < grid.size(); ++i) out->half[i] = ScalarGrid::float_to_half(grid[i]);
    }
    out->n = static_cast<int>(nc);
    return true;
}

namespace {

struct PendingBlock {
    long c0[3], c1[3];      // coarse cells [c0, c1)
    long lo[3], size[3];    // fine lattice region
    std::vector<std::uint32_t> exact;  // local indices of exact (decoded) points
    std::vector<std::int64_t> src;     // per exact point: >= 0 index into the batch query, < 0: -(i + 1) into the cached seam values
};

// Weld key of a block-seam vertex given in fine index coordinates: two integral coordinates and
// the edge axis, or a lattice point (axis 3).
bool seam_key(const MeshVertex& v, std::uint64_t* key) {
    const float c[3] = {v.x, v.y, v.z};
    int axis = 3, non_int = 0;
    std::uint64_t k[3];
    for (int a = 0; a < 3; ++a) {
        const float f = std::floor(c[a]);
        if (f != c[a]) { axis = a; ++non_int; }
        k[a] = static_cast<std::uint64_t>(f);
    }
    if (non_int > 1) return false;
    *key = (k[0] << 44) | (k[1] << 24) | (k[2] << 4) | static_cast<std::uint64_t>(axis);
    return true;
}

}  // namespace

bool refine_mesh_blockwise(const SdfQuery& query, const std::uint16_t* coarse, int nc_in, const RefineOptions& o, Mesh* out,
                           RefineStats* stats, std::string* error) {
    RefineStats st;
    const std::size_t nc = static_cast<std::size_t>(nc_in);
    if (nc < 2 || (!o.dense && coarse == nullptr)) {
        if (error) *error = "refine: no coarse grid";
        return false;
    }
    const std::size_t m = nc - 1;           // coarse cells per axis
    const long K = std::max(2, o.factor);   // fine cells per coarse cell
    const std::size_t nf = static_cast<std::size_t>(K) * m + 1;  // fine points per axis
    st.fine_points = nf;
    const float b = o.bounds;
    auto cval = [&](std::size_t x, std::size_t y, std::size_t z) { return ScalarGrid::half_to_float(coarse[idx3(nc, x, y, z)]); };
    // Level handling: rel() is the value relative to the (local) level, negative inside; shifted()
    // the raw value moved by the level (for the band test on raw logits).
    auto rel = [&](float v, float level) { return (o.inside_positive ? -v : v) - level; };
    auto shifted = [&](float v, float level) { return o.inside_positive ? v + level : v - level; };
    // Local level weights on the coarse grid (0..255).
    std::vector<std::uint8_t> lw;
    if (o.local_iso > 0.f && coarse != nullptr) {
        // Plateau criterion (tuned on the real field dumps of the Lars chibi, gpu2/kriterium.py): points
        // with 0 < v <= local_iso and a gradient below local_grad per coarse cell (the rolled hem is a
        // flat layer just above 0; regular surfaces rise ~0.4-0.8 per cell), grouped into 26-connected
        // plateau parts; only parts of at most local_max_points are raised (the hair is one large flat
        // volume and stays at the base level).
        auto grad = [&](std::size_t x, std::size_t y, std::size_t z) {
            const std::size_t c[3] = {x, y, z};
            float g2 = 0.f;
            for (int a = 0; a < 3; ++a) {
                std::size_t lo[3] = {x, y, z}, hi[3] = {x, y, z};
                float span = 2.f;
                if (c[a] > 0) --lo[a]; else span -= 1.f;
                if (c[a] + 1 < nc) ++hi[a]; else span -= 1.f;
                if (span <= 0.f) continue;
                const float d = (rel(cval(hi[0], hi[1], hi[2]), 0.f) - rel(cval(lo[0], lo[1], lo[2]), 0.f)) / span;
                g2 += d * d;
            }
            return std::sqrt(g2);
        };
        std::vector<std::uint64_t> pts;  // plateau points, ascending linear index
        for (std::size_t x = 0; x < nc; ++x)
            for (std::size_t y = 0; y < nc; ++y)
                for (std::size_t z = 0; z < nc; ++z) {
                    const float s0 = rel(cval(x, y, z), 0.f);
                    if (!(s0 > 0.f && s0 <= o.local_iso)) continue;
                    if (grad(x, y, z) < o.local_grad) pts.push_back(idx3(nc, x, y, z));
                }
        std::vector<std::uint32_t> parent(pts.size());
        for (std::uint32_t i = 0; i < parent.size(); ++i) parent[i] = i;
        auto findp = [&](std::uint32_t v) {
            while (parent[v] != v) v = parent[v] = parent[parent[v]];
            return v;
        };
        for (std::size_t i = 0; i < pts.size(); ++i) {
            const std::size_t x = static_cast<std::size_t>(pts[i] / (nc * nc)), y = static_cast<std::size_t>((pts[i] / nc) % nc),
                              z = static_cast<std::size_t>(pts[i] % nc);
            for (int dx = 0; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz) {
                        if (dx == 0 && (dy < 0 || (dy == 0 && dz <= 0))) continue;  // 13 forward neighbours
                        const long xx = static_cast<long>(x) + dx, yy = static_cast<long>(y) + dy, zz = static_cast<long>(z) + dz;
                        if (xx >= static_cast<long>(nc) || yy < 0 || zz < 0 || yy >= static_cast<long>(nc) || zz >= static_cast<long>(nc)) continue;
                        const std::uint64_t q = idx3(nc, static_cast<std::size_t>(xx), static_cast<std::size_t>(yy), static_cast<std::size_t>(zz));
                        const auto it = std::lower_bound(pts.begin(), pts.end(), q);
                        if (it == pts.end() || *it != q) continue;
                        const std::uint32_t a = findp(static_cast<std::uint32_t>(i)), b = findp(static_cast<std::uint32_t>(it - pts.begin()));
                        if (a != b) parent[std::max(a, b)] = std::min(a, b);
                    }
        }
        std::unordered_map<std::uint32_t, std::size_t> part_size;
        for (std::uint32_t i = 0; i < parent.size(); ++i) ++part_size[findp(i)];
        std::vector<std::uint8_t> mark(nc * nc * nc, 0);
        // Bridge guard: plateau points on the ridge of an open gap between two bodies do not raise the
        // level (see RefineOptions::bridge_guard).
        std::vector<std::uint64_t> bridge;
        std::unordered_set<std::uint32_t> bridge_parts;
        auto base = [&](std::size_t i) { return rel(ScalarGrid::half_to_float(coarse[i]), o.iso_level); };
        for (std::uint32_t i = 0; i < parent.size(); ++i) {
            if (part_size[findp(i)] > o.local_max_points) continue;
            if (o.bridge_guard && bridges_gap(nc, base, static_cast<std::size_t>(pts[i] / (nc * nc)), static_cast<std::size_t>((pts[i] / nc) % nc),
                                              static_cast<std::size_t>(pts[i] % nc), o.bridge_gap, o.bridge_wall, o.bridge_open, o.bridge_reach)) {
                bridge.push_back(pts[i]);
                bridge_parts.insert(findp(i));
                continue;
            }
            mark[pts[i]] = 1;
            ++st.near_miss_points;
        }
        st.bridge_points = bridge.size();
        st.plateau_parts_bridging = bridge_parts.size();
        for (const auto& [root, n] : part_size) (n <= o.local_max_points ? st.plateau_parts : st.plateau_parts_skipped) += 1;
        std::vector<std::uint64_t>().swap(pts);
        std::vector<std::uint32_t>().swap(parent);
        dilate_box(&mark, nc, 2);
        // One 3^3 box blur (separable) for a smooth fade: weight 255 inside, fractional at the rim.
        lw.assign(mark.size(), 0);
        for (std::size_t i = 0; i < mark.size(); ++i) lw[i] = mark[i] ? 255 : 0;
        std::vector<std::uint8_t>().swap(mark);
        std::vector<float> line(nc);
        for (int axis = 0; axis < 3; ++axis)
            for (std::size_t a = 0; a < nc; ++a)
                for (std::size_t b2 = 0; b2 < nc; ++b2) {
                    auto at = [&](std::size_t i) -> std::uint8_t& {
                        return axis == 0 ? lw[idx3(nc, i, a, b2)] : axis == 1 ? lw[idx3(nc, a, i, b2)] : lw[idx3(nc, a, b2, i)];
                    };
                    bool any = false;
                    for (std::size_t i = 0; i < nc; ++i) { line[i] = at(i); any |= line[i] != 0.f; }
                    if (!any) continue;
                    for (std::size_t i = 0; i < nc; ++i) {
                        const float l = i > 0 ? line[i - 1] : line[i], r = i + 1 < nc ? line[i + 1] : line[i];
                        at(i) = static_cast<std::uint8_t>(std::lround((l + line[i] + r) / 3.f));
                    }
                }
        // Bridge guard: no raise around the bridging points either (the neighbouring plateau points of
        // the same gap would fill it otherwise); smooth fade as for the blob guard.
        if (!bridge.empty()) {
            const float clear = std::max(0.f, o.bridge_radius), far = clear + kBridgeRamp;
            const long pad = static_cast<long>(std::ceil(far)), n = static_cast<long>(nc);
            std::unordered_map<std::uint64_t, float> d2;  // squared distance to the nearest bridging point
            for (std::uint64_t p : bridge) {
                const long px = static_cast<long>(p / (nc * nc)), py = static_cast<long>((p / nc) % nc), pz = static_cast<long>(p % nc);
                for (long x = std::max(0L, px - pad); x <= std::min(n - 1, px + pad); ++x)
                    for (long y = std::max(0L, py - pad); y <= std::min(n - 1, py + pad); ++y)
                        for (long z = std::max(0L, pz - pad); z <= std::min(n - 1, pz + pad); ++z) {
                            const std::uint64_t j = idx3(nc, static_cast<std::size_t>(x), static_cast<std::size_t>(y), static_cast<std::size_t>(z));
                            if (lw[j] == 0) continue;
                            const float dd = static_cast<float>((x - px) * (x - px) + (y - py) * (y - py) + (z - pz) * (z - pz));
                            if (dd >= far * far) continue;
                            const auto [it, fresh] = d2.try_emplace(j, dd);
                            if (!fresh) it->second = std::min(it->second, dd);
                        }
            }
            for (const auto& [j, dd] : d2) {
                const float fade = std::clamp((std::sqrt(dd) - clear) / kBridgeRamp, 0.f, 1.f);
                lw[j] = static_cast<std::uint8_t>(std::lround(fade * static_cast<float>(lw[j])));
            }
        }
        // Blob guard: a small near-zero blob floating next to the body sits in the same flat field and
        // would be inflated and fused to it (a lump); keep the level at the base around such blobs.
        if (o.blob_guard)
            st.blobs_guarded = guard_blobs(nc, [&](std::size_t i) { return rel(cval(i / (nc * nc), (i / nc) % nc, i % nc), o.iso_level); },
                                           o.local_iso, o.blob_max_points, o.blob_min_value, o.blob_min_ratio, o.blob_max_radius, &lw);
    }
    auto clevel = [&](std::size_t i) { return lw.empty() ? o.iso_level : o.iso_level + o.local_iso * static_cast<float>(lw[i]) / 255.f; };
    // Level at a fine point: trilinear from the coarse weights.
    auto flevel = [&](long fx, long fy, long fz) -> float {
        if (lw.empty()) return o.iso_level;
        const long f[3] = {fx, fy, fz};
        std::size_t i0[3], i1[3];
        float t[3];
        for (int a = 0; a < 3; ++a) {
            i0[a] = static_cast<std::size_t>(f[a] / (std::max(2, o.factor)));
            const long r = f[a] % std::max(2, o.factor);
            i1[a] = r ? i0[a] + 1 : i0[a];
            t[a] = static_cast<float>(r) / static_cast<float>(std::max(2, o.factor));
        }
        float w = 0.f;
        for (int c = 0; c < 8; ++c) {
            const int bx = c & 1, by = (c >> 1) & 1, bz = (c >> 2) & 1;
            const float ww = (bx ? t[0] : 1 - t[0]) * (by ? t[1] : 1 - t[1]) * (bz ? t[2] : 1 - t[2]);
            if (ww == 0.f) continue;
            w += ww * static_cast<float>(lw[idx3(nc, bx ? i1[0] : i0[0], by ? i1[1] : i0[1], bz ? i1[2] : i0[2])]);
        }
        return o.iso_level + o.local_iso * w / 255.f;
    };

    // Band cells on the coarse grid (as extract_sdf_grid): a near corner or a sign change,
    // dilated by o.dilate cells.
    std::vector<std::uint8_t> band;
    if (!o.dense) {
        std::vector<std::uint8_t> nearp(nc * nc * nc);
        for (std::size_t i = 0; i < nearp.size(); ++i)
            nearp[i] = sdf_near_surface(shifted(ScalarGrid::half_to_float(coarse[i]), clevel(i)), o.band_test, o.band) ? 1 : 0;
        band.assign(m * m * m, 0);
        for (std::size_t x = 0; x < m; ++x)
            for (std::size_t y = 0; y < m; ++y)
                for (std::size_t z = 0; z < m; ++z) {
                    bool pos = false, neg = false, nr = false;
                    for (int c = 0; c < 8; ++c) {
                        const std::size_t i = idx3(nc, x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1));
                        const float g = rel(ScalarGrid::half_to_float(coarse[i]), clevel(i));
                        pos |= g > 0.f;
                        neg |= g <= 0.f;
                        nr |= nearp[i] != 0;
                    }
                    if ((pos && neg) || nr) band[idx3(m, x, y, z)] = 1;
                }
        std::vector<std::uint8_t>().swap(nearp);
        dilate_box(&band, m, o.dilate);
        for (std::uint8_t v : band) st.band_cells += v;
    }
    auto band_cell = [&](long x, long y, long z) -> bool {
        if (o.dense) return true;
        if (x < 0 || y < 0 || z < 0 || x >= static_cast<long>(m) || y >= static_cast<long>(m) || z >= static_cast<long>(m)) return false;
        return band[idx3(m, static_cast<std::size_t>(x), static_cast<std::size_t>(y), static_cast<std::size_t>(z))] != 0;
    };
    // A fine point is queried if any coarse cell containing it is a band cell.
    auto exact_point = [&](long fx, long fy, long fz) -> bool {
        if (o.dense) return true;
        const long f[3] = {fx, fy, fz};
        long cl[3][2];
        int cn[3];
        for (int a = 0; a < 3; ++a) {
            if (f[a] % K == 0) { cl[a][0] = f[a] / K - 1; cl[a][1] = f[a] / K; cn[a] = 2; }
            else { cl[a][0] = f[a] / K; cn[a] = 1; }
        }
        for (int i = 0; i < cn[0]; ++i)
            for (int j = 0; j < cn[1]; ++j)
                for (int k = 0; k < cn[2]; ++k)
                    if (band_cell(cl[0][i], cl[1][j], cl[2][k])) return true;
        return false;
    };
    auto interp = [&](long fx, long fy, long fz) -> float {
        const long f[3] = {fx, fy, fz};
        std::size_t i0[3], i1[3];
        float t[3];
        for (int a = 0; a < 3; ++a) {
            i0[a] = static_cast<std::size_t>(f[a] / K);
            const long r = f[a] % K;
            i1[a] = r ? i0[a] + 1 : i0[a];
            t[a] = static_cast<float>(r) / static_cast<float>(K);
        }
        float v = 0.f;
        for (int c = 0; c < 8; ++c) {
            const int bx = c & 1, by = (c >> 1) & 1, bz = (c >> 2) & 1;
            const float w = (bx ? t[0] : 1 - t[0]) * (by ? t[1] : 1 - t[1]) * (bz ? t[2] : 1 - t[2]);
            if (w == 0.f) continue;
            v += w * cval(bx ? i1[0] : i0[0], by ? i1[1] : i0[1], bz ? i1[2] : i0[2]);
        }
        return v;
    };

    const bool dmc = o.method == SurfaceMethod::dmc;
    const long nfl = static_cast<long>(nf);
    const float fmin[3] = {-b, -b, -b}, fmax[3] = {b, b, b};
    const long npts[3] = {nfl, nfl, nfl};
    DmcOptions dopt;  // the blocks hold values relative to the level, negative inside
    dopt.iso_level = 0.f;
    dopt.inside_positive = false;
    DmcBuilder builder(dopt, npts, fmin, fmax);
    Mesh mc_mesh;  // fine index coordinates until the end
    std::unordered_map<std::uint64_t, std::uint32_t> seam;
    MarchingCubesOptions mo;
    mo.iso_level = 0.f;
    mo.inside_positive = false;
    mo.method = o.method == SurfaceMethod::mc_classic ? MarchingCubesMethod::classic
              : o.method == SurfaceMethod::mc_join    ? MarchingCubesMethod::classic_join_inside
                                                      : MarchingCubesMethod::lewiner;

    const long B = o.block_cells > 0 ? o.block_cells : std::max(4L, 32 / K);
    const long nb = (static_cast<long>(m) + B - 1) / B;
    st.blocks = static_cast<std::size_t>(nb * nb * nb);
    std::vector<PendingBlock> pending;
    std::vector<float> points, values, local, cached;
    std::size_t blocks_done = 0;
    // Block seams: the regions of neighbouring blocks share lattice points (the seam plane and, for
    // DMC, the halo plane below it). Each such point is decoded exactly once and its value reused by
    // every block that holds it, so both sides of a seam mesh the same numbers (the decoder may
    // round differently in a batch of another size). seam_vals holds decoded seam values,
    // seam_pending the seam points queued in the current batch.
    const long KB = K * B;
    std::unordered_map<std::uint64_t, float> seam_vals;
    std::unordered_map<std::uint64_t, std::uint32_t> seam_pending;
    auto shared_point = [&](long fx, long fy, long fz) {
        const long f[3] = {fx, fy, fz};
        for (int a = 0; a < 3; ++a) {
            const long r = f[a] % KB;
            if (r == 0 || (dmc && r == KB - 1)) return true;
        }
        return false;
    };

    auto mesh_block = [&](const PendingBlock& pb) {
        const std::size_t count = static_cast<std::size_t>(pb.size[0] * pb.size[1] * pb.size[2]);
        local.assign(count, 0.f);
        std::vector<std::uint8_t> is_exact(count, 0);
        for (std::size_t i = 0; i < pb.exact.size(); ++i) {
            const std::int64_t s = pb.src[i];
            local[pb.exact[i]] = s >= 0 ? values[static_cast<std::size_t>(s)] : cached[static_cast<std::size_t>(-s - 1)];
            is_exact[pb.exact[i]] = 1;
        }
        for (long x = 0; x < pb.size[0]; ++x)
            for (long y = 0; y < pb.size[1]; ++y)
                for (long z = 0; z < pb.size[2]; ++z) {
                    const std::size_t i = (static_cast<std::size_t>(x) * static_cast<std::size_t>(pb.size[1]) + static_cast<std::size_t>(y)) *
                                              static_cast<std::size_t>(pb.size[2]) + static_cast<std::size_t>(z);
                    const long fx = pb.lo[0] + x, fy = pb.lo[1] + y, fz = pb.lo[2] + z;
                    const float v = is_exact[i] ? local[i] : interp(fx, fy, fz);
                    // Relative to the (local) level, negative inside; never exactly on it (coincident
                    // vertices), deterministic per point so block seams agree.
                    float g = rel(v, flevel(fx, fy, fz));
                    if (std::fabs(g) < kLevelMargin) g = g < 0.f ? -kLevelMargin : kLevelMargin;
                    local[i] = g;
                }
        if (dmc) {
            DmcBlockView view;
            view.values = local.data();
            long elo[3], ehi[3];
            for (int a = 0; a < 3; ++a) {
                view.origin[a] = pb.lo[a];
                view.size[a] = pb.size[a];
                elo[a] = K * pb.c0[a];
                ehi[a] = pb.c1[a] >= static_cast<long>(m) ? nfl : K * pb.c1[a];
            }
            builder.add_block(view, elo, ehi);
        } else {
            ScalarGrid g;
            g.values = local.data();
            g.nx = static_cast<std::size_t>(pb.size[0]);
            g.ny = static_cast<std::size_t>(pb.size[1]);
            g.nz = static_cast<std::size_t>(pb.size[2]);
            for (int a = 0; a < 3; ++a) {
                g.min[a] = static_cast<float>(pb.lo[a]);
                g.max[a] = static_cast<float>(pb.lo[a] + pb.size[a] - 1);
            }
            Mesh part = marching_cubes(g, mo);
            std::vector<std::uint32_t> remap(part.vertices.size());
            for (std::size_t v = 0; v < part.vertices.size(); ++v) {
                const MeshVertex& p = part.vertices[v];
                const float c[3] = {p.x, p.y, p.z};
                bool on_seam = false;
                for (int a = 0; a < 3; ++a)
                    on_seam |= c[a] == static_cast<float>(pb.lo[a]) || c[a] == static_cast<float>(pb.lo[a] + pb.size[a] - 1);
                std::uint64_t key = 0;
                if (on_seam && seam_key(p, &key)) {
                    auto it = seam.find(key);
                    if (it != seam.end()) { remap[v] = it->second; continue; }
                    remap[v] = static_cast<std::uint32_t>(mc_mesh.vertices.size());
                    seam.emplace(key, remap[v]);
                } else {
                    remap[v] = static_cast<std::uint32_t>(mc_mesh.vertices.size());
                }
                mc_mesh.vertices.push_back(p);
            }
            for (const auto& f : part.faces) {
                const std::uint32_t a = remap[f[0]], c = remap[f[1]], d = remap[f[2]];
                if (a == c || c == d || a == d) continue;
                mc_mesh.faces.push_back({a, c, d});
            }
        }
        ++st.blocks_meshed;
    };
    auto flush = [&]() -> bool {
        if (pending.empty()) return true;
        if (!points.empty() && !query_points(query, points, &values, 1u << 15, error)) return false;
        st.queried += points.size() / 3;
        for (const auto& [key, qi] : seam_pending) seam_vals.emplace(key, values[qi]);
        seam_pending.clear();
        for (const PendingBlock& pb : pending) mesh_block(pb);
        cached.clear();
        blocks_done += pending.size();
        if (o.progress) o.progress(blocks_done, st.blocks);
        pending.clear();
        points.clear();
        return true;
    };

    std::size_t skipped_blocks = 0;
    const std::uint64_t plane = static_cast<std::uint64_t>(nf) * nf;
    for (long bx = 0; bx < nb; ++bx) {
        // Seam values below this x slab are not needed any more (regions start at K * c0 - 1).
        const std::uint64_t keep_from = static_cast<std::uint64_t>(std::max(0L, bx * KB - 1));
        for (auto it = seam_vals.begin(); it != seam_vals.end();)
            it = it->first / plane < keep_from ? seam_vals.erase(it) : std::next(it);
        for (long by = 0; by < nb; ++by)
            for (long bz = 0; bz < nb; ++bz) {
                PendingBlock pb;
                const long bi[3] = {bx, by, bz};
                for (int a = 0; a < 3; ++a) {
                    pb.c0[a] = bi[a] * B;
                    pb.c1[a] = std::min(static_cast<long>(m), pb.c0[a] + B);
                }
                bool any = o.dense;
                for (long x = pb.c0[0] - 1; x <= pb.c1[0] && !any; ++x)
                    for (long y = pb.c0[1] - 1; y <= pb.c1[1] && !any; ++y)
                        for (long z = pb.c0[2] - 1; z <= pb.c1[2] && !any; ++z) any = band_cell(x, y, z);
                if (!any) {
                    ++skipped_blocks;
                    continue;
                }
                for (int a = 0; a < 3; ++a) {
                    pb.lo[a] = dmc ? std::max(0L, K * pb.c0[a] - 1) : K * pb.c0[a];
                    const long hi = std::min(nfl - 1, K * pb.c1[a]);
                    pb.size[a] = hi - pb.lo[a] + 1;
                }
                for (long x = 0; x < pb.size[0]; ++x)
                    for (long y = 0; y < pb.size[1]; ++y)
                        for (long z = 0; z < pb.size[2]; ++z) {
                            const long fx = pb.lo[0] + x, fy = pb.lo[1] + y, fz = pb.lo[2] + z;
                            if (!exact_point(fx, fy, fz)) continue;
                            pb.exact.push_back(static_cast<std::uint32_t>((x * pb.size[1] + y) * pb.size[2] + z));
                            const bool shared = shared_point(fx, fy, fz);
                            const std::uint64_t key = shared ? (static_cast<std::uint64_t>(fx) * nf + static_cast<std::uint64_t>(fy)) * nf + static_cast<std::uint64_t>(fz) : 0;
                            if (shared) {
                                if (auto it = seam_vals.find(key); it != seam_vals.end()) {
                                    cached.push_back(it->second);
                                    pb.src.push_back(-static_cast<std::int64_t>(cached.size()));
                                    continue;
                                }
                                if (auto it = seam_pending.find(key); it != seam_pending.end()) {
                                    pb.src.push_back(static_cast<std::int64_t>(it->second));
                                    continue;
                                }
                            }
                            const auto qi = static_cast<std::uint32_t>(points.size() / 3);
                            if (shared) seam_pending.emplace(key, qi);
                            pb.src.push_back(static_cast<std::int64_t>(qi));
                            points.push_back(coord(b, nf, static_cast<std::size_t>(fx)));
                            points.push_back(coord(b, nf, static_cast<std::size_t>(fy)));
                            points.push_back(coord(b, nf, static_cast<std::size_t>(fz)));
                        }
                pending.push_back(std::move(pb));
                if (points.size() / 3 >= o.batch_points && !flush()) return false;
            }
    }
    if (!flush()) return false;
    blocks_done += skipped_blocks;
    if (o.progress) o.progress(st.blocks, st.blocks);

    if (dmc) {
        st.skipped_quads = builder.skipped_quads();
        *out = builder.take();
    } else {
        const float s = 2 * b / static_cast<float>(nf - 1);
        for (auto& v : mc_mesh.vertices) {
            v.x = -b + v.x * s;
            v.y = -b + v.y * s;
            v.z = -b + v.z * s;
        }
        *out = std::move(mc_mesh);
    }
    if (stats) *stats = st;
    return true;
}

}  // namespace gufo::triposg
