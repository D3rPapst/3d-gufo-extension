// Direct3D-V3: CPU geometry (see geometry.hpp).
// Written with AI assistance (Claude Code), 2026-12-13.
#include "src/models/direct3d_v3/geometry.hpp"

#include "src/models/direct3d_v3/config.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <unordered_set>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gufo::direct3d_v3 {
namespace {

#include "src/models/direct3d_v3/mc_table.inc"

struct P3 {
    float x, y, z;
};
// floor(v) limited to [lo, hi] before the float -> int conversion; NaN gives lo.
inline int floor_between(float v, int lo, int hi) {
    if (!(v >= static_cast<float>(lo))) return lo;
    if (v >= static_cast<float>(hi)) return hi;
    return static_cast<int>(std::floor(v));
}
P3 sub(const P3& a, const P3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
P3 cross(const P3& a, const P3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
float dot(const P3& a, const P3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// voxel_kernel.cu overlapOnAxis: a zero axis never separates.
bool overlap_on_axis(const P3 tv[3], float half, const P3& axis) {
    if (axis.x == 0 && axis.y == 0 && axis.z == 0) return true;
    const float p0 = dot(tv[0], axis), p1 = dot(tv[1], axis), p2 = dot(tv[2], axis);
    const float mn = std::min(p0, std::min(p1, p2)), mx = std::max(p0, std::max(p1, p2));
    const float r = half * std::fabs(axis.x) + half * std::fabs(axis.y) + half * std::fabs(axis.z);
    return !(mn > r || mx < -r);
}

// triangleIntersectsCube of voxel_kernel.cu, cube_min = i / (D - 1) - 0.5 per axis.
bool triangle_cube(const P3 t[3], const P3& cube_min, int dim) {
    const float half = 0.5f / static_cast<float>(dim - 1);
    const P3 c{cube_min.x + half, cube_min.y + half, cube_min.z + half};
    const P3 tv[3] = {sub(t[0], c), sub(t[1], c), sub(t[2], c)};
    const P3 e0 = sub(tv[1], tv[0]), e1 = sub(tv[2], tv[1]), e2 = sub(tv[0], tv[2]);
    const P3 axes[13] = {{1, 0, 0},           {0, 1, 0},           {0, 0, 1},           cross(e0, e1),
                         {0, -e0.z, e0.y},    {0, -e1.z, e1.y},    {0, -e2.z, e2.y},    {e0.z, 0, -e0.x},
                         {e1.z, 0, -e1.x},    {e2.z, 0, -e2.x},    {-e0.y, e0.x, 0},    {-e1.y, e1.x, 0},
                         {-e2.y, e2.x, 0}};
    for (const P3& a : axes)
        if (!overlap_on_axis(tv, half, a)) return false;
    return true;
}

float sample_coord(int i, int dim) {
    // (float)i / (DIM - 1) - 0.5 in the kernel: float division, double subtraction, float store.
    return static_cast<float>(static_cast<double>(static_cast<float>(i) / static_cast<float>(dim - 1)) - 0.5);
}

void split_until(const std::array<P3, 3>& tri, float max_edge, std::vector<std::array<P3, 3>>* out) {
    std::vector<std::array<P3, 3>> stack{tri};
    while (!stack.empty()) {
        const auto t = stack.back();
        stack.pop_back();
        float len[3];
        for (int k = 0; k < 3; ++k) {
            const P3 d = sub(t[(k + 1) % 3], t[k]);
            len[k] = std::sqrt(dot(d, d));
        }
        const int longest = static_cast<int>(std::max_element(len, len + 3) - len);
        if (len[longest] <= max_edge) {
            out->push_back(t);
            continue;
        }
        const P3& a = t[longest];
        const P3& b = t[(longest + 1) % 3];
        const P3& c = t[(longest + 2) % 3];
        const P3 m{(a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f, (a.z + b.z) * 0.5f};
        stack.push_back({a, m, c});
        stack.push_back({m, b, c});
    }
}

}  // namespace

std::vector<PatchCoord> voxelize_patches(const Mesh& mesh, int resolution, int patch) {
    const int D = resolution, g = resolution / patch;
    const std::size_t cells = static_cast<std::size_t>(g) * g * g;
    const float max_edge = 4.f / static_cast<float>(D - 1);   // split triangles longer than 4 voxels
    const long long nf = static_cast<long long>(mesh.faces.size());
    int threads = 1;
#ifdef _OPENMP
    threads = std::max(1, omp_get_max_threads());
#endif
    std::vector<std::vector<unsigned char>> occupied(static_cast<std::size_t>(threads));
#pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& occ = occupied[static_cast<std::size_t>(tid)];
        occ.assign(cells, 0);
        std::vector<std::array<P3, 3>> parts;
#pragma omp for schedule(dynamic, 1024)
        for (long long f = 0; f < nf; ++f) {
            const auto& face = mesh.faces[static_cast<std::size_t>(f)];
            std::array<P3, 3> tri;
            bool finite = true;
            for (int k = 0; k < 3; ++k) {
                const auto& v = mesh.vertices[face[static_cast<std::size_t>(k)]];
                tri[static_cast<std::size_t>(k)] = {v.x, v.y, v.z};
                finite = finite && std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
            }
            if (!finite) continue;
            parts.clear();
            split_until(tri, max_edge, &parts);
            for (const auto& t : parts) {
                const float mn[3] = {std::min({t[0].x, t[1].x, t[2].x}), std::min({t[0].y, t[1].y, t[2].y}),
                                     std::min({t[0].z, t[1].z, t[2].z})};
                const float mx[3] = {std::max({t[0].x, t[1].x, t[2].x}), std::max({t[0].y, t[1].y, t[2].y}),
                                     std::max({t[0].z, t[1].z, t[2].z})};
                int lo[3], hi[3];
                for (int a = 0; a < 3; ++a) {
                    // limited before the conversion: coordinates far outside the grid select no cell
                    lo[a] = std::max(0, floor_between((mn[a] + 0.5f) * static_cast<float>(D - 1), -1, D + 1) - 1);
                    hi[a] = std::min(D - 1, floor_between((mx[a] + 0.5f) * static_cast<float>(D - 1), -2, D) + 1);
                }
                for (int i = lo[0]; i <= hi[0]; ++i)
                    for (int j = lo[1]; j <= hi[1]; ++j)
                        for (int k = lo[2]; k <= hi[2]; ++k) {
                            const P3 q{sample_coord(i, D), sample_coord(j, D), sample_coord(k, D)};
                            if (!triangle_cube(t.data(), q, D)) continue;
                            // voxel + its +1 neighbours, accumulated in patch space
                            const int pl[3] = {i / patch, j / patch, k / patch};
                            const int ph[3] = {std::min(i + 1, D - 1) / patch, std::min(j + 1, D - 1) / patch,
                                               std::min(k + 1, D - 1) / patch};
                            for (int cx = 0; cx < 2; ++cx)
                                for (int cy = 0; cy < 2; ++cy)
                                    for (int cz = 0; cz < 2; ++cz) {
                                        const std::size_t idx =
                                            (static_cast<std::size_t>(cx ? ph[0] : pl[0]) * g + (cy ? ph[1] : pl[1])) * g +
                                            (cz ? ph[2] : pl[2]);
                                        occ[idx] = 1;
                                    }
                        }
            }
        }
    }
    std::vector<PatchCoord> out;
    for (std::size_t c = 0; c < cells; ++c) {
        bool any = false;
        for (const auto& occ : occupied)
            if (!occ.empty() && occ[c]) {
                any = true;
                break;
            }
        if (any)
            out.push_back({static_cast<std::int32_t>(c / (static_cast<std::size_t>(g) * g)),
                           static_cast<std::int32_t>((c / g) % g), static_cast<std::int32_t>(c % g)});
    }
    return out;
}

bool fit_patches(const Mesh& mesh, int resolution, int patch, int max_tokens, FitResult* out, std::string* error) {
    if (mesh.vertices.empty() || mesh.faces.empty()) {
        if (error) *error = "Direct3D-V3: the coarse mesh is empty";
        return false;
    }
    float low[3] = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::infinity()};
    float high[3] = {-low[0], -low[1], -low[2]};
    for (const auto& v : mesh.vertices) {
        const float p[3] = {v.x, v.y, v.z};
        for (int a = 0; a < 3; ++a) {
            low[a] = std::min(low[a], p[a]);
            high[a] = std::max(high[a], p[a]);
        }
    }
    const float extent = std::max({high[0] - low[0], high[1] - low[1], high[2] - low[2]});
    if (!(extent > 0.f) || !std::isfinite(extent)) {
        if (error) *error = "Direct3D-V3: the coarse mesh has zero extent";
        return false;
    }
    const float f = kFitExtent / extent;
    float centre[3];
    for (int a = 0; a < 3; ++a) centre[a] = (low[a] + high[a]) / 2.f;
    Mesh fitted;
    fitted.faces = mesh.faces;
    fitted.vertices.resize(mesh.vertices.size());
    // The original shrinks by 0.99 per attempt (scale_k = 0.99^k, multiplied in float) and keeps
    // the first k whose patch count fits. Patches grow roughly with scale^2, so after the first
    // count we jump close to the predicted k and walk to the first fitting step from there (the
    // same k as stepping one by one unless the count is not monotonic right at the boundary).
    std::vector<float> scales{1.f};
    auto scale_at = [&](int k) {
        while (static_cast<int>(scales.size()) <= k) scales.push_back(scales.back() * kTokenShrink);
        return scales[static_cast<std::size_t>(k)];
    };
    int attempts = 0;
    auto patches_at = [&](int k, std::vector<PatchCoord>* coords) {
        const float scale = scale_at(k);
        for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
            const auto& v = mesh.vertices[i];
            fitted.vertices[i] = {((v.x - centre[0]) * f) * scale * 0.5f, ((v.y - centre[1]) * f) * scale * 0.5f,
                                  ((v.z - centre[2]) * f) * scale * 0.5f};
        }
        *coords = voxelize_patches(fitted, resolution, patch);
        ++attempts;
        return static_cast<int>(coords->size());
    };
    const float min_scale = 1.f / static_cast<float>(resolution - 1);
    std::vector<PatchCoord> coords;
    int k = 0;
    int n = patches_at(0, &coords);
    if (n == 0) {
        if (error) *error = "Direct3D-V3: no occupied patches at resolution " + std::to_string(resolution);
        return false;
    }
    if (n > max_tokens) {
        const double steps = std::log(std::sqrt(static_cast<double>(max_tokens) / n)) / std::log(static_cast<double>(kTokenShrink));
        k = std::max(1, static_cast<int>(std::ceil(steps)) - 2);
        // never jump past the step where the original would have given up
        while (k > 1 && scale_at(k - 1) < min_scale) --k;
        n = patches_at(k, &coords);
        if (n > 0 && n <= max_tokens) {
            std::vector<PatchCoord> before;
            while (k > 1) {   // walk back while the previous step fits too
                const int m = patches_at(k - 1, &before);
                if (m == 0 || m > max_tokens) break;
                --k;
                coords.swap(before);
                n = m;
            }
        } else {
            while (n == 0 || n > max_tokens) {
                if (n == 0) {
                    if (error) *error = "Direct3D-V3: no occupied patches at resolution " + std::to_string(resolution);
                    return false;
                }
                if (scale_at(k) < min_scale) {
                    if (error)
                        *error = "Direct3D-V3: at resolution " + std::to_string(resolution) + " the mesh needs at least " +
                                 std::to_string(n) + " tokens";
                    return false;
                }
                n = patches_at(++k, &coords);
            }
        }
    }
    out->coords = std::move(coords);
    out->scale = scale_at(k);
    out->attempts = attempts;
    return true;
}

WindowPartition window_partition(const std::vector<PatchCoord>& coords, int window, int shift) {
    WindowPartition p;
    const std::size_t n = coords.size();
    p.order.resize(n);
    if (n == 0) return p;
    int mx[3] = {0, 0, 0};
    for (const auto& c : coords) {
        mx[0] = std::max(mx[0], c.x + shift);
        mx[1] = std::max(mx[1], c.y + shift);
        mx[2] = std::max(mx[2], c.z + shift);
    }
    const long long nw[3] = {(mx[0] + window) / window, (mx[1] + window) / window, (mx[2] + window) / window};
    std::vector<long long> key(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& c = coords[i];
        key[i] = ((static_cast<long long>((c.x + shift) / window) * nw[1]) + (c.y + shift) / window) * nw[2] +
                 (c.z + shift) / window;
    }
    std::iota(p.order.begin(), p.order.end(), 0);
    std::stable_sort(p.order.begin(), p.order.end(), [&](std::int32_t a, std::int32_t b) { return key[static_cast<std::size_t>(a)] < key[static_cast<std::size_t>(b)]; });
    for (std::size_t i = 0; i < n; ++i) {
        if (i == 0 || key[static_cast<std::size_t>(p.order[i])] != key[static_cast<std::size_t>(p.order[i - 1])]) {
            p.starts.push_back(static_cast<std::int32_t>(i));
            p.lengths.push_back(0);
        }
        ++p.lengths.back();
    }
    return p;
}

std::vector<float> rope_angles(const std::vector<PatchCoord>& coords, int head_dim, float theta) {
    const int f = head_dim / 6, pairs = head_dim / 2;
    std::vector<float> freq(static_cast<std::size_t>(f));
    for (int i = 0; i < f; ++i) {
        // 1.0 / (10000 ** (arange(f) / f)) in float32
        const float e = static_cast<float>(i) / static_cast<float>(f);
        freq[static_cast<std::size_t>(i)] = 1.f / std::pow(theta, e);
    }
    std::vector<float> out(coords.size() * static_cast<std::size_t>(pairs), 0.f);
    for (std::size_t n = 0; n < coords.size(); ++n) {
        const int c[3] = {coords[n].x, coords[n].y, coords[n].z};
        for (int p = 0; p < 3 * f; ++p)
            out[n * static_cast<std::size_t>(pairs) + static_cast<std::size_t>(p)] =
                static_cast<float>(c[p / f]) * freq[static_cast<std::size_t>(p % f)];
        // pairs beyond 3 f (head_dim not divisible by 6) keep angle 0 like the padding
    }
    return out;
}

bool sparse_marching_cubes(const std::vector<PatchCoord>& coords, const float* sdf, int resolution, int patch,
                           float threshold, Mesh* out, McStats* stats, std::string* error) {
    out->vertices.clear();
    out->faces.clear();
    if (coords.empty()) {
        if (error) *error = "Direct3D-V3: the sparse SDF is empty";
        return false;
    }
    const int R = resolution, g = resolution / patch, pv = patch * patch * patch;
    std::vector<std::int32_t> patch_index(static_cast<std::size_t>(g) * g * g, -1);
    for (std::size_t n = 0; n < coords.size(); ++n)
        patch_index[(static_cast<std::size_t>(coords[n].x) * g + coords[n].y) * g + coords[n].z] = static_cast<std::int32_t>(n);
    // A sample exists when its patch exists and every coordinate is below R - 1.
    auto value = [&](int x, int y, int z, float* v) {
        if (x < 0 || y < 0 || z < 0 || x >= R - 1 || y >= R - 1 || z >= R - 1) return false;
        const std::int32_t n = patch_index[(static_cast<std::size_t>(x / patch) * g + y / patch) * g + z / patch];
        if (n < 0) return false;
        const int l = ((x % patch) * patch + (y % patch)) * patch + (z % patch);
        *v = sdf[static_cast<std::size_t>(n) * pv + l] - threshold;
        return true;
    };
    // Corner order of sparse_mc.surface_cells: offsets 0, 1, R + 1, R, R^2, R^2 + 1, R^2 + R + 1, R^2 + R
    // of the key x R^2 + y R + z.
    static constexpr int kCorner[8][3] = {{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0},
                                          {1, 0, 0}, {1, 0, 1}, {1, 1, 1}, {1, 1, 0}};
    static constexpr int kEdge[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
                                         {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    using Key = std::uint64_t;
    struct EdgeRef {
        Key a, b;      // sample keys, a < b
        float va, vb;  // threshold-subtracted values
    };
    const long long np = static_cast<long long>(coords.size());
    int threads = 1;
#ifdef _OPENMP
    threads = std::max(1, omp_get_max_threads());
#endif
    std::vector<std::vector<EdgeRef>> refs(static_cast<std::size_t>(threads));
    std::vector<std::size_t> samples(static_cast<std::size_t>(threads), 0), cubes(static_cast<std::size_t>(threads), 0);
    // Patches are cut into `threads` contiguous ranges so the concatenation keeps patch order.
    const long long per = (np + threads - 1) / threads;
#pragma omp parallel num_threads(threads)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& my = refs[static_cast<std::size_t>(tid)];
        const long long n0 = std::min<long long>(np, per * tid), n1 = std::min<long long>(np, n0 + per);
        for (long long n = n0; n < n1; ++n) {
            const auto& c = coords[static_cast<std::size_t>(n)];
            for (int l = 0; l < pv; ++l) {
                const int x = c.x * patch + l / (patch * patch), y = c.y * patch + (l / patch) % patch,
                          z = c.z * patch + l % patch;
                float v[8];
                if (!value(x, y, z, &v[0])) continue;
                ++samples[static_cast<std::size_t>(tid)];
                bool all = true;
                for (int k = 1; k < 8 && all; ++k) all = value(x + kCorner[k][0], y + kCorner[k][1], z + kCorner[k][2], &v[k]);
                if (!all) continue;
                int cs = 0;
                for (int k = 0; k < 8; ++k)
                    if (v[k] < 0.f) cs |= 1 << k;
                if (cs == 0 || cs == 255) continue;
                ++cubes[static_cast<std::size_t>(tid)];
                const signed char* row = kClassicTriTable[cs];
                for (int s = 0; s < 16 && row[s] >= 0; ++s) {
                    const int e = row[s];
                    const int ca = kEdge[e][0], cb = kEdge[e][1];
                    const Key ka = (static_cast<Key>(x + kCorner[ca][0]) * R + static_cast<Key>(y + kCorner[ca][1])) * R +
                                   static_cast<Key>(z + kCorner[ca][2]);
                    const Key kb = (static_cast<Key>(x + kCorner[cb][0]) * R + static_cast<Key>(y + kCorner[cb][1])) * R +
                                   static_cast<Key>(z + kCorner[cb][2]);
                    if (ka < kb) my.push_back({ka, kb, v[ca], v[cb]});
                    else my.push_back({kb, ka, v[cb], v[ca]});
                }
            }
        }
    }
    std::size_t total = 0;
    for (const auto& r : refs) total += r.size();
    if (stats) {
        stats->samples = 0;
        stats->cubes = 0;
        for (int t = 0; t < threads; ++t) {
            stats->samples += samples[static_cast<std::size_t>(t)];
            stats->cubes += cubes[static_cast<std::size_t>(t)];
        }
    }
    if (total == 0) {
        if (error) *error = "Direct3D-V3: no surface crosses the marching-cubes threshold";
        return false;
    }
    // Vertices: unique sample pairs in key order (torch.unique of min * n + max).
    std::vector<std::uint32_t> order(total);
    std::vector<const EdgeRef*> flat;
    flat.reserve(total);
    for (const auto& r : refs)
        for (const auto& e : r) flat.push_back(&e);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](std::uint32_t i, std::uint32_t j) {
        const EdgeRef& a = *flat[i];
        const EdgeRef& b = *flat[j];
        return a.a != b.a ? a.a < b.a : a.b < b.b;
    });
    std::vector<std::uint32_t> vertex_of(total);
    const float inv = 1.f / static_cast<float>(R - 1);
    for (std::size_t i = 0; i < total; ++i) {
        const EdgeRef& e = *flat[order[i]];
        if (i == 0 || e.a != flat[order[i - 1]]->a || e.b != flat[order[i - 1]]->b) {
            const float t = e.va / (e.va - e.vb);
            const float pa[3] = {static_cast<float>(e.a / (static_cast<Key>(R) * R)), static_cast<float>((e.a / R) % R),
                                 static_cast<float>(e.a % R)};
            const float pb[3] = {static_cast<float>(e.b / (static_cast<Key>(R) * R)), static_cast<float>((e.b / R) % R),
                                 static_cast<float>(e.b % R)};
            float p[3];
            for (int a = 0; a < 3; ++a)   // torch.lerp
                p[a] = t < 0.5f ? pa[a] + t * (pb[a] - pa[a]) : pb[a] - (pb[a] - pa[a]) * (1.f - t);
            out->vertices.push_back({p[0] * inv - 0.5f, p[1] * inv - 0.5f, p[2] * inv - 0.5f});
        }
        vertex_of[order[i]] = static_cast<std::uint32_t>(out->vertices.size() - 1);
    }
    out->faces.resize(total / 3);
    for (std::size_t f = 0; f < total / 3; ++f)
        out->faces[f] = {vertex_of[3 * f], vertex_of[3 * f + 1], vertex_of[3 * f + 2]};
    return true;
}

namespace {

std::uint64_t edge_key(std::uint32_t a, std::uint32_t b) {
    return (static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
}

struct EdgeTable {
    // Directed edges e = side * F + f (side 0: v0 v1, 1: v1 v2, 2: v2 v0), grouped by undirected key.
    std::vector<std::uint64_t> keys;          // unique undirected keys, sorted
    std::vector<std::uint32_t> counts;        // occurrences per key
    std::vector<std::uint64_t> first;         // smallest directed edge index per key
};

EdgeTable group_edges(const Mesh& m) {
    const std::size_t F = m.faces.size();
    std::vector<std::pair<std::uint64_t, std::uint64_t>> all(3 * F);
    for (std::size_t side = 0; side < 3; ++side)
        for (std::size_t f = 0; f < F; ++f) {
            const auto& t = m.faces[f];
            all[side * F + f] = {edge_key(t[side], t[(side + 1) % 3]), side * F + f};
        }
    std::sort(all.begin(), all.end());
    EdgeTable e;
    for (std::size_t i = 0; i < all.size(); ++i) {
        if (i == 0 || all[i].first != all[i - 1].first) {
            e.keys.push_back(all[i].first);
            e.counts.push_back(0);
            e.first.push_back(all[i].second);
        }
        ++e.counts.back();
    }
    return e;
}

std::array<std::uint32_t, 2> directed(const Mesh& m, std::uint64_t edge) {
    const std::size_t F = m.faces.size();
    const std::size_t side = edge / F, f = edge % F;
    const auto& t = m.faces[f];
    return {t[side], t[(side + 1) % 3]};
}

double angle_score(const P3& prev, const P3& curr, const P3& next, const P3& normal) {
    const P3 v1 = sub(curr, prev), v2 = sub(next, curr);
    const float l1 = std::sqrt(dot(v1, v1)) + 1e-8f, l2 = std::sqrt(dot(v2, v2)) + 1e-8f;
    float d = -dot(v1, v2) / (l1 * l2);
    d = std::max(-1.f, std::min(1.f, d));
    float th = std::acos(d);
    if (dot(cross(v1, v2), normal) < 0.f) th = 2.f * 3.14159265358979323846f - th;
    return th;
}

}  // namespace

HoleStats fill_holes(Mesh* mesh, float max_edge) {
    HoleStats st;
    if (mesh->faces.empty()) return st;
    EdgeTable e = group_edges(*mesh);
    {
        const std::size_t F = mesh->faces.size();
        std::vector<std::uint8_t> boundary_count(F, 0);
        std::vector<bool> drop(F, false);
        for (std::size_t i = 0; i < e.keys.size(); ++i) {
            if (e.counts[i] == 1) ++boundary_count[e.first[i] % F];
            if (e.counts[i] > 2) drop[e.first[i] % F] = true;
        }
        for (std::size_t f = 0; f < F; ++f)
            if (boundary_count[f] == 2) drop[f] = true;
        std::size_t removed = 0;
        for (std::size_t f = 0; f < F; ++f) removed += drop[f] ? 1 : 0;
        if (removed) {
            std::vector<std::array<std::uint32_t, 3>> kept;
            kept.reserve(F - removed);
            for (std::size_t f = 0; f < F; ++f)
                if (!drop[f]) kept.push_back(mesh->faces[f]);
            mesh->faces = std::move(kept);
            st.removed_faces = removed;
            if (mesh->faces.empty()) return st;
            e = group_edges(*mesh);
        }
    }
    const std::size_t F = mesh->faces.size();
    // Boundary edges (in key order), without those of faces whose three edges are all boundary.
    std::vector<std::uint8_t> per_face(F, 0);
    for (std::size_t i = 0; i < e.keys.size(); ++i)
        if (e.counts[i] == 1) ++per_face[e.first[i] % F];
    std::map<std::uint32_t, std::vector<std::uint32_t>> edge_map;
    std::map<std::uint32_t, int> stat;
    for (std::size_t i = 0; i < e.keys.size(); ++i) {
        if (e.counts[i] != 1 || per_face[e.first[i] % F] >= 3) continue;
        const auto d = directed(*mesh, e.first[i]);
        const std::uint32_t a = d[1], b = d[0];   // reversed: the hole runs against the faces
        edge_map[a].push_back(b);
        stat[a] = 0;
        stat[b] = 0;
    }
    if (edge_map.empty()) return st;
    // build_boundary_loops1
    std::unordered_set<std::uint32_t> visited;
    std::vector<std::vector<std::uint32_t>> loops;
    for (const auto& kv : edge_map) {
        const std::uint32_t start = kv.first;
        if (visited.count(start)) continue;
        std::vector<std::uint32_t> loop{start};
        std::unordered_set<std::uint32_t> temp{start};
        std::uint32_t curr = start;
        bool have_prev = false;
        long long next_v = -1;
        visited.insert(curr);
        while (true) {
            const auto it = edge_map.find(curr);
            if (it == edge_map.end() || it->second.empty()) break;
            const auto& nb = it->second;
            next_v = (nb.size() == 1 || !have_prev) ? nb[0] : nb[static_cast<std::size_t>(stat[curr] % 2)];
            if (temp.count(static_cast<std::uint32_t>(next_v))) break;
            loop.push_back(static_cast<std::uint32_t>(next_v));
            temp.insert(static_cast<std::uint32_t>(next_v));
            have_prev = true;
            curr = static_cast<std::uint32_t>(next_v);
        }
        if (next_v != static_cast<long long>(loop[0])) {
            if (next_v >= 0) stat[static_cast<std::uint32_t>(next_v)] += 1;
            continue;
        }
        if (loop.size() >= 3) {
            for (std::uint32_t v : loop) {
                stat[v] += 1;
                visited.insert(v);
            }
            loops.push_back(std::move(loop));
        }
    }
    st.loops = loops.size();
    std::unordered_set<std::uint64_t> existing(e.keys.begin(), e.keys.end());
    const double lim = static_cast<double>(max_edge) * max_edge;
    auto pos = [&](std::uint32_t v) {
        const auto& p = mesh->vertices[v];
        return P3{p.x, p.y, p.z};
    };
    auto within = [&](std::uint32_t a, std::uint32_t b) {
        const auto& p = mesh->vertices[a];
        const auto& q = mesh->vertices[b];
        const double dx = static_cast<double>(p.x) - q.x, dy = static_cast<double>(p.y) - q.y,
                     dz = static_cast<double>(p.z) - q.z;
        return dx * dx + dy * dy + dz * dz <= lim;
    };
    std::vector<std::array<std::uint32_t, 3>> added;
    for (auto loop : loops) {
        const std::size_t L = loop.size();
        bool ok = true;
        for (std::size_t i = 0; i < L && ok; ++i) ok = within(loop[i], loop[(i + 1) % L]);
        if (!ok) continue;
        P3 normal{0, 0, 0};
        for (std::size_t i = 0; i < L; ++i) {
            const P3 c = cross(pos(loop[i]), pos(loop[(i + 1) % L]));
            normal = {normal.x + c.x, normal.y + c.y, normal.z + c.z};
        }
        const float len = std::sqrt(dot(normal, normal)) + 1e-12f;
        normal = {normal.x / len, normal.y / len, normal.z / len};
        std::vector<std::array<std::uint32_t, 3>> tris;
        while (loop.size() > 2) {
            const std::size_t r = loop.size();
            double best = 1e9;
            long long bi = -1;
            for (std::size_t i = 0; i < r; ++i) {
                const std::uint32_t a = loop[(i + r - 1) % r], c = loop[i], b = loop[(i + 1) % r];
                if (!within(a, b)) continue;
                double s = angle_score(pos(a), pos(c), pos(b), normal);
                if (existing.count(edge_key(a, b))) s += 10.0;
                if (s < best) {
                    best = s;
                    bi = static_cast<long long>(i);
                }
            }
            if (bi < 0) {
                ok = false;
                break;
            }
            const std::size_t i = static_cast<std::size_t>(bi);
            tris.push_back({loop[(i + r - 1) % r], loop[i], loop[(i + 1) % r]});
            loop.erase(loop.begin() + static_cast<std::ptrdiff_t>(i));
        }
        if (!ok) continue;
        ++st.filled;
        added.insert(added.end(), tris.begin(), tris.end());
    }
    st.added_faces = added.size();
    mesh->faces.insert(mesh->faces.end(), added.begin(), added.end());
    return st;
}

}  // namespace gufo::direct3d_v3
