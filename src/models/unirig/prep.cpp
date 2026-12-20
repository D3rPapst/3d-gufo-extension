// UniRig CPU side (see prep.hpp). Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/unirig/prep.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gufo::unirig {
namespace {

// Static k-d tree over 3D points (double distances), k nearest / nearest within a radius.
class KdTree {
public:
    explicit KdTree(const std::vector<Vec3>& p) : p_(p), idx_(p.size()) {
        std::iota(idx_.begin(), idx_.end(), 0);
        if (!idx_.empty()) build(0, static_cast<int>(idx_.size()), 0);
    }
    // k nearest (sorted by distance), ties by index.
    void knn(const double q[3], int k, std::vector<std::pair<double, int>>* out) const {
        out->clear();
        heap_.clear();
        if (idx_.empty()) return;
        search(0, static_cast<int>(idx_.size()), 0, q, k);
        *out = heap_;
        std::sort(out->begin(), out->end());
        for (auto& e : *out) e.first = std::sqrt(e.first);
    }

private:
    void build(int lo, int hi, int depth) {
        if (hi - lo <= 8) return;
        const int axis = depth % 3, mid = (lo + hi) / 2;
        std::nth_element(idx_.begin() + lo, idx_.begin() + mid, idx_.begin() + hi,
                         [&](int a, int b) { return p_[a][axis] < p_[b][axis]; });
        build(lo, mid, depth + 1);
        build(mid + 1, hi, depth + 1);
    }
    void consider(int i, const double q[3], int k) const {
        const double dx = p_[i][0] - q[0], dy = p_[i][1] - q[1], dz = p_[i][2] - q[2];
        const double d = dx * dx + dy * dy + dz * dz;
        std::pair<double, int> e{d, i};
        if (static_cast<int>(heap_.size()) < k) {
            heap_.push_back(e);
            std::push_heap(heap_.begin(), heap_.end());
        } else if (e < heap_.front()) {
            std::pop_heap(heap_.begin(), heap_.end());
            heap_.back() = e;
            std::push_heap(heap_.begin(), heap_.end());
        }
    }
    void search(int lo, int hi, int depth, const double q[3], int k) const {
        if (hi - lo <= 8) {
            for (int i = lo; i < hi; ++i) consider(idx_[i], q, k);
            return;
        }
        const int axis = depth % 3, mid = (lo + hi) / 2;
        const int m = idx_[mid];
        const double diff = q[axis] - p_[m][axis];
        consider(m, q, k);
        const bool left_first = diff < 0;
        if (left_first) search(lo, mid, depth + 1, q, k);
        else search(mid + 1, hi, depth + 1, q, k);
        if (static_cast<int>(heap_.size()) < k || diff * diff <= heap_.front().first) {
            if (left_first) search(mid + 1, hi, depth + 1, q, k);
            else search(lo, mid, depth + 1, q, k);
        }
    }
    const std::vector<Vec3>& p_;
    std::vector<int> idx_;
    mutable std::vector<std::pair<double, int>> heap_;
};

double dist3(const Vec3& a, const Vec3& b) {
    const double dx = double(a[0]) - b[0], dy = double(a[1]) - b[1], dz = double(a[2]) - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

}  // namespace

// ------------------------------------------------------------------------------------------------
void compute_normals(const std::vector<Vec3>& v, const std::vector<Face>& f, std::vector<Vec3>* vn,
                     std::vector<Vec3>* fn) {
    fn->assign(f.size(), Vec3{0, 0, 0});
    std::vector<double> acc(v.size() * 3, 0.0);
    for (std::size_t t = 0; t < f.size(); ++t) {
        double p[3][3];
        for (int c = 0; c < 3; ++c)
            for (int a = 0; a < 3; ++a) p[c][a] = v[f[t][c]][a];
        const double e1[3] = {p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]};
        const double e2[3] = {p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]};
        double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double ln = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (ln > 0)
            for (double& x : n) x /= ln;
        else
            n[0] = n[1] = n[2] = 0;
        for (int a = 0; a < 3; ++a) (*fn)[t][a] = static_cast<float>(n[a]);
        for (int c = 0; c < 3; ++c) {
            const double* o = p[c];
            const double* b = p[(c + 1) % 3];
            const double* d = p[(c + 2) % 3];
            const double a1[3] = {b[0] - o[0], b[1] - o[1], b[2] - o[2]};
            const double a2[3] = {d[0] - o[0], d[1] - o[1], d[2] - o[2]};
            const double la = std::sqrt(a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2]);
            const double lb = std::sqrt(a2[0] * a2[0] + a2[1] * a2[1] + a2[2] * a2[2]);
            double cs = (a1[0] * a2[0] + a1[1] * a2[1] + a1[2] * a2[2]) / std::max(la * lb, 1e-300);
            cs = std::clamp(cs, -1.0, 1.0);
            const double ang = std::acos(cs);
            for (int a = 0; a < 3; ++a) acc[std::size_t(f[t][c]) * 3 + a] += n[a] * ang;
        }
    }
    vn->assign(v.size(), Vec3{0, 0, 0});
    for (std::size_t i = 0; i < v.size(); ++i) {
        const double* a = &acc[i * 3];
        const double ln = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        if (ln > 0)
            for (int k = 0; k < 3; ++k) (*vn)[i][k] = static_cast<float>(a[k] / ln);
    }
}

PreparedMesh prepare_mesh(const std::vector<Vec3>& pos, const std::vector<Face>& faces,
                          std::vector<std::int32_t>* weld_map) {
    PreparedMesh m;
    // glTF (Y up) -> Blender (Z up): (x, y, z) -> (x, -z, y); exact weld, first appearance order.
    struct Key {
        std::uint32_t b[3];
        bool operator==(const Key& o) const { return b[0] == o.b[0] && b[1] == o.b[1] && b[2] == o.b[2]; }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const {
            std::uint64_t h = k.b[0] * 0x9E3779B97F4A7C15ull;
            h ^= (k.b[1] + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2));
            h ^= (k.b[2] * 0xC2B2AE3D27D4EB4Full + (h << 6) + (h >> 2));
            return static_cast<std::size_t>(h);
        }
    };
    std::unordered_map<Key, std::int32_t, KeyHash> ids;
    ids.reserve(pos.size() * 2);
    std::vector<std::int32_t> map(pos.size());
    std::vector<Vec3> v;
    for (std::size_t i = 0; i < pos.size(); ++i) {
        Vec3 b{pos[i][0], -pos[i][2], pos[i][1]};
        if (b[1] == 0.f) b[1] = 0.f;   // -0 -> +0 so the bit key is unique
        Key k;
        std::memcpy(k.b, b.data(), 12);
        auto [it, fresh] = ids.emplace(k, static_cast<std::int32_t>(v.size()));
        if (fresh) v.push_back(b);
        map[i] = it->second;
    }
    m.faces.resize(faces.size());
    for (std::size_t t = 0; t < faces.size(); ++t)
        for (int c = 0; c < 3; ++c) m.faces[t][c] = map[faces[t][c]];
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (const auto& p : v)
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], double(p[a]));
            hi[a] = std::max(hi[a], double(p[a]));
        }
    double ext = 0;
    for (int a = 0; a < 3; ++a) {
        m.center[a] = (lo[a] + hi[a]) / 2;
        ext = std::max(ext, hi[a] - lo[a]);
    }
    m.scale = ext > 0 ? ext / 2 : 1.0;
    m.vertices.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
        for (int a = 0; a < 3; ++a) m.vertices[i][a] = static_cast<float>((v[i][a] - m.center[a]) / m.scale);
    compute_normals(m.vertices, m.faces, &m.vertex_normals, &m.face_normals);
    if (weld_map) *weld_map = std::move(map);
    return m;
}

// ------------------------------------------------------------------------------------------------
Random::Random(std::uint64_t seed) {
    std::uint64_t z = seed;
    for (auto& s : s_) {
        z += 0x9E3779B97F4A7C15ull;
        std::uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        s = x ^ (x >> 31);
    }
}
std::uint64_t Random::next() {
    const auto rotl = [](std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); };
    const std::uint64_t r = rotl(s_[1] * 5, 7) * 9;
    const std::uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return r;
}
double Random::uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
std::uint64_t Random::below(std::uint64_t n) { return n ? next() % n : 0; }

Samples sample_mix(const PreparedMesh& m, int num_samples, int vertex_samples, Random& rng,
                   const std::vector<float>& groups, int G) {
    Samples s;
    const std::size_t V = m.vertices.size();
    std::vector<std::int32_t> perm(V);
    std::iota(perm.begin(), perm.end(), 0);
    for (std::size_t i = V; i > 1; --i) std::swap(perm[i - 1], perm[rng.below(i)]);
    const int vs = static_cast<int>(std::min<std::size_t>(vertex_samples, V));
    const int rest = num_samples - vs;
    s.points.reserve(num_samples);
    s.normals.reserve(num_samples);
    if (G > 0) s.groups.reserve(std::size_t(num_samples) * G);
    for (int i = 0; i < vs; ++i) {
        s.points.push_back(m.vertices[perm[i]]);
        s.normals.push_back(m.vertex_normals[perm[i]]);
        if (G > 0)
            s.groups.insert(s.groups.end(), groups.begin() + std::size_t(perm[i]) * G,
                            groups.begin() + std::size_t(perm[i] + 1) * G);
    }
    // surface: face weight |cross|^2 (sampler.sample_surface)
    std::vector<double> cum(m.faces.size());
    double total = 0;
    for (std::size_t t = 0; t < m.faces.size(); ++t) {
        const Vec3& a = m.vertices[m.faces[t][0]];
        const Vec3& b = m.vertices[m.faces[t][1]];
        const Vec3& c = m.vertices[m.faces[t][2]];
        const double e1[3] = {double(b[0]) - a[0], double(b[1]) - a[1], double(b[2]) - a[2]};
        const double e2[3] = {double(c[0]) - a[0], double(c[1]) - a[1], double(c[2]) - a[2]};
        const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        total += n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        cum[t] = total;
    }
    for (int i = 0; i < rest && !m.faces.empty(); ++i) {
        const double pick = rng.uniform() * total;
        std::size_t t = std::lower_bound(cum.begin(), cum.end(), pick) - cum.begin();
        t = std::min(t, cum.size() - 1);
        double r1 = rng.uniform(), r2 = rng.uniform();
        if (r1 + r2 > 1.0) {
            r1 = std::abs(r1 - 1.0);
            r2 = std::abs(r2 - 1.0);
        }
        const Face& f = m.faces[t];
        Vec3 p;
        for (int a = 0; a < 3; ++a) {
            const double o = m.vertices[f[0]][a];
            p[a] = static_cast<float>(o + (m.vertices[f[1]][a] - o) * r1 + (m.vertices[f[2]][a] - o) * r2);
        }
        s.points.push_back(p);
        s.normals.push_back(m.face_normals[t]);
        if (G > 0)
            for (int g = 0; g < G; ++g) {
                const double o = groups[std::size_t(f[0]) * G + g];
                s.groups.push_back(static_cast<float>(o + (groups[std::size_t(f[1]) * G + g] - o) * r1 +
                                                      (groups[std::size_t(f[2]) * G + g] - o) * r2));
            }
    }
    return s;
}

std::vector<std::int32_t> farthest_points(const std::vector<Vec3>& p, int count) {
    const std::size_t n = p.size();
    std::vector<std::int32_t> out(count);
    std::vector<float> dist(n, std::numeric_limits<float>::infinity());
    std::size_t cur = 0;
    for (int i = 0; i < count; ++i) {
        out[i] = static_cast<std::int32_t>(cur);
        const Vec3 c = p[cur];
        float best = -1.f;
        std::size_t arg = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const float dx = p[j][0] - c[0], dy = p[j][1] - c[1], dz = p[j][2] - c[2];
            const float d = dx * dx + dy * dy + dz * dz;
            if (d < dist[j]) dist[j] = d;
            if (dist[j] > best) {
                best = dist[j];
                arg = j;
            }
        }
        cur = arg;
    }
    return out;
}

// ------------------------------------------------------------------------------------------------
std::vector<Vec3> voxelize_inside(const std::vector<Vec3>& v, const std::vector<Face>& f, int grid) {
    std::vector<double> c(grid);
    for (int i = 0; i < grid; ++i) c[i] = i * 2.0 / grid - 1.0 + 1.0 / grid;
    const std::size_t G2 = std::size_t(grid) * grid;
    std::vector<std::uint8_t> count(G2 * grid, 0);   // [x][y][z]
    for (int ax = 0; ax < 3; ++ax) {
        const int u = ax == 0 ? 1 : 0, w = ax == 2 ? 1 : 2;
        std::vector<double> lo(G2, std::numeric_limits<double>::infinity()), hi(G2, -std::numeric_limits<double>::infinity());
        for (const Face& t : f) {
            const double A[3] = {v[t[0]][0], v[t[0]][1], v[t[0]][2]};
            const double B[3] = {v[t[1]][0], v[t[1]][1], v[t[1]][2]};
            const double C[3] = {v[t[2]][0], v[t[2]][1], v[t[2]][2]};
            const double umin = std::min({A[u], B[u], C[u]}), umax = std::max({A[u], B[u], C[u]});
            const double wmin = std::min({A[w], B[w], C[w]}), wmax = std::max({A[w], B[w], C[w]});
            const int i0 = static_cast<int>(std::clamp(std::ceil((umin + 1 - 1.0 / grid) * grid / 2), 0.0, double(grid)));
            const int i1 = static_cast<int>(std::clamp(std::floor((umax + 1 - 1.0 / grid) * grid / 2), -1.0, double(grid - 1)));
            const int j0 = static_cast<int>(std::clamp(std::ceil((wmin + 1 - 1.0 / grid) * grid / 2), 0.0, double(grid)));
            const int j1 = static_cast<int>(std::clamp(std::floor((wmax + 1 - 1.0 / grid) * grid / 2), -1.0, double(grid - 1)));
            if (i1 < i0 || j1 < j0) continue;
            const double d = (B[u] - A[u]) * (C[w] - A[w]) - (C[u] - A[u]) * (B[w] - A[w]);
            if (!(std::abs(d) > 1e-20)) continue;
            for (int i = i0; i <= i1; ++i)
                for (int j = j0; j <= j1; ++j) {
                    const double pu = c[i], pw = c[j];
                    const double l1 = ((pu - A[u]) * (C[w] - A[w]) - (C[u] - A[u]) * (pw - A[w])) / d;
                    const double l2 = ((B[u] - A[u]) * (pw - A[w]) - (pu - A[u]) * (B[w] - A[w])) / d;
                    const double l0 = 1 - l1 - l2;
                    constexpr double eps = -1e-9;
                    if (l0 < eps || l1 < eps || l2 < eps) continue;
                    const double z = l0 * A[ax] + l1 * B[ax] + l2 * C[ax];
                    const std::size_t k = std::size_t(i) * grid + j;
                    lo[k] = std::min(lo[k], z);
                    hi[k] = std::max(hi[k], z);
                }
        }
        for (int i = 0; i < grid; ++i)
            for (int j = 0; j < grid; ++j) {
                const std::size_t k = std::size_t(i) * grid + j;
                if (!(lo[k] <= hi[k])) continue;
                for (int s = 0; s < grid; ++s) {
                    if (c[s] < lo[k] || c[s] > hi[k]) continue;
                    int xyz[3];
                    xyz[ax] = s;
                    xyz[u] = i;
                    xyz[w] = j;
                    ++count[(std::size_t(xyz[0]) * grid + xyz[1]) * grid + xyz[2]];
                }
            }
    }
    std::vector<Vec3> out;
    for (int x = 0; x < grid; ++x)
        for (int y = 0; y < grid; ++y)
            for (int z = 0; z < grid; ++z)
                if (count[(std::size_t(x) * grid + y) * grid + z] >= 2)
                    out.push_back(Vec3{float(c[x]), float(c[y]), float(c[z])});
    return out;
}

bool voxel_skin(const PreparedMesh& m, const std::vector<Vec3>& joints, const VoxelSkinOptions& o,
                std::vector<float>* skin_out, std::size_t* voxel_count, std::string* error) {
    const int grid = o.grid;
    const std::vector<Vec3>& V = m.vertices;
    const std::size_t N = V.size();
    const int J = static_cast<int>(joints.size());
    if (J == 0 || N == 0) {
        if (error) *error = "voxel_skin: empty mesh or skeleton";
        return false;
    }
    const std::vector<Vec3> gc = voxelize_inside(V, m.faces, grid);
    const std::size_t M = gc.size();
    if (voxel_count) *voxel_count = M;
    const double cell = 2.0 / grid, link = cell * 1.001;
    // directed edges (src, dst) -> summed weight (scipy csr sums duplicates)
    std::vector<std::pair<std::uint64_t, double>> e;
    e.reserve(m.faces.size() * 3 + M * 7 + N);
    auto add = [&](std::uint32_t a, std::uint32_t b, double w) { e.push_back({(std::uint64_t(a) << 32) | b, w}); };
    // close vertices: 4-NN, others with 0 < d < link_dis * 1.001
    {
        KdTree vt(V);
        std::vector<std::pair<double, int>> nn;
        // only vertices with a neighbour that close matter; the kd query is cheap enough.
        for (std::size_t i = 0; i < N; ++i) {
            const double q[3] = {V[i][0], V[i][1], V[i][2]};
            vt.knn(q, 4, &nn);
            for (std::size_t k = 1; k < nn.size(); ++k)
                if (nn[k].first > 0 && nn[k].first < o.link_dis * 1.001) add(std::uint32_t(i), std::uint32_t(nn[k].second), nn[k].first);
        }
        // grids -> nearest vertex
        for (std::size_t g = 0; g < M; ++g) {
            const double q[3] = {gc[g][0], gc[g][1], gc[g][2]};
            vt.knn(q, 1, &nn);
            if (!nn.empty() && nn[0].first > 0 && nn[0].first < link)
                add(std::uint32_t(N + g), std::uint32_t(nn[0].second), nn[0].first);
        }
    }
    for (const Face& t : m.faces) {
        add(t[0], t[1], dist3(V[t[0]], V[t[1]]));
        add(t[1], t[2], dist3(V[t[1]], V[t[2]]));
        add(t[2], t[0], dist3(V[t[2]], V[t[0]]));
    }
    // grid -> its face neighbours (the 6 nearest within 2/grid*1.001)
    {
        std::vector<std::int32_t> at(std::size_t(grid) * grid * grid, -1);
        auto index = [&](double x) { return static_cast<int>(std::lround((x + 1.0 - 1.0 / grid) * grid / 2)); };
        std::vector<std::array<int, 3>> gi(M);
        for (std::size_t g = 0; g < M; ++g) {
            gi[g] = {index(gc[g][0]), index(gc[g][1]), index(gc[g][2])};
            at[(std::size_t(gi[g][0]) * grid + gi[g][1]) * grid + gi[g][2]] = static_cast<std::int32_t>(g);
        }
        static const int off[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
        for (std::size_t g = 0; g < M; ++g)
            for (const auto& d : off) {
                const int x = gi[g][0] + d[0], y = gi[g][1] + d[1], z = gi[g][2] + d[2];
                if (x < 0 || y < 0 || z < 0 || x >= grid || y >= grid || z >= grid) continue;
                const std::int32_t h = at[(std::size_t(x) * grid + y) * grid + z];
                if (h < 0) continue;
                const double dd = dist3(gc[g], gc[h]);
                if (dd > 0 && dd < link) add(std::uint32_t(N + g), std::uint32_t(N + h), dd * o.grid_weight);
            }
    }
    std::sort(e.begin(), e.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    // undirected adjacency (both directions; Dijkstra keeps the cheaper one)
    const std::size_t T = N + M;
    std::vector<std::uint32_t> deg(T + 1, 0);
    std::vector<std::pair<std::uint64_t, double>> u;
    u.reserve(e.size());
    for (std::size_t i = 0; i < e.size();) {
        std::size_t j = i;
        double w = 0;
        while (j < e.size() && e[j].first == e[i].first) w += e[j++].second;
        u.push_back({e[i].first, w});
        i = j;
    }
    e.clear();
    e.shrink_to_fit();
    for (const auto& x : u) {
        ++deg[x.first >> 32];
        ++deg[x.first & 0xFFFFFFFFu];
    }
    std::vector<std::uint64_t> start(T + 1, 0);
    for (std::size_t i = 0; i < T; ++i) start[i + 1] = start[i] + deg[i];
    std::vector<std::uint32_t> to(start[T]);
    std::vector<double> wt(start[T]);
    std::vector<std::uint64_t> fill(start.begin(), start.end() - 1);
    for (const auto& x : u) {
        const std::uint32_t a = std::uint32_t(x.first >> 32), b = std::uint32_t(x.first & 0xFFFFFFFFu);
        to[fill[a]] = b;
        wt[fill[a]++] = x.second;
        to[fill[b]] = a;
        wt[fill[b]++] = x.second;
    }
    u.clear();
    u.shrink_to_fit();
    // joints -> nearest combined node
    std::vector<std::uint32_t> src(J);
    for (int j = 0; j < J; ++j) {
        double best = 1e300;
        std::uint32_t arg = 0;
        for (std::size_t i = 0; i < T; ++i) {
            const Vec3& p = i < N ? V[i] : gc[i - N];
            const double dx = double(p[0]) - joints[j][0], dy = double(p[1]) - joints[j][1], dz = double(p[2]) - joints[j][2];
            const double d = dx * dx + dy * dy + dz * dz;
            if (d < best) {
                best = d;
                arg = std::uint32_t(i);
            }
        }
        src[j] = arg;
    }
    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> dis(std::size_t(J) * N, kInf);
    std::atomic<bool> cancelled{false};
#ifdef _OPENMP
    const int threads = o.threads > 0 ? o.threads : omp_get_max_threads();
#endif
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int j = 0; j < J; ++j) {
        if (cancelled || (o.cancel && o.cancel->load())) {
            cancelled = true;
            continue;
        }
        std::vector<double> d(T, kInf);
        using Item = std::pair<double, std::uint32_t>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
        d[src[j]] = 0;
        pq.push({0.0, src[j]});
        while (!pq.empty()) {
            const auto [dd, x] = pq.top();
            pq.pop();
            if (dd > d[x]) continue;
            for (std::uint64_t k = start[x]; k < start[x + 1]; ++k) {
                const double nd = dd + wt[k];
                if (nd < d[to[k]]) {
                    d[to[k]] = nd;
                    pq.push({nd, to[k]});
                }
            }
        }
        std::copy(d.begin(), d.begin() + N, dis.begin() + std::size_t(j) * N);
    }
    if (cancelled) {
        if (error) *error = "the job was cancelled";
        return false;
    }
    // unreachable vertices: euclidean distance to the min(J, 3) nearest joints
    {
        KdTree jt(joints);
        std::vector<std::pair<double, int>> nn;
        const int k = std::min(J, 3);
        for (std::size_t i = 0; i < N; ++i) {
            bool any = false;
            for (int j = 0; j < J && !any; ++j) any = std::isfinite(dis[std::size_t(j) * N + i]);
            if (any) continue;
            const double q[3] = {V[i][0], V[i][1], V[i][2]};
            jt.knn(q, k, &nn);
            for (const auto& x : nn) dis[std::size_t(x.second) * N + i] = x.first;
        }
    }
    double maxd = 0;
    for (double x : dis)
        if (std::isfinite(x)) maxd = std::max(maxd, x);
    skin_out->assign(N * J, 0.f);
    const double a = o.alpha;
    std::vector<double> row(J);
    for (std::size_t i = 0; i < N; ++i) {
        double sum = 0;
        for (int j = 0; j < J; ++j) {
            double d = dis[std::size_t(j) * N + i];
            if (!std::isfinite(d)) d = maxd;
            d = std::max(d, 1e-6);
            const double s = 1.0 / ((1 - a) * d + a * d * d);
            row[j] = s * s;
            sum += row[j];
        }
        for (int j = 0; j < J; ++j) {
            double s = row[j] / sum;
            if (!std::isfinite(s)) s = 0;
            (*skin_out)[i * J + j] = static_cast<float>(s);
        }
    }
    return true;
}

std::vector<float> reskin(const std::vector<Vec3>& samples, const std::vector<float>& ss, const PreparedMesh& m,
                          const std::vector<int>& parents, int J, double alpha, double threshold) {
    const std::size_t N = m.vertices.size();
    std::vector<double> skin(N * J);
    {
        KdTree tree(samples);
        std::vector<std::pair<double, int>> nn;
        double col[7];
        for (std::size_t i = 0; i < N; ++i) {
            const double q[3] = {m.vertices[i][0], m.vertices[i][1], m.vertices[i][2]};
            tree.knn(q, 7, &nn);
            const int k = static_cast<int>(nn.size());
            for (int j = 0; j < J; ++j) {
                for (int t = 0; t < k; ++t) col[t] = ss[std::size_t(nn[t].second) * J + j];
                std::sort(col, col + k);
                skin[i * J + j] = (k % 2) ? col[k / 2] : 0.5 * (col[k / 2 - 1] + col[k / 2]);
            }
        }
    }
    // one diffusion step (numpy's buffered fancy "+=": for each target row the last edge wins)
    std::vector<double> sum = skin;
    for (int i = J - 1; i >= 0; --i)
        if (parents[i] >= 0)
            for (std::size_t v = 0; v < N; ++v) sum[v * J + parents[i]] += sum[v * J + i];
    const std::size_t F = m.faces.size();
    std::vector<std::int64_t> last(N, -1);   // index into the 6F edge list
    auto edge = [&](std::int64_t e, std::int32_t* a, std::int32_t* b) {
        const std::int64_t block = e / std::int64_t(F), t = e % std::int64_t(F);
        const Face& f = m.faces[t];
        static const int pa[6] = {0, 1, 2, 1, 2, 0}, pb[6] = {1, 2, 0, 0, 1, 2};
        *a = f[pa[block]];
        *b = f[pb[block]];
    };
    for (std::int64_t e = 0; e < std::int64_t(6 * F); ++e) {
        std::int32_t a, b;
        edge(e, &a, &b);
        last[b] = e;
    }
    std::vector<double> nsk(N * J, 0.0), nco(N * J, 0.0);
    for (std::size_t v = 0; v < N; ++v) {
        if (last[v] < 0) continue;
        std::int32_t a, b;
        edge(last[v], &a, &b);
        const double co = std::exp(-dist3(m.vertices[a], m.vertices[b]) * alpha);
        for (int j = 0; j < J; ++j) {
            const bool mask = sum[std::size_t(b) * J + j] < sum[std::size_t(a) * J + j];
            nsk[v * J + j] = mask ? sum[std::size_t(a) * J + j] * co : 0.0;
            nco[v * J + j] = mask ? co : 0.0;
        }
    }
    for (std::size_t k = 0; k < N * J; ++k) sum[k] = (sum[k] + nsk[k]) / (1.0 + nco[k]);
    for (int i = 0; i < J; ++i)
        if (parents[i] >= 0)
            for (std::size_t v = 0; v < N; ++v) sum[v * J + parents[i]] -= sum[v * J + i];
    std::vector<float> out(N * J);
    for (std::size_t v = 0; v < N; ++v) {
        double s = 0;
        for (int j = 0; j < J; ++j) s += sum[v * J + j];
        bool any = false;
        for (int j = 0; j < J; ++j) {
            skin[v * J + j] = sum[v * J + j] / s;
            any = any || skin[v * J + j] >= threshold;
        }
        double t = 0;
        for (int j = 0; j < J; ++j) {
            if (any && skin[v * J + j] < threshold) skin[v * J + j] = 0;
            t += skin[v * J + j];
        }
        for (int j = 0; j < J; ++j) out[v * J + j] = static_cast<float>(skin[v * J + j] / t);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------
std::uint64_t z_order_code(std::int64_t x, std::int64_t y, std::int64_t z, int depth) {
    std::uint64_t key = 0;
    for (int i = 0; i < depth; ++i) {
        key |= (std::uint64_t((x >> i) & 1) << (3 * i + 2)) | (std::uint64_t((y >> i) & 1) << (3 * i + 1)) |
               (std::uint64_t((z >> i) & 1) << (3 * i));
    }
    return key;
}

std::uint64_t hilbert_code(std::int64_t x, std::int64_t y, std::int64_t z, int nb) {
    // pointcept serialization/hilbert.py encode (Skilling), bit 0 = most significant
    std::uint8_t g[3][64];
    const std::int64_t loc[3] = {x, y, z};
    for (int d = 0; d < 3; ++d)
        for (int b = 0; b < nb; ++b) g[d][b] = static_cast<std::uint8_t>((loc[d] >> (nb - 1 - b)) & 1);
    for (int bit = 0; bit < nb; ++bit)
        for (int dim = 0; dim < 3; ++dim) {
            const std::uint8_t mask = g[dim][bit];
            for (int k = bit + 1; k < nb; ++k) g[0][k] ^= mask;
            for (int k = bit + 1; k < nb; ++k) {
                const std::uint8_t flip = (!mask) & (g[0][k] ^ g[dim][k]);
                g[dim][k] ^= flip;
                g[0][k] ^= flip;
            }
        }
    const int L = nb * 3;
    std::uint64_t code = 0;
    std::uint8_t acc = 0;
    for (int k = 0; k < L; ++k) {
        acc ^= g[k % 3][k / 3];   // flattened: bit-major, dim-minor; prefix xor = gray -> binary
        code |= std::uint64_t(acc) << (L - 1 - k);
    }
    return code;
}

PointGrid build_point_grid(const std::vector<Vec3>& p, float grid_size) {
    PointGrid g;
    const std::size_t n = p.size();
    float mn[3] = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                   std::numeric_limits<float>::infinity()};
    for (const auto& q : p)
        for (int a = 0; a < 3; ++a) mn[a] = std::min(mn[a], q[a]);
    g.coord.resize(n);
    std::int32_t mx = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a) {
            const float d = (p[i][a] - mn[a]) / grid_size;
            g.coord[i][a] = static_cast<std::int32_t>(std::trunc(d));
            mx = std::max(mx, g.coord[i][a]);
        }
    g.depth = 0;
    while ((std::int64_t(1) << g.depth) <= mx) ++g.depth;
    for (int o = 0; o < 4; ++o) {
        std::vector<std::uint64_t> code(n);
        for (std::size_t i = 0; i < n; ++i) {
            std::int64_t x = g.coord[i][0], y = g.coord[i][1], z = g.coord[i][2];
            if (o == 1 || o == 3) std::swap(x, y);
            code[i] = o < 2 ? z_order_code(x, y, z, g.depth) : hilbert_code(x, y, z, g.depth);
        }
        g.order[o].resize(n);
        std::iota(g.order[o].begin(), g.order[o].end(), 0);
        std::stable_sort(g.order[o].begin(), g.order[o].end(), [&](int a, int b) { return code[a] < code[b]; });
    }
    // submanifold neighbour tables
    auto key = [](std::int64_t x, std::int64_t y, std::int64_t z) { return ((x + 8) * 8192 + (y + 8)) * 8192 + (z + 8); };
    std::unordered_map<std::int64_t, std::int32_t> cell;
    cell.reserve(n * 2);
    for (std::size_t i = 0; i < n; ++i) cell.emplace(key(g.coord[i][0], g.coord[i][1], g.coord[i][2]), std::int32_t(i));
    for (int k : {5, 3}) {
        const int r = k / 2, taps = k * k * k;
        std::vector<std::int32_t>& t = k == 5 ? g.nbr5 : g.nbr3;
        t.assign(n * taps, -1);
        for (std::size_t i = 0; i < n; ++i) {
            int tap = 0;
            for (int a = 0; a < k; ++a)
                for (int b = 0; b < k; ++b)
                    for (int c = 0; c < k; ++c, ++tap) {
                        const auto it = cell.find(key(g.coord[i][0] + a - r, g.coord[i][1] + b - r, g.coord[i][2] + c - r));
                        if (it != cell.end()) t[i * taps + tap] = it->second;
                    }
        }
    }
    return g;
}

void michelangelo_features(const std::vector<Vec3>& p, const std::vector<Vec3>& n, std::vector<float>* out) {
    out->resize(p.size() * 54);
    for (std::size_t i = 0; i < p.size(); ++i) {
        float* o = out->data() + i * 54;
        for (int a = 0; a < 3; ++a) o[a] = p[i][a];
        for (int a = 0; a < 3; ++a)
            for (int k = 0; k < 8; ++k) {
                const float e = p[i][a] * static_cast<float>(1 << k);
                o[3 + a * 8 + k] = std::sin(e);
                o[27 + a * 8 + k] = std::cos(e);
            }
        for (int a = 0; a < 3; ++a) o[51 + a] = n[i][a];
    }
}

}  // namespace gufo::unirig
