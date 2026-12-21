// TRELLIS.2: narrow-band dual-contouring remesh (see remesh.hpp).
// AI-assisted (Claude Code), 2026-12-21.
#include "src/models/trellis2/remesh.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace gufo::trellis2 {

namespace {

using Clock = std::chrono::steady_clock;
double SecondsSince(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

constexpr std::uint16_t kUnset = 0xFFFF;   // distance >= R (or never written)
constexpr float kQMax = 65534.f;

struct Brick {
    std::uint16_t q[512];        // quantised UDF: d / R * 65534
    std::uint64_t in[8];         // inside bits
    std::uint64_t ext[8];        // reached from the outside
};

inline bool GetBit(const std::uint64_t* w, int l) { return (w[l >> 6] >> (l & 63)) & 1u; }
inline void SetBit(std::uint64_t* w, int l) { w[l >> 6] |= std::uint64_t{1} << (l & 63); }

struct V3 { float x, y, z; };
inline V3 Sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline float Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 Cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

inline float SegmentDist2(V3 p, V3 a, V3 b) {
    const V3 ab = Sub(b, a), ap = Sub(p, a);
    const float l2 = Dot(ab, ab);
    float t = l2 > 0.f ? Dot(ap, ab) / l2 : 0.f;
    t = std::clamp(t, 0.f, 1.f);
    const V3 d{ap.x - t * ab.x, ap.y - t * ab.y, ap.z - t * ab.z};
    return Dot(d, d);
}

// Squared distance from p to triangle abc (Ericson, Real-Time Collision Detection 5.1.5).
inline float TriangleDist2(V3 p, V3 a, V3 b, V3 c) {
    const V3 ab = Sub(b, a), ac = Sub(c, a), ap = Sub(p, a);
    const float d1 = Dot(ab, ap), d2 = Dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) return Dot(ap, ap);
    const V3 bp = Sub(p, b);
    const float d3 = Dot(ab, bp), d4 = Dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) return Dot(bp, bp);
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
        const float v = d1 / (d1 - d3);
        const V3 d{ap.x - v * ab.x, ap.y - v * ab.y, ap.z - v * ab.z};
        return Dot(d, d);
    }
    const V3 cp = Sub(p, c);
    const float d5 = Dot(ab, cp), d6 = Dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) return Dot(cp, cp);
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
        const float w = d2 / (d2 - d6);
        const V3 d{ap.x - w * ac.x, ap.y - w * ac.y, ap.z - w * ac.z};
        return Dot(d, d);
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const V3 bc = Sub(c, b);
        const V3 d{bp.x - w * bc.x, bp.y - w * bc.y, bp.z - w * bc.z};
        return Dot(d, d);
    }
    const float denom = 1.f / (va + vb + vc);
    const float v = vb * denom, w = vc * denom;
    const V3 d{ap.x - ab.x * v - ac.x * w, ap.y - ab.y * v - ac.y * w, ap.z - ab.z * v - ac.z * w};
    return Dot(d, d);
}

inline int FloorDiv8(int v) { return v >= 0 ? v / 8 : -((-v + 7) / 8); }

// Corner order inside a cell: k = x + 2y + 4z; the six faces in cyclic corner order.
constexpr int kFaces[6][4] = {{0, 2, 6, 4}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 5, 7, 6}};
// The four cells around a grid edge leaving corner c along axis a, relative to the owner
// cell c - 1 + e_a (o_voxel / CuMesh order: wound so that the normal points to -a).
constexpr int kEdgeCells[3][4][3] = {
    {{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0}},
    {{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}},
    {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0}},
};

class Grid {
public:
    int nb[3] = {0, 0, 0};     // bricks per axis
    int n[3] = {0, 0, 0};      // corners per axis (8 * nb)
    int base[3] = {0, 0, 0};   // grid index of offset corner 0
    std::vector<std::int32_t> index;           // brick -> slot in bricks, -1 = not allocated
    std::vector<std::uint8_t> coarse_inside;   // unallocated bricks: 1 = cavity (inside)
    std::vector<std::uint8_t> coarse_ext;      // unallocated bricks: reached from the outside
    std::vector<Brick> bricks;
    std::uint16_t q_eps = 0;   // q < q_eps: inside

    std::size_t BrickLin(int bx, int by, int bz) const {
        return (static_cast<std::size_t>(bx) * static_cast<std::size_t>(nb[1]) + static_cast<std::size_t>(by)) * static_cast<std::size_t>(nb[2]) +
               static_cast<std::size_t>(bz);
    }
    void BrickXyz(std::size_t b, int* bx, int* by, int* bz) const {
        *bz = static_cast<int>(b % static_cast<std::size_t>(nb[2]));
        *by = static_cast<int>((b / static_cast<std::size_t>(nb[2])) % static_cast<std::size_t>(nb[1]));
        *bx = static_cast<int>(b / (static_cast<std::size_t>(nb[1]) * static_cast<std::size_t>(nb[2])));
    }
    bool InRange(int x, int y, int z) const { return x >= 0 && y >= 0 && z >= 0 && x < n[0] && y < n[1] && z < n[2]; }
    static int Local(int x, int y, int z) { return ((x & 7) * 8 + (y & 7)) * 8 + (z & 7); }
    Brick* Find(int x, int y, int z) {
        const std::int32_t i = index[BrickLin(x >> 3, y >> 3, z >> 3)];
        return i < 0 ? nullptr : &bricks[static_cast<std::size_t>(i)];
    }
    const Brick* Find(int x, int y, int z) const {
        const std::int32_t i = index[BrickLin(x >> 3, y >> 3, z >> 3)];
        return i < 0 ? nullptr : &bricks[static_cast<std::size_t>(i)];
    }
    bool Inside(int x, int y, int z) const {
        if (!InRange(x, y, z)) return false;
        const std::size_t b = BrickLin(x >> 3, y >> 3, z >> 3);
        const std::int32_t i = index[b];
        if (i < 0) return coarse_inside[b] != 0;
        return GetBit(bricks[static_cast<std::size_t>(i)].in, Local(x, y, z));
    }
    std::uint16_t Q(int x, int y, int z) const {
        if (!InRange(x, y, z)) return kUnset;
        const Brick* b = Find(x, y, z);
        return b ? b->q[Local(x, y, z)] : kUnset;
    }
    std::uint64_t Key(int x, int y, int z) const {
        return (static_cast<std::uint64_t>(x) * static_cast<std::uint64_t>(n[1]) + static_cast<std::uint64_t>(y)) * static_cast<std::uint64_t>(n[2]) +
               static_cast<std::uint64_t>(z);
    }
    void KeyXyz(std::uint64_t k, int* x, int* y, int* z) const {
        *z = static_cast<int>(k % static_cast<std::uint64_t>(n[2]));
        *y = static_cast<int>((k / static_cast<std::uint64_t>(n[2])) % static_cast<std::uint64_t>(n[1]));
        *x = static_cast<int>(k / (static_cast<std::uint64_t>(n[1]) * static_cast<std::uint64_t>(n[2])));
    }
    bool Mixed(int x, int y, int z) const {
        if (!InRange(x + 1, y + 1, z + 1)) return false;
        int ins = 0;
        for (int k = 0; k < 8; ++k) ins += Inside(x + (k & 1), y + ((k >> 1) & 1), z + (k >> 2));
        return ins > 0 && ins < 8;
    }
};

}  // namespace

Mesh remesh_narrow_band(const Mesh& in, const RemeshOptions& opt, RemeshStats* stats) {
    RemeshStats st;
    Mesh out;
    const int G = std::max(8, opt.resolution);
    st.resolution = G;
    if (in.faces.empty() || in.vertices.empty()) { if (stats) *stats = st; return out; }
    const float h = (opt.aabb_max - opt.aabb_min) / static_cast<float>(G);
    const float eps = std::max(0.25f, opt.band) * h;
    const float R = eps + 2.5f * h;   // distances beyond R are not stored (>= R)
    const float R2 = R * R;
    const float to_q = kQMax / R;

    // Bounding box of the referenced vertices.
    float bmin[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    float bmax[3] = {-bmin[0], -bmin[1], -bmin[2]};
    for (const auto& f : in.faces)
        for (auto vi : f) {
            const MeshVertex& v = in.vertices[vi];
            const float p[3] = {v.x, v.y, v.z};
            for (int d = 0; d < 3; ++d) { bmin[d] = std::min(bmin[d], p[d]); bmax[d] = std::max(bmax[d], p[d]); }
        }
    Grid g;
    const int rpad = static_cast<int>(std::ceil(R / h)) + 1;
    for (int d = 0; d < 3; ++d) {
        const int lo = static_cast<int>(std::floor((bmin[d] - opt.aabb_min) / h)) - rpad;
        const int hi = static_cast<int>(std::ceil((bmax[d] - opt.aabb_min) / h)) + rpad;
        const int b0 = FloorDiv8(lo) - 1, b1 = FloorDiv8(hi) + 1;
        g.nb[d] = b1 - b0 + 1;
        g.n[d] = g.nb[d] * 8;
        g.base[d] = b0 * 8;
    }
    const std::size_t nbricks = static_cast<std::size_t>(g.nb[0]) * static_cast<std::size_t>(g.nb[1]) * static_cast<std::size_t>(g.nb[2]);
    g.index.assign(nbricks, -1);
    g.coarse_inside.assign(nbricks, 0);
    g.coarse_ext.assign(nbricks, 0);
    g.q_eps = static_cast<std::uint16_t>(std::lround(eps * to_q));

    auto corner_pos = [&](int x, int y, int z) {
        return V3{opt.aabb_min + static_cast<float>(x + g.base[0]) * h, opt.aabb_min + static_cast<float>(y + g.base[1]) * h,
                  opt.aabb_min + static_cast<float>(z + g.base[2]) * h};
    };
    // Corner range (offset coordinates) within R of a triangle's box.
    auto tri_range = [&](const std::array<std::uint32_t, 3>& f, int* lo, int* hi) {
        for (int d = 0; d < 3; ++d) {
            float mn = std::numeric_limits<float>::max(), mx = -mn;
            for (auto vi : f) {
                const MeshVertex& v = in.vertices[vi];
                const float p = d == 0 ? v.x : (d == 1 ? v.y : v.z);
                mn = std::min(mn, p); mx = std::max(mx, p);
            }
            lo[d] = std::max(0, static_cast<int>(std::ceil((mn - R - opt.aabb_min) / h)) - g.base[d]);
            hi[d] = std::min(g.n[d] - 1, static_cast<int>(std::floor((mx + R - opt.aabb_min) / h)) - g.base[d]);
        }
    };

    // Long triangles (decimated or broken inputs) span many bricks: a brick is only visited when
    // its centre is within R + half its diagonal of the triangle.
    const float brick_reach = R + 0.5f * std::sqrt(3.f) * 7.5f * h;
    auto brick_near = [&](int bx, int by, int bz, V3 a, V3 b, V3 c) {
        const V3 centre = corner_pos(bx * 8, by * 8, bz * 8);
        const V3 p{centre.x + 3.5f * h, centre.y + 3.5f * h, centre.z + 3.5f * h};
        V3 n = Cross(Sub(b, a), Sub(c, a));
        const float d2 = Dot(n, n) > 1e-24f ? TriangleDist2(p, a, b, c) : std::min({SegmentDist2(p, a, b), SegmentDist2(p, b, c), SegmentDist2(p, c, a)});
        return d2 <= brick_reach * brick_reach;
    };
    // 1. Bricks touched by any triangle's R-box.
    auto t0 = Clock::now();
    {
        std::vector<std::uint8_t> touched(nbricks, 0);
        for (const auto& f : in.faces) {
            int lo[3], hi[3];
            tri_range(f, lo, hi);
            if (lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2]) continue;
            const V3 a{in.vertices[f[0]].x, in.vertices[f[0]].y, in.vertices[f[0]].z};
            const V3 b{in.vertices[f[1]].x, in.vertices[f[1]].y, in.vertices[f[1]].z};
            const V3 c{in.vertices[f[2]].x, in.vertices[f[2]].y, in.vertices[f[2]].z};
            for (int bx = lo[0] >> 3; bx <= hi[0] >> 3; ++bx)
                for (int by = lo[1] >> 3; by <= hi[1] >> 3; ++by)
                    for (int bz = lo[2] >> 3; bz <= hi[2] >> 3; ++bz)
                        if (brick_near(bx, by, bz, a, b, c)) touched[g.BrickLin(bx, by, bz)] = 1;
        }
        std::int32_t count = 0;
        for (std::size_t b = 0; b < nbricks; ++b)
            if (touched[b]) g.index[b] = count++;
        g.bricks.resize(static_cast<std::size_t>(count));
        for (Brick& b : g.bricks) {
            std::fill(std::begin(b.q), std::end(b.q), kUnset);
            std::fill(std::begin(b.in), std::end(b.in), std::uint64_t{0});
            std::fill(std::begin(b.ext), std::end(b.ext), std::uint64_t{0});
        }
        st.bricks = g.bricks.size();
    }

    // 2. Unsigned distance on the band corners. Thread t owns the bricks with bx % T == t, so no
    // two threads write the same corner.
    {
        const std::size_t F = in.faces.size();
#if defined(_OPENMP)
        const int T = opt.threads > 0 ? opt.threads : std::min(16, omp_get_max_threads());
#pragma omp parallel num_threads(T)
#endif
        {
            int t = 0, nt = 1;
#if defined(_OPENMP)
            t = omp_get_thread_num();
            nt = omp_get_num_threads();
#endif
            for (std::size_t fi = 0; fi < F; ++fi) {
                const auto& f = in.faces[fi];
                int lo[3], hi[3];
                tri_range(f, lo, hi);
                if (lo[0] > hi[0] || lo[1] > hi[1] || lo[2] > hi[2]) continue;
                const int bx0 = lo[0] >> 3, bx1 = hi[0] >> 3;
                bool mine = false;
                for (int bx = bx0; bx <= bx1 && !mine; ++bx) mine = bx % nt == t;
                if (!mine) continue;
                const V3 a{in.vertices[f[0]].x, in.vertices[f[0]].y, in.vertices[f[0]].z};
                const V3 b{in.vertices[f[1]].x, in.vertices[f[1]].y, in.vertices[f[1]].z};
                const V3 c{in.vertices[f[2]].x, in.vertices[f[2]].y, in.vertices[f[2]].z};
                V3 nrm = Cross(Sub(b, a), Sub(c, a));
                const float nl2 = Dot(nrm, nrm);
                const bool degenerate = !(nl2 > 1e-24f);
                if (!degenerate) { const float inv = 1.f / std::sqrt(nl2); nrm = {nrm.x * inv, nrm.y * inv, nrm.z * inv}; }
                const bool large = (hi[1] >> 3) - (lo[1] >> 3) > 1 || (hi[2] >> 3) - (lo[2] >> 3) > 1 || bx1 - bx0 > 1;
                for (int bx = bx0; bx <= bx1; ++bx) {
                    if (bx % nt != t) continue;
                    const int xs = std::max(lo[0], bx * 8), xe = std::min(hi[0], bx * 8 + 7);
                    for (int by = lo[1] >> 3; by <= hi[1] >> 3; ++by)
                    for (int bz = lo[2] >> 3; bz <= hi[2] >> 3; ++bz) {
                    if (large && !brick_near(bx, by, bz, a, b, c)) continue;
                    const int ys = std::max(lo[1], by * 8), ye = std::min(hi[1], by * 8 + 7);
                    const int zs = std::max(lo[2], bz * 8), ze = std::min(hi[2], bz * 8 + 7);
                    for (int x = xs; x <= xe; ++x)
                        for (int y = ys; y <= ye; ++y)
                            for (int z = zs; z <= ze; ++z) {
                                const V3 p = corner_pos(x, y, z);
                                if (!degenerate) {
                                    const float pd = Dot(Sub(p, a), nrm);
                                    if (pd * pd >= R2) continue;
                                }
                                const float d2 = degenerate ? std::min({SegmentDist2(p, a, b), SegmentDist2(p, b, c), SegmentDist2(p, c, a)})
                                                            : TriangleDist2(p, a, b, c);
                                if (!(d2 < R2)) continue;
                                const auto q = static_cast<std::uint16_t>(std::min(kQMax, std::sqrt(d2) * to_q));
                                Brick* br = g.Find(x, y, z);
                                if (!br) continue;
                                std::uint16_t& cur = br->q[Grid::Local(x, y, z)];
                                if (q < cur) cur = q;
                            }
                    }
                }
            }
        }
        for (Brick& b : g.bricks)
            for (int l = 0; l < 512; ++l)
                if (b.q[l] < g.q_eps) { SetBit(b.in, l); ++st.inside_corners; }
    }
    st.seconds_udf = SecondsSince(t0);

    // 3. Outside flood over unallocated bricks (as a whole) and band corners; everything not
    // reached is a cavity and becomes inside.
    t0 = Clock::now();
    if (opt.fill_cavities) {
        std::vector<std::uint64_t> queue;
        queue.reserve(1u << 20);
        constexpr std::uint64_t kBrickNode = std::uint64_t{1} << 63;
        auto push_corner = [&](int x, int y, int z) {
            Brick* br = g.Find(x, y, z);
            const int l = Grid::Local(x, y, z);
            if (GetBit(br->in, l) || GetBit(br->ext, l)) return;
            SetBit(br->ext, l);
            queue.push_back(g.Key(x, y, z));
        };
        auto push_brick = [&](std::size_t b) {
            if (g.coarse_ext[b]) return;
            g.coarse_ext[b] = 1;
            queue.push_back(kBrickNode | b);
        };
        push_brick(0);   // brick (0,0,0) is padding, never allocated
        std::size_t head = 0;
        while (head < queue.size()) {
            const std::uint64_t node = queue[head++];
            if (node & kBrickNode) {
                const std::size_t b = static_cast<std::size_t>(node & ~kBrickNode);
                int bc[3];
                g.BrickXyz(b, &bc[0], &bc[1], &bc[2]);
                for (int a = 0; a < 3; ++a)
                    for (int dir = -1; dir <= 1; dir += 2) {
                        int nbk[3] = {bc[0], bc[1], bc[2]};
                        nbk[a] += dir;
                        if (nbk[a] < 0 || nbk[a] >= g.nb[a]) continue;
                        const std::size_t nbl = g.BrickLin(nbk[0], nbk[1], nbk[2]);
                        if (g.index[nbl] < 0) { push_brick(nbl); continue; }
                        const int layer = dir > 0 ? 0 : 7;   // face layer of the neighbour touching this brick
                        for (int u = 0; u < 8; ++u)
                            for (int v = 0; v < 8; ++v) {
                                int c[3];
                                c[a] = nbk[a] * 8 + layer;
                                c[(a + 1) % 3] = nbk[(a + 1) % 3] * 8 + u;
                                c[(a + 2) % 3] = nbk[(a + 2) % 3] * 8 + v;
                                push_corner(c[0], c[1], c[2]);
                            }
                    }
            } else {
                int x, y, z;
                g.KeyXyz(node, &x, &y, &z);
                for (int a = 0; a < 3; ++a)
                    for (int dir = -1; dir <= 1; dir += 2) {
                        int c[3] = {x, y, z};
                        c[a] += dir;
                        if (!g.InRange(c[0], c[1], c[2])) continue;
                        const std::size_t nbl = g.BrickLin(c[0] >> 3, c[1] >> 3, c[2] >> 3);
                        if (g.index[nbl] < 0) push_brick(nbl);
                        else push_corner(c[0], c[1], c[2]);
                    }
            }
            if (head > (1u << 22) && head * 2 > queue.size()) {
                queue.erase(queue.begin(), queue.begin() + static_cast<std::ptrdiff_t>(head));
                head = 0;
            }
        }
        for (std::size_t b = 0; b < nbricks; ++b)
            if (g.index[b] < 0 && !g.coarse_ext[b]) g.coarse_inside[b] = 1;
        for (Brick& b : g.bricks)
            for (int l = 0; l < 512; ++l)
                if (!GetBit(b.in, l) && !GetBit(b.ext, l)) { SetBit(b.in, l); ++st.cavity_corners; }
    }
    st.seconds_flood = SecondsSince(t0);

    auto for_each_allocated_corner = [&](auto&& fn) {
        for (std::size_t b = 0; b < nbricks; ++b) {
            if (g.index[b] < 0) continue;
            int bx, by, bz;
            g.BrickXyz(b, &bx, &by, &bz);
            for (int l = 0; l < 512; ++l) fn(bx * 8 + (l >> 6), by * 8 + ((l >> 3) & 7), bz * 8 + (l & 7));
        }
    };

    // 4. Well-composed repair: only adds corners to the inside, so it terminates.
    t0 = Clock::now();
    if (opt.well_composed) {
        std::vector<std::uint64_t> work;   // cell keys (min corner)
        for_each_allocated_corner([&](int x, int y, int z) {
            if (g.Mixed(x, y, z)) work.push_back(g.Key(x, y, z));
        });
        auto flip = [&](int x, int y, int z) {
            Brick* br = g.InRange(x, y, z) ? g.Find(x, y, z) : nullptr;
            if (!br) return false;
            const int l = Grid::Local(x, y, z);
            SetBit(br->in, l);
            if (br->q[l] >= g.q_eps) br->q[l] = static_cast<std::uint16_t>(g.q_eps > 0 ? g.q_eps - 1 : 0);
            ++st.repaired_corners;
            for (int k = 0; k < 8; ++k) {
                const int cx = x - (k & 1), cy = y - ((k >> 1) & 1), cz = z - (k >> 2);
                if (cx >= 0 && cy >= 0 && cz >= 0) work.push_back(g.Key(cx, cy, cz));
            }
            return true;
        };
        while (!work.empty()) {
            const std::uint64_t k = work.back();
            work.pop_back();
            int x, y, z;
            g.KeyXyz(k, &x, &y, &z);
            if (!g.InRange(x + 1, y + 1, z + 1)) continue;
            bool s[8];
            std::uint16_t q[8];
            int ins = 0;
            for (int c = 0; c < 8; ++c) {
                const int cx = x + (c & 1), cy = y + ((c >> 1) & 1), cz = z + (c >> 2);
                s[c] = g.Inside(cx, cy, cz);
                q[c] = g.Q(cx, cy, cz);
                ins += s[c];
            }
            if (ins == 0 || ins == 8) continue;
            // Outside corners that would remove the critical configuration (closest first).
            int cand[6], nc = 0;
            for (const auto& f : kFaces) {
                if (s[f[0]] == s[f[2]] && s[f[1]] == s[f[3]] && s[f[0]] != s[f[1]]) {
                    if (s[f[0]]) { cand[0] = f[1]; cand[1] = f[3]; } else { cand[0] = f[0]; cand[1] = f[2]; }
                    nc = 2;
                    break;
                }
            }
            if (nc == 0 && (ins == 2 || ins == 6)) {
                const bool cls = ins == 2;   // the class with two members
                int first = -1;
                for (int c = 0; c < 8; ++c)
                    if (s[c] == cls) { first = c; break; }
                if (s[7 - first] == cls) {
                    if (cls) {   // two antipodal inside corners: connect them through a neighbour
                        for (int bit = 1; bit <= 4; bit <<= 1) { cand[nc++] = first ^ bit; cand[nc++] = (7 - first) ^ bit; }
                    } else {     // two antipodal outside corners: add one of them
                        cand[0] = first; cand[1] = 7 - first; nc = 2;
                    }
                }
            }
            if (nc == 0) continue;
            std::sort(cand, cand + nc, [&](int l, int r) { return q[l] < q[r]; });
            bool done = false;
            for (int i = 0; i < nc && !done; ++i) {
                const int c = cand[i];
                done = flip(x + (c & 1), y + ((c >> 1) & 1), z + (c >> 2));
            }
            if (done) work.push_back(k);
            else ++st.unresolved_cells;
        }
    }
    st.seconds_repair = SecondsSince(t0);

    // 5. Dual contouring: one vertex per crossed cell, one quad per crossed edge.
    t0 = Clock::now();
    std::vector<std::uint64_t> cells;
    for_each_allocated_corner([&](int x, int y, int z) {
        if (g.Mixed(x, y, z)) cells.push_back(g.Key(x, y, z));
    });
    std::sort(cells.begin(), cells.end());
    st.cells = cells.size();
    auto value = [&](int x, int y, int z) {   // UDF - eps
        const std::uint16_t q = g.Q(x, y, z);
        const float d = q == kUnset ? R : static_cast<float>(q) / to_q;
        return d - eps;
    };
    out.vertices.resize(cells.size());
    for (std::size_t i = 0; i < cells.size(); ++i) {
        int x, y, z;
        g.KeyXyz(cells[i], &x, &y, &z);
        double sum[3] = {0, 0, 0};
        int count = 0;
        for (int a = 0; a < 3; ++a)
            for (int u = 0; u <= 1; ++u)
                for (int v = 0; v <= 1; ++v) {
                    int c0[3];
                    c0[a] = 0; c0[(a + 1) % 3] = u; c0[(a + 2) % 3] = v;
                    int c1[3] = {c0[0], c0[1], c0[2]};
                    c1[a] = 1;
                    const bool s0 = g.Inside(x + c0[0], y + c0[1], z + c0[2]), s1 = g.Inside(x + c1[0], y + c1[1], z + c1[2]);
                    if (s0 == s1) continue;
                    const float v0 = value(x + c0[0], y + c0[1], z + c0[2]), v1 = value(x + c1[0], y + c1[1], z + c1[2]);
                    float t;
                    if ((v0 < 0.f) != (v1 < 0.f) && v0 != v1) t = std::clamp(v0 / (v0 - v1), 0.f, 1.f);
                    else t = 0.5f;
                    double p[3] = {static_cast<double>(c0[0]), static_cast<double>(c0[1]), static_cast<double>(c0[2])};
                    p[a] = t;
                    for (int d = 0; d < 3; ++d) sum[d] += p[d];
                    ++count;
                }
        const double inv = count ? 1.0 / count : 0.0;
        const double c[3] = {count ? sum[0] * inv : 0.5, count ? sum[1] * inv : 0.5, count ? sum[2] * inv : 0.5};
        out.vertices[i] = {opt.aabb_min + static_cast<float>((x + g.base[0] + c[0]) * h), opt.aabb_min + static_cast<float>((y + g.base[1] + c[1]) * h),
                           opt.aabb_min + static_cast<float>((z + g.base[2] + c[2]) * h)};
    }
    auto cell_id = [&](int x, int y, int z) -> std::int64_t {
        if (!g.InRange(x, y, z)) return -1;
        const std::uint64_t k = g.Key(x, y, z);
        const auto it = std::lower_bound(cells.begin(), cells.end(), k);
        return it != cells.end() && *it == k ? static_cast<std::int64_t>(it - cells.begin()) : -1;
    };
    auto normal = [&](std::uint32_t i0, std::uint32_t i1, std::uint32_t i2) {
        const V3 A{out.vertices[i0].x, out.vertices[i0].y, out.vertices[i0].z};
        const V3 B{out.vertices[i1].x, out.vertices[i1].y, out.vertices[i1].z};
        const V3 C{out.vertices[i2].x, out.vertices[i2].y, out.vertices[i2].z};
        const V3 n = Cross(Sub(B, A), Sub(C, A));
        const float l = std::sqrt(Dot(n, n));
        return l > 0.f ? V3{n.x / l, n.y / l, n.z / l} : V3{0.f, 0.f, 0.f};
    };
    auto emit_edge = [&](int x, int y, int z, int a) {
        int e[3] = {x, y, z};
        e[a] += 1;
        if (!g.InRange(x, y, z) || !g.InRange(e[0], e[1], e[2])) return;
        const bool s0 = g.Inside(x, y, z), s1 = g.Inside(e[0], e[1], e[2]);
        if (s0 == s1) return;
        int owner[3] = {x - 1, y - 1, z - 1};
        owner[a] += 1;
        std::uint32_t q[4];
        for (int k = 0; k < 4; ++k) {
            const std::int64_t id = cell_id(owner[0] + kEdgeCells[a][k][0], owner[1] + kEdgeCells[a][k][1], owner[2] + kEdgeCells[a][k][2]);
            if (id < 0) { ++st.missing_quads; return; }
            q[k] = static_cast<std::uint32_t>(id);
        }
        if (s0) std::swap(q[1], q[3]);   // inside at the lower end: the normal points to +a
        ++st.quads;
        // Diagonal whose two triangles are closer to coplanar.
        const float align02 = Dot(normal(q[0], q[1], q[2]), normal(q[0], q[2], q[3]));
        const float align13 = Dot(normal(q[0], q[1], q[3]), normal(q[1], q[2], q[3]));
        if (align02 >= align13) {
            out.faces.push_back({q[0], q[1], q[2]});
            out.faces.push_back({q[0], q[2], q[3]});
        } else {
            out.faces.push_back({q[0], q[1], q[3]});
            out.faces.push_back({q[1], q[2], q[3]});
        }
    };
    for_each_allocated_corner([&](int x, int y, int z) {
        const int c[3] = {x, y, z};
        for (int a = 0; a < 3; ++a) {
            emit_edge(x, y, z, a);
            // An edge arriving from an unallocated brick is not visited from there.
            if (c[a] > 0 && (c[a] & 7) == 0) {
                int p[3] = {x, y, z};
                p[a] -= 1;
                if (g.index[g.BrickLin(p[0] >> 3, p[1] >> 3, p[2] >> 3)] < 0) emit_edge(p[0], p[1], p[2], a);
            }
        }
    });
    st.seconds_contour = SecondsSince(t0);
    if (stats) *stats = st;
    return out;
}

TopologyStats topology_stats(const Mesh& mesh) {
    TopologyStats ts;
    std::vector<std::uint64_t> edges;
    edges.reserve(mesh.faces.size() * 3);
    for (const auto& f : mesh.faces) {
        if (f[0] == f[1] || f[1] == f[2] || f[0] == f[2]) ++ts.degenerate_faces;
        for (int e = 0; e < 3; ++e) {
            const std::uint32_t a = f[static_cast<std::size_t>(e)], b = f[static_cast<std::size_t>((e + 1) % 3)];
            if (a == b) continue;
            edges.push_back((static_cast<std::uint64_t>(std::min(a, b)) << 32) | std::max(a, b));
        }
    }
    std::sort(edges.begin(), edges.end());
    for (std::size_t i = 0; i < edges.size();) {
        std::size_t j = i + 1;
        while (j < edges.size() && edges[j] == edges[i]) ++j;
        if (j - i == 1) ++ts.open_edges;
        else if (j - i > 2) ++ts.nonmanifold_edges;
        i = j;
    }
    std::vector<std::uint32_t> parent(mesh.vertices.size());
    for (std::uint32_t i = 0; i < parent.size(); ++i) parent[i] = i;
    auto root = [&](std::uint32_t i) {
        while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
        return i;
    };
    std::vector<std::uint8_t> used(mesh.vertices.size(), 0);
    for (const auto& f : mesh.faces) {
        used[f[0]] = used[f[1]] = used[f[2]] = 1;
        for (int k = 1; k < 3; ++k) {
            const std::uint32_t a = root(f[0]), b = root(f[static_cast<std::size_t>(k)]);
            if (a != b) parent[b] = a;
        }
    }
    for (std::uint32_t i = 0; i < parent.size(); ++i)
        if (used[i] && root(i) == i) ++ts.components;
    return ts;
}

bool write_mesh_dump(const Mesh& mesh, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const std::uint32_t nv = static_cast<std::uint32_t>(mesh.vertices.size()), nf = static_cast<std::uint32_t>(mesh.faces.size());
    f.write("GTRM", 4);
    f.write(reinterpret_cast<const char*>(&nv), 4);
    f.write(reinterpret_cast<const char*>(&nf), 4);
    f.write(reinterpret_cast<const char*>(mesh.vertices.data()), static_cast<std::streamsize>(sizeof(MeshVertex) * nv));
    f.write(reinterpret_cast<const char*>(mesh.faces.data()), static_cast<std::streamsize>(sizeof(std::uint32_t) * 3 * nf));
    return static_cast<bool>(f);
}

bool read_mesh_dump(const std::string& path, Mesh* mesh) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4];
    std::uint32_t nv = 0, nf = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&nv), 4);
    f.read(reinterpret_cast<char*>(&nf), 4);
    if (!f || std::memcmp(magic, "GTRM", 4) != 0) return false;
    mesh->vertices.resize(nv);
    mesh->faces.resize(nf);
    f.read(reinterpret_cast<char*>(mesh->vertices.data()), static_cast<std::streamsize>(sizeof(MeshVertex) * nv));
    f.read(reinterpret_cast<char*>(mesh->faces.data()), static_cast<std::streamsize>(sizeof(std::uint32_t) * 3 * nf));
    if (!f) return false;
    for (const auto& t : mesh->faces)
        for (auto v : t)
            if (v >= nv) return false;
    return true;
}

}  // namespace gufo::trellis2
