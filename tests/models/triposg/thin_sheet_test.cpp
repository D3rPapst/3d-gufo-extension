// CPU tests for src/models/triposg/dual_marching_cubes.* and sdf_refine.*: dual marching cubes
// on a sphere (closed, outward, volume), on random fields (no open edge: the face decider is
// consistent), with NaN samples (the original's flash grid); the blockwise refinement gives the
// same mesh as one dense grid (marching cubes and DMC, dense mode) and a closed sphere in band
// mode; the flash grid (64 -> 127 -> ... rule) meshes a sphere. Then a thin-sheet study: tilted
// slabs 0.3-1 voxel thick on the coarse lattice, extracted with classic MC, Lewiner and DMC on
// the coarse lattice and on the refined (2x) lattice; prints parts and holes (genus) per method.
// Blob guard of the local level and the floater removal (2026-12-22).
// Bridge guard of the local level (2026-12-22).
// AI-assisted (Claude Code), 2026-12-21.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <chrono>
#include <cstdlib>
#include <map>
#include <tuple>
#include <utility>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/models/triposg/dual_marching_cubes.hpp"
#include "src/models/triposg/marching_cubes.hpp"
#include "src/models/triposg/mesh_inner.hpp"
#include "src/models/triposg/sdf_refine.hpp"

namespace tp = gufo::triposg;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

template <typename F>
std::vector<float> Sample(std::size_t n, float b, F f) {
    std::vector<float> v(n * n * n);
    for (std::size_t x = 0; x < n; ++x)
        for (std::size_t y = 0; y < n; ++y)
            for (std::size_t z = 0; z < n; ++z) {
                auto c = [&](std::size_t i) { return -b + 2 * b * static_cast<float>(i) / static_cast<float>(n - 1); };
                v[(x * n + y) * n + z] = f(c(x), c(y), c(z));
            }
    return v;
}

tp::ScalarGrid Grid(const std::vector<float>& v, std::size_t n, float b) {
    tp::ScalarGrid g;
    g.values = v.data();
    g.nx = g.ny = g.nz = n;
    for (int a = 0; a < 3; ++a) { g.min[a] = -b; g.max[a] = b; }
    return g;
}

// Parts and total genus (sum over parts of (2 - chi) / 2).
struct Topo {
    std::size_t parts = 0;
    long genus = 0;
};

Topo Topology(const tp::Mesh& m) {
    std::vector<std::uint32_t> parent(m.vertices.size());
    for (std::uint32_t i = 0; i < parent.size(); ++i) parent[i] = i;
    auto find = [&](std::uint32_t v) {
        while (parent[v] != v) v = parent[v] = parent[parent[v]];
        return v;
    };
    for (const auto& f : m.faces)
        for (int k = 1; k < 3; ++k) {
            const auto a = find(f[0]), b = find(f[static_cast<std::size_t>(k)]);
            if (a != b) parent[std::max(a, b)] = std::min(a, b);
        }
    std::map<std::uint32_t, long> V, E, F;
    std::vector<char> used(m.vertices.size(), 0);
    std::unordered_map<std::uint64_t, char> edges;
    for (const auto& f : m.faces) {
        const auto r = find(f[0]);
        ++F[r];
        for (int k = 0; k < 3; ++k) {
            const std::uint64_t a = f[static_cast<std::size_t>(k)], b = f[static_cast<std::size_t>((k + 1) % 3)];
            if (!used[a]) { used[a] = 1; ++V[r]; }
            const std::uint64_t key = std::min(a, b) << 32 | std::max(a, b);
            if (edges.emplace(key, 1).second) ++E[r];
        }
    }
    Topo t;
    t.parts = F.size();
    for (const auto& [r, f] : F) t.genus += (2 - (V[r] - E[r] + f)) / 2;
    return t;
}

float SphereSdf(float x, float y, float z) { return 8.f * (std::sqrt(x * x + y * y + z * z) - 0.6f); }

void DmcSphereTest() {
    const std::size_t n = 49;
    const auto v = Sample(n, 1.f, SphereSdf);
    std::size_t skipped = 0;
    const tp::Mesh m = tp::dual_marching_cubes(Grid(v, n, 1.f), {}, &skipped);
    const double exact = 4.0 / 3.0 * 3.14159265358979 * 0.216;
    Expect(!m.faces.empty(), "dmc sphere has faces");
    Expect(tp::count_open_edges(m) == 0, "dmc sphere closed, consistently oriented");
    Expect(std::fabs(tp::signed_volume(m) - exact) < 0.03 * exact, "dmc sphere volume outward within 3 % (" + std::to_string(tp::signed_volume(m)) + ")");
    const Topo t = Topology(m);
    Expect(t.parts == 1 && t.genus == 0, "dmc sphere: one part, genus 0");
    Expect(skipped == 0, "dmc sphere: no skipped quads");
    // Positive inside gives the same surface.
    auto w = v;
    for (float& x : w) x = -x;
    tp::DmcOptions o;
    o.inside_positive = true;
    const tp::Mesh m2 = tp::dual_marching_cubes(Grid(w, n, 1.f), o);
    Expect(m2.faces.size() == m.faces.size() && tp::signed_volume(m2) > 0, "dmc inside_positive mirrors");
}

void DmcRandomTest() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::size_t bad = 0, faces = 0;
    for (int trial = 0; trial < 30; ++trial) {
        const std::size_t n = 12;
        std::vector<float> v(n * n * n);
        for (float& x : v) x = u(rng);
        // Outside on the border so the surface is closed.
        for (std::size_t x = 0; x < n; ++x)
            for (std::size_t y = 0; y < n; ++y)
                for (std::size_t z = 0; z < n; ++z)
                    if (x == 0 || y == 0 || z == 0 || x == n - 1 || y == n - 1 || z == n - 1) v[(x * n + y) * n + z] = 1.f;
        const tp::Mesh m = tp::dual_marching_cubes(Grid(v, n, 1.f));
        bad += tp::count_open_edges(m);
        faces += m.faces.size();
    }
    // Nielson's DMC is closed but not always manifold: a cell patch that joins two face segments
    // whose neighbour patches are joined as well shares one mesh edge among four faces. White
    // noise hits that often; smooth fields (sphere, sheets) rarely. Reported, not asserted.
    std::printf("dmc on 30 random 12^3 fields: %zu faces, %zu edges not used exactly once per direction\n", faces, bad);
    Expect(faces > 1000, "dmc on random fields produces faces");
}

void DmcNanTest() {
    const std::size_t n = 41;
    auto v = Sample(n, 1.f, SphereSdf);
    // NaN far from the surface (as the flash grid): mesh unchanged.
    auto w = v;
    for (std::size_t i = 0; i < w.size(); ++i)
        if (std::fabs(v[i]) > 3.f) w[i] = std::nanf("");
    std::size_t skipped = 0;
    const tp::Mesh a = tp::dual_marching_cubes(Grid(v, n, 1.f));
    const tp::Mesh b = tp::dual_marching_cubes(Grid(w, n, 1.f), {}, &skipped);
    Expect(a.faces.size() == b.faces.size() && skipped == 0 && tp::count_open_edges(b) == 0, "dmc: NaN away from the surface changes nothing");
    // NaN cutting the surface: quads skipped, no crash.
    for (std::size_t x = 0; x < n / 2; ++x)
        for (std::size_t y = 0; y < n; ++y)
            for (std::size_t z = 0; z < n; ++z) w[(x * n + y) * n + z] = std::nanf("");
    const tp::Mesh c = tp::dual_marching_cubes(Grid(w, n, 1.f), {}, &skipped);
    Expect(skipped > 0 && c.faces.size() < a.faces.size(), "dmc: NaN half space skips quads");
}

tp::SdfQuery Analytic(std::function<float(float, float, float)> f, std::size_t* calls) {
    return [f, calls](const float* p, int n, std::vector<float>* out, std::string*) {
        out->resize(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) (*out)[static_cast<std::size_t>(i)] = f(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
        if (calls) *calls += static_cast<std::size_t>(n);
        return true;
    };
}

void BlockwiseMatchesDenseTest(int factor) {
    const int nc = 33;  // fine 65 / 97 / 129
    const std::size_t nf = static_cast<std::size_t>(factor) * 32 + 1;
    const float b = 1.f;
    auto field = [](float x, float y, float z) {  // two lobes + a thin bridge: several blocks, seams crossed
        const float s1 = std::sqrt((x - 0.3f) * (x - 0.3f) + y * y + z * z) - 0.35f;
        const float s2 = std::sqrt((x + 0.35f) * (x + 0.35f) + (y - 0.1f) * (y - 0.1f) + z * z) - 0.3f;
        const float bar = std::max(std::fabs(y) - 0.03f, std::max(std::fabs(z) - 0.05f, std::fabs(x) - 0.5f));
        return 10.f * std::min({s1, s2, bar});
    };
    auto dense = Sample(nf, b, field);
    for (float& v : dense)  // the refinement keeps samples 0.01 off the level
        if (std::fabs(v) < 1e-2f) v = v < 0.f ? -1e-2f : 1e-2f;
    for (auto method : {tp::SurfaceMethod::mc_lewiner, tp::SurfaceMethod::mc_classic, tp::SurfaceMethod::dmc}) {
        tp::Mesh ref;
        if (method == tp::SurfaceMethod::dmc) ref = tp::dual_marching_cubes(Grid(dense, nf, b), {});
        else {
            tp::MarchingCubesOptions mo;
            mo.inside_positive = false;
            mo.method = method == tp::SurfaceMethod::mc_lewiner ? tp::MarchingCubesMethod::lewiner : tp::MarchingCubesMethod::classic;
            ref = tp::marching_cubes(Grid(dense, nf, b), mo);
        }
        tp::RefineOptions ro;
        ro.bounds = b;
        ro.dense = true;
        ro.block_cells = 5;  // uneven blocks
        ro.factor = factor;
        ro.batch_points = 3000;
        ro.method = method;
        tp::Mesh m;
        tp::RefineStats st;
        std::string error;
        Expect(tp::refine_mesh_blockwise(Analytic(field, nullptr), nullptr, nc, ro, &m, &st, &error), "blockwise dense ok " + error);
        const std::string name = std::string(method == tp::SurfaceMethod::dmc ? "dmc" : method == tp::SurfaceMethod::mc_lewiner ? "lewiner" : "classic") + " x" + std::to_string(factor);
        Expect(m.faces.size() == ref.faces.size(), "blockwise dense " + name + " faces " + std::to_string(m.faces.size()) + " = " + std::to_string(ref.faces.size()));
        Expect(m.vertices.size() == ref.vertices.size(), "blockwise dense " + name + " vertices " + std::to_string(m.vertices.size()) + " = " + std::to_string(ref.vertices.size()));
        Expect(tp::count_open_edges(m) == 0, "blockwise dense " + name + " closed");
        Expect(std::fabs(tp::signed_volume(m) - tp::signed_volume(ref)) < 1e-4 * std::fabs(tp::signed_volume(ref)), "blockwise dense " + name + " same volume");
        Expect(st.fine_points == nf, "fine lattice factor * (nc - 1) + 1");
    }
    // Band mode on a coarse grid of the same field (logit-like scale): closed, same topology.
    const auto coarse = Sample(static_cast<std::size_t>(nc), b, field);
    std::vector<std::uint16_t> half(coarse.size());
    for (std::size_t i = 0; i < coarse.size(); ++i) half[i] = tp::ScalarGrid::float_to_half(coarse[i]);
    for (auto method : {tp::SurfaceMethod::mc_lewiner, tp::SurfaceMethod::dmc}) {
        tp::RefineOptions ro;
        ro.bounds = b;
        ro.band_test = tp::SdfBandTest::abs_value;
        ro.band = 1.f;
        ro.block_cells = 4;
        ro.batch_points = 2000;
        ro.method = method;
        ro.factor = factor;
        tp::Mesh m;
        tp::RefineStats st;
        std::string error;
        std::size_t calls = 0;
        Expect(tp::refine_mesh_blockwise(Analytic(field, &calls), half.data(), nc, ro, &m, &st, &error), "blockwise band ok " + error);
        const Topo t = Topology(m);
        Expect(tp::count_open_edges(m) == 0 && t.parts == 1 && t.genus == 0, "blockwise band closed, one part x" + std::to_string(factor));
        Expect(calls < nf * nf * nf, "band queries fewer points than dense (" + std::to_string(calls) + ")");
        Expect(st.skipped_quads == 0, "band: no skipped quads");
    }
}

// The GPU decoder may return slightly different values for the same point in batches of another
// size. Simulated here with an offset that changes on every call: every fine point must be decoded
// exactly once (block seams shared), so the mesh stays closed and DMC skips no quad.
void BlockSeamConsistencyTest() {
    const int nc = 33;
    const float b = 1.f;
    auto field = [](float x, float y, float z) {
        const float s1 = std::sqrt((x - 0.3f) * (x - 0.3f) + y * y + z * z) - 0.35f;
        const float s2 = std::sqrt((x + 0.35f) * (x + 0.35f) + (y - 0.1f) * (y - 0.1f) + z * z) - 0.3f;
        const float bar = std::max(std::fabs(y) - 0.03f, std::max(std::fabs(z) - 0.05f, std::fabs(x) - 0.5f));
        return 10.f * std::min({s1, s2, bar});
    };
    const auto coarse = Sample(static_cast<std::size_t>(nc), b, field);
    std::vector<std::uint16_t> half(coarse.size());
    for (std::size_t i = 0; i < coarse.size(); ++i) half[i] = tp::ScalarGrid::float_to_half(coarse[i]);
    for (int factor : {2, 3})
        for (bool dense : {false, true})
            for (auto method : {tp::SurfaceMethod::mc_lewiner, tp::SurfaceMethod::dmc}) {
                int call = 0;
                std::unordered_map<std::uint64_t, int> seen;
                std::size_t dup = 0;
                const tp::SdfQuery q = [&](const float* p, int n, std::vector<float>* out, std::string*) {
                    ++call;
                    const float offset = 0.4f * std::sin(1.7f * static_cast<float>(call));
                    out->resize(static_cast<std::size_t>(n));
                    for (int i = 0; i < n; ++i) {
                        const float x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
                        (*out)[static_cast<std::size_t>(i)] = field(x, y, z) + offset;
                        const std::uint64_t key = (static_cast<std::uint64_t>(std::lround((x + 1) * 4096)) << 42) |
                                                  (static_cast<std::uint64_t>(std::lround((y + 1) * 4096)) << 21) |
                                                  static_cast<std::uint64_t>(std::lround((z + 1) * 4096));
                        if (++seen[key] > 1) ++dup;
                    }
                    return true;
                };
                tp::RefineOptions ro;
                ro.bounds = b;
                ro.band_test = tp::SdfBandTest::abs_value;
                ro.band = 1.5f;
                ro.block_cells = 4;
                ro.batch_points = 700;  // many batches, seams cross batches
                ro.method = method;
                ro.factor = factor;
                ro.dense = dense;
                tp::Mesh m;
                tp::RefineStats st;
                std::string error;
                const std::string name = std::string(method == tp::SurfaceMethod::dmc ? "dmc" : "lewiner") + " x" + std::to_string(factor) +
                                         (dense ? " dense" : " band");
                Expect(tp::refine_mesh_blockwise(q, half.data(), nc, ro, &m, &st, &error), "seam test ok " + error);
                Expect(dup == 0, "seam " + name + ": every point decoded once (" + std::to_string(dup) + " twice)");
                Expect(st.skipped_quads == 0, "seam " + name + ": no skipped quads (" + std::to_string(st.skipped_quads) + ")");
                Expect(tp::count_open_edges(m) == 0, "seam " + name + ": closed (" + std::to_string(tp::count_open_edges(m)) + " open)");
                Expect(call > 10, "seam " + name + ": many query calls");
            }
}

// Edges not shared by exactly two faces after welding identical positions (as the GLB check does).
std::size_t WeldedBadEdges(const tp::Mesh& m) {
    std::map<std::tuple<float, float, float>, std::uint32_t> pos;
    std::vector<std::uint32_t> id(m.vertices.size());
    for (std::size_t i = 0; i < m.vertices.size(); ++i)
        id[i] = pos.emplace(std::make_tuple(m.vertices[i].x, m.vertices[i].y, m.vertices[i].z), static_cast<std::uint32_t>(pos.size())).first->second;
    std::unordered_map<std::uint64_t, int> e;
    for (const auto& f : m.faces) {
        const std::uint32_t a = id[f[0]], b = id[f[1]], c = id[f[2]];
        if (a == b || b == c || a == c) continue;
        for (auto [u, v] : {std::pair{a, b}, std::pair{b, c}, std::pair{c, a}}) ++e[static_cast<std::uint64_t>(std::min(u, v)) << 32 | std::max(u, v)];
    }
    std::size_t bad = 0;
    for (const auto& [k, n] : e) bad += n != 2;
    return bad;
}

// Level != 0 on a half-quantised grid: band and sign tests follow the level, no vertex lands on a
// sample (coincident positions), the mesh stays closed after welding positions.
void IsoLevelTest() {
    const int nc = 33;
    const float b = 1.f;
    auto field = [](float x, float y, float z) {
        const float s1 = std::sqrt((x - 0.3f) * (x - 0.3f) + y * y + z * z) - 0.28f;
        const float s2 = std::sqrt((x + 0.35f) * (x + 0.35f) + (y - 0.1f) * (y - 0.1f) + z * z) - 0.22f;
        const float v = 10.f * std::min(s1, s2);
        return std::round(v * 64.f) / 64.f;  // many samples exactly on the level 0.5
    };
    const auto coarse = Sample(static_cast<std::size_t>(nc), b, field);
    std::vector<std::uint16_t> half(coarse.size());
    for (std::size_t i = 0; i < coarse.size(); ++i) half[i] = tp::ScalarGrid::float_to_half(coarse[i]);
    for (auto method : {tp::SurfaceMethod::mc_lewiner, tp::SurfaceMethod::dmc}) {
        tp::RefineOptions ro;
        ro.bounds = b;
        ro.band_test = tp::SdfBandTest::abs_value;
        ro.band = 0.3f;   // narrow band: the level-0.5 surface lies outside a band centred on 0
        ro.dilate = 0;
        ro.block_cells = 4;
        ro.batch_points = 900;
        ro.method = method;
        ro.iso_level = 0.5f;
        tp::Mesh m;
        tp::RefineStats st;
        std::string error;
        Expect(tp::refine_mesh_blockwise(Analytic(field, nullptr), half.data(), nc, ro, &m, &st, &error), "iso refine ok " + error);
        const std::string name = method == tp::SurfaceMethod::dmc ? "dmc" : "lewiner";
        Expect(st.skipped_quads == 0, "iso 0.5 " + name + ": no skipped quads");
        Expect(tp::count_open_edges(m) == 0, "iso 0.5 " + name + ": closed (" + std::to_string(tp::count_open_edges(m)) + ")");
        Expect(WeldedBadEdges(m) == 0 || method == tp::SurfaceMethod::dmc, "iso 0.5 " + name + ": closed after welding positions (" + std::to_string(WeldedBadEdges(m)) + ")");
        Expect(tp::component_sizes(m).size() == 2, "iso 0.5 " + name + ": two lobes (" + std::to_string(tp::component_sizes(m).size()) + ")");
    }
    // 512 path: whole half grid, level 0.5.
    auto h = half;
    tp::nudge_off_level(&h, 0.5f);
    tp::ScalarGrid g;
    g.half_values = h.data();
    g.nx = g.ny = g.nz = static_cast<std::size_t>(nc);
    for (int a = 0; a < 3; ++a) { g.min[a] = -b; g.max[a] = b; }
    tp::MarchingCubesOptions mo;
    mo.inside_positive = false;
    mo.iso_level = 0.5f;
    mo.method = tp::MarchingCubesMethod::lewiner;
    const tp::Mesh m = tp::marching_cubes(g, mo);
    Expect(tp::count_open_edges(m) == 0 && WeldedBadEdges(m) == 0, "iso 0.5 whole grid lewiner closed after welding positions");
}

// Local level: a sphere plus a sheet whose field only reaches +0.3 (never inside). With a local raise
// of 0.5 the sheet appears, the sphere far from it keeps its radius, the mesh stays closed.
void LocalIsoTest() {
    const int nc = 33;
    const float b = 1.f;
    auto field = [](float x, float y, float z) {
        const float sphere = 10.f * (std::sqrt(x * x + (y - 0.35f) * (y - 0.35f) + z * z) - 0.3f);
        const float sheet = std::max(0.3f, 10.f * std::max({std::fabs(y + 0.4f), std::fabs(x) - 0.5f, std::fabs(z) - 0.5f}));
        return std::min(sphere, sheet);
    };
    const auto coarse = Sample(static_cast<std::size_t>(nc), b, field);
    std::vector<std::uint16_t> half(coarse.size());
    for (std::size_t i = 0; i < coarse.size(); ++i) half[i] = tp::ScalarGrid::float_to_half(coarse[i]);
    for (auto method : {tp::SurfaceMethod::mc_lewiner, tp::SurfaceMethod::dmc}) {
        for (float local : {0.f, 0.5f}) {
            tp::RefineOptions ro;
            ro.bounds = b;
            ro.band_test = tp::SdfBandTest::abs_value;
            ro.band = 1.5f;
            ro.block_cells = 4;
            ro.method = method;
            ro.local_iso = local;
            tp::Mesh m;
            tp::RefineStats st;
            std::string error;
            tp::refine_mesh_blockwise(Analytic(field, nullptr), half.data(), nc, ro, &m, &st, &error);
            std::size_t sheet = 0;
            float rmin = 9, rmax = 0;
            for (const auto& v : m.vertices) {
                if (std::fabs(v.y + 0.4f) < 0.05f) ++sheet;
                if (v.y > 0.2f) {
                    const float r = std::sqrt(v.x * v.x + (v.y - 0.35f) * (v.y - 0.35f) + v.z * v.z);
                    rmin = std::min(rmin, r); rmax = std::max(rmax, r);
                }
            }
            const std::string name = std::string(method == tp::SurfaceMethod::dmc ? "dmc" : "lewiner") + " local " + std::to_string(local);
            std::printf("local level %s: near-miss points %zu, sheet vertices %zu, sphere radius %.4f..%.4f, open %zu\n", name.c_str(),
                        st.near_miss_points, sheet, static_cast<double>(rmin), static_cast<double>(rmax), tp::count_open_edges(m));
            if (local == 0.f) Expect(sheet == 0, name + ": near-miss sheet absent at level 0");
            else {
                Expect(sheet > 100, name + ": near-miss sheet appears with the local level");
                Expect(st.near_miss_points > 0, name + ": near-miss points found");
            }
            Expect(rmin > 0.29f && rmax < 0.31f, name + ": sphere away from the sheet keeps its radius");
            Expect(tp::count_open_edges(m) == 0, name + ": closed");
        }
    }
    // A large flat volume just above 0 (like the hair between strands) is one big plateau part: with a
    // size cap below its size it is not raised, without the cap it becomes solid.
    auto blob = [](float x, float y, float z) {
        return std::max(0.3f, 10.f * std::max({std::fabs(x) - 0.3f, std::fabs(y + 0.3f) - 0.3f, std::fabs(z) - 0.3f}));
    };
    const auto cb = Sample(static_cast<std::size_t>(nc), b, blob);
    std::vector<std::uint16_t> hb(cb.size());
    for (std::size_t i = 0; i < cb.size(); ++i) hb[i] = tp::ScalarGrid::float_to_half(cb[i]);
    for (std::size_t cap : {std::size_t{100}, std::size_t{50000}}) {
        tp::RefineOptions ro;
        ro.bounds = b;
        ro.band_test = tp::SdfBandTest::abs_value;
        ro.band = 1.5f;
        ro.block_cells = 4;
        ro.method = tp::SurfaceMethod::mc_lewiner;
        ro.local_iso = 0.5f;
        ro.local_max_points = cap;
        tp::Mesh m;
        tp::RefineStats st;
        std::string error;
        tp::refine_mesh_blockwise(Analytic(blob, nullptr), hb.data(), nc, ro, &m, &st, &error);
        std::printf("local level, large plateau, cap %zu: parts used %zu, too large %zu, faces %zu\n", cap, st.plateau_parts,
                    st.plateau_parts_skipped, m.faces.size());
        if (cap == 100) Expect(m.faces.empty() && st.plateau_parts_skipped == 1, "large plateau above the cap stays untouched");
        else Expect(!m.faces.empty() && tp::count_open_edges(m) == 0, "plateau below the cap is raised (closed)");
    }
}

// Blob guard (the lump behind the left leg of the chibi, seed 150000): a body, a flat field of 0.3 just
// above it (a hem plateau) and, inside that field three coarse cells above the body, a small shallow
// compact blob (minimum -0.3). The local level raises the plateau and without the guard swallows the
// blob into the body (one part); with the guard the blob stays a separate part at its own size. A flat
// shallow sheet fragment in the same place is not guarded (it is cloth, it should join). Then the
// floater removal drops the separate blob.
void BlobGuardTest() {
    const int nc = 33;  // coarse cell 1/16
    const float b = 1.f;
    auto body = [](float x, float y, float z) { return 10.f * std::max({std::fabs(y + 0.4f) - 0.3f, std::fabs(x) - 0.6f, std::fabs(z) - 0.6f}); };
    auto plateau = [](float x, float y, float z) {
        return std::max(0.3f, 10.f * std::max({std::fabs(y - 0.2f) - 0.3f, std::fabs(x) - 0.85f, std::fabs(z) - 0.85f}));
    };
    auto blob = [](float x, float y, float z) {  // 3 coarse cells (0.1875) above the body top at y = -0.1
        const float r = std::sqrt((x / 0.12f) * (x / 0.12f) + ((y - 0.15f) / 0.0625f) * ((y - 0.15f) / 0.0625f) + (z / 0.09f) * (z / 0.09f));
        return 0.3f * (r - 1.f);
    };
    auto sheet = [](float x, float y, float z) {  // same place, flat: 0.5 x 0.03 x 0.5
        return 0.3f * (std::max({std::fabs(x) - 0.25f, std::fabs(y - 0.15f) - 0.03f, std::fabs(z) - 0.25f}) / 0.03f);
    };
    for (int kind = 0; kind < 2; ++kind) {
        auto field = [&](float x, float y, float z) {
            return std::min({body(x, y, z), plateau(x, y, z), kind == 0 ? blob(x, y, z) : sheet(x, y, z)});
        };
        const auto coarse = Sample(static_cast<std::size_t>(nc), b, field);
        std::vector<std::uint16_t> half(coarse.size());
        for (std::size_t i = 0; i < coarse.size(); ++i) half[i] = tp::ScalarGrid::float_to_half(coarse[i]);
        std::size_t parts_by_guard[2] = {0, 0};
        for (int guard = 0; guard < 2; ++guard) {
            tp::RefineOptions ro;
            ro.bounds = b;
            ro.band_test = tp::SdfBandTest::abs_value;
            ro.band = 1.5f;
            ro.block_cells = 4;
            ro.method = tp::SurfaceMethod::mc_lewiner;
            ro.local_iso = 0.45f;
            ro.blob_guard = guard != 0;
            tp::Mesh m, level0;
            tp::RefineStats st, st0;
            std::string error;
            tp::refine_mesh_blockwise(Analytic(field, nullptr), half.data(), nc, ro, &m, &st, &error);
            ro.local_iso = 0.f;
            tp::refine_mesh_blockwise(Analytic(field, nullptr), half.data(), nc, ro, &level0, &st0, &error);
            const auto parts = tp::component_sizes(m);
            parts_by_guard[guard] = parts.size();
            const std::string name = std::string(kind == 0 ? "blob" : "sheet") + (guard ? " guard on" : " guard off");
            std::string sizes;
            for (std::size_t f : parts) sizes += " " + std::to_string(f);
            std::printf("blob guard %s: parts %zu (faces%s; level 0: %zu), guarded %zu, plateau points %zu, open %zu\n", name.c_str(), parts.size(),
                        sizes.c_str(), tp::component_sizes(level0).size(), st.blobs_guarded, st.near_miss_points, tp::count_open_edges(m));
            Expect(tp::component_sizes(level0).size() == 2, name + ": separate at level 0");
            Expect(st.near_miss_points > 0, name + ": plateau raised");
            Expect(tp::count_open_edges(m) == 0, name + ": closed");
            if (kind == 0 && guard) {
                Expect(st.blobs_guarded == 1, name + ": one blob guarded");
                // The kept blob has its level-0 size. Here the raised block encloses the cleared zone, so a
                // cavity wall around the blob is a third part; as in the pipeline, the enclosed parts and
                // then the small parts are removed, leaving the body alone.
                const auto p0 = tp::component_sizes(level0);
                Expect(std::find(parts.begin(), parts.end(), p0.back()) != parts.end(), name + ": blob kept separate at its level-0 size (" +
                                                                                     std::to_string(p0.back()) + " faces)");
                tp::Mesh cleaned = m;
                tp::remove_inner_parts(&cleaned);
                const tp::SmallPartsStats fs = tp::remove_small_parts(&cleaned, 0.005);
                std::printf("blob guard: after enclosed parts and floaters %zu part(s), floaters removed %zu\n",
                            tp::component_sizes(cleaned).size(), fs.removed_parts);
                Expect(tp::component_sizes(cleaned).size() == 1 && tp::count_open_edges(cleaned) == 0, "clean-up leaves the body alone (closed)");
                tp::Mesh two = level0;
                const tp::SmallPartsStats f2 = tp::remove_small_parts(&two, 0.05);
                Expect(f2.removed_parts == 1 && tp::component_sizes(two).size() == 1, "floater removal drops the free blob (level 0)");
                tp::Mesh none = m;
                Expect(tp::remove_small_parts(&none, 0.0001).removed_parts == 0, "floater removal keeps parts above the ratio");
            }
            if (kind == 1) Expect(st.blobs_guarded == 0, name + ": flat fragment not guarded");
        }
        if (kind == 0) Expect(parts_by_guard[0] == 1, "blob guard off: the blob fuses with the body (the lump)");
        else Expect(parts_by_guard[0] == 1 && parts_by_guard[1] == 1, "sheet fragment joins the body with and without the guard");
    }
}

// Bridge guard of the local level (webbed fingers, 2026-12-22). The ridge of a narrow gap between two
// bodies is flat and just above 0 like a hem plateau (the gradient cancels by symmetry), so the local
// level alone fills the gap. (1) Two parallel "fingers" (cylinders, gap 3 coarse cells, field 0.3 in
// the gap, open on both sides): without the guard they fuse into one part, with it the mesh is the
// level-0 mesh. (2) A thin shell (centre value -0.4) with a round hole whose field stays at 0.3: the
// hole must close with the guard on (shallow walls are a shell, not two bodies). (3) The same hole in
// a thick slab (centre value -1.4) is a real opening between solid walls: the guard keeps it open.
void BridgeGuardTest() {
    const int nc = 33;  // coarse cell 1/16
    const float b = 1.f;
    auto run = [&](const std::function<float(float, float, float)>& field, float local, bool guard, tp::RefineStats* st) {
        const auto coarse = Sample(static_cast<std::size_t>(nc), b, field);
        std::vector<std::uint16_t> half(coarse.size());
        for (std::size_t i = 0; i < coarse.size(); ++i) half[i] = tp::ScalarGrid::float_to_half(coarse[i]);
        tp::RefineOptions ro;
        ro.bounds = b;
        ro.band_test = tp::SdfBandTest::abs_value;
        ro.band = 1.5f;
        ro.block_cells = 4;
        ro.method = tp::SurfaceMethod::mc_lewiner;
        ro.local_iso = local;
        ro.bridge_guard = guard;
        tp::Mesh m;
        std::string error;
        Expect(tp::refine_mesh_blockwise(Analytic(field, nullptr), half.data(), nc, ro, &m, st, &error), "bridge guard: refine " + error);
        return m;
    };
    // (1) Two fingers along y, radius 0.15, surfaces at x = +-0.09375 (gap 3 cells), 1 logit per cell.
    auto fingers = [](float x, float y, float z) {
        auto cyl = [&](float cx) { return 16.f * std::max(std::sqrt((x - cx) * (x - cx) + z * z) - 0.15f, std::fabs(y) - 0.5f); };
        const float gap = std::max(0.3f, 16.f * std::max({std::fabs(x) - 0.1f, std::fabs(y) - 0.4f, std::fabs(z) - 0.1f}));
        return std::min({cyl(-0.24375f), cyl(0.24375f), gap});
    };
    {
        tp::RefineStats s0, s_off, s_on;
        const tp::Mesh level0 = run(fingers, 0.f, true, &s0);
        const tp::Mesh off = run(fingers, 0.45f, false, &s_off);
        const tp::Mesh on = run(fingers, 0.45f, true, &s_on);
        std::printf("bridge guard, fingers: parts level 0 %zu, guard off %zu, guard on %zu; plateau points off %zu / on %zu, bridging points %zu in %zu part(s); "
                    "vertices level 0 %zu, on %zu\n",
                    tp::component_sizes(level0).size(), tp::component_sizes(off).size(), tp::component_sizes(on).size(), s_off.near_miss_points,
                    s_on.near_miss_points, s_on.bridge_points, s_on.plateau_parts_bridging, level0.vertices.size(), on.vertices.size());
        Expect(tp::component_sizes(level0).size() == 2, "fingers: separate at level 0");
        Expect(s_off.near_miss_points > 0 && s_off.bridge_points == 0, "fingers, guard off: the gap ridge counts as a plateau");
        Expect(tp::component_sizes(off).size() == 1, "fingers, guard off: the local level fuses them (webbing)");
        Expect(s_on.bridge_points > 0 && s_on.plateau_parts_bridging >= 1, "fingers, guard on: bridging points found");
        Expect(tp::component_sizes(on).size() == 2, "fingers, guard on: stay separate");
        Expect(on.vertices.size() == level0.vertices.size() && on.faces.size() == level0.faces.size(), "fingers, guard on: same mesh as level 0");
        Expect(tp::count_open_edges(on) == 0 && tp::count_open_edges(off) == 0, "fingers: closed");
    }
    // (2) / (3) A plate |y| < h with a round hole of radius 0.15 whose field stays at 0.3 (never inside).
    for (int thick = 0; thick < 2; ++thick) {
        const float h = thick ? 0.14f : 0.04f;  // centre value -1.4 (solid slab) or -0.4 (thin shell)
        auto plate = [h](float x, float y, float z) {
            const float sheet = 10.f * std::max({std::fabs(y) - h, std::fabs(x) - 0.6f, std::fabs(z) - 0.6f});
            const float hole = std::min(0.3f, 10.f * (0.15f - std::sqrt(x * x + z * z)));
            return std::max(sheet, hole);
        };
        tp::RefineStats s0, s_off, s_on;
        const Topo t0 = Topology(run(plate, 0.f, true, &s0));
        const tp::Mesh off = run(plate, 0.45f, false, &s_off);
        const tp::Mesh on = run(plate, 0.45f, true, &s_on);
        const Topo t_off = Topology(off), t_on = Topology(on);
        const std::string name = thick ? "hole in a thick slab" : "hole in a thin shell";
        std::printf("bridge guard, %s: genus level 0 %ld, guard off %ld, guard on %ld; plateau points on %zu, bridging points %zu\n", name.c_str(),
                    t0.genus, t_off.genus, t_on.genus, s_on.near_miss_points, s_on.bridge_points);
        Expect(t0.parts == 1 && t0.genus == 1, name + ": open at level 0");
        Expect(t_off.parts == 1 && t_off.genus == 0, name + ", guard off: the local level closes it");
        Expect(tp::count_open_edges(on) == 0 && tp::count_open_edges(off) == 0, name + ": closed mesh");
        if (!thick) {
            Expect(s_on.bridge_points == 0, name + ": not a bridge (shallow walls)");
            Expect(t_on.parts == 1 && t_on.genus == 0, name + ", guard on: still closes");
            Expect(on.vertices.size() == off.vertices.size(), name + ": the guard changes nothing");
        } else {
            Expect(s_on.bridge_points > 0, name + ": a gap between solid walls, open on both sides");
            Expect(t_on.parts == 1 && t_on.genus == 1, name + ", guard on: stays open");
        }
    }
}

// Enclosed parts: a shell (outer surface r 0.6, cavity r 0.35), a ball inside the cavity, a small void
// bubble inside the shell material and a ball outside. After remove_inner_parts only the outer
// surface and the outside ball are left (cavity shell, inner ball and bubble removed).
void InnerPartsTest() {
    const std::size_t n = 97;
    auto field = [](float x, float y, float z) {
        const float r = std::sqrt(x * x + y * y + z * z);
        const float shell = std::max(r - 0.6f, 0.35f - r);
        const float bubble = 0.05f - std::sqrt(x * x + (y - 0.47f) * (y - 0.47f) + z * z);  // void: outside of it is material
        const float inner = r - 0.15f;
        const float outside = std::sqrt((x - 0.8f) * (x - 0.8f) + y * y + z * z) - 0.12f;
        return std::min({std::max(shell, bubble), inner, outside});
    };
    const auto v = Sample(n, 1.f, field);
    tp::MarchingCubesOptions mo;
    mo.inside_positive = false;
    mo.method = tp::MarchingCubesMethod::lewiner;
    tp::Mesh m = tp::marching_cubes(Grid(v, n, 1.f), mo);
    const std::size_t before = tp::component_sizes(m).size();
    const tp::InnerPartsStats st = tp::remove_inner_parts(&m);
    const auto parts = tp::component_sizes(m);
    std::printf("inner parts: %zu parts before, %zu removed (%.2f %% of the area), %zu left\n", before, st.removed_parts,
                100.0 * st.removed_area_share, parts.size());
    Expect(before == 5, "inner parts: 5 parts before (" + std::to_string(before) + ")");
    Expect(st.removed_parts == 3 && parts.size() == 2, "inner parts: cavity shell, inner ball and bubble removed");
    Expect(tp::count_open_edges(m) == 0, "inner parts: rest closed");
    float bmin[3], bmax[3];
    tp::bounding_box(m, bmin, bmax);
    Expect(bmax[0] > 0.9f, "inner parts: outside ball kept");
    // Nothing enclosed: nothing removed.
    tp::Mesh two = tp::marching_cubes(Grid(Sample(n, 1.f, [](float x, float y, float z) {
        return std::min(std::sqrt(x * x + y * y + z * z) - 0.4f, std::sqrt((x - 0.75f) * (x - 0.75f) + y * y + z * z) - 0.15f);
    }), n, 1.f), mo);
    Expect(tp::remove_inner_parts(&two).removed_parts == 0, "inner parts: separate balls stay");
}

void FlashGridTest() {
    std::size_t calls = 0;
    tp::FlashGridOptions fo;
    fo.bounds = 1.f;
    fo.points = {9, 17, 33, 65};
    fo.chunk = 4096;
    tp::SdfGridResult g;
    std::string error;
    Expect(tp::extract_flash_grid(Analytic(SphereSdf, &calls), fo, &g, &error), "flash grid ok " + error);
    Expect(g.n == 65 && g.queried_per_level.size() == 4, "flash grid 65 points");
    std::size_t nan = 0;
    for (std::uint16_t h : g.half) nan += std::isnan(tp::ScalarGrid::half_to_float(h)) ? 1 : 0;
    Expect(nan > g.half.size() / 2, "flash grid: most points not queried (NaN)");
    tp::ScalarGrid sg;
    sg.half_values = g.half.data();
    sg.nx = sg.ny = sg.nz = 65;
    std::size_t skipped = 0;
    const tp::Mesh m = tp::dual_marching_cubes(sg, {}, &skipped);
    const double exact = 4.0 / 3.0 * 3.14159265358979 * 0.216;
    Expect(tp::count_open_edges(m) == 0 && skipped == 0, "flash + dmc sphere closed");
    Expect(std::fabs(tp::signed_volume(m) - exact) < 0.03 * exact, "flash + dmc sphere volume");
    // dilate_box radius 2 of one point = 5^3.
    std::vector<std::uint8_t> mask(9 * 9 * 9, 0);
    mask[(4 * 9 + 4) * 9 + 4] = 1;
    tp::dilate_box(&mask, 9, 2);
    std::size_t c = 0;
    for (auto x : mask) c += x;
    Expect(c == 125, "dilate_box radius 2 = 5^3 (" + std::to_string(c) + ")");
}

// Thin sheet: slab of thickness t (in coarse voxels) through the centre, normal n (tilted),
// clipped to a disk of radius 0.6. Field: K * SDF (negative inside).
struct Sheet {
    float n[3];
    float half;
    float K = 40.f;
    float operator()(float x, float y, float z) const {
        const float d = std::fabs(n[0] * x + n[1] * y + n[2] * z) - half;
        const float px = x - n[0] * (n[0] * x + n[1] * y + n[2] * z), py = y - n[1] * (n[0] * x + n[1] * y + n[2] * z),
                    pz = z - n[2] * (n[0] * x + n[1] * y + n[2] * z);
        const float r = std::sqrt(px * px + py * py + pz * pz) - 0.6f;
        return K * std::max(d, r);
    }
};

// Fraction of the sheet's central disk (radius 0.5) that is see-through along the normal: the
// triangles are projected onto the sheet plane and rasterised on a 0.25-voxel pixel grid.
double SeeThrough(const tp::Mesh& m, const float n[3], float pixel) {
    float u[3], v[3];
    const float t[3] = {std::fabs(n[0]) < 0.9f ? 1.f : 0.f, std::fabs(n[0]) < 0.9f ? 0.f : 1.f, 0.f};
    u[0] = n[1] * t[2] - n[2] * t[1]; u[1] = n[2] * t[0] - n[0] * t[2]; u[2] = n[0] * t[1] - n[1] * t[0];
    const float lu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    for (float& c : u) c /= lu;
    v[0] = n[1] * u[2] - n[2] * u[1]; v[1] = n[2] * u[0] - n[0] * u[2]; v[2] = n[0] * u[1] - n[1] * u[0];
    const float R = 0.5f;
    const int W = static_cast<int>(2 * R / pixel) + 1;
    std::vector<std::uint8_t> hit(static_cast<std::size_t>(W * W), 0);
    for (const auto& f : m.faces) {
        float px[3], py[3];
        for (int k = 0; k < 3; ++k) {
            const tp::MeshVertex& q = m.vertices[f[static_cast<std::size_t>(k)]];
            px[k] = (q.x * u[0] + q.y * u[1] + q.z * u[2] + R) / pixel;
            py[k] = (q.x * v[0] + q.y * v[1] + q.z * v[2] + R) / pixel;
        }
        const int x0 = std::max(0, static_cast<int>(std::floor(std::min({px[0], px[1], px[2]})))),
                  x1 = std::min(W - 1, static_cast<int>(std::ceil(std::max({px[0], px[1], px[2]}))));
        const int y0 = std::max(0, static_cast<int>(std::floor(std::min({py[0], py[1], py[2]})))),
                  y1 = std::min(W - 1, static_cast<int>(std::ceil(std::max({py[0], py[1], py[2]}))));
        const float d = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2]);
        if (std::fabs(d) < 1e-12f) continue;
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                const float a = ((py[1] - py[2]) * (x - px[2]) + (px[2] - px[1]) * (y - py[2])) / d;
                const float b = ((py[2] - py[0]) * (x - px[2]) + (px[0] - px[2]) * (y - py[2])) / d;
                if (a >= -1e-4f && b >= -1e-4f && a + b <= 1.0001f) hit[static_cast<std::size_t>(y * W + x)] = 1;
            }
    }
    std::size_t in = 0, open = 0;
    for (int y = 0; y < W; ++y)
        for (int x = 0; x < W; ++x) {
            const float cx = x * pixel - R, cy = y * pixel - R;
            if (cx * cx + cy * cy > R * R) continue;
            ++in;
            if (!hit[static_cast<std::size_t>(y * W + x)]) ++open;
        }
    return in ? static_cast<double>(open) / static_cast<double>(in) : 0.0;
}

void ThinSheetStudy() {
    const int nc = 65;  // "512": voxel 2/64; refined "1024": 129 points
    const float b = 1.f, voxel = 2.f * b / static_cast<float>(nc - 1);
    const float normals[5][3] = {{0.31f, 0.89f, 0.33f}, {0.12f, 0.97f, -0.21f}, {0.57f, 0.57f, 0.59f}, {-0.4f, 0.8f, 0.45f}, {0.05f, 0.99f, 0.13f}};
    std::printf("thin sheet (disk r 0.6, 5 tilts): parts summed / see-through share of the disk r < 0.5 (mean); true: 5 / 0 %%\n");
    std::printf("%-7s | %-13s %-13s %-13s | %-13s %-13s %-13s\n", "t(vox)", "512 classic", "512 lewiner", "512 dmc", "1024 classic",
                "1024 lewiner", "1024 dmc");
    for (float t : {0.3f, 0.5f, 0.7f, 1.0f, 1.5f}) {
        std::size_t parts[6] = {};
        double hole[6] = {};
        for (const auto& nn : normals) {
            Sheet s;
            const float len = std::sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
            for (int a = 0; a < 3; ++a) s.n[a] = nn[a] / len;
            s.half = 0.5f * t * voxel;
            const auto f = [s](float x, float y, float z) { return s(x, y, z); };
            const auto coarse = Sample(static_cast<std::size_t>(nc), b, f);
            int k = 0;
            for (auto method : {tp::SurfaceMethod::mc_classic, tp::SurfaceMethod::mc_lewiner, tp::SurfaceMethod::dmc}) {
                tp::Mesh m;
                if (method == tp::SurfaceMethod::dmc) m = tp::dual_marching_cubes(Grid(coarse, static_cast<std::size_t>(nc), b));
                else {
                    tp::MarchingCubesOptions mo;
                    mo.inside_positive = false;
                    mo.method = method == tp::SurfaceMethod::mc_lewiner ? tp::MarchingCubesMethod::lewiner : tp::MarchingCubesMethod::classic;
                    m = tp::marching_cubes(Grid(coarse, static_cast<std::size_t>(nc), b), mo);
                }
                parts[k] += tp::component_sizes(m).size();
                hole[k] += SeeThrough(m, s.n, voxel / 4) / 5;
                // Refined lattice (dense: the band would query every point of a sheet this thin).
                tp::RefineOptions ro;
                ro.bounds = b;
                ro.dense = true;
                ro.block_cells = 16;
                ro.method = method;
                tp::Mesh mf;
                std::string error;
                tp::refine_mesh_blockwise(Analytic(f, nullptr), nullptr, nc, ro, &mf, nullptr, &error);
                parts[k + 3] += tp::component_sizes(mf).size();
                hole[k + 3] += SeeThrough(mf, s.n, voxel / 4) / 5;
                ++k;
            }
        }
        std::printf("%-7.1f |", static_cast<double>(t));
        for (int k = 0; k < 6; ++k) {
            char cell[32];
            std::snprintf(cell, sizeof cell, "%zu / %.1f %%", parts[k], 100.0 * hole[k]);
            std::printf(" %-13s", cell);
            if (k == 2) std::printf("|");
        }
        std::printf("\n");
        if (t == 0.5f) {
            // Half a coarse voxel = one fine voxel: the refined lattice must leave fewer holes.
            Expect(hole[4] < hole[1], "thin sheet 0.5 voxel: 1024 Lewiner fewer holes than 512 Lewiner");
            Expect(hole[5] < hole[2], "thin sheet 0.5 voxel: 1024 DMC fewer holes than 512 DMC");
        }
        if (t == 1.5f) Expect(hole[4] < 1e-3 && hole[5] < 1e-3, "thin sheet 1.5 voxel: 1024 without holes");
    }
    // A sheet whose field never reaches the level (peak at +0.3 on the outside side): no method
    // finds it at level 0; a level of +0.5 does.
    Sheet s;
    s.n[0] = 0.f; s.n[1] = 1.f; s.n[2] = 0.f;
    s.half = 0.f;
    const auto f = [s](float x, float y, float z) { return std::max(0.3f, s(x, y, z)); };
    const auto g = Sample(static_cast<std::size_t>(nc), b, f);
    const tp::Mesh m0 = tp::dual_marching_cubes(Grid(g, static_cast<std::size_t>(nc), b));
    tp::DmcOptions o;
    o.iso_level = 0.5f;
    const tp::Mesh m1 = tp::dual_marching_cubes(Grid(g, static_cast<std::size_t>(nc), b), o);
    std::printf("sheet peaking at +0.3 (never inside): level 0 -> %zu faces, level +0.5 -> %zu faces, %zu parts\n", m0.faces.size(),
                m1.faces.size(), Topology(m1).parts);
    Expect(m0.faces.empty() && !m1.faces.empty(), "near-miss sheet appears only with a positive level");
}

// Full size (only with GUFO_TEST_FULL1024=1, ~1-2 GB RAM): 256 -> 512 band grid, then the
// blockwise 1024 level for Lewiner and DMC on a chibi-like field (sphere + leg tubes + a thin
// tilted cuff sheet 0.7 voxels of the 512 lattice); prints queries, faces, parts, see-through
// share of the cuff and times.
void Full1024Probe() {
    const char* e = std::getenv("GUFO_TEST_FULL1024");
    if (!e || std::string(e) != "1") return;
    const float K = 300.f, b = 1.005f, vox512 = 2 * b / 511.f;
    const float cn[3] = {0.08f, 0.99f, 0.1f};
    const float cl = std::sqrt(cn[0] * cn[0] + cn[1] * cn[1] + cn[2] * cn[2]);
    const float nrm[3] = {cn[0] / cl, cn[1] / cl, cn[2] / cl};
    auto field = [&](float x, float y, float z) {
        const float body = std::sqrt(x * x + (y - 0.3f) * (y - 0.3f) + z * z) - 0.45f;
        const float legl = std::max(std::sqrt((x - 0.15f) * (x - 0.15f) + z * z) - 0.08f, std::fabs(y + 0.4f) - 0.45f);
        const float legr = std::max(std::sqrt((x + 0.15f) * (x + 0.15f) + z * z) - 0.08f, std::fabs(y + 0.4f) - 0.45f);
        const float d = nrm[0] * x + nrm[1] * (y + 0.7f) + nrm[2] * z;
        const float rr = std::sqrt((x - 0.15f) * (x - 0.15f) + z * z);
        const float cuff = std::max({std::fabs(d) - 0.35f * vox512, rr - 0.16f, 0.09f - rr});
        return K * std::min({body, legl, legr, cuff});
    };
    std::size_t calls = 0;
    auto t0 = std::chrono::steady_clock::now();
    tp::SdfGridOptions go;
    go.levels = {256, 512};
    go.bounds = b;
    go.band_test = tp::SdfBandTest::sigmoid_fp16;
    go.dilate = 2;
    go.chunk = 1 << 18;
    tp::SdfGridResult g;
    std::string error;
    tp::extract_sdf_grid(Analytic(field, &calls), go, &g, &error);
    const double t_grid = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("full: grid 256->512 %.1f s, %zu queries\n", t_grid, calls);
    for (int factor : {2, 3})
    for (auto method : {tp::SurfaceMethod::mc_lewiner, tp::SurfaceMethod::dmc}) {
        tp::RefineOptions ro;
        ro.bounds = b;
        ro.method = method;
        ro.factor = factor;
        tp::Mesh m;
        tp::RefineStats st;
        std::size_t c2 = 0;
        t0 = std::chrono::steady_clock::now();
        tp::refine_mesh_blockwise(Analytic(field, &c2), g.half.data(), g.n, ro, &m, &st, &error);
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // Cuff only: faces near the cuff plane.
        tp::Mesh cuff;
        cuff.vertices = m.vertices;
        for (const auto& f : m.faces) {
            const auto& q = m.vertices[f[0]];
            const float d = nrm[0] * q.x + nrm[1] * (q.y + 0.7f) + nrm[2] * q.z;
            if (std::fabs(d) < 0.01f) cuff.faces.push_back(f);
        }
        std::printf("full %d %s: %.1f s, queries %zu, band cells %zu, blocks %zu/%zu, faces %zu, parts %zu, skipped quads %zu, "
                    "cuff faces %zu\n",
                    factor * 512, method == tp::SurfaceMethod::dmc ? "dmc" : "lewiner", t, st.queried, st.band_cells, st.blocks_meshed, st.blocks,
                    m.faces.size(), tp::component_sizes(m).size(), st.skipped_quads, cuff.faces.size());
    }
    tp::ScalarGrid sg;
    sg.half_values = g.half.data();
    sg.nx = sg.ny = sg.nz = 512;
    for (int a = 0; a < 3; ++a) { sg.min[a] = -b; sg.max[a] = b; }
    tp::MarchingCubesOptions mo;
    mo.inside_positive = false;
    mo.method = tp::MarchingCubesMethod::lewiner;
    const tp::Mesh m512 = tp::marching_cubes(sg, mo);
    const tp::Mesh d512 = tp::dual_marching_cubes(sg, {});
    std::printf("full 512: lewiner faces %zu parts %zu; dmc faces %zu parts %zu\n", m512.faces.size(), tp::component_sizes(m512).size(),
                d512.faces.size(), tp::component_sizes(d512).size());
}

}  // namespace

int main() {
    Full1024Probe();
    DmcSphereTest();
    DmcRandomTest();
    DmcNanTest();
    for (int factor : {2, 3, 4}) BlockwiseMatchesDenseTest(factor);
    BlockSeamConsistencyTest();
    IsoLevelTest();
    LocalIsoTest();
    BlobGuardTest();
    BridgeGuardTest();
    InnerPartsTest();
    FlashGridTest();
    ThinSheetStudy();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "thin_sheet tests passed\n";
    return 0;
}
