// CPU tests for src/models/triposg/marching_cubes.*: analytic sphere SDF (vertex /
// face counts, Euler characteristic, closed oriented surface, volume within 2 %),
// the TripoSG sign convention (positive inside), two disjoint spheres and a random
// field covering all 256 cube cases (every used edge id must be a crossing edge, so a
// broken table row shows up as an open edge inside a cube). The Lewiner variant: sphere,
// orientation, no open edge on random fields (topologically consistent), the counts of
// skimage.measure.marching_cubes(method="lewiner") on a fixed field, thin tubes and plates
// (fewer parts than the classic table), component counting.
// AI-assisted (Claude Code), 2026-11-12; Lewiner tests 2026-12-21.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/triposg/marching_cubes.hpp"

namespace mc = gufo::triposg;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

template <typename F>
std::vector<float> Sample(std::size_t n, float lo, float hi, F f) {
    std::vector<float> values(n * n * n);
    const float step = (hi - lo) / static_cast<float>(n - 1);
    for (std::size_t ix = 0; ix < n; ++ix)
        for (std::size_t iy = 0; iy < n; ++iy)
            for (std::size_t iz = 0; iz < n; ++iz)
                values[(ix * n + iy) * n + iz] =
                    f(lo + static_cast<float>(ix) * step, lo + static_cast<float>(iy) * step,
                      lo + static_cast<float>(iz) * step);
    return values;
}

mc::ScalarGrid Grid(const std::vector<float>& values, std::size_t n, float lo, float hi) {
    mc::ScalarGrid g;
    g.values = values.data();
    g.nx = g.ny = g.nz = n;
    for (int a = 0; a < 3; ++a) { g.min[a] = lo; g.max[a] = hi; }
    return g;
}

void SphereTest() {
    const std::size_t n = 65;
    const float r = 0.7f;
    const auto values = Sample(n, -1.f, 1.f, [&](float x, float y, float z) {
        return std::sqrt(x * x + y * y + z * z) - r;  // plain SDF, negative inside
    });
    mc::MarchingCubesOptions opt;
    opt.inside_positive = false;
    const mc::Mesh mesh = mc::marching_cubes(Grid(values, n, -1.f, 1.f), opt);

    Expect(!mesh.vertices.empty() && !mesh.faces.empty(), "sphere: mesh not empty");
    // Closed triangle mesh of genus 0: F = 2V - 4, E = 3F/2.
    Expect(mesh.faces.size() == 2 * mesh.vertices.size() - 4,
           "sphere: Euler characteristic 2 (V=" + std::to_string(mesh.vertices.size()) +
               " F=" + std::to_string(mesh.faces.size()) + ")");
    // Surface area 4*pi*r^2 at ~0.031 spacing: roughly 4*pi*r^2 / (0.5*h^2) faces.
    Expect(mesh.faces.size() > 8000 && mesh.faces.size() < 20000,
           "sphere: face count plausible (" + std::to_string(mesh.faces.size()) + ")");
    Expect(mc::count_open_edges(mesh) == 0, "sphere: closed and consistently oriented");
    const double expected = 4.0 / 3.0 * 3.14159265358979 * r * r * r;
    const double vol = mc::signed_volume(mesh);
    Expect(std::fabs(vol - expected) / expected < 0.02,
           "sphere: volume " + std::to_string(vol) + " ~ " + std::to_string(expected));
    Expect(vol > 0, "sphere: outward orientation (positive signed volume)");
    float bmin[3], bmax[3];
    Expect(mc::bounding_box(mesh, bmin, bmax), "sphere: bounding box");
    for (int a = 0; a < 3; ++a) {
        Expect(std::fabs(bmin[a] + r) < 0.02f && std::fabs(bmax[a] - r) < 0.02f,
               "sphere: bbox axis " + std::to_string(a));
    }
    // All vertices lie on the sphere within one cell.
    float worst = 0.f;
    for (const auto& v : mesh.vertices)
        worst = std::max(worst, std::fabs(std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z) - r));
    Expect(worst < 0.01f, "sphere: vertices on the surface (worst " + std::to_string(worst) + ")");

    // TripoSG convention: the decoder returns -SDF (positive inside). Same mesh expected.
    std::vector<float> negated(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) negated[i] = -values[i];
    mc::MarchingCubesOptions opt_pos;
    opt_pos.inside_positive = true;
    const mc::Mesh mesh_pos = mc::marching_cubes(Grid(negated, n, -1.f, 1.f), opt_pos);
    Expect(mesh_pos.vertices.size() == mesh.vertices.size() && mesh_pos.faces.size() == mesh.faces.size(),
           "inside_positive: same counts");
    Expect(mc::signed_volume(mesh_pos) > 0 && mc::count_open_edges(mesh_pos) == 0,
           "inside_positive: outward and closed");

    // Without welding every triangle has its own vertices.
    mc::MarchingCubesOptions opt_soup = opt;
    opt_soup.weld = false;
    const mc::Mesh soup = mc::marching_cubes(Grid(values, n, -1.f, 1.f), opt_soup);
    Expect(soup.faces.size() == mesh.faces.size() && soup.vertices.size() == 3 * soup.faces.size(),
           "weld=false: triangle soup");
}

void TwoSpheresTest() {
    const std::size_t n = 49;
    const auto values = Sample(n, -1.f, 1.f, [](float x, float y, float z) {
        const float a = std::sqrt((x - 0.45f) * (x - 0.45f) + y * y + z * z) - 0.35f;
        const float b = std::sqrt((x + 0.45f) * (x + 0.45f) + y * y + z * z) - 0.35f;
        return std::min(a, b);
    });
    mc::MarchingCubesOptions opt;
    opt.inside_positive = false;
    const mc::Mesh mesh = mc::marching_cubes(Grid(values, n, -1.f, 1.f), opt);
    // Two genus-0 components: V - E + F = 4.
    Expect(mesh.faces.size() == 2 * mesh.vertices.size() - 8, "two spheres: Euler characteristic 4");
    Expect(mc::count_open_edges(mesh) == 0, "two spheres: closed");
    const double expected = 2.0 * 4.0 / 3.0 * 3.14159265358979 * 0.35 * 0.35 * 0.35;
    Expect(std::fabs(mc::signed_volume(mesh) - expected) / expected < 0.03, "two spheres: volume");
}

void RandomFieldTest() {
    // Every one of the 256 cases occurs; each cube's patch must be manifold inside the
    // cube (the table only references crossing edges, so an open edge inside a cube
    // means a broken row). Open edges between neighbouring cubes can legitimately
    // occur on ambiguous faces with the classic table; they are counted separately.
    const std::size_t n = 12;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> values(n * n * n);
    std::vector<bool> seen(256, false);
    for (int round = 0; round < 30; ++round) {
        for (auto& v : values) v = dist(rng);
        for (std::size_t ix = 0; ix + 1 < n; ++ix)
            for (std::size_t iy = 0; iy + 1 < n; ++iy)
                for (std::size_t iz = 0; iz + 1 < n; ++iz) {
                    int idx = 0;
                    const int off[8][3] = {{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};
                    for (int c = 0; c < 8; ++c)
                        if (values[((ix + off[c][0]) * n + iy + off[c][1]) * n + iz + off[c][2]] < 0.f) idx |= 1 << c;
                    seen[static_cast<std::size_t>(idx)] = true;
                }
        mc::MarchingCubesOptions opt;
        opt.inside_positive = false;
        const mc::Mesh mesh = mc::marching_cubes(Grid(values, n, -1.f, 1.f), opt);
        Expect(!mesh.faces.empty(), "random: mesh produced");
        for (const auto& f : mesh.faces)
            for (auto i : f) Expect(i < mesh.vertices.size(), "random: index in range");
        // With welding the open edges are only on ambiguous faces: far fewer than the
        // ~1/8 of all edges a broken row would produce.
        const std::size_t open = mc::count_open_edges(mesh);
        Expect(open < mesh.faces.size() * 3 / 8,
               "random: open edges " + std::to_string(open) + " of " + std::to_string(mesh.faces.size() * 3));
    }
    int covered = 0;
    for (bool s : seen) covered += s ? 1 : 0;
    Expect(covered == 256, "random: all 256 cases exercised (" + std::to_string(covered) + ")");
}

void EmptyAndDegenerateTest() {
    const std::size_t n = 8;
    const auto all_outside = Sample(n, -1.f, 1.f, [](float, float, float) { return 1.f; });
    mc::MarchingCubesOptions opt;
    opt.inside_positive = false;
    Expect(mc::marching_cubes(Grid(all_outside, n, -1.f, 1.f), opt).faces.empty(), "all outside: no faces");
    mc::ScalarGrid bad;
    Expect(mc::marching_cubes(bad, opt).faces.empty(), "null grid: no faces");
    const mc::Mesh empty;
    float a[3], b[3];
    Expect(!mc::bounding_box(empty, a, b), "empty mesh: no bbox");
    Expect(mc::count_open_edges(empty) == 0 && mc::signed_volume(empty) == 0.0, "empty mesh: zero");
}

const char* MethodName(mc::MarchingCubesMethod m) {
    return m == mc::MarchingCubesMethod::lewiner ? "lewiner" : m == mc::MarchingCubesMethod::classic ? "classic" : "join";
}

// The sphere through the other two methods: closed, genus 0, outward, both sign conventions.
void MethodSphereTest() {
    const std::size_t n = 65;
    const float r = 0.7f;
    const auto values = Sample(n, -1.f, 1.f, [&](float x, float y, float z) { return std::sqrt(x * x + y * y + z * z) - r; });
    std::vector<float> negated(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) negated[i] = -values[i];
    const double expected = 4.0 / 3.0 * 3.14159265358979 * r * r * r;
    for (auto method : {mc::MarchingCubesMethod::classic_join_inside, mc::MarchingCubesMethod::lewiner}) {
        const std::string name = MethodName(method);
        mc::MarchingCubesOptions opt;
        opt.inside_positive = false;
        opt.method = method;
        const mc::Mesh mesh = mc::marching_cubes(Grid(values, n, -1.f, 1.f), opt);
        Expect(mesh.faces.size() == 2 * mesh.vertices.size() - 4, name + " sphere: Euler characteristic 2");
        Expect(mc::count_open_edges(mesh) == 0, name + " sphere: closed");
        const double vol = mc::signed_volume(mesh);
        Expect(vol > 0 && std::fabs(vol - expected) / expected < 0.02, name + " sphere: outward, volume " + std::to_string(vol));
        float worst = 0.f;
        for (const auto& v : mesh.vertices) worst = std::max(worst, std::fabs(std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z) - r));
        Expect(worst < 0.01f, name + " sphere: vertices on the surface");
        mc::MarchingCubesOptions pos = opt;
        pos.inside_positive = true;
        const mc::Mesh mesh_pos = mc::marching_cubes(Grid(negated, n, -1.f, 1.f), pos);
        Expect(mesh_pos.faces.size() == mesh.faces.size() && mc::signed_volume(mesh_pos) > 0 && mc::count_open_edges(mesh_pos) == 0,
               name + " sphere: inside_positive gives the same closed outward mesh");
        mc::MarchingCubesOptions soup = opt;
        soup.weld = false;
        const mc::Mesh s = mc::marching_cubes(Grid(values, n, -1.f, 1.f), soup);
        Expect(s.faces.size() == mesh.faces.size() && s.vertices.size() == 3 * s.faces.size(), name + " weld=false: triangle soup");
    }
    // iso_level: occupancy 1 inside / 0 outside, inside_positive, level -0.5 (the print step's use).
    const auto occ = Sample(n, -1.f, 1.f, [&](float x, float y, float z) { return std::sqrt(x * x + y * y + z * z) < r ? 1.f : 0.f; });
    for (auto method : {mc::MarchingCubesMethod::classic, mc::MarchingCubesMethod::classic_join_inside, mc::MarchingCubesMethod::lewiner}) {
        mc::MarchingCubesOptions opt;
        opt.inside_positive = true;
        opt.iso_level = -0.5f;
        opt.method = method;
        const mc::Mesh mesh = mc::marching_cubes(Grid(occ, n, -1.f, 1.f), opt);
        const double vol = mc::signed_volume(mesh);
        Expect(mc::count_open_edges(mesh) == 0 && std::fabs(vol - expected) / expected < 0.05,
               std::string(MethodName(method)) + " occupancy at level -0.5: closed, volume " + std::to_string(vol));
    }
}

// Lewiner is topologically consistent: on random fields every edge is shared by exactly two
// faces (the surface is cut by the grid border, so the border cells are kept outside).
void LewinerRandomClosedTest() {
    const std::size_t n = 14;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> values(n * n * n);
    for (int round = 0; round < 30; ++round) {
        for (std::size_t ix = 0; ix < n; ++ix)
            for (std::size_t iy = 0; iy < n; ++iy)
                for (std::size_t iz = 0; iz < n; ++iz) {
                    const bool border = ix == 0 || iy == 0 || iz == 0 || ix == n - 1 || iy == n - 1 || iz == n - 1;
                    values[(ix * n + iy) * n + iz] = border ? 1.f : dist(rng);
                }
        mc::MarchingCubesOptions opt;
        opt.inside_positive = false;
        opt.method = mc::MarchingCubesMethod::lewiner;
        const mc::Mesh mesh = mc::marching_cubes(Grid(values, n, -1.f, 1.f), opt);
        Expect(!mesh.faces.empty(), "lewiner random: mesh produced");
        for (const auto& f : mesh.faces)
            for (auto i : f) Expect(i < mesh.vertices.size(), "lewiner random: index in range");
        Expect(mc::count_open_edges(mesh) == 0, "lewiner random round " + std::to_string(round) + ": no open edge (" +
                                                     std::to_string(mc::count_open_edges(mesh)) + ")");
    }
}

// skimage.measure.marching_cubes(vol, 0.0, method="lewiner") on this field gives 6040 vertices and
// 11974 faces (scikit-image 0.26.0; the triangle sets were also compared one by one, equal).
void LewinerSkimageCountsTest() {
    const std::size_t n = 16;
    std::vector<float> values(n * n * n);
    std::uint64_t state = 12345;
    for (auto& v : values) {
        state = (state * 1103515245ULL + 12345ULL) & 0x7FFFFFFFULL;
        v = static_cast<float>(static_cast<double>(state) / 2147483648.0 * 2.0 - 1.0);
    }
    mc::MarchingCubesOptions opt;
    opt.inside_positive = true;   // skimage: bit set above the level
    opt.method = mc::MarchingCubesMethod::lewiner;
    mc::ScalarGrid g = Grid(values, n, 0.f, static_cast<float>(n - 1));
    const mc::Mesh mesh = mc::marching_cubes(g, opt);
    Expect(mesh.vertices.size() == 6040 && mesh.faces.size() == 11974,
           "lewiner = skimage counts (V=" + std::to_string(mesh.vertices.size()) + " F=" + std::to_string(mesh.faces.size()) + ")");
}

// Thin features at the sampling limit (tube radius 0.5-1 voxel, plate 1-2 voxels), all attached
// to one sphere, so the true shape is one part. The classic table splits the inside corners of
// every ambiguous face; Lewiner decides by the saddle value. Counts measured 21.12.2026:
//   tube r 0.75 voxel, plate 1.5 voxel, 128^3: classic 21 parts, join 2, lewiner 1.
float SegmentDistance(float px, float py, float pz, const float a[3], const float b[3]) {
    const float ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, ap[3] = {px - a[0], py - a[1], pz - a[2]};
    float t = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]);
    t = std::min(1.f, std::max(0.f, t));
    const float d[3] = {ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2]};
    return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
}

float ThinBody(float x, float y, float z, float h, float tube_voxels, float plate_voxels) {
    float d = std::sqrt(x * x + (y + 0.2f) * (y + 0.2f) + z * z) - 0.35f;
    for (int s = 0; s < 12; ++s) {   // curved strands leaving the sphere
        const float a = 6.2831853f * static_cast<float>(s) / 12.f, tilt = 0.35f + 0.25f * static_cast<float>(s % 3);
        float prev[3] = {0.25f * std::cos(a), 0.f, 0.25f * std::sin(a)};
        for (int k = 1; k <= 8; ++k) {
            const float t = static_cast<float>(k) / 8.f, r = 0.25f + 0.45f * t;
            const float cur[3] = {r * std::cos(a + 0.6f * t), tilt * t - 0.5f * t * t, r * std::sin(a + 0.6f * t)};
            d = std::min(d, SegmentDistance(x, y, z, prev, cur) - tube_voxels * h);
            for (int c = 0; c < 3; ++c) prev[c] = cur[c];
        }
    }
    // A tilted hem: a slab ring between radius 0.2 and 0.6 around (0, -0.45, 0).
    const float nx = 0.25f, ny = 1.f, nz = 0.15f, nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    const float py = y + 0.45f;
    const float slab = std::fabs((x * nx + py * ny + z * nz) / nl) - 0.5f * plate_voxels * h;
    const float rr = std::sqrt(x * x + z * z);
    return std::min(d, std::max(slab, std::max(rr - 0.6f, 0.2f - rr)));
}

void ThinFeaturePartsTest() {
    const std::size_t n = 128;
    const float h = 2.f / static_cast<float>(n - 1);
    const auto values = Sample(n, -1.f, 1.f, [&](float x, float y, float z) { return ThinBody(x, y, z, h, 0.75f, 1.5f); });
    std::size_t parts[3] = {0, 0, 0};
    int k = 0;
    for (auto method : {mc::MarchingCubesMethod::classic, mc::MarchingCubesMethod::classic_join_inside, mc::MarchingCubesMethod::lewiner}) {
        mc::MarchingCubesOptions opt;
        opt.inside_positive = false;
        opt.method = method;
        const mc::Mesh mesh = mc::marching_cubes(Grid(values, n, -1.f, 1.f), opt);
        parts[k++] = mc::component_sizes(mesh).size();
        Expect(mc::count_open_edges(mesh) == 0 && mc::signed_volume(mesh) > 0, std::string(MethodName(method)) + " thin body: closed, outward");
    }
    std::cout << "thin body parts: classic " << parts[0] << ", join " << parts[1] << ", lewiner " << parts[2] << '\n';
    Expect(parts[2] == 1, "lewiner thin body: one part (" + std::to_string(parts[2]) + ")");
    Expect(parts[0] >= 10, "classic thin body: splits (" + std::to_string(parts[0]) + " parts)");
}

void ComponentSizesTest() {
    const std::size_t n = 49;
    const auto values = Sample(n, -1.f, 1.f, [](float x, float y, float z) {
        const float a = std::sqrt((x - 0.45f) * (x - 0.45f) + y * y + z * z) - 0.35f;
        const float b = std::sqrt((x + 0.5f) * (x + 0.5f) + y * y + z * z) - 0.2f;
        return std::min(a, b);
    });
    mc::MarchingCubesOptions opt;
    opt.inside_positive = false;
    opt.method = mc::MarchingCubesMethod::lewiner;
    const mc::Mesh mesh = mc::marching_cubes(Grid(values, n, -1.f, 1.f), opt);
    const auto sizes = mc::component_sizes(mesh);
    Expect(sizes.size() == 2 && sizes[0] > sizes[1] && sizes[0] + sizes[1] == mesh.faces.size(), "component sizes: two parts, largest first");
    Expect(mc::component_sizes(mc::Mesh{}).empty(), "component sizes: empty mesh");
}

}  // namespace

int main() {
    SphereTest();
    TwoSpheresTest();
    RandomFieldTest();
    EmptyAndDegenerateTest();
    MethodSphereTest();
    LewinerRandomClosedTest();
    LewinerSkimageCountsTest();
    ThinFeaturePartsTest();
    ComponentSizesTest();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "marching_cubes_test: ok\n";
    return 0;
}
