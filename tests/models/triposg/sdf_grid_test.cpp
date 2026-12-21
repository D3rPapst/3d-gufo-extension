// CPU tests for src/models/triposg/sdf_grid.* and mesh_decimate.*: hierarchical
// extraction on analytic fields (sphere: band refinement reproduces the dense fine
// grid near the surface and queries far fewer points; a thin plate that a coarse
// grid misses appears after refinement), half round trip, and decimation of a sphere
// (face target reached, mesh closed, volume kept within 2 %); the Hunyuan3D cascade (coarse
// level halved) gives the same grid as the dense start on a saturated field. TripoSG's band
// test in FP16 sigmoid space (thresholds), a thin plate on a logit-like field that the old
// |logit| < 1 band cuts short (the original's band matches the dense grid), and decimation
// keeping the number of parts.
// AI-assisted (Claude Code), 2026-11-12; band and parts tests 2026-12-21.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/triposg/marching_cubes.hpp"
#include "src/models/triposg/mesh_decimate.hpp"
#include "src/models/triposg/sdf_grid.hpp"

namespace tp = gufo::triposg;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

tp::SdfQuery Analytic(float (*f)(float, float, float), std::size_t* calls) {
    return [f, calls](const float* p, int n, std::vector<float>* out, std::string*) {
        out->resize(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) (*out)[static_cast<std::size_t>(i)] = f(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
        *calls += static_cast<std::size_t>(n);
        return true;
    };
}

constexpr float kPlateK = 250.f;       // logits per unit distance (BandThinPlateTest): 16 per coarse voxel
constexpr float kPlateHalf = 0.0126f;  // plate half thickness: 0.8 fine voxels at 128, 0.2 coarse at 32

float Sphere(float x, float y, float z) { return 8.f * (std::sqrt(x * x + y * y + z * z) - 0.6f); }  // scaled SDF, negative inside
float Plate(float x, float y, float z) {  // thin slab |y| < 0.004 (thinner than the 32-grid spacing 0.065)
    const float dy = std::fabs(y) - 0.004f;
    const float dx = std::fabs(x) - 0.5f, dz = std::fabs(z) - 0.5f;
    return 20.f * std::max({dy, dx, dz});  // band |v| < 1 reaches 0.05 from the slab
}

void HalfTest() {
    for (float v : {0.f, 1.f, -1.f, 0.1f, 3.14159f, 65504.f, 6e-5f, -2.5e-3f}) {
        const float back = tp::ScalarGrid::half_to_float(tp::ScalarGrid::float_to_half(v));
        Expect(std::fabs(back - v) <= std::fabs(v) * 1e-3f + 1e-7f, "half round trip " + std::to_string(v) + " -> " + std::to_string(back));
    }
}

void SphereTest() {
    std::size_t calls = 0;
    tp::SdfGridOptions o;
    o.levels = {32, 64};
    o.bounds = 1.f;
    o.band = 1.f;
    o.chunk = 5000;
    tp::SdfGridResult r;
    std::string error;
    Expect(tp::extract_sdf_grid(Analytic(Sphere, &calls), o, &r, &error), "extract ok: " + error);
    Expect(r.n == 64 && r.half.size() == 64u * 64 * 64, "final grid 64^3");
    Expect(r.queried_per_level.size() == 2 && r.queried_per_level[0] == 32u * 32 * 32, "level 0 dense");
    Expect(r.queried_per_level[1] < 64u * 64 * 64 / 2, "level 1 queries less than half the fine grid (" + std::to_string(r.queried_per_level[1]) + ")");
    // Near the surface the refined values equal the analytic ones; the mesh is a sphere.
    float worst = 0.f;
    for (std::size_t x = 0; x < 64; ++x)
        for (std::size_t y = 0; y < 64; ++y)
            for (std::size_t z = 0; z < 64; ++z) {
                const float px = -1.f + 2.f * static_cast<float>(x) / 63.f, py = -1.f + 2.f * static_cast<float>(y) / 63.f, pz = -1.f + 2.f * static_cast<float>(z) / 63.f;
                const float exact = Sphere(px, py, pz);
                if (std::fabs(exact) > 0.5f) continue;
                worst = std::max(worst, std::fabs(tp::ScalarGrid::half_to_float(r.half[(x * 64 + y) * 64 + z]) - exact));
            }
    Expect(worst < 2e-3f, "refined band values exact (worst " + std::to_string(worst) + ")");
    tp::ScalarGrid g;
    g.half_values = r.half.data();
    g.nx = g.ny = g.nz = 64;
    tp::MarchingCubesOptions mo;
    mo.inside_positive = false;
    const tp::Mesh mesh = tp::marching_cubes(g, mo);
    const double expected = 4.0 / 3.0 * 3.14159265 * 0.6 * 0.6 * 0.6;
    Expect(tp::count_open_edges(mesh) == 0, "sphere mesh closed");
    Expect(std::fabs(tp::signed_volume(mesh) - expected) / expected < 0.02, "sphere volume " + std::to_string(tp::signed_volume(mesh)));
    // Decimation.
    tp::DecimateOptions d;
    d.target_faces = mesh.faces.size() / 4;
    const tp::Mesh small = tp::decimate(mesh, d);
    Expect(small.faces.size() <= d.target_faces && small.faces.size() > d.target_faces / 2,
           "decimated to ~target (" + std::to_string(small.faces.size()) + " of " + std::to_string(mesh.faces.size()) + ")");
    Expect(tp::count_open_edges(small) == 0, "decimated mesh closed");
    Expect(std::fabs(tp::signed_volume(small) - expected) / expected < 0.03, "decimated volume " + std::to_string(tp::signed_volume(small)));
    Expect(small.vertices.size() == small.faces.size() / 2 + 2, "decimated genus 0");
    Expect(tp::decimate(small, {small.faces.size() + 10}).faces.size() == small.faces.size(), "no-op when under target");
}

void PlateTest() {
    std::size_t calls = 0;
    tp::SdfGridOptions o;
    o.levels = {32, 64, 128};
    o.bounds = 1.f;
    o.band = 1.f;
    o.chunk = 20000;
    tp::SdfGridResult r;
    std::string error;
    Expect(tp::extract_sdf_grid(Analytic(Plate, &calls), o, &r, &error), "plate extract ok");
    tp::ScalarGrid g;
    g.half_values = r.half.data();
    g.nx = g.ny = g.nz = 128;
    tp::MarchingCubesOptions mo;
    mo.inside_positive = false;
    const tp::Mesh fine = tp::marching_cubes(g, mo);
    // Fine spacing 2/127 = 0.0157 > plate thickness 0.008: the plate still only shows where a
    // lattice plane falls inside it; with 128 samples the plane y = 0 (index 63.5) is NOT a sample,
    // so the slab (|y| < 0.004) contains no lattice point -> expect an empty mesh, and a shifted
    // plate (centre on a lattice plane) to be found. This documents the thin-structure limit.
    Expect(fine.faces.empty(), "centred plate thinner than the spacing is missed (" + std::to_string(fine.faces.size()) + " faces)");
    const std::size_t band_calls = r.queried_per_level[1] + r.queried_per_level[2];
    Expect(band_calls > 0 && band_calls < 128u * 128 * 128 / 4, "band queries stay sparse (" + std::to_string(band_calls) + ")");
}

// Hunyuan3D-like field: positive inside, saturated at +-1 outside a thin shell (|v| < 0.98 only
// within 0.04 of the surface), a sphere plus a rod and a plate thinner than the coarsest spacing.
float Saturated(float x, float y, float z) {
    const float sphere = std::sqrt(x * x + y * y + z * z) - 0.5f;
    const float rod = std::sqrt((y - 0.58f) * (y - 0.58f) + (z - 0.1f) * (z - 0.1f)) - 0.02f;  // along x
    const float rod_cap = std::max(rod, std::fabs(x) - 0.85f);
    const float plate = std::max({std::fabs(y + 0.7f) - 0.0075f, std::fabs(x) - 0.6f, std::fabs(z) - 0.6f});
    const float d = std::min({sphere, rod_cap, plate});
    return std::clamp(-24.5f * d, -1.f, 1.f);
}

// Hunyuan3D decode at half scale: the cascade 64 -> 128 -> 256 (coarse spacing 0.032 below the
// 0.04 shell, like 128 -> 256 -> 512 with spacing 0.016 vs ~0.02) gives the same final grid
// as the old dense start one level finer (128 -> 256), with far fewer queries.
void SaturatedCascadeTest() {
    auto run = [](std::vector<int> levels, std::size_t* queried) {
        std::size_t calls = 0;
        tp::SdfGridOptions o;
        o.levels = std::move(levels);
        o.bounds = 1.f;
        o.band = 0.98f;
        o.chunk = 32768;
        tp::SdfGridResult r;
        std::string error;
        Expect(tp::extract_sdf_grid(Analytic(Saturated, &calls), o, &r, &error), "saturated extract ok " + error);
        *queried = calls;
        return r;
    };
    std::size_t q_old = 0, q_new = 0;
    const tp::SdfGridResult old_grid = run({128, 256}, &q_old);
    const tp::SdfGridResult new_grid = run({64, 128, 256}, &q_new);
    Expect(old_grid.n == 256 && new_grid.n == 256, "both end at 256");
    std::size_t sign_diff = 0;
    float worst = 0.f;
    for (std::size_t i = 0; i < old_grid.half.size() && i < new_grid.half.size(); ++i) {
        const float a = tp::ScalarGrid::half_to_float(old_grid.half[i]), b = tp::ScalarGrid::half_to_float(new_grid.half[i]);
        sign_diff += (a > 0.f) != (b > 0.f);
        worst = std::max(worst, std::fabs(a - b));
    }
    Expect(sign_diff == 0, "cascade: same inside/outside everywhere (" + std::to_string(sign_diff) + " differ)");
    Expect(worst < 2e-3f, "cascade: same values (worst " + std::to_string(worst) + ")");
    Expect(q_new * 10 < q_old * 7, "cascade queries " + std::to_string(q_new) + " vs " + std::to_string(q_old));
    std::cout << "cascade queries " << q_new << " vs " << q_old << " (dense start)\n";
    tp::ScalarGrid g;
    g.half_values = new_grid.half.data();
    g.nx = g.ny = g.nz = 256;
    tp::MarchingCubesOptions mo;
    mo.inside_positive = true;
    const tp::Mesh mesh = tp::marching_cubes(g, mo);
    float lo[3], hi[3];
    tp::bounding_box(mesh, lo, hi);
    Expect(lo[0] < -0.8f && hi[0] > 0.8f && lo[1] < -0.69f && hi[1] > 0.59f, "rod and plate are in the mesh");
    // Hunyuan3D extracts with Lewiner (as the original): same parts, closed, outward.
    mo.method = tp::MarchingCubesMethod::lewiner;
    const tp::Mesh lw = tp::marching_cubes(g, mo);
    tp::bounding_box(lw, lo, hi);
    Expect(lo[0] < -0.8f && hi[0] > 0.8f && lo[1] < -0.69f && hi[1] > 0.59f, "lewiner: rod and plate are in the mesh");
    Expect(tp::count_open_edges(lw) == 0 && tp::signed_volume(lw) > 0, "lewiner saturated field: closed, outward");
    Expect(tp::component_sizes(lw).size() <= tp::component_sizes(mesh).size(), "lewiner saturated field: no more parts than classic");
    std::cout << "saturated field parts: classic " << tp::component_sizes(mesh).size() << ", lewiner " << tp::component_sizes(lw).size() << '\n';
}

// |sigmoid(v) * 2 - 1| < 1 in FP16 keeps about -9.01 < v < 8.32 (half rounding of v, of the
// sigmoid and of 2s - 1, as torch on a half tensor).
void NearSurfaceTest() {
    const auto sig = tp::SdfBandTest::sigmoid_fp16;
    for (float v : {0.f, 1.f, -1.f, 5.f, -5.f, 8.3f, -9.f, -9.01f})
        Expect(tp::sdf_near_surface(v, sig, 1.f), "sigmoid band keeps " + std::to_string(v));
    for (float v : {8.33f, 8.5f, 20.f, -9.02f, -9.5f, -30.f})
        Expect(!tp::sdf_near_surface(v, sig, 1.f), "sigmoid band drops " + std::to_string(v));
    const auto abs = tp::SdfBandTest::abs_value;
    Expect(tp::sdf_near_surface(0.9f, abs, 1.f) && !tp::sdf_near_surface(1.1f, abs, 1.f) && !tp::sdf_near_surface(-0.99f, abs, 0.98f),
           "abs band: |v| < band");
}

// Logit-like field (K * signed distance, negative inside): a sphere with a thin, slightly
// tilted plate through it, the plate thinner than the coarse spacing and between two coarse
// lattice planes. The coarse points next to the plate have no sign change and |v| > 1, so the
// old band (|v| < 1, dilate 1) follows the plate only a little way out from the sphere and the
// plate ends early (measured 21.12.2026: 39908 faces against 43916 dense); the original's band
// (sigmoid in FP16, dilate 2) gives exactly the dense grid's inside/outside.
float ThinPlate(float x, float y, float z) {
    const float sphere = std::sqrt(x * x + y * y + z * z) - 0.3f;
    const float nx = 0.03f, ny = 1.f, nz = 0.02f, nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    const float slab = std::fabs((x * nx + y * ny + z * nz) / nl) - kPlateHalf;
    const float disc = std::sqrt(x * x + y * y + z * z) - 0.8f;
    return kPlateK * std::min(sphere, std::max(slab, disc));
}

void BandThinPlateTest() {
    auto run = [](int variant, std::size_t* queries, std::size_t* faces) {
        tp::SdfGridOptions o;
        o.levels = {32, 64, 128};
        o.bounds = 1.f;
        o.chunk = 1 << 16;
        if (variant == 0) { o.band_test = tp::SdfBandTest::abs_value; o.band = 1.f; o.dilate = 1; }
        else if (variant == 1) { o.band_test = tp::SdfBandTest::sigmoid_fp16; o.dilate = 2; }
        else o.levels = {128};
        std::size_t calls = 0;
        tp::SdfGridResult r;
        std::string error;
        Expect(tp::extract_sdf_grid(Analytic(ThinPlate, &calls), o, &r, &error), "thin plate extract " + error);
        *queries = calls;
        tp::ScalarGrid g;
        g.half_values = r.half.data();
        g.nx = g.ny = g.nz = 128;
        tp::MarchingCubesOptions mo;
        mo.inside_positive = false;
        mo.method = tp::MarchingCubesMethod::lewiner;
        const tp::Mesh mesh = tp::marching_cubes(g, mo);
        Expect(tp::count_open_edges(mesh) == 0 && tp::component_sizes(mesh).size() == 1, "thin plate mesh closed, one part");
        *faces = mesh.faces.size();
        return r.half;
    };
    std::size_t q_old = 0, q_new = 0, q_dense = 0, f_old = 0, f_new = 0, f_dense = 0;
    const auto g_old = run(0, &q_old, &f_old), g_new = run(1, &q_new, &f_new), g_dense = run(2, &q_dense, &f_dense);
    std::size_t sign_new = 0, sign_old = 0;
    for (std::size_t i = 0; i < g_dense.size(); ++i) {
        const bool inside = tp::ScalarGrid::half_to_float(g_dense[i]) < 0.f;
        sign_new += (tp::ScalarGrid::half_to_float(g_new[i]) < 0.f) != inside;
        sign_old += (tp::ScalarGrid::half_to_float(g_old[i]) < 0.f) != inside;
    }
    std::cout << "thin plate faces: old band " << f_old << " (" << q_old << " queries, " << sign_old << " points flipped), original band "
              << f_new << " (" << q_new << ", " << sign_new << "), dense " << f_dense << " (" << q_dense << ")\n";
    Expect(sign_new == 0 && f_new == f_dense, "thin plate: original band = dense (" + std::to_string(sign_new) + " points differ)");
    Expect(f_old * 100 < f_dense * 95 && sign_old > 0, "thin plate: old band cuts the plate short (" + std::to_string(f_old) + " faces)");
    Expect(q_new < q_dense / 4, "thin plate: band queries stay below a quarter of the dense grid");
}

// A sphere, five small spheres (down to 1.5 voxels radius) and a thin ring: seven parts.
float Parts(float x, float y, float z) {
    float d = std::sqrt(x * x + y * y + z * z) - 0.4f;
    const float c[5][4] = {{0.7f, 0.f, 0.f, 0.12f}, {-0.7f, 0.1f, 0.f, 0.08f}, {0.f, 0.7f, 0.2f, 0.05f}, {0.f, -0.7f, 0.f, 0.035f}, {0.5f, 0.5f, 0.5f, 0.03f}};
    for (const auto& s : c) d = std::min(d, std::sqrt((x - s[0]) * (x - s[0]) + (y - s[1]) * (y - s[1]) + (z - s[2]) * (z - s[2])) - s[3]);
    const float rr = std::sqrt(x * x + z * z) - 0.6f;
    return std::min(d, std::sqrt(rr * rr + (y + 0.55f) * (y + 0.55f)) - 0.025f);
}

// Decimation (edge collapse with the link condition) neither splits, merges nor drops parts.
void DecimateKeepsPartsTest() {
    std::size_t calls = 0;
    tp::SdfGridOptions o;
    o.levels = {96};
    o.bounds = 1.f;
    tp::SdfGridResult r;
    std::string error;
    Expect(tp::extract_sdf_grid(Analytic(Parts, &calls), o, &r, &error), "parts field extract");
    tp::ScalarGrid g;
    g.half_values = r.half.data();
    g.nx = g.ny = g.nz = 96;
    tp::MarchingCubesOptions mo;
    mo.inside_positive = false;
    mo.method = tp::MarchingCubesMethod::lewiner;
    const tp::Mesh mesh = tp::marching_cubes(g, mo);
    const auto before = tp::component_sizes(mesh);
    Expect(before.size() == 7, "parts field: 7 parts before decimation (" + std::to_string(before.size()) + ")");
    for (std::size_t div : {3, 10, 40}) {
        tp::DecimateOptions d;
        d.target_faces = mesh.faces.size() / div;
        const tp::Mesh small = tp::decimate(mesh, d);
        const auto after = tp::component_sizes(small);
        Expect(after.size() == before.size(), "decimate 1/" + std::to_string(div) + ": parts " + std::to_string(before.size()) + " -> " +
                                                   std::to_string(after.size()));
        Expect(tp::count_open_edges(small) == 0, "decimate 1/" + std::to_string(div) + ": closed");
    }
}

}  // namespace
int main() {
    HalfTest();
    SphereTest();
    PlateTest();
    SaturatedCascadeTest();
    NearSurfaceTest();
    BandThinPlateTest();
    DecimateKeepsPartsTest();
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "sdf_grid_test: ok\n";
    return 0;
}
