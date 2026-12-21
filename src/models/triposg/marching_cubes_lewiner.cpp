// TripoSG: marching cubes with topological guarantees after
//   T. Lewiner, H. Lopes, A. W. Vieira, G. Tavares, "Efficient implementation of Marching
//   Cubes' cases with topological guarantees", Journal of Graphics Tools 8(2), 2003.
// Port of scikit-image's skimage/measure/_marching_cubes_lewiner_cy.pyx (Lewiner's C++ code,
// ported to Cython by Almar Klein), Copyright (c) 2009-2022 the scikit-image team,
// BSD-3-Clause (licenses/scikit-image.txt). The lookup tables are included unchanged from
// marching_cubes_lewiner_tables.inc (tools/triposg/gen_lewiner_tables.py).
//
// The case analysis (the "big switch", the face test and the interior test) follows the Cython
// code line by line, including its numerics (double precision, epsilon = np.spacing(1.0)) and
// one quirk: where Lewiner's C++ test_internal falls through to `return s < 0`, the Cython port
// falls off the end of a cdef int function and returns 0; we keep the Cython result so that the
// topology matches skimage.measure.marching_cubes(volume, level, method="lewiner").
//
// Frame: the original TripoSG pipeline calls skimage on grid[i][j][k] (C order, k fastest), so
// skimage's x/y/z axes are our iz/iy/ix. We visit the cells and label the cube corners in the
// same way, so the triangulation equals skimage's; the vertices are written in (ix, iy, iz)
// order, which is skimage's output order after its fliplr. Differences to skimage: faces wind
// outward (reverse of skimage's default "descent" order), vertices are
// shared through a hash on the grid edge instead of skimage's face layers (same result), no
// normals/values are computed, and skimage's removal of zero-area faces (only possible when a
// corner value equals the iso level exactly) is not done.
// AI-assisted (Claude Code), 2026-12-21.
#include "marching_cubes_lewiner.hpp"

#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace gufo::triposg::detail {
namespace {

#include "src/models/triposg/marching_cubes_lewiner_tables.inc"

constexpr double kEps = 2.220446049250313e-16;  // np.spacing(1.0), skimage's FLT_EPSILON

// Lewiner corner c sits at (dx, dy, dz) in skimage's (x, y, z) frame.
constexpr int kCorner[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
};
// Edge e joins corners kEdge[e][0] and kEdge[e][1] (skimage's EDGETORELATIVEPOS{X,Y,Z}).
constexpr int kEdge[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},
    {4, 5}, {5, 6}, {6, 7}, {7, 4},
    {0, 4}, {1, 5}, {2, 6}, {3, 7},
};

// Face test: true if the face contains part of the surface (asymptotic decider on the face).
bool test_face(const double* v, int face) {
    const int abs_face = face < 0 ? -face : face;
    double A = 0, B = 0, C = 0, D = 0;
    switch (abs_face) {
        case 1: A = v[0]; B = v[4]; C = v[5]; D = v[1]; break;
        case 2: A = v[1]; B = v[5]; C = v[6]; D = v[2]; break;
        case 3: A = v[2]; B = v[6]; C = v[7]; D = v[3]; break;
        case 4: A = v[3]; B = v[7]; C = v[4]; D = v[0]; break;
        case 5: A = v[0]; B = v[3]; C = v[2]; D = v[1]; break;
        case 6: A = v[4]; B = v[7]; C = v[6]; D = v[5]; break;
        default: break;
    }
    const double ac_bd = A * C - B * D;
    if (ac_bd > -kEps && ac_bd < kEps) return face >= 0;
    return face * A * ac_bd >= 0;  // face and A invert signs
}

// Interior test (cases 4, 6, 7, 10, 12, 13).
bool test_internal(const double* v, int kase, int config, int subconfig, int s) {
    double t = 0, At = 0, Bt = 0, Ct = 0, Dt = 0;
    if (kase == 4 || kase == 10) {
        const double a = (v[4] - v[0]) * (v[6] - v[2]) - (v[7] - v[3]) * (v[5] - v[1]);
        const double b = v[2] * (v[4] - v[0]) + v[0] * (v[6] - v[2]) - v[1] * (v[7] - v[3]) - v[3] * (v[5] - v[1]);
        t = -b / (2 * a + kEps);
        if (t < 0 || t > 1) return s > 0;
        At = v[0] + (v[4] - v[0]) * t;
        Bt = v[3] + (v[7] - v[3]) * t;
        Ct = v[2] + (v[6] - v[2]) * t;
        Dt = v[1] + (v[5] - v[1]) * t;
    } else if (kase == 6 || kase == 7 || kase == 12 || kase == 13) {
        int edge = -1;
        if (kase == 6) edge = kTest6[config][2];
        else if (kase == 7) edge = kTest7[config][4];
        else if (kase == 12) edge = kTest12[config][3];
        else edge = kTiling1351[config][subconfig][0];
        // For edge (p, q): t on the edge, then the bilinear values on the parallel edges.
        auto on = [&](int p, int q, int b0, int b1, int c0, int c1, int d0, int d1) {
            t = v[p] / (v[p] - v[q] + kEps);
            At = 0;
            Bt = v[b0] + (v[b1] - v[b0]) * t;
            Ct = v[c0] + (v[c1] - v[c0]) * t;
            Dt = v[d0] + (v[d1] - v[d0]) * t;
        };
        switch (edge) {
            case 0: on(0, 1, 3, 2, 7, 6, 4, 5); break;
            case 1: on(1, 2, 0, 3, 4, 7, 5, 6); break;
            case 2: on(2, 3, 1, 0, 5, 4, 6, 7); break;
            case 3: on(3, 0, 2, 1, 6, 5, 7, 4); break;
            case 4: on(4, 5, 7, 6, 3, 2, 0, 1); break;
            case 5: on(5, 6, 4, 7, 0, 3, 1, 2); break;
            case 6: on(6, 7, 5, 4, 1, 0, 2, 3); break;
            case 7: on(7, 4, 6, 5, 2, 1, 3, 0); break;
            case 8: on(0, 4, 3, 7, 2, 6, 1, 5); break;
            case 9: on(1, 5, 0, 4, 3, 7, 2, 6); break;
            case 10: on(2, 6, 1, 5, 0, 4, 3, 7); break;
            case 11: on(3, 7, 2, 6, 1, 5, 0, 4); break;
            default: break;  // invalid edge: At..Dt stay 0 (as in skimage)
        }
    }
    int test = 0;
    if (At >= 0) test += 1;
    if (Bt >= 0) test += 2;
    if (Ct >= 0) test += 4;
    if (Dt >= 0) test += 8;
    switch (test) {
        case 0: case 1: case 2: case 3: case 4: case 6: case 8: case 9: case 12: return s > 0;
        case 5:
            if (At * Ct - Bt * Dt < kEps) return s > 0;
            return false;  // Cython falls off the end (C++ original: s < 0)
        case 10:
            if (At * Ct - Bt * Dt >= kEps) return s > 0;
            return false;  // see case 5
        default: return s < 0;  // 7, 11, 13, 14, 15
    }
}

struct EdgeKeyHash {
    std::size_t operator()(std::uint64_t x) const {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
        return static_cast<std::size_t>(x);
    }
};

}  // namespace

Mesh marching_cubes_lewiner(const ScalarGrid& grid, const MarchingCubesOptions& options) {
    Mesh mesh;
    if ((grid.values == nullptr && grid.half_values == nullptr) || grid.nx < 2 || grid.ny < 2 || grid.nz < 2) return mesh;
    // Lewiner's tables set bit i when corner i is above the level; we feed w = value seen with
    // inside positive, shifted so that the level is 0 (iso_level semantics: marching_cubes.hpp).
    const double sgn = options.inside_positive ? 1.0 : -1.0;
    const double shift = static_cast<double>(options.iso_level);
    float step[3];
    const std::size_t n[3] = {grid.nx, grid.ny, grid.nz};
    for (int a = 0; a < 3; ++a) step[a] = (grid.max[a] - grid.min[a]) / static_cast<float>(n[a] - 1);

    std::unordered_map<std::uint64_t, std::uint32_t, EdgeKeyHash> edge_vertex;
    if (options.weld) edge_vertex.reserve(grid.nx * grid.ny * 4);

    double v[8];
    std::size_t cx = 0, cy = 0, cz = 0;   // current cell, our (ix, iy, iz)
    std::int64_t center = -1;             // vertex index of the cell centre (edge 12), per cell
    std::uint32_t tri[3];
    int tri_fill = 0;

    // Our grid offset of Lewiner corner c: skimage (x, y, z) = our (iz, iy, ix).
    auto our = [](int c, int axis) { return kCorner[c][2 - axis]; };
    auto add_vertex = [&](double gx, double gy, double gz) {
        const auto index = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back(MeshVertex{grid.min[0] + static_cast<float>(gx) * step[0], grid.min[1] + static_cast<float>(gy) * step[1],
                                           grid.min[2] + static_cast<float>(gz) * step[2]});
        return index;
    };
    auto vertex_of_edge = [&](int e) -> std::uint32_t {
        if (e == 12) {
            if (center >= 0 && options.weld) return static_cast<std::uint32_t>(center);
            // Centre of mass of the corners with weights 1 / |w| (skimage calculate_center_vertex).
            double f[3] = {0, 0, 0}, ff = 0;
            for (int c = 0; c < 8; ++c) {
                const double w = 1.0 / (kEps + std::fabs(v[c]));
                for (int a = 0; a < 3; ++a) f[a] += our(c, a) * w;
                ff += w;
            }
            const std::uint32_t index = add_vertex(static_cast<double>(cx) + f[0] / ff, static_cast<double>(cy) + f[1] / ff,
                                                   static_cast<double>(cz) + f[2] / ff);
            center = index;
            return index;
        }
        const int c0 = kEdge[e][0], c1 = kEdge[e][1];
        int axis = 0;
        for (int a = 0; a < 3; ++a)
            if (our(c0, a) != our(c1, a)) axis = a;
        const int lo = our(c0, axis) < our(c1, axis) ? c0 : c1;
        const std::uint64_t key = (static_cast<std::uint64_t>(cx + our(lo, 0)) << 42) | (static_cast<std::uint64_t>(cy + our(lo, 1)) << 22) |
                                  (static_cast<std::uint64_t>(cz + our(lo, 2)) << 2) | static_cast<std::uint64_t>(axis);
        if (options.weld) {
            auto it = edge_vertex.find(key);
            if (it != edge_vertex.end()) return it->second;
        }
        // skimage: centre of mass of the two corners with weights 1 / |w| (= linear interpolation).
        const double f0 = 1.0 / (kEps + std::fabs(v[c0])), f1 = 1.0 / (kEps + std::fabs(v[c1]));
        double g[3];
        for (int a = 0; a < 3; ++a) g[a] = (our(c0, a) * f0 + our(c1, a) * f1) / (f0 + f1);
        const std::uint32_t index = add_vertex(static_cast<double>(cx) + g[0], static_cast<double>(cy) + g[1], static_cast<double>(cz) + g[2]);
        if (options.weld) edge_vertex.emplace(key, index);
        return index;
    };
    auto push = [&](int e) {
        tri[tri_fill++] = vertex_of_edge(e);
        if (tri_fill < 3) return;
        tri_fill = 0;
        if (tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2]) return;
        // The table order is counter-clockwise seen from outside in our (ix, iy, iz) frame for the
        // positive-inside w (outward normals). skimage's default gradient_direction="descent"
        // reverses it, so its faces wind the other way in the same index frame.
        mesh.faces.push_back({tri[0], tri[1], tri[2]});
    };
    auto add = [&](const signed char* edges, int nt) {
        for (int i = 0; i < 3 * nt; ++i) push(edges[i]);
    };

    for (cx = 0; cx + 1 < grid.nx; ++cx) {
        for (cy = 0; cy + 1 < grid.ny; ++cy) {
            for (cz = 0; cz + 1 < grid.nz; ++cz) {
                int index = 0;
                for (int c = 0; c < 8; ++c) {
                    v[c] = sgn * static_cast<double>(grid.at(cx + static_cast<std::size_t>(our(c, 0)), cy + static_cast<std::size_t>(our(c, 1)),
                                                             cz + static_cast<std::size_t>(our(c, 2)))) + shift;
                    if (v[c] > 0.0) index |= 1 << c;
                }
                const int kase = kCases[index][0];
                if (kase <= 0) continue;
                const int config = kCases[index][1];
                center = -1;
                int subconfig = 0;
                switch (kase) {
                    case 1: add(kTiling1[config], 1); break;
                    case 2: add(kTiling2[config], 2); break;
                    case 3:
                        if (test_face(v, kTest3[config])) add(kTiling32[config], 4);
                        else add(kTiling31[config], 2);
                        break;
                    case 4:
                        if (test_internal(v, kase, config, subconfig, kTest4[config])) add(kTiling41[config], 2);
                        else add(kTiling42[config], 6);
                        break;
                    case 5: add(kTiling5[config], 3); break;
                    case 6:
                        if (test_face(v, kTest6[config][0])) add(kTiling62[config], 5);
                        else if (test_internal(v, kase, config, subconfig, kTest6[config][1])) add(kTiling611[config], 3);
                        else add(kTiling612[config], 9);
                        break;
                    case 7:
                        if (test_face(v, kTest7[config][0])) subconfig += 1;
                        if (test_face(v, kTest7[config][1])) subconfig += 2;
                        if (test_face(v, kTest7[config][2])) subconfig += 4;
                        switch (subconfig) {
                            case 0: add(kTiling71[config], 3); break;
                            case 1: add(kTiling72[config][0], 5); break;
                            case 2: add(kTiling72[config][1], 5); break;
                            case 3: add(kTiling73[config][0], 9); break;
                            case 4: add(kTiling72[config][2], 5); break;
                            case 5: add(kTiling73[config][1], 9); break;
                            case 6: add(kTiling73[config][2], 9); break;
                            default:
                                if (test_internal(v, kase, config, subconfig, kTest7[config][3])) add(kTiling742[config], 9);
                                else add(kTiling741[config], 5);
                                break;
                        }
                        break;
                    case 8: add(kTiling8[config], 2); break;
                    case 9: add(kTiling9[config], 4); break;
                    case 10:
                        if (test_face(v, kTest10[config][0])) {
                            if (test_face(v, kTest10[config][1])) add(kTiling1011B[config], 4);
                            else add(kTiling102[config], 8);
                        } else {
                            if (test_face(v, kTest10[config][1])) add(kTiling102B[config], 8);
                            else if (test_internal(v, kase, config, subconfig, kTest10[config][2])) add(kTiling1011[config], 4);
                            else add(kTiling1012[config], 8);
                        }
                        break;
                    case 11: add(kTiling11[config], 4); break;
                    case 12:
                        if (test_face(v, kTest12[config][0])) {
                            if (test_face(v, kTest12[config][1])) add(kTiling1211B[config], 4);
                            else add(kTiling122[config], 8);
                        } else {
                            if (test_face(v, kTest12[config][1])) add(kTiling122B[config], 8);
                            else if (test_internal(v, kase, config, subconfig, kTest12[config][2])) add(kTiling1211[config], 4);
                            else add(kTiling1212[config], 8);
                        }
                        break;
                    case 13: {
                        for (int k = 0; k < 6; ++k)
                            if (test_face(v, kTest13[config][k])) subconfig += 1 << k;
                        const int sub = kSubconfig13[subconfig];
                        if (sub == 0) add(kTiling131[config], 4);
                        else if (sub >= 1 && sub <= 6) add(kTiling132[config][sub - 1], 6);
                        else if (sub >= 7 && sub <= 18) add(kTiling133[config][sub - 7], 10);
                        else if (sub >= 19 && sub <= 22) add(kTiling134[config][sub - 19], 12);
                        else if (sub >= 23 && sub <= 26) {
                            const int k = sub - 23;  // the original sets subconfig = k before the test
                            if (test_internal(v, kase, config, k, kTest13[config][6])) add(kTiling1351[config][k], 6);
                            else add(kTiling1352[config][k], 10);
                        } else if (sub >= 27 && sub <= 38) add(kTiling133B[config][sub - 27], 10);
                        else if (sub >= 39 && sub <= 44) add(kTiling132B[config][sub - 39], 6);
                        else if (sub == 45) add(kTiling131B[config], 4);
                        break;  // other values cannot occur ("impossible case 13")
                    }
                    case 14: add(kTiling14[config], 4); break;
                    default: break;
                }
            }
        }
    }
    return mesh;
}

}  // namespace gufo::triposg::detail
