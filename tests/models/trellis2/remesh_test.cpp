// CPU tests for src/models/trellis2/remesh.cpp (narrow-band dual-contouring remesh, the CPU
// counterpart of the original's to_glb(remesh=True)): broken inputs (holes, flipped faces, a
// non-manifold fin, cubes touching along an edge or at a corner, an open sheet) come out closed
// and edge-manifold, wound outwards; cavities are filled (one shell instead of an inner offset
// shell). With GUFO3D_TRELLIS2_MESH_DUMP=<file> (GTRM dump, see remesh.hpp or
// tools/trellis2/glb_to_dump.py) a real TRELLIS.2 mesh is remeshed at
// GUFO3D_TRELLIS2_REMESH_RES (default 512; GUFO3D_TRELLIS2_DENSE_OUT=<file> writes that mesh) and
// decimated to GUFO3D_TRELLIS2_MAX_FACES (default
// 500000), and both stages must have 0 open and 0 non-manifold edges;
// GUFO3D_TRELLIS2_MESH_OUT=<file> writes the result.
// AI-assisted (Claude Code), 2026-12-21.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/trellis2/mesh_post.hpp"
#include "src/models/trellis2/remesh.hpp"
#include "src/models/trellis2/texture_bake.hpp"
#include "src/models/triposg/mesh_decimate.hpp"

namespace tr = gufo::trellis2;

namespace {
int failures = 0;
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

std::string Describe(const tr::Mesh& m) {
    const tr::TopologyStats t = tr::topology_stats(m);
    return std::to_string(m.faces.size()) + " faces, open " + std::to_string(t.open_edges) + ", non-manifold " + std::to_string(t.nonmanifold_edges) +
           ", components " + std::to_string(t.components) + ", volume " + std::to_string(tr::mesh_stats(m).volume);
}

void AddCube(tr::Mesh* m, float x0, float y0, float z0, float s) {
    const auto base = static_cast<std::uint32_t>(m->vertices.size());
    for (int i = 0; i < 8; ++i) m->vertices.push_back({x0 + ((i & 1) ? s : 0.f), y0 + ((i & 2) ? s : 0.f), z0 + ((i & 4) ? s : 0.f)});
    auto quad = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
        m->faces.push_back({base + a, base + b, base + c});
        m->faces.push_back({base + a, base + c, base + d});
    };
    quad(0, 2, 3, 1); quad(4, 5, 7, 6); quad(0, 1, 5, 4); quad(2, 6, 7, 3); quad(0, 4, 6, 2); quad(1, 3, 7, 5);
}

tr::Mesh Sphere(float r, int rings, int segs) {
    tr::Mesh m;
    const float pi = 3.14159265f;
    for (int i = 0; i <= rings; ++i)
        for (int j = 0; j < segs; ++j) {
            const float th = pi * static_cast<float>(i) / static_cast<float>(rings), ph = 2.f * pi * static_cast<float>(j) / static_cast<float>(segs);
            m.vertices.push_back({r * std::sin(th) * std::cos(ph), r * std::sin(th) * std::sin(ph), r * std::cos(th)});
        }
    auto id = [&](int i, int j) { return static_cast<std::uint32_t>(i * segs + (j % segs)); };
    for (int i = 0; i < rings; ++i)
        for (int j = 0; j < segs; ++j) {
            m.faces.push_back({id(i, j), id(i + 1, j), id(i + 1, j + 1)});
            m.faces.push_back({id(i, j), id(i + 1, j + 1), id(i, j + 1)});
        }
    return m;
}

void ExpectWatertight(const tr::Mesh& m, const std::string& what, std::size_t components = 1) {
    const tr::TopologyStats t = tr::topology_stats(m);
    Expect(!m.faces.empty() && t.open_edges == 0 && t.nonmanifold_edges == 0 && t.degenerate_faces == 0,
           what + ": closed and edge-manifold (" + Describe(m) + ")");
    if (components > 0) Expect(t.components == components, what + ": " + std::to_string(components) + " component(s) (" + Describe(m) + ")");
    Expect(tr::mesh_stats(m).volume > 0, what + ": wound outwards (" + Describe(m) + ")");
}

void RealDump(const char* path) {
    tr::Mesh raw;
    if (!tr::read_mesh_dump(path, &raw)) { Expect(false, std::string("read dump ") + path); return; }
    const char* res_env = std::getenv("GUFO3D_TRELLIS2_REMESH_RES");
    const char* faces_env = std::getenv("GUFO3D_TRELLIS2_MAX_FACES");
    tr::RemeshOptions o;
    o.resolution = res_env ? std::atoi(res_env) : 512;
    const std::size_t max_faces = faces_env ? static_cast<std::size_t>(std::atoll(faces_env)) : 500000;
    std::cout << "dump: " << Describe(raw) << '\n';
    const auto t0 = std::chrono::steady_clock::now();
    tr::RemeshStats st;
    tr::Mesh m = tr::remesh_narrow_band(raw, o, &st);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "remesh " << o.resolution << ": " << Describe(m) << "; bricks " << st.bricks << ", cavity corners " << st.cavity_corners
              << ", repaired " << st.repaired_corners << ", unresolved " << st.unresolved_cells << ", missing quads " << st.missing_quads << "; udf "
              << st.seconds_udf << " s, flood " << st.seconds_flood << " s, repair " << st.seconds_repair << " s, contour " << st.seconds_contour
              << " s, total " << sec << " s\n";
    ExpectWatertight(m, "real dump remeshed", 0);
    Expect(st.missing_quads == 0 && st.unresolved_cells == 0, "real dump: no missing quads, no unresolved cells");
    {   // texture sampling positions: project the remeshed vertices back onto the raw surface
        const auto tp = std::chrono::steady_clock::now();
        const tr::SurfaceProjector sp(raw, o.resolution, 8);
        const double build = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        const std::size_t n = std::min<std::size_t>(m.vertices.size(), 2000000);
        std::size_t found = 0, far = 0;
        double sum = 0, worst = 0;
        const auto tq = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < n; ++i) {
            const float q[3] = {m.vertices[i].x, m.vertices[i].y, m.vertices[i].z};
            float out[3];
            if (!sp.Project(q, out)) continue;
            ++found;
            const double d = std::sqrt(double(out[0] - q[0]) * (out[0] - q[0]) + double(out[1] - q[1]) * (out[1] - q[1]) +
                                       double(out[2] - q[2]) * (out[2] - q[2])) * o.resolution;
            sum += d;
            worst = std::max(worst, d);
            far += d > 2.0;
        }
        const double q_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tq).count();
        std::cout << "projection: build " << build << " s (reach " << sp.reach_cells() << " cells), " << n << " queries in " << q_sec << " s ("
                  << q_sec / std::max<std::size_t>(n, 1) * 1e6 << " us each, one thread), found " << found << ", mean distance "
                  << sum / std::max<std::size_t>(found, 1) << " cells, max " << worst << ", above 2 cells " << far << '\n';
        Expect(found == n, "every remeshed vertex finds the raw surface");
        Expect(sum / std::max<std::size_t>(found, 1) < 1.5, "remeshed surface lies about one cell outside the raw one");
    }
    if (const char* dense = std::getenv("GUFO3D_TRELLIS2_DENSE_OUT")) Expect(tr::write_mesh_dump(m, dense), "write remeshed dump");
    if (max_faces > 0 && m.faces.size() > max_faces) {
        const auto t1 = std::chrono::steady_clock::now();
        m = tr::decimate_mesh(m, max_faces);
        std::cout << "decimate " << max_faces << ": " << Describe(m) << "; "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() << " s\n";
        ExpectWatertight(m, "real dump decimated", 0);
    }
    if (const char* outp = std::getenv("GUFO3D_TRELLIS2_MESH_OUT")) Expect(tr::write_mesh_dump(m, outp), "write result dump");
}
}  // namespace

int main() {
    tr::RemeshOptions o;
    o.resolution = 128;

    // sphere with holes, flipped faces and a non-manifold fin
    {
        tr::Mesh s = Sphere(0.3f, 40, 60);
        for (std::size_t i = 0; i < s.faces.size(); i += 37) std::swap(s.faces[i][1], s.faces[i][2]);
        std::vector<std::array<std::uint32_t, 3>> kept;
        for (std::size_t i = 0; i < s.faces.size(); ++i)
            if (i % 211 != 5) kept.push_back(s.faces[i]);
        s.faces = std::move(kept);
        const auto fin = static_cast<std::uint32_t>(s.vertices.size());
        s.vertices.push_back({0.f, 0.f, 0.f});
        s.faces.push_back({s.faces[100][0], s.faces[100][1], fin});
        const tr::TopologyStats before = tr::topology_stats(s);
        Expect(before.open_edges > 0 && before.nonmanifold_edges > 0, "sphere input is broken (" + Describe(s) + ")");
        tr::RemeshStats st;
        const tr::Mesh m = tr::remesh_narrow_band(s, o, &st);
        ExpectWatertight(m, "broken sphere");
        const double r = 0.3 + 1.0 / 128;   // offset surface at one cell
        const double expected = 4.0 / 3.0 * 3.14159265 * r * r * r;
        Expect(std::fabs(tr::mesh_stats(m).volume / expected - 1.0) < 0.05, "sphere volume within 5 % (" + Describe(m) + ")");
        Expect(st.cavity_corners > 0, "sphere interior filled as cavity");
        Expect(st.missing_quads == 0 && st.unresolved_cells == 0, "sphere: no missing quads / unresolved cells");
        tr::RemeshOptions keep = o;
        keep.fill_cavities = false;
        const tr::Mesh two = tr::remesh_narrow_band(s, keep, nullptr);
        Expect(tr::topology_stats(two).components == 2, "without cavity filling: outer and inner offset shell (" + Describe(two) + ")");
        const tr::Mesh dec = tr::decimate_mesh(m, m.faces.size() / 8);
        ExpectWatertight(dec, "decimated sphere");
    }
    // two cubes sharing only an edge, two sharing only a corner (non-manifold inputs)
    {
        tr::Mesh e;
        AddCube(&e, -0.2f, -0.2f, -0.1f, 0.2f);
        AddCube(&e, 0.0f, 0.0f, -0.1f, 0.2f);
        ExpectWatertight(tr::remesh_narrow_band(e, o, nullptr), "cubes sharing an edge");
        tr::Mesh c;
        AddCube(&c, -0.2f, -0.2f, -0.2f, 0.2f);
        AddCube(&c, 0.0f, 0.0f, 0.0f, 0.2f);
        ExpectWatertight(tr::remesh_narrow_band(c, o, nullptr), "cubes sharing a corner");
        // nearly touching at sub-cell distance along a diagonal: the classic ambiguous face
        tr::Mesh d;
        AddCube(&d, -0.2f, -0.2f, -0.1f, 0.2f);
        AddCube(&d, 0.0f + 1.3f / 128, 0.0f + 1.3f / 128, -0.1f, 0.2f);
        tr::RemeshStats st;
        const tr::Mesh dm = tr::remesh_narrow_band(d, o, &st);
        ExpectWatertight(dm, "cubes almost touching diagonally", 0);
    }
    // an open, single-sided sheet becomes a thin closed slab
    {
        tr::Mesh p;
        p.vertices = {{-0.2f, -0.2f, 0.01f}, {0.2f, -0.2f, 0.01f}, {0.2f, 0.2f, 0.03f}, {-0.2f, 0.2f, 0.01f}};
        p.faces = {{0, 1, 2}, {0, 2, 3}};
        ExpectWatertight(tr::remesh_narrow_band(p, o, nullptr), "open sheet");
    }
    // random thin noisy shell pieces at grid resolution (stress for the repair)
    {
        tr::Mesh n;
        unsigned seed = 12345;
        auto rnd = [&]() { seed = seed * 1103515245u + 12345u; return static_cast<float>((seed >> 8) & 0xFFFF) / 65535.f; };
        for (int i = 0; i < 3000; ++i) {
            const float cx = rnd() * 0.6f - 0.3f, cy = rnd() * 0.6f - 0.3f, cz = rnd() * 0.6f - 0.3f;
            const auto b = static_cast<std::uint32_t>(n.vertices.size());
            for (int k = 0; k < 3; ++k) n.vertices.push_back({cx + (rnd() - 0.5f) * 0.03f, cy + (rnd() - 0.5f) * 0.03f, cz + (rnd() - 0.5f) * 0.03f});
            n.faces.push_back({b, b + 1, b + 2});
        }
        tr::RemeshStats st;
        const tr::Mesh m = tr::remesh_narrow_band(n, o, &st);
        ExpectWatertight(m, "triangle soup", 0);
        Expect(st.missing_quads == 0 && st.unresolved_cells == 0, "soup: no missing quads / unresolved cells (missing " +
                                                                       std::to_string(st.missing_quads) + ", unresolved " + std::to_string(st.unresolved_cells) + ")");
        std::cout << "soup: " << Describe(m) << ", repaired corners " << st.repaired_corners << '\n';
    }
    // decimation cost (CuMesh-like vs classic quadric): a big smooth sphere next to a small one
    // (detail); after decimating to 3000 faces the big sphere must not end as a few large facets
    {
        tr::Mesh two = Sphere(0.3f, 60, 90);
        const tr::Mesh small = Sphere(0.04f, 40, 60);
        const auto base = static_cast<std::uint32_t>(two.vertices.size());
        for (auto v : small.vertices) two.vertices.push_back({v.x + 0.4f, v.y, v.z});
        for (auto f : small.faces) two.faces.push_back({f[0] + base, f[1] + base, f[2] + base});
        tr::RemeshOptions ro;
        ro.resolution = 256;
        const tr::Mesh dense = tr::remesh_narrow_band(two, ro, nullptr);
        ExpectWatertight(dense, "two spheres remeshed", 2);
        auto measure = [&](const gufo::triposg::Mesh& m, double* top10, double* worst_deg) {
            std::vector<double> big_areas;
            double worst = 0;
            for (const auto& f : m.faces) {
                const auto& a = m.vertices[f[0]];
                const auto& b = m.vertices[f[1]];
                const auto& c = m.vertices[f[2]];
                const double cx = (a.x + b.x + c.x) / 3.0, cy = (a.y + b.y + c.y) / 3.0, cz = (a.z + b.z + c.z) / 3.0;
                if (cx > 0.33) continue;   // the small sphere
                const double ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z, vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
                const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                const double len = std::sqrt(nx * nx + ny * ny + nz * nz), rl = std::sqrt(cx * cx + cy * cy + cz * cz);
                big_areas.push_back(len / 2);
                if (len > 0 && rl > 0) worst = std::max(worst, std::acos(std::clamp((nx * cx + ny * cy + nz * cz) / (len * rl), -1.0, 1.0)) * 57.29578);
            }
            std::sort(big_areas.begin(), big_areas.end(), std::greater<double>());
            double all = 0, top = 0;
            for (std::size_t i = 0; i < big_areas.size(); ++i) { all += big_areas[i]; if (i < big_areas.size() / 10) top += big_areas[i]; }
            *top10 = all > 0 ? top / all : 0;
            *worst_deg = worst;
            return big_areas.size();
        };
        gufo::triposg::Mesh tm;
        for (const auto& v : dense.vertices) tm.vertices.push_back({v.x, v.y, v.z});
        tm.faces = dense.faces;
        gufo::triposg::DecimateOptions classic, cumesh;
        classic.target_faces = cumesh.target_faces = 3000;
        cumesh.memoryless = true;
        cumesh.edge_length_weight = 1e-1;   // as decimate_mesh
        cumesh.skinny_weight = 1e-3;
        double t_classic, w_classic, t_cumesh, w_cumesh;
        const std::size_t n_classic = measure(gufo::triposg::decimate(tm, classic), &t_classic, &w_classic);
        const std::size_t n_cumesh = measure(gufo::triposg::decimate(tm, cumesh), &t_cumesh, &w_cumesh);
        std::cout << "decimate 3000: big sphere classic " << n_classic << " faces, top 10 % area " << t_classic << ", worst normal " << w_classic
                  << " deg; cumesh cost " << n_cumesh << " faces, top 10 % area " << t_cumesh << ", worst normal " << w_cumesh << " deg\n";
        Expect(t_cumesh < 0.2 && w_cumesh < 15.0, "CuMesh-like cost: even triangles on the smooth sphere");
        Expect(tr::topology_stats(tr::decimate_mesh(dense, 3000)).nonmanifold_edges == 0, "decimate_mesh keeps the mesh manifold");
    }

    if (const char* dump = std::getenv("GUFO3D_TRELLIS2_MESH_DUMP")) RealDump(dump);
    if (failures == 0) std::cout << "remesh_test: all passed\n";
    return failures == 0 ? 0 : 1;
}
