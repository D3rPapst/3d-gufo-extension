// UniRig (VAST-AI-Research, automatic rigging): CPU side of the native port - mesh preparation,
// the samplers, farthest point sampling, the voxel skin prior (voxel_skin), the PTv3 grid /
// serialisation / neighbour tables and the reskin step back onto the mesh vertices.
// Mirrors UniRig 6793c66 (src/data/sampler.py, vertex_group.py, system/skin.py reskin,
// model/pointcept/...), see docs/models/unirig.md for the deliberate differences.
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gufo::unirig {

using Vec3 = std::array<float, 3>;
using Face = std::array<std::int32_t, 3>;

// Welded triangle mesh in UniRig's frame (Blender Z up), normalised into [-1, 1].
struct PreparedMesh {
    std::vector<Vec3> vertices;      // normalised
    std::vector<Face> faces;
    std::vector<Vec3> vertex_normals;   // angle weighted (trimesh.weighted_vertex_normals)
    std::vector<Vec3> face_normals;
    double center[3] = {0, 0, 0};    // Blender frame, before normalisation
    double scale = 1;                // half of the largest box edge
};

// positions: glTF world frame (Y up), faces index them. weld_map[i] = welded vertex of position i.
PreparedMesh prepare_mesh(const std::vector<Vec3>& positions_gltf, const std::vector<Face>& faces,
                          std::vector<std::int32_t>* weld_map);

// Unit normals of the face / angle-weighted vertex normals of a mesh.
void compute_normals(const std::vector<Vec3>& v, const std::vector<Face>& f, std::vector<Vec3>* vn,
                     std::vector<Vec3>* fn);

// Deterministic generator (splitmix64 -> xoshiro256**), uniform doubles in [0, 1).
class Random {
public:
    explicit Random(std::uint64_t seed);
    std::uint64_t next();
    double uniform();
    std::uint64_t below(std::uint64_t n);

private:
    std::uint64_t s_[4];
};

// SamplerMix: `vertex_samples` random vertices (or all when fewer), the rest on the surface with
// probability ~ |cross|^2 (UniRig's face weight). groups [V, G] (may be empty) are carried along:
// vertex samples copy them, surface samples interpolate them barycentrically.
struct Samples {
    std::vector<Vec3> points, normals;
    std::vector<float> groups;   // [points, G]
};
Samples sample_mix(const PreparedMesh& m, int num_samples, int vertex_samples, Random& rng,
                   const std::vector<float>& groups = {}, int group_count = 0);

// torch_cluster.fps (random_start=False): FP32 squared distances, first maximum wins.
std::vector<std::int32_t> farthest_points(const std::vector<Vec3>& p, int count);

// vertex_group.voxelization (2 of 3 axes inside, cell centres of [-1,1]^3 at `grid`^3) with an own
// rasteriser of the first / last surface hit per column.
std::vector<Vec3> voxelize_inside(const std::vector<Vec3>& v, const std::vector<Face>& f, int grid);

struct VoxelSkinOptions {
    int grid = 196;
    double alpha = 0.5, link_dis = 0.00001, grid_weight = 3.0;
    int threads = 0;   // 0 = hardware
    const std::atomic<bool>* cancel = nullptr;
};
// vertex_group.voxel_skin (mode "square") for joints in the mesh's normalised frame. Returns [V, J].
// voxel_count receives the number of inside cells.
bool voxel_skin(const PreparedMesh& m, const std::vector<Vec3>& joints, const VoxelSkinOptions& o,
                std::vector<float>* skin, std::size_t* voxel_count, std::string* error);

// system/skin.py reskin (median of 7 nearest samples, one diffusion step, threshold) -> [V, J].
std::vector<float> reskin(const std::vector<Vec3>& samples, const std::vector<float>& sample_skin,
                          const PreparedMesh& m, const std::vector<int>& parents, int J, double alpha = 2.0,
                          double threshold = 0.03);

// PTv3 input: grid coordinates (trunc((p - min) / grid_size) in FP32), the serialisation of the
// four orders (z, z-trans, hilbert, hilbert-trans: order[o][k] = point at position k) and the
// submanifold neighbour tables of kernel 5 and 3 (row-major [N, k^3], -1 = empty; duplicate cells:
// the lowest point index of a cell answers for it).
struct PointGrid {
    std::vector<std::array<std::int32_t, 3>> coord;
    int depth = 0;
    std::array<std::vector<std::int32_t>, 4> order;
    std::vector<std::int32_t> nbr5, nbr3;
};
PointGrid build_point_grid(const std::vector<Vec3>& points, float grid_size);
std::uint64_t z_order_code(std::int64_t x, std::int64_t y, std::int64_t z, int depth);
std::uint64_t hilbert_code(std::int64_t x, std::int64_t y, std::int64_t z, int depth);

// Fourier features of Michelangelo (x, sin(x f), cos(x f), f = 2^k, k < 8) + normal: 54 per point.
void michelangelo_features(const std::vector<Vec3>& p, const std::vector<Vec3>& n, std::vector<float>* out);

}  // namespace gufo::unirig
