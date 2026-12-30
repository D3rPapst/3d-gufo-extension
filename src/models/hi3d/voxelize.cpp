// Hi3D: surface voxelization (see voxelize.hpp).
// AI-assisted (Claude Code), 2026-11-29.
#include "src/models/hi3d/voxelize.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

#include "src/models/hi3d/config.hpp"

namespace gufo::hi3d {
namespace {

// floor(v) limited to [lo, hi] before the float -> int conversion; NaN gives lo.
inline int floor_between(float v, int lo, int hi) {
    if (!(v >= static_cast<float>(lo))) return lo;
    if (v >= static_cast<float>(hi)) return hi;
    return static_cast<int>(std::floor(v));
}

inline bool axis_overlaps(float v0x, float v0y, float v0z, float v1x, float v1y, float v1z, float v2x, float v2y,
                          float v2z, float ax, float ay, float az) {
    const float p0 = v0x * ax + v0y * ay + v0z * az;
    const float p1 = v1x * ax + v1y * ay + v1z * az;
    const float p2 = v2x * ax + v2y * ay + v2z * az;
    const float lo = std::min(std::min(p0, p1), p2), hi = std::max(std::max(p0, p1), p2);
    const float radius = 0.5f * (std::fabs(ax) + std::fabs(ay) + std::fabs(az));
    return lo <= radius && hi >= -radius;
}

// _triangle_overlaps_voxel of the Triton kernel, FP32.
bool triangle_overlaps_voxel(const float* a, const float* b, const float* c, int x, int y, int z) {
    const float cx = static_cast<float>(x) + 0.5f, cy = static_cast<float>(y) + 0.5f, cz = static_cast<float>(z) + 0.5f;
    const float v0x = a[0] - cx, v0y = a[1] - cy, v0z = a[2] - cz;
    const float v1x = b[0] - cx, v1y = b[1] - cy, v1z = b[2] - cz;
    const float v2x = c[0] - cx, v2y = c[1] - cy, v2z = c[2] - cz;
    if (!(std::min(std::min(v0x, v1x), v2x) <= 0.5f && std::max(std::max(v0x, v1x), v2x) >= -0.5f &&
          std::min(std::min(v0y, v1y), v2y) <= 0.5f && std::max(std::max(v0y, v1y), v2y) >= -0.5f &&
          std::min(std::min(v0z, v1z), v2z) <= 0.5f && std::max(std::max(v0z, v1z), v2z) >= -0.5f))
        return false;
    const float e0x = v1x - v0x, e0y = v1y - v0y, e0z = v1z - v0z;
    const float e1x = v2x - v1x, e1y = v2y - v1y, e1z = v2z - v1z;
    const float e2x = v0x - v2x, e2y = v0y - v2y, e2z = v0z - v2z;
    const float axes[9][3] = {{0.f, e0z, -e0y}, {-e0z, 0.f, e0x}, {e0y, -e0x, 0.f},
                              {0.f, e1z, -e1y}, {-e1z, 0.f, e1x}, {e1y, -e1x, 0.f},
                              {0.f, e2z, -e2y}, {-e2z, 0.f, e2x}, {e2y, -e2x, 0.f}};
    for (const auto& ax : axes)
        if (!axis_overlaps(v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, ax[0], ax[1], ax[2])) return false;
    const float nx = e0y * e1z - e0z * e1y, ny = e0z * e1x - e0x * e1z, nz = e0x * e1y - e0y * e1x;
    const float offset = -(nx * v0x + ny * v0y + nz * v0z);
    const float radius = 0.5f * (std::fabs(nx) + std::fabs(ny) + std::fabs(nz));
    return std::fabs(offset) <= radius;
}

}  // namespace

std::vector<Coord> voxelize_surface(const trellis2::Mesh& mesh, int resolution) {
    std::vector<Coord> out;
    if (mesh.vertices.empty() || mesh.faces.empty()) return out;
    if (resolution <= 0 || resolution > kMaxVoxelizeResolution) return out;
    float vmin[3] = {INFINITY, INFINITY, INFINITY}, vmax[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (const auto& v : mesh.vertices) {
        const float p[3] = {v.x, v.y, v.z};
        for (int d = 0; d < 3; ++d) {
            vmin[d] = std::min(vmin[d], p[d]);
            vmax[d] = std::max(vmax[d], p[d]);
        }
    }
    const float eps = PipelineConfig::vox_eps;
    float center[3], range = 0.f;
    for (int d = 0; d < 3; ++d) {
        const float lo = vmin[d] - eps, hi = vmax[d] + eps;
        center[d] = (lo + hi) / 2.f;
        range = std::max(range, hi - lo);
    }
    const float scale =
        static_cast<float>(static_cast<double>(resolution) - 2.0 * PipelineConfig::vox_pad - 2.0 * eps) / range;
    const float half = static_cast<float>(resolution) / 2.f;
    std::vector<float> nv(mesh.vertices.size() * 3);
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const float p[3] = {mesh.vertices[i].x, mesh.vertices[i].y, mesh.vertices[i].z};
        for (int d = 0; d < 3; ++d) nv[i * 3 + static_cast<std::size_t>(d)] = (p[d] - center[d]) * scale + half;
    }
    // One bit per voxel, set while the faces are walked: memory res^3 / 8 bytes whatever the number
    // of faces (a request mesh that repeats one large triangle many times used to store one key per
    // face and voxel before the duplicates were removed). Reading the bits in (z, y, x) order gives the
    // order of the sorted keys (z << 22) | (y << 11) | x. Nothing is allocated inside the parallel region.
    const std::size_t res = static_cast<std::size_t>(resolution);
    std::vector<std::uint64_t> bits((res * res * res + 63) / 64, 0);
    std::uint64_t* words = bits.data();
#pragma omp parallel for schedule(dynamic, 256)
    for (std::int64_t f = 0; f < static_cast<std::int64_t>(mesh.faces.size()); ++f) {
        const auto& t = mesh.faces[static_cast<std::size_t>(f)];
        const float* a = nv.data() + static_cast<std::size_t>(t[0]) * 3;
        const float* b = nv.data() + static_cast<std::size_t>(t[1]) * 3;
        const float* c = nv.data() + static_cast<std::size_t>(t[2]) * 3;
        int lo[3], hi[3];
        for (int d = 0; d < 3; ++d) {
            // clamped before the conversion: the mesh comes from a request, a degenerate one (no
            // extent) gives non-finite coordinates here, and those then select no voxel
            lo[d] = floor_between(std::min(std::min(a[d], b[d]), c[d]), 0, resolution);
            hi[d] = floor_between(std::max(std::max(a[d], b[d]), c[d]), -1, resolution - 1);
        }
        for (int z = lo[2]; z <= hi[2]; ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x)
                    if (triangle_overlaps_voxel(a, b, c, x, y, z)) {
                        const std::size_t i = (static_cast<std::size_t>(z) * res + static_cast<std::size_t>(y)) * res +
                                              static_cast<std::size_t>(x);
                        const std::uint64_t bit = std::uint64_t{1} << (i & 63);
#pragma omp atomic
                        words[i >> 6] |= bit;
                    }
    }
    std::size_t count = 0;
    for (const std::uint64_t w : bits) count += static_cast<std::size_t>(std::popcount(w));
    out.reserve(count);
    for (std::size_t w = 0; w < bits.size(); ++w)
        for (std::uint64_t m = bits[w]; m != 0; m &= m - 1) {
            const std::size_t i = w * 64 + static_cast<std::size_t>(std::countr_zero(m));
            out.push_back(Coord{static_cast<int>(i % res), static_cast<int>((i / res) % res), static_cast<int>(i / (res * res))});
        }
    return out;
}

AdaptiveVoxels adaptive_voxelize(const trellis2::Mesh& mesh, int resolution, std::size_t budget) {
    AdaptiveVoxels r;
    double scale = 1.0;
    const int min_res = 2 * PipelineConfig::vox_pad + 1;
    while (true) {
        const int cur = static_cast<int>(resolution * scale);
        if (cur < min_res) {
            r.coords.clear();
            r.resolution = 0;
            return r;
        }
        ++r.attempts;
        r.coords = voxelize_surface(mesh, cur);
        r.resolution = cur;
        if (r.coords.size() <= budget) return r;
        scale *= PipelineConfig::vox_shrink;
    }
}

}  // namespace gufo::hi3d
