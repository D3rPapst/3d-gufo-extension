// CPU tests for src/models/trellis2/texture_bake.cpp: the unwrap of a cube gives UVs in [0, 1]
// for every face and source indices into the input; the voxel sampler interpolates between two
// voxel centres and falls back to the nearest voxel for far positions; baking one large
// triangle with a constant voxel colour fills its texels (and a dilated rim) with that colour
// and the metallic/roughness channels; the GLB writer embeds TEXCOORD_0, images, textures and a
// textured material that the reader accepts. 21.12.: empty texels are filled (pull-push), values
// are clipped after the interpolation, the surface projector finds closest points on the raw
// surface and removes the nearest-voxel fallback for a surface one cell outside the voxels.
// AI-assisted (Claude Code), 2026-11-12.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/trellis2/glb_writer.hpp"
#include "src/models/trellis2/png.hpp"
#include "src/models/trellis2/texture_bake.hpp"

namespace tr = gufo::trellis2;

namespace {
int failures = 0;
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}
}  // namespace

int main() {
    // --- unwrap a cube
    tr::Mesh cube;
    cube.vertices = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
    cube.faces = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4}, {1, 2, 6}, {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
    tr::UvMesh uvm;
    std::string error;
    const bool ok = tr::unwrap_uv(cube, 256, &uvm, &error);
    Expect(ok, "unwrap succeeds: " + error);
    if (ok) {
        Expect(uvm.mesh.faces.size() == 12 && uvm.mesh.vertices.size() >= 8 && uvm.charts >= 1,
               "unwrap keeps 12 faces, splits seams (" + std::to_string(uvm.mesh.vertices.size()) + " vertices, " + std::to_string(uvm.charts) + " charts)");
        bool in_range = true, src_ok = true;
        for (std::size_t i = 0; i < uvm.mesh.vertices.size(); ++i) {
            in_range = in_range && uvm.uv[i * 2] >= 0.f && uvm.uv[i * 2] <= 1.f && uvm.uv[i * 2 + 1] >= 0.f && uvm.uv[i * 2 + 1] <= 1.f;
            src_ok = src_ok && uvm.source[i] < 8 && uvm.mesh.vertices[i].x == cube.vertices[uvm.source[i]].x;
        }
        Expect(in_range, "uv in [0, 1]");
        Expect(src_ok, "source indices map to the input vertices");
        Expect(uvm.atlas_width > 0 && uvm.atlas_height > 0, "atlas has a size (" + std::to_string(uvm.atlas_width) + "x" + std::to_string(uvm.atlas_height) + ")");
        // normals across the seams: fully smooth -> all copies of a corner share one normal; with a
        // 60 degree crease the cube edges stay hard (each copy keeps its face direction)
        // (cube with one copy of every corner per side, as a per-side unwrap would give)
        tr::Mesh split;
        std::vector<std::uint32_t> src;
        for (const auto& f : cube.faces) {
            std::array<std::uint32_t, 3> g{};
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t v = f[static_cast<std::size_t>(k)];
                std::uint32_t id = static_cast<std::uint32_t>(split.vertices.size());
                // reuse the copy of v on the same side (same face pair: faces 2s and 2s + 1)
                const std::size_t side = static_cast<std::size_t>(&f - cube.faces.data()) / 2;
                for (std::uint32_t q = 0; q < split.vertices.size(); ++q)
                    if (src[q] == v && q / 4 == side) { id = q; break; }
                if (id == split.vertices.size()) {
                    while (split.vertices.size() < side * 4) { split.vertices.push_back({0, 0, 0}); src.push_back(UINT32_MAX); }
                    split.vertices.push_back(cube.vertices[v]);
                    src.push_back(v);
                }
                g[static_cast<std::size_t>(k)] = id;
            }
            split.faces.push_back(g);
        }
        const std::vector<tr::MeshVertex> smooth = tr::vertex_normals_welded(split, src, 180.f);
        const std::vector<tr::MeshVertex> hard = tr::vertex_normals_welded(split, src, 60.f);
        bool same = true, axis = true;
        Expect(split.vertices.size() == 24, "split cube has 24 vertices (" + std::to_string(split.vertices.size()) + ")");
        for (std::size_t i = 0; i < split.vertices.size(); ++i)
            for (std::size_t j = 0; j < split.vertices.size(); ++j)
                if (src[i] == src[j])
                    same = same && std::fabs(smooth[i].x - smooth[j].x) < 1e-6f && std::fabs(smooth[i].y - smooth[j].y) < 1e-6f && std::fabs(smooth[i].z - smooth[j].z) < 1e-6f;
        for (const auto& n : hard) axis = axis && std::max({std::fabs(n.x), std::fabs(n.y), std::fabs(n.z)}) > 0.999f;
        Expect(same, "smooth welded normals are equal on all seam copies");
        Expect(axis, "60 degree crease keeps the cube faces flat");
        std::cout << "atlas " << uvm.atlas_width << "x" << uvm.atlas_height << ", " << uvm.charts << " charts\n";
    }

    // --- sampler: two voxels at resolution 2, red and blue
    std::vector<tr::Coord> coords = {{0, 0, 0}, {1, 0, 0}};
    std::vector<float> attrs = {1, 0, 0, 0.2f, 0.4f, 1, 0, 0, 1, 0.6f, 0.8f, 1};
    tr::VoxelAttrSampler sampler(coords, attrs, 6, 2, 8);
    float a[6];
    Expect(sampler.Sample(-0.25f, -0.25f, -0.25f, a) && std::fabs(a[0] - 1.f) < 1e-5f && std::fabs(a[2]) < 1e-5f, "centre of voxel 0 is red");
    Expect(sampler.Sample(0.f, -0.25f, -0.25f, a) && std::fabs(a[0] - 0.5f) < 1e-5f && std::fabs(a[2] - 0.5f) < 1e-5f && std::fabs(a[3] - 0.4f) < 1e-5f,
           "midpoint between the centres mixes half/half (" + std::to_string(a[0]) + ")");
    Expect(sampler.Sample(0.49f, 0.49f, 0.49f, a) && std::fabs(a[2] - 1.f) < 1e-5f, "far position falls back to the nearest voxel (blue)");
    tr::VoxelAttrSampler tight(coords, attrs, 6, 2, 0);
    a[0] = -1.f;
    Expect(!tight.Sample(0.49f, 0.49f, 0.49f, a) && a[0] == -1.f, "no fallback radius -> no sample, output untouched");

    // --- bake: one triangle over the lower-left half of a 64x64 atlas, every position samples voxel 0
    tr::UvMesh tri;
    // all three corners at the centre of voxel 0, so every texel samples exactly that voxel
    tri.mesh.vertices = {{-0.25f, -0.25f, -0.25f}, {-0.25f, -0.25f, -0.25f}, {-0.25f, -0.25f, -0.25f}};
    tri.mesh.faces = {{0, 1, 2}};
    tri.uv = {0.f, 0.f, 1.f, 0.f, 0.f, 1.f};
    tri.source = {0, 1, 2};
    const tr::BakedTextures bt = tr::bake_textures(tri, sampler, 64, 2);
    Expect(bt.size == 64 && bt.covered_texels > 64 * 64 * 0.45 && bt.covered_texels < 64 * 64 * 0.56 && bt.unsampled_texels == 0,
           "half the atlas is covered (" + std::to_string(bt.covered_texels) + ")");
    // inside texel (2, 2): red, alpha 255, roughness 0.4 -> G 102, metallic 0.2 -> B 51
    const std::size_t t = 2 * 64 + 2;
    Expect(bt.base_color[t * 4] == 255 && bt.base_color[t * 4 + 1] == 0 && bt.base_color[t * 4 + 3] == 255, "covered texel is red and opaque");
    Expect(bt.metallic_roughness[t * 3] == 0 && bt.metallic_roughness[t * 3 + 1] == 102 && bt.metallic_roughness[t * 3 + 2] == 51,
           "metallic/roughness texel (G roughness, B metallic) " + std::to_string(bt.metallic_roughness[t * 3 + 1]) + "/" + std::to_string(bt.metallic_roughness[t * 3 + 2]));
    // a texel just outside the diagonal is filled by the dilation, one far away by the pull-push fill
    const std::size_t near = 33 * 64 + 32, far = 60 * 64 + 60;
    Expect(bt.base_color[near * 4] == 255, "dilation fills the rim");
    Expect(bt.base_color[far * 4] == 255 && bt.base_color[far * 4 + 2] == 0 && bt.base_color[far * 4 + 3] == 255,
           "far texel is filled with the chart colour, not black (" + std::to_string(bt.base_color[far * 4]) + ")");
    {
        std::size_t black = 0;
        for (std::size_t i = 0; i < bt.base_color.size() / 4; ++i) black += bt.base_color[i * 4] == 0 && bt.base_color[i * 4 + 1] == 0 && bt.base_color[i * 4 + 2] == 0;
        Expect(black == 0, "no black texel left in the atlas (" + std::to_string(black) + ")");
        Expect(std::fabs(bt.mean_base_color[0] - 1.0) < 1e-6 && std::fabs(bt.mean_metallic - 0.2) < 1e-3, "mean over covered texels");
    }

    // --- values are clipped after the interpolation (original: grid_sample_3d, then np.clip)
    {
        std::vector<tr::Coord> c2 = {{0, 0, 0}, {1, 0, 0}};
        std::vector<float> a2 = {1.4f, 0, 0, 0, 0, 1, 0.2f, 0, 0, 0, 0, 1};
        tr::VoxelAttrSampler s2(c2, a2, 6, 2, 8);
        tr::UvMesh mid;
        mid.mesh.vertices = {{0.f, -0.25f, -0.25f}, {0.f, -0.25f, -0.25f}, {0.f, -0.25f, -0.25f}};
        mid.mesh.faces = {{0, 1, 2}};
        mid.uv = {0.f, 0.f, 1.f, 0.f, 0.f, 1.f};
        mid.source = {0, 1, 2};
        const tr::BakedTextures b2 = tr::bake_textures(mid, s2, 32, 2);
        Expect(b2.base_color[(2 * 32 + 2) * 4] == 204, "interpolate 1.4 / 0.2 -> 0.8 -> 204, then clip (" + std::to_string(b2.base_color[(2 * 32 + 2) * 4]) + ")");
    }

    // --- surface projector: a finely triangulated plane z = 0 over [-0.25, 0.25]^2 at resolution 64
    {
        const int res = 64, n = 32;
        tr::Mesh plane;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i)
                plane.vertices.push_back({-0.25f + 0.5f * static_cast<float>(i) / n, -0.25f + 0.5f * static_cast<float>(j) / n, 0.f});
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const std::uint32_t a = static_cast<std::uint32_t>(j * (n + 1) + i), b = a + 1, c = a + static_cast<std::uint32_t>(n + 1), d = c + 1;
                plane.faces.push_back({a, b, d});
                plane.faces.push_back({a, d, c});
            }
        tr::Mesh big;   // one triangle much larger than a cell (hole cap)
        big.vertices = {{-0.4f, -0.4f, 0.f}, {0.4f, -0.4f, 0.f}, {0.f, 0.4f, 0.f}};
        big.faces = {{0, 1, 2}};
        for (int which = 0; which < 2; ++which) {
            tr::SurfaceProjector sp(which == 0 ? plane : big, res, 8);
            float q[3] = {0.1f, 0.05f, 1.6f / res}, out[3] = {9, 9, 9};
            Expect(sp.Project(q, out) && std::fabs(out[0] - 0.1f) < 1e-5f && std::fabs(out[1] - 0.05f) < 1e-5f && std::fabs(out[2]) < 1e-6f,
                   std::string(which == 0 ? "plane" : "big triangle") + ": point 1.6 cells above projects straight down (" + std::to_string(out[2]) + ")");
            float edge[3] = {0.25f + 1.f / res, 0.f, -1.f / res};
            if (which == 0) Expect(sp.Project(edge, out) && std::fabs(out[0] - 0.25f) < 1e-5f && std::fabs(out[2]) < 1e-6f, "beyond the edge -> edge point");
            float far_q[3] = {0.f, 0.f, 20.f / res};
            out[0] = 9.f;
            Expect(!sp.Project(far_q, out) && out[0] == 9.f, std::string(which == 0 ? "plane" : "big triangle") + ": 20 cells away is out of reach");
        }
        // bake one triangle 1.6 cells above the voxel layer (z cells 31, 32): without projection every
        // texel needs the nearest-voxel fallback, with projection none
        std::vector<tr::Coord> vc;
        std::vector<float> va;
        for (int x = 16; x < 48; ++x)
            for (int y = 16; y < 48; ++y)
                for (int z = 31; z <= 32; ++z) {
                    vc.push_back({x, y, z});
                    const float r = static_cast<float>(x - 16) / 31.f;
                    va.insert(va.end(), {r, 0.5f, 0.2f, 0.f, 0.8f, 1.f});
                }
        tr::VoxelAttrSampler vs(vc, va, 6, res, 8);
        tr::UvMesh lifted;
        const float h = 1.6f / res;
        lifted.mesh.vertices = {{-0.2f, -0.2f, h}, {0.2f, -0.2f, h}, {-0.2f, 0.2f, h}};
        lifted.mesh.faces = {{0, 1, 2}};
        lifted.uv = {0.f, 0.f, 1.f, 0.f, 0.f, 1.f};
        lifted.source = {0, 1, 2};
        tr::SurfaceProjector sp(plane, res, 8);
        const tr::BakedTextures without = tr::bake_textures(lifted, vs, 64, 2);
        const tr::BakedTextures with = tr::bake_textures(lifted, vs, 64, 2, &sp);
        Expect(without.nearest_texels == without.covered_texels && without.projected_texels == 0,
               "lifted surface: all texels need the nearest voxel (" + std::to_string(without.nearest_texels) + "/" + std::to_string(without.covered_texels) + ")");
        Expect(with.nearest_texels == 0 && with.projected_texels == with.covered_texels && with.unsampled_texels == 0,
               "projected: trilinear everywhere (" + std::to_string(with.nearest_texels) + " nearest)");
        // the red ramp is smooth with projection: neighbouring texels differ by at most a few steps
        int max_jump = 0;
        for (int x = 1; x < 30; ++x) max_jump = std::max(max_jump, std::abs(static_cast<int>(with.base_color[(5 * 64 + x) * 4]) - static_cast<int>(with.base_color[(5 * 64 + x - 1) * 4])));
        Expect(max_jump <= 4, "projected ramp is smooth (max step " + std::to_string(max_jump) + ")");
    }

    // --- attribute dump round trip
    {
        const std::string path = "trellis2_attr_dump_test.gtra";
        Expect(tr::write_attr_dump(coords, attrs, 2, path), "attribute dump written");
        std::vector<tr::Coord> c3;
        std::vector<float> a3;
        int r3 = 0, ch3 = 0;
        Expect(tr::read_attr_dump(path, &c3, &a3, &r3, &ch3) && r3 == 2 && ch3 == 6 && c3 == coords && a3 == attrs, "attribute dump reads back");
        std::remove(path.c_str());
    }

    // --- GLB with textures
    if (ok) {
        const std::vector<std::uint8_t> base = tr::encode_png_rgba(bt.base_color.data(), bt.size, bt.size);
        const std::vector<std::uint8_t> mr = tr::encode_png_rgb(bt.metallic_roughness.data(), bt.size, bt.size);
        Expect(base.size() > 100 && base.size() < bt.base_color.size(), "RGBA PNG is compressed (" + std::to_string(base.size()) + " bytes)");
        tr::GlbWriteOptions go;
        go.texcoords = &uvm.uv;
        go.base_color_png = &base;
        go.metallic_roughness_png = &mr;
        const std::vector<std::uint8_t> glb = tr::write_glb(uvm.mesh, go);
        tr::Mesh back;
        std::string json;
        const bool read = tr::read_glb(glb, &back, &error, &json);
        Expect(read && back.faces.size() == 12 && back.vertices.size() == uvm.mesh.vertices.size(), "textured GLB reads back: " + error);
        Expect(json.find("TEXCOORD_0") != std::string::npos && json.find("\"images\"") != std::string::npos && json.find("baseColorTexture") != std::string::npos &&
               json.find("metallicRoughnessTexture") != std::string::npos && json.find("image/png") != std::string::npos && json.find("\"doubleSided\":true") != std::string::npos,
               "GLB JSON carries texcoords, images, textures and the PBR material");
        Expect(json.find("COLOR_0") == std::string::npos, "no vertex colours next to textures");
    }
    if (failures == 0) std::cout << "trellis2_texture_bake_test: all checks passed\n";
    return failures == 0 ? 0 : 1;
}
