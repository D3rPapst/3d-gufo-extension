// Hunyuan3D-2.1 Paint, CPU side: everything around the networks, ported from hy3dpaint
// (DifferentiableRenderer/MeshRender.py, custom_rasterizer, mesh_inpaint_processor.cpp,
// utils/pipeline_utils.py, utils/uvwrap_utils.py) and from the library calls it makes (PIL resize /
// paste, OpenCV Canny / inpaint(NS) / resize, xatlas.parametrize):
//   * UV unwrap with xatlas (python-xatlas defaults); seams duplicate vertices, positions are
//     copied bit for bit, triangle order and count stay,
//   * MeshRender: glTF -> render frame (x, y, z) -> (-x, z, -y), centring, scale 1.15 / diameter,
//     orthographic cameras (scale 1.2, distance 1.45), the original z-buffer rasteriser (CPU
//     variant), face-normal / position maps, alpha (face id) maps for the view selection,
//   * back projection ("back_sample") with Canny depth edges, eroded masks and cos^4 view weights,
//     fast_bake_texture, the mesh vertex inpaint ("smooth") and OpenCV's Navier-Stokes inpaint,
//   * PIL bicubic resize (8 bit fixed point), RGBA premultiply / paste on white, the DINOv2
//     BitImageProcessor (resize 256, crop 224, ImageNet normalisation), OpenCV 2x area downscale,
//   * the multiview attention's voxel indices (FP16 arithmetic of compute_discrete_voxel_indice,
//     including the in-place change of the position maps after the first level) and RoPE tables.
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace gufo::hy3dpaint {

// ---- images -----------------------------------------------------------------------------------
struct Image8 {
    int w = 0, h = 0, c = 0;
    std::vector<std::uint8_t> px;   // row-major, c channels
};
Image8 pil_resize_bicubic(const Image8& in, int w, int h);   // PIL Image.resize(BICUBIC); RGBA premultiplied
Image8 paste_on_white(const Image8& rgba);                     // Image.new RGB white + paste(mask=A)
// Hunyuan3DPaintPipeline.__call__ image_style: resize to 512, composite RGBA on white, RGB;
// then forward_one resizes to the view size when it is not 512.
Image8 prepare_reference(const Image8& in, int view_size);
// Dinov2 BitImageProcessor (slow): [3, 224, 224] float.
std::vector<float> dino_pixels(const Image8& rgb);

// ---- mesh -------------------------------------------------------------------------------------
struct PaintMesh {
    std::vector<float> pos;          // [V, 3] glTF frame (input positions, seam vertices duplicated)
    std::vector<std::int32_t> faces; // [F, 3]
    std::vector<float> uv;           // [V, 2] xatlas (u, v) in [0, 1]
    std::vector<std::int32_t> xref;  // input vertex of every vertex
};
// xatlas.parametrize(vertices, faces) with default chart / pack options.
bool unwrap_uv(const std::vector<float>& pos, const std::vector<std::int32_t>& faces, PaintMesh* out, std::string* error);

struct View {
    float elev = 0, azim = 0, weight = 0;
};

class Renderer {
public:
    // render_size: back projection resolution (2048), texture_size: UV map (4096).
    Renderer(const PaintMesh& mesh, int render_size = 2048, int texture_size = 4096);
    // RGB8 maps as render_normal(use_abs_coor=True) / render_position(...) return them (res x res).
    Image8 normal_map(const View& v, int res) const;
    Image8 position_map(const View& v, int res) const;
    // bake_view_selection: the six fixed views, then greedy by newly seen area (> 1 %).
    std::vector<View> select_views(int max_views) const;
    // back_project + fast_bake_texture of RGB views [res, res, 3] (float, 0..1) into the UV map:
    // texture [T, T, 3] and valid mask [T, T].
    void bake(const std::vector<std::vector<float>>& views, int res, const std::vector<View>& cams,
              std::vector<float>* texture, std::vector<std::uint8_t>* mask) const;
    // One view's back projection (texture, cos map) for the parity check.
    void back_project(const std::vector<float>& image, int res, const View& v, std::vector<float>* texture,
                      std::vector<float>* cos_map) const;
    // texture_inpaint: meshVerticeInpaint (smooth) + cv2.inpaint(NS, radius 3) -> RGB8 [T, T, 3].
    std::vector<std::uint8_t> inpaint(const std::vector<float>& texture, const std::vector<std::uint8_t>& mask,
                                      std::vector<float>* vertex_inpainted = nullptr,
                                      std::vector<std::uint8_t>* vertex_mask = nullptr) const;
    // Mesh-aware fill (gufo addition, not in the original): texels inside triangles that no view
    // covered take their colour from the surface around them in 3D instead of from their UV-layout
    // neighbours. Vertex colours are welded across UV seams (equal input positions), seeded from the
    // covered texels of the incident triangles (barycentric weights), propagated ring by ring over the
    // welded vertex graph (inverse squared distance) and interpolated into every uncovered texel of a
    // triangle; only the gutter between the charts is left to cv2.inpaint(NS, radius 3). Vertices no
    // covered texel reaches (separate parts nothing saw) take the mean of all covered texels.
    // texture [T, T, C] float, mask [T, T] (> 0 = covered) -> RGB8/C-channel u8 [T, T, C].
    // filled: number of triangle texels coloured by the fill (may be null).
    std::vector<std::uint8_t> inpaint_mesh(const std::vector<float>& texture, const std::vector<std::uint8_t>& mask,
                                           std::size_t* filled = nullptr) const;
    // texel index (row * T + col) and face of every texel inside a triangle of the UV layout
    const std::vector<std::int32_t>& texel_index() const { return tex_grid_; }
    const std::vector<std::int32_t>& texel_face() const { return tex_face_; }
    int texture_size() const { return T_; }
    int render_size() const { return R_; }
    std::size_t texels() const { return tex_grid_.size(); }
    // render-frame vertex positions (normalised) for previews
    const std::vector<float>& vtx() const { return vtx_; }

private:
    struct Raster {
        std::vector<std::int32_t> face;   // 0 = background, else face + 1
        std::vector<float> bary;          // [px, 3]
    };
    Raster rasterize_view(const View& v, int res, std::vector<float>* pos_camera) const;
    const PaintMesh& m_;
    int R_, T_;
    std::vector<float> vtx_;        // [V, 3] render frame, normalised
    std::vector<float> fnormal_;    // [F, 3] face normals (render frame)
    float scale_factor_ = 1.15f;
    int unreliable_ = 4;            // bake_unreliable_kernel_size (set while the selection ran at 1024)
    // extract_textiles
    std::vector<std::int32_t> tex_grid_;   // texel index row * T + col
    std::vector<float> tex_pos_;           // [N, 3]
    std::vector<std::int32_t> tex_face_;   // [N] face of each texel
};

// Exact ports of the OpenCV calls.
std::vector<std::uint8_t> canny(const std::vector<std::uint8_t>& img, int w, int h, int low, int high);
void inpaint_ns(std::vector<std::uint8_t>& rgb, const std::vector<std::uint8_t>& inpaint_mask, int w, int h, int radius);
// cv2.resize(float32 [h, w, 3], half size) (INTER_LINEAR at exactly 1/2 = area average), then
// (x * 255).astype(uint8).
std::vector<std::uint8_t> half_size_u8(const std::vector<std::uint8_t>& rgb8, int w, int h);

// ---- multiview attention positions ----------------------------------------------------------------
// position maps: uint8 [nv, res, res, 3] (RGB of render_position resized to the view size).
// Returns per level (grid res/8, res/16, res/32, res/64) the voxel indices [nv * g * g, 3].
std::vector<std::vector<std::int32_t>> voxel_indices(const std::vector<Image8>& position_maps);
// RoPE tables of one level: cos / sin [rows, 64] for voxel indices at voxel resolution vr.
void rope_tables(const std::vector<std::int32_t>& vox, int vr, std::vector<float>* cs, std::vector<float>* sn);

}  // namespace gufo::hy3dpaint
