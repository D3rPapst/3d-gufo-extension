// TRELLIS.2 (from the TripoSG port): minimal glTF 2.0 binary (GLB) and OBJ writers for triangle meshes,
// plus a GLB reader for round-trip tests and the /v1/3d API (vertex/face counts).
// AI-assisted (Claude Code), 2026-11-12.
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "src/models/trellis2/mesh.hpp"

namespace gufo::trellis2 {

struct GlbWriteOptions {
    bool write_normals = true;        // smooth per-vertex normals (area weighted)
    // Optional precomputed normals ([vertices]); default: vertex_normals(mesh), which treats UV
    // seam copies as separate vertices (visible creases along every chart border).
    const std::vector<MeshVertex>* normals = nullptr;
    std::string generator = "gufo trellis2";
    std::string mesh_name = "trellis2";
    // Optional per-vertex RGBA colours in [0, 1] ([vertices * 4]); written as COLOR_0 (VEC4
    // FLOAT) with a pbrMetallicRoughness material (base colour factor 1, the factors below).
    const std::vector<float>* vertex_colors = nullptr;
    float metallic_factor = 0.f;
    float roughness_factor = 0.9f;
    // Optional textures (stage 9): per-vertex UV ([vertices * 2], v = 0 at the top of the image) and
    // PNG images embedded in the BIN chunk. With UVs and the base colour image the material gets
    // baseColorTexture (+ metallicRoughnessTexture: G roughness, B metallic) with factors 1 and
    // COLOR_0 is not written.
    const std::vector<float>* texcoords = nullptr;
    const std::vector<std::uint8_t>* base_color_png = nullptr;
    const std::vector<std::uint8_t>* metallic_roughness_png = nullptr;
    bool double_sided = true;
};

// Serialises the mesh as one GLB (12-byte header, JSON chunk, BIN chunk);
// positions VEC3/FLOAT with min/max, indices SCALAR/UNSIGNED_INT, optional normals.
std::vector<std::uint8_t> write_glb(const Mesh& mesh, const GlbWriteOptions& options = {});
bool write_glb_file(const std::filesystem::path& path, const Mesh& mesh, std::string* error,
                    const GlbWriteOptions& options = {});

// Wavefront OBJ (positions + faces, 1-based indices).
std::string write_obj(const Mesh& mesh);

// Reads the first triangle primitive of the first mesh of a GLB written by any
// conforming exporter with FLOAT positions and UNSIGNED_INT/UNSIGNED_SHORT indices.
// Returns false and fills *error on malformed input.
bool read_glb(std::span<const std::uint8_t> bytes, Mesh* mesh, std::string* error,
              std::string* json_text = nullptr);

// Area-weighted vertex normals (unit length; zero for isolated vertices).
std::vector<MeshVertex> vertex_normals(const Mesh& mesh);

// Normals across UV seams: vertices with the same `source` (welded vertex before the unwrap) share
// the faces of the welded vertex, so chart borders do not show as creases. Faces whose normal
// deviates more than `crease_deg` from the vertex's own faces are left out (hard edges stay
// hard); crease_deg >= 180 = plain smooth normals as the original export
// (CuMesh compute_vertex_normals before the UV split).
std::vector<MeshVertex> vertex_normals_welded(const Mesh& mesh, const std::vector<std::uint32_t>& source, float crease_deg);

}  // namespace gufo::trellis2
