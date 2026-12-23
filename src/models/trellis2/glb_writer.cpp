// TRELLIS.2 (from the TripoSG port): minimal glTF 2.0 binary (GLB) and OBJ writers plus a GLB reader.
// glTF 2.0 spec: https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html
// AI-assisted (Claude Code), 2026-11-12.
#include "src/models/trellis2/glb_writer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

#include <gufo/ext/json.hpp>

#include "src/core/mesh/glb_checked.hpp"

namespace gufo::trellis2 {
namespace {

constexpr std::uint32_t kGlbMagic = 0x46546C67;  // "glTF"
constexpr std::uint32_t kChunkJson = 0x4E4F534A;  // "JSON"
constexpr std::uint32_t kChunkBin = 0x004E4942;   // "BIN\0"
constexpr int kComponentFloat = 5126;
constexpr int kComponentUnsignedInt = 5125;
constexpr int kComponentUnsignedShort = 5123;
constexpr int kTargetArrayBuffer = 34962;
constexpr int kTargetElementArrayBuffer = 34963;

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xff));
}

void put_f32(std::vector<std::uint8_t>& out, float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    put_u32(out, bits);
}

std::uint32_t get_u32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

float get_f32(const std::uint8_t* p) {
    const std::uint32_t bits = get_u32(p);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void pad_to(std::vector<std::uint8_t>& out, std::size_t align, std::uint8_t fill) {
    while (out.size() % align != 0) out.push_back(fill);
}

}  // namespace

std::vector<MeshVertex> vertex_normals(const Mesh& mesh) {
    std::vector<MeshVertex> normals(mesh.vertices.size(), MeshVertex{0.f, 0.f, 0.f});
    for (const auto& f : mesh.faces) {
        const MeshVertex& a = mesh.vertices[f[0]];
        const MeshVertex& b = mesh.vertices[f[1]];
        const MeshVertex& c = mesh.vertices[f[2]];
        const float ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
        const float vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
        // Cross product length is twice the triangle area: area weighting for free.
        const float nx = uy * vz - uz * vy;
        const float ny = uz * vx - ux * vz;
        const float nz = ux * vy - uy * vx;
        for (int k = 0; k < 3; ++k) {
            MeshVertex& n = normals[f[static_cast<std::size_t>(k)]];
            n.x += nx; n.y += ny; n.z += nz;
        }
    }
    for (auto& n : normals) {
        const float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
        if (len > 0.f) { n.x /= len; n.y /= len; n.z /= len; }
    }
    return normals;
}

std::vector<MeshVertex> vertex_normals_welded(const Mesh& mesh, const std::vector<std::uint32_t>& source, float crease_deg) {
    const std::size_t V = mesh.vertices.size(), F = mesh.faces.size();
    if (source.size() != V) return vertex_normals(mesh);
    std::uint32_t W = 0;
    for (auto s : source) W = std::max(W, s + 1);
    // area-weighted face normals and unit face normals
    std::vector<MeshVertex> fn(F), fu(F);
    for (std::size_t f = 0; f < F; ++f) {
        const MeshVertex& a = mesh.vertices[mesh.faces[f][0]];
        const MeshVertex& b = mesh.vertices[mesh.faces[f][1]];
        const MeshVertex& c = mesh.vertices[mesh.faces[f][2]];
        const float ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z, vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
        fn[f] = {uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx};
        const float len = std::sqrt(fn[f].x * fn[f].x + fn[f].y * fn[f].y + fn[f].z * fn[f].z);
        fu[f] = len > 0.f ? MeshVertex{fn[f].x / len, fn[f].y / len, fn[f].z / len} : MeshVertex{0.f, 0.f, 0.f};
    }
    // faces per welded vertex (CSR)
    std::vector<std::uint32_t> start(static_cast<std::size_t>(W) + 1, 0), list(F * 3);
    for (const auto& f : mesh.faces) for (auto v : f) ++start[source[v] + 1];
    for (std::size_t w = 0; w < W; ++w) start[w + 1] += start[w];
    std::vector<std::uint32_t> fill(start.begin(), start.end() - 1);
    for (std::size_t f = 0; f < F; ++f) for (auto v : mesh.faces[f]) list[fill[source[v]]++] = static_cast<std::uint32_t>(f);
    // reference direction per vertex: its own faces
    std::vector<MeshVertex> ref = vertex_normals(mesh);
    const bool all = crease_deg >= 180.f;
    const float cos_limit = std::cos(crease_deg * 3.14159265f / 180.f);
    std::vector<MeshVertex> out(V, MeshVertex{0.f, 0.f, 0.f});
    for (std::size_t i = 0; i < V; ++i) {
        const std::uint32_t w = source[i];
        MeshVertex n{0.f, 0.f, 0.f};
        for (std::uint32_t k = start[w]; k < start[w + 1]; ++k) {
            const std::uint32_t f = list[k];
            if (!all && fu[f].x * ref[i].x + fu[f].y * ref[i].y + fu[f].z * ref[i].z < cos_limit) continue;
            n.x += fn[f].x; n.y += fn[f].y; n.z += fn[f].z;
        }
        const float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
        out[i] = len > 0.f ? MeshVertex{n.x / len, n.y / len, n.z / len} : ref[i];
    }
    return out;
}

std::vector<std::uint8_t> write_glb(const Mesh& mesh, const GlbWriteOptions& options) {
    using gufo::json::Value;

    // --- BIN chunk -------------------------------------------------------
    std::vector<std::uint8_t> bin;
    bin.reserve(mesh.vertices.size() * 24 + mesh.faces.size() * 12);

    float pmin[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                     std::numeric_limits<float>::max()};
    float pmax[3] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                     std::numeric_limits<float>::lowest()};
    const std::size_t positions_offset = bin.size();
    for (const auto& v : mesh.vertices) {
        put_f32(bin, v.x); put_f32(bin, v.y); put_f32(bin, v.z);
        const float c[3] = {v.x, v.y, v.z};
        for (int k = 0; k < 3; ++k) {
            pmin[k] = std::min(pmin[k], c[k]);
            pmax[k] = std::max(pmax[k], c[k]);
        }
    }
    const std::size_t positions_bytes = bin.size() - positions_offset;
    if (mesh.vertices.empty()) pmin[0] = pmin[1] = pmin[2] = pmax[0] = pmax[1] = pmax[2] = 0.f;

    std::size_t normals_offset = 0, normals_bytes = 0;
    if (options.write_normals) {
        normals_offset = bin.size();
        const bool given = options.normals != nullptr && options.normals->size() == mesh.vertices.size();
        const std::vector<MeshVertex> own = given ? std::vector<MeshVertex>{} : vertex_normals(mesh);
        for (const auto& n : given ? *options.normals : own) { put_f32(bin, n.x); put_f32(bin, n.y); put_f32(bin, n.z); }
        normals_bytes = bin.size() - normals_offset;
    }

    const bool textured = options.texcoords != nullptr && options.texcoords->size() == mesh.vertices.size() * 2 &&
                          options.base_color_png != nullptr && !options.base_color_png->empty();
    std::size_t colors_offset = 0, colors_bytes = 0;
    const bool with_colors = !textured && options.vertex_colors != nullptr && options.vertex_colors->size() == mesh.vertices.size() * 4;
    if (with_colors) {
        colors_offset = bin.size();
        for (float c : *options.vertex_colors) put_f32(bin, std::min(1.f, std::max(0.f, c)));
        colors_bytes = bin.size() - colors_offset;
    }

    std::size_t uv_offset = 0, uv_bytes = 0;
    if (textured) {
        uv_offset = bin.size();
        for (float t : *options.texcoords) put_f32(bin, t);
        uv_bytes = bin.size() - uv_offset;
    }

    const std::size_t indices_offset = bin.size();
    for (const auto& f : mesh.faces) { put_u32(bin, f[0]); put_u32(bin, f[1]); put_u32(bin, f[2]); }
    const std::size_t indices_bytes = bin.size() - indices_offset;
    pad_to(bin, 4, 0x00);

    // Images live in the BIN chunk too (bufferViews without a target).
    std::size_t image_offset[2] = {0, 0}, image_bytes[2] = {0, 0};
    int image_count = 0;
    if (textured) {
        const std::vector<std::uint8_t>* pngs[2] = {options.base_color_png, options.metallic_roughness_png};
        for (int i = 0; i < 2; ++i) {
            if (!pngs[i] || pngs[i]->empty()) continue;
            image_offset[image_count] = bin.size();
            bin.insert(bin.end(), pngs[i]->begin(), pngs[i]->end());
            image_bytes[image_count] = bin.size() - image_offset[image_count];
            pad_to(bin, 4, 0x00);
            ++image_count;
        }
    }

    // --- JSON chunk ------------------------------------------------------
    Value root = Value::object();
    Value asset = Value::object();
    asset["version"] = Value("2.0");
    asset["generator"] = Value(options.generator);
    root["asset"] = asset;

    Value buffers = Value::array();
    Value buffer = Value::object();
    buffer["byteLength"] = Value(static_cast<unsigned long long>(bin.size()));
    buffers.push_back(buffer);
    root["buffers"] = buffers;

    Value views = Value::array();
    Value accessors = Value::array();
    auto add_view = [&](std::size_t offset, std::size_t length, int target) {
        Value v = Value::object();
        v["buffer"] = Value(0);
        v["byteOffset"] = Value(static_cast<unsigned long long>(offset));
        v["byteLength"] = Value(static_cast<unsigned long long>(length));
        v["target"] = Value(target);
        views.push_back(v);
        return static_cast<int>(views.size() - 1);
    };
    auto add_accessor = [&](int view, int component, std::size_t count, const char* type) {
        Value a = Value::object();
        a["bufferView"] = Value(view);
        a["byteOffset"] = Value(0);
        a["componentType"] = Value(component);
        a["count"] = Value(static_cast<unsigned long long>(count));
        a["type"] = Value(type);
        accessors.push_back(a);
        return static_cast<int>(accessors.size() - 1);
    };

    const int pos_view = add_view(positions_offset, positions_bytes, kTargetArrayBuffer);
    const int pos_acc = add_accessor(pos_view, kComponentFloat, mesh.vertices.size(), "VEC3");
    {
        // min/max are required for POSITION accessors.
        Value& acc = const_cast<Value&>(accessors.items()[static_cast<std::size_t>(pos_acc)]);
        Value vmin = Value::array(), vmax = Value::array();
        for (int k = 0; k < 3; ++k) { vmin.push_back(Value(static_cast<double>(pmin[k]))); vmax.push_back(Value(static_cast<double>(pmax[k]))); }
        acc["min"] = vmin;
        acc["max"] = vmax;
    }
    int nrm_acc = -1;
    if (options.write_normals) {
        const int nrm_view = add_view(normals_offset, normals_bytes, kTargetArrayBuffer);
        nrm_acc = add_accessor(nrm_view, kComponentFloat, mesh.vertices.size(), "VEC3");
    }
    int col_acc = -1;
    if (with_colors) {
        const int col_view = add_view(colors_offset, colors_bytes, kTargetArrayBuffer);
        col_acc = add_accessor(col_view, kComponentFloat, mesh.vertices.size(), "VEC4");
    }
    const int idx_view = add_view(indices_offset, indices_bytes, kTargetElementArrayBuffer);
    const int idx_acc = add_accessor(idx_view, kComponentUnsignedInt, mesh.faces.size() * 3, "SCALAR");
    int uv_acc = -1, image_view[2] = {-1, -1};
    if (textured) {
        const int uv_view = add_view(uv_offset, uv_bytes, kTargetArrayBuffer);
        uv_acc = add_accessor(uv_view, kComponentFloat, mesh.vertices.size(), "VEC2");
        for (int i = 0; i < image_count; ++i) {
            Value v = Value::object();
            v["buffer"] = Value(0);
            v["byteOffset"] = Value(static_cast<unsigned long long>(image_offset[i]));
            v["byteLength"] = Value(static_cast<unsigned long long>(image_bytes[i]));
            views.push_back(v);
            image_view[i] = static_cast<int>(views.size() - 1);
        }
    }

    root["bufferViews"] = views;
    root["accessors"] = accessors;

    Value attributes = Value::object();
    attributes["POSITION"] = Value(pos_acc);
    if (nrm_acc >= 0) attributes["NORMAL"] = Value(nrm_acc);
    if (col_acc >= 0) attributes["COLOR_0"] = Value(col_acc);
    if (uv_acc >= 0) attributes["TEXCOORD_0"] = Value(uv_acc);
    Value primitive = Value::object();
    primitive["attributes"] = attributes;
    primitive["indices"] = Value(idx_acc);
    primitive["mode"] = Value(4);  // TRIANGLES
    if (col_acc >= 0 || uv_acc >= 0) {
        Value pbr = Value::object();
        Value base = Value::array();
        for (int k = 0; k < 4; ++k) base.push_back(Value(1.0));
        pbr["baseColorFactor"] = base;
        Value material = Value::object();
        if (uv_acc >= 0) {
            Value images = Value::array(), textures = Value::array(), samplers = Value::array();
            Value sampler = Value::object();
            sampler["magFilter"] = Value(9729);   // LINEAR
            sampler["minFilter"] = Value(9987);   // LINEAR_MIPMAP_LINEAR
            sampler["wrapS"] = Value(10497);      // REPEAT
            sampler["wrapT"] = Value(10497);
            samplers.push_back(sampler);
            for (int i = 0; i < image_count; ++i) {
                Value img = Value::object();
                img["bufferView"] = Value(image_view[i]);
                img["mimeType"] = Value("image/png");
                images.push_back(img);
                Value tex = Value::object();
                tex["sampler"] = Value(0);
                tex["source"] = Value(i);
                textures.push_back(tex);
            }
            root["images"] = images;
            root["textures"] = textures;
            root["samplers"] = samplers;
            Value base_tex = Value::object();
            base_tex["index"] = Value(0);
            base_tex["texCoord"] = Value(0);
            pbr["baseColorTexture"] = base_tex;
            if (image_count > 1) {
                Value mr_tex = Value::object();
                mr_tex["index"] = Value(1);
                mr_tex["texCoord"] = Value(0);
                pbr["metallicRoughnessTexture"] = mr_tex;
                pbr["metallicFactor"] = Value(1.0);
                pbr["roughnessFactor"] = Value(1.0);
            } else {
                pbr["metallicFactor"] = Value(static_cast<double>(options.metallic_factor));
                pbr["roughnessFactor"] = Value(static_cast<double>(options.roughness_factor));
            }
            material["name"] = Value(options.mesh_name + "-pbr-textured");
            material["doubleSided"] = Value(options.double_sided);
        } else {
            pbr["metallicFactor"] = Value(static_cast<double>(options.metallic_factor));
            pbr["roughnessFactor"] = Value(static_cast<double>(options.roughness_factor));
            material["name"] = Value(options.mesh_name + "-vertex-colours");
        }
        material["pbrMetallicRoughness"] = pbr;
        Value materials = Value::array();
        materials.push_back(material);
        root["materials"] = materials;
        primitive["material"] = Value(0);
    }
    Value primitives = Value::array();
    primitives.push_back(primitive);
    Value mesh_obj = Value::object();
    mesh_obj["name"] = Value(options.mesh_name);
    mesh_obj["primitives"] = primitives;
    Value meshes = Value::array();
    meshes.push_back(mesh_obj);
    root["meshes"] = meshes;

    Value node = Value::object();
    node["mesh"] = Value(0);
    node["name"] = Value(options.mesh_name);
    Value nodes = Value::array();
    nodes.push_back(node);
    root["nodes"] = nodes;

    Value scene = Value::object();
    Value scene_nodes = Value::array();
    scene_nodes.push_back(Value(0));
    scene["nodes"] = scene_nodes;
    Value scenes = Value::array();
    scenes.push_back(scene);
    root["scenes"] = scenes;
    root["scene"] = Value(0);

    std::string json_text = root.dump();
    while (json_text.size() % 4 != 0) json_text.push_back(' ');

    // --- container -------------------------------------------------------
    std::vector<std::uint8_t> out;
    const std::size_t total = 12 + 8 + json_text.size() + 8 + bin.size();
    out.reserve(total);
    put_u32(out, kGlbMagic);
    put_u32(out, 2);
    put_u32(out, static_cast<std::uint32_t>(total));
    put_u32(out, static_cast<std::uint32_t>(json_text.size()));
    put_u32(out, kChunkJson);
    out.insert(out.end(), json_text.begin(), json_text.end());
    put_u32(out, static_cast<std::uint32_t>(bin.size()));
    put_u32(out, kChunkBin);
    out.insert(out.end(), bin.begin(), bin.end());
    return out;
}

bool write_glb_file(const std::filesystem::path& path, const Mesh& mesh, std::string* error,
                    const GlbWriteOptions& options) {
    const std::vector<std::uint8_t> bytes = write_glb(mesh, options);
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (error) *error = "cannot open " + path.string() + " for writing";
        return false;
    }
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        if (error) *error = "write failed for " + path.string();
        return false;
    }
    return true;
}

std::string write_obj(const Mesh& mesh) {
    std::ostringstream o;
    o.precision(7);
    o << "# gufo triposg\n";
    for (const auto& v : mesh.vertices) o << "v " << v.x << ' ' << v.y << ' ' << v.z << '\n';
    for (const auto& f : mesh.faces) o << "f " << f[0] + 1 << ' ' << f[1] + 1 << ' ' << f[2] + 1 << '\n';
    return o.str();
}

bool read_glb(std::span<const std::uint8_t> bytes, Mesh* mesh, std::string* error,
              std::string* json_text_out) {
    namespace glb = gufo::mesh::glb;
    auto fail = [&](const std::string& what) {
        if (error) *error = what;
        return false;
    };
    // The file may come from a request: container, indices and byte ranges are checked in glb_checked.hpp.
    glb::Chunks chunks;
    std::string detail;
    if (!glb::split(bytes, &chunks, &detail)) return fail(detail);
    const std::string json_text(reinterpret_cast<const char*>(chunks.json.data()), chunks.json.size());
    const std::span<const std::uint8_t> bin = chunks.bin;
    if (json_text_out) *json_text_out = json_text;

    gufo::json::Value root;
    try {
        root = gufo::json::parse(json_text);
    } catch (const std::exception& e) {
        return fail(std::string("GLB JSON: ") + e.what());
    }
    const gufo::json::Value* meshes = glb::array_member(root, "meshes");
    if (!meshes || meshes->empty()) return fail("GLB has no meshes");
    const gufo::json::Value* prims = glb::array_member(meshes->items()[0], "primitives");
    if (!prims || prims->empty()) return fail("mesh has no primitives");
    const gufo::json::Value& prim = prims->items()[0];
    std::uint64_t mode = 4;
    if (!glb::optional_whole(prim, "mode", 4, &mode) || mode != 4) return fail("primitive is not TRIANGLES");
    const gufo::json::Value* attrs = prim.find("attributes");
    const gufo::json::Value* position = attrs ? attrs->find("POSITION") : nullptr;
    if (!position) return fail("primitive has no POSITION");

    glb::Accessor pa;
    if (!glb::accessor(root, bin, *position, glb::kMaxVertices, &pa, &detail)) return fail("bad POSITION accessor: " + detail);
    if (pa.component != kComponentFloat || pa.width != 3) return fail("POSITION is not FLOAT VEC3");

    Mesh out;
    out.vertices.reserve(pa.count);
    for (std::size_t i = 0; i < pa.count; ++i) {
        const std::uint8_t* p = pa.data + i * pa.stride;
        const float x = get_f32(p), y = get_f32(p + 4), z = get_f32(p + 8);
        if (!glb::coordinate_ok(x) || !glb::coordinate_ok(y) || !glb::coordinate_ok(z))
            return fail("POSITION holds a non-finite or oversized coordinate");
        out.vertices.push_back(MeshVertex{x, y, z});
    }

    const gufo::json::Value* indices = prim.find("indices");
    if (indices) {
        glb::Accessor ia;
        if (!glb::accessor(root, bin, *indices, glb::kMaxIndices, &ia, &detail)) return fail("bad indices accessor: " + detail);
        if (ia.width != 1 || (ia.component != kComponentUnsignedInt && ia.component != kComponentUnsignedShort))
            return fail("indices are neither UNSIGNED_INT nor UNSIGNED_SHORT");
        if (ia.count % 3 != 0) return fail("index count is not a multiple of 3");
        out.faces.reserve(ia.count / 3);
        for (std::size_t i = 0; i + 2 < ia.count; i += 3) {
            std::array<std::uint32_t, 3> f{};
            for (std::size_t k = 0; k < 3; ++k) {
                const std::uint8_t* p = ia.data + (i + k) * ia.stride;
                f[k] = ia.element == 4 ? get_u32(p) : static_cast<std::uint32_t>(p[0] | (p[1] << 8));
                if (f[k] >= out.vertices.size()) return fail("index out of range");
            }
            out.faces.push_back(f);
        }
    } else {
        if (out.vertices.size() % 3 != 0) return fail("non-indexed vertex count is not a multiple of 3");
        for (std::uint32_t i = 0; i + 2 < out.vertices.size(); i += 3) out.faces.push_back({i, i + 1, i + 2});
    }
    if (out.faces.empty()) return fail("the GLB holds no triangles");
    *mesh = std::move(out);
    return true;
}

}  // namespace gufo::trellis2
