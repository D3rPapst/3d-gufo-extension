// GLB readers against broken files: TRELLIS.2 / TripoSG read_glb (the coarse mesh of Hi3D and
// Direct3D-V3 arrives as gufo.mesh) and the print step's read_glb_mesh. Each case must end in an
// error text; seeded mutations of a valid file must never crash or return an inconsistent mesh.
// Written with AI assistance (Claude Code), 2026-12-23.
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "src/core/mesh/print_ready.hpp"
#include "src/models/trellis2/glb_writer.hpp"
#include "src/models/triposg/glb_writer.hpp"
#include "tests/core/glb_cases.hpp"

namespace {

template <typename MeshT, typename ReadFn>
glbtest::Reader indexed_reader(const char* name, ReadFn read) {
    return {name, false, [read](const glbtest::Bytes& glb, std::string* error, std::string* broken) {
                MeshT mesh;
                if (!read(std::span<const std::uint8_t>(glb.data(), glb.size()), &mesh, error)) return false;
                for (const auto& f : mesh.faces)
                    for (const std::uint32_t i : f)
                        if (i >= mesh.vertices.size()) *broken = "face index outside the vertices";
                if (mesh.faces.empty()) *broken = "accepted without a triangle";
                return true;
            }};
}

}  // namespace

int main() {
    std::vector<glbtest::Reader> readers;
    readers.push_back(indexed_reader<gufo::trellis2::Mesh>(
        "trellis2::read_glb", [](std::span<const std::uint8_t> g, gufo::trellis2::Mesh* m, std::string* e) {
            return gufo::trellis2::read_glb(g, m, e, nullptr);
        }));
    readers.push_back(indexed_reader<gufo::triposg::Mesh>(
        "triposg::read_glb", [](std::span<const std::uint8_t> g, gufo::triposg::Mesh* m, std::string* e) {
            return gufo::triposg::read_glb(g, m, e, nullptr);
        }));
    readers.push_back({"mesh::read_glb_mesh", false, [](const glbtest::Bytes& glb, std::string* error, std::string* broken) {
                           gufo::mesh::PrintMesh mesh;
                           if (!gufo::mesh::read_glb_mesh(std::span<const std::uint8_t>(glb.data(), glb.size()), &mesh, error))
                               return false;
                           if (mesh.positions.size() % 3 != 0 || mesh.indices.size() % 3 != 0 || mesh.face_count() == 0)
                               *broken = "inconsistent sizes";
                           if (!mesh.colors.empty() && mesh.colors.size() != mesh.vertex_count() * 4) *broken = "colour size";
                           for (const std::uint32_t i : mesh.indices)
                               if (i >= mesh.vertex_count()) *broken = "index outside the vertices";
                           return true;
                       }});
    const int failures = glbtest::run(readers, 4000);
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
