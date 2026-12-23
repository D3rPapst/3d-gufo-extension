// UniRig GLB reader / writer against broken files (the mesh arrives as gufo.mesh; the paint port of gufo3d_hunyuan
// reads it through the same function): indices of children, scenes, meshes, accessors and
// bufferViews outside their arrays, sizes that wrap, missing fields, broken containers, node cycles
// and counts above the limits. Every accepted file also goes through write_rigged_glb and back.
// Written with AI assistance (Claude Code), 2026-12-23.
#include <array>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "src/models/unirig/glb_rig.hpp"
#include "tests/core/glb_cases.hpp"

namespace u = gufo::unirig;

namespace {

bool read_and_rig(const glbtest::Bytes& glb, std::string* error, std::string* broken) {
    u::GlbMeshes in;
    if (!u::read_glb_meshes(std::span<const std::uint8_t>(glb.data(), glb.size()), &in, error)) return false;
    const std::size_t n = in.positions.size();
    for (const u::Face& f : in.faces)
        for (int k = 0; k < 3; ++k)
            if (f[k] < 0 || std::size_t(f[k]) >= n) *broken = "face index outside the positions";
    if (in.faces.empty()) *broken = "accepted without a triangle";
    std::size_t covered = 0;
    for (const u::GlbPrimitive& p : in.primitives) {
        if (p.first != covered || p.count > n - p.first) *broken = "primitive range";
        covered += p.count;
    }
    if (covered != n) *broken = "primitives do not cover the positions";
    // the writer indexes scenes, nodes, meshes and primitives of the same JSON again
    std::vector<u::RigBone> bones(2);
    bones[0] = {"root", -1, {0, 0, 0}};
    bones[1] = {"tip", 0, {0, 1, 0}};
    const std::vector<std::array<std::uint16_t, 4>> joints(n, {0, 1, 0, 0});
    const std::vector<std::array<float, 4>> weights(n, {0.5f, 0.5f, 0, 0});
    std::vector<std::uint8_t> rigged;
    std::string write_error;
    if (u::write_rigged_glb(in, bones, joints, weights, &rigged, &write_error)) {
        u::GlbMeshes back;
        std::string back_error;
        if (!u::read_glb_meshes(rigged, &back, &back_error)) *broken = "the rigged GLB is not read back: " + back_error;
        else if (back.positions.size() != n || back.faces.size() != in.faces.size()) *broken = "the rigged GLB changed the mesh";
    } else if (write_error.empty()) {
        *broken = "write_rigged_glb failed without an error text";
    }
    return true;
}

}  // namespace

int main() {
    int failures = glbtest::run({{"unirig::read_glb_meshes", true, read_and_rig}}, 4000);
    // write_rigged_glb with data that does not match the JSON: an error, no out-of-range access
    {
        const glbtest::Bytes glb = glbtest::Spec().glb();
        u::GlbMeshes in;
        std::string error;
        if (!u::read_glb_meshes(glb, &in, &error)) {
            std::cerr << "FAIL: valid file: " << error << '\n';
            ++failures;
        }
        const std::vector<u::RigBone> bones(1);
        std::vector<std::uint8_t> out;
        auto rejected = [&](const char* what, const u::GlbMeshes& bad, std::size_t given) {
            const std::vector<std::array<std::uint16_t, 4>> jj(given);
            const std::vector<std::array<float, 4>> ww(given);
            std::string e;
            if (u::write_rigged_glb(bad, bones, jj, ww, &out, &e) || e.empty()) {
                std::cerr << "FAIL: write_rigged_glb accepted: " << what << '\n';
                ++failures;
            }
        };
        u::GlbMeshes bad = in;
        bad.primitives[0].node = 5;
        rejected("node outside the nodes", bad, in.positions.size());
        bad = in;
        bad.primitives[0].mesh = -1;
        rejected("negative mesh", bad, in.positions.size());
        bad = in;
        bad.primitives[0].primitive = 3;
        rejected("primitive outside the mesh", bad, in.positions.size());
        bad = in;
        bad.primitives[0].count = 1000;
        rejected("count beyond the positions", bad, in.positions.size());
        rejected("too few joints", in, 1);
        bad = in;
        const std::string json = R"({"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{}}]}],"scene":4,"scenes":[{}]})";
        bad.json.assign(json.begin(), json.end());
        rejected("scene index outside the scenes", bad, in.positions.size());
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
