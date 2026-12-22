// CPU test for Renderer::inpaint_mesh (src/models/hy3dpaint/render.cpp): a flat 8 x 8 quad grid is
// split into two UV charts (left and right half, seam vertices duplicated like xatlas does); a far
// away "decoy" quad gets its own chart right next to the right half in the UV layout. The left half
// and the decoy are covered (green / blue), the right half is unseen. After the fill no triangle
// texel may keep the bake's empty colour (black), the right half must be green (its 3D neighbour
// across the seam), not blue (its UV neighbour). A second part that no texel covers takes the mean
// colour. The original texture_inpaint (vertex texels + NS in UV space) is run for comparison.
// Written with AI assistance (Claude Code), 2026-12-22.
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/hy3dpaint/paint_cpu.hpp"

namespace hp = gufo::hy3dpaint;

namespace {
int failures = 0;
void Expect(bool c, const std::string& what) {
    if (!c) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

struct Builder {
    hp::PaintMesh m;
    std::int32_t add(float x, float y, float z, float u, float v, std::int32_t xref) {
        m.pos.insert(m.pos.end(), {x, y, z});
        m.uv.insert(m.uv.end(), {u, v});
        m.xref.push_back(xref);
        return std::int32_t(m.xref.size() - 1);
    }
};
}  // namespace

int main() {
    constexpr int kN = 8, kT = 128;
    Builder b;
    // 0..kN-1 faces of the grid: left half x in [0, 0.5], right half [0.5, 1]
    auto grid_chart = [&](int c0, int c1, float u0, float v0, int part) {
        std::vector<std::int32_t> id((c1 - c0 + 1) * (kN + 1));
        for (int r = 0; r <= kN; ++r)
            for (int c = c0; c <= c1; ++c) {
                const float x = float(c) / kN, y = float(r) / kN;
                const float u = u0 + 0.4f * float(c - c0) / float(c1 - c0), v = v0 + 0.4f * float(r) / kN;
                id[std::size_t(r) * (c1 - c0 + 1) + (c - c0)] = b.add(x, y, 0.f, u, v, part * 1000 + r * (kN + 1) + c);
            }
        std::vector<std::int32_t> faces;
        const int w = c1 - c0 + 1;
        for (int r = 0; r < kN; ++r)
            for (int c = 0; c < c1 - c0; ++c) {
                const std::int32_t a = id[r * w + c], bb = id[r * w + c + 1], d = id[(r + 1) * w + c], e = id[(r + 1) * w + c + 1];
                faces.insert(faces.end(), {a, bb, e, a, e, d});
            }
        return faces;
    };
    std::vector<std::int32_t> left = grid_chart(0, kN / 2, 0.05f, 0.05f, 0);
    std::vector<std::int32_t> right = grid_chart(kN / 2, kN, 0.05f, 0.55f, 0);
    // decoy: a quad far away (z = 3), chart placed 2 to 3 texels right of the right half's chart
    const std::int32_t d0 = b.add(5, 5, 3, 0.47f, 0.55f, 9000), d1 = b.add(6, 5, 3, 0.95f, 0.55f, 9001);
    const std::int32_t d2 = b.add(6, 6, 3, 0.95f, 0.95f, 9002), d3 = b.add(5, 6, 3, 0.47f, 0.95f, 9003);
    // lone part nothing sees (z = -3), own chart
    const std::int32_t l0 = b.add(-5, -5, -3, 0.55f, 0.05f, 9100), l1 = b.add(-4, -5, -3, 0.75f, 0.05f, 9101);
    const std::int32_t l2 = b.add(-4, -4, -3, 0.75f, 0.25f, 9102);
    b.m.faces = left;
    const std::size_t f_right0 = b.m.faces.size() / 3;
    b.m.faces.insert(b.m.faces.end(), right.begin(), right.end());
    const std::size_t f_decoy0 = b.m.faces.size() / 3;
    b.m.faces.insert(b.m.faces.end(), {d0, d1, d2, d0, d2, d3});
    const std::size_t f_lone = b.m.faces.size() / 3;
    b.m.faces.insert(b.m.faces.end(), {l0, l1, l2});

    hp::Renderer r(b.m, 64, kT);
    const auto& idx = r.texel_index();
    const auto& face = r.texel_face();
    Expect(idx.size() == face.size() && !idx.empty(), "texel faces recorded");
    const std::size_t T2 = std::size_t(kT) * kT;
    std::vector<float> tex(T2 * 3, 0.f);   // bake: uncovered texels stay 0 (black)
    std::vector<std::uint8_t> mask(T2, 0);
    std::size_t n_left = 0, n_right = 0, n_decoy = 0, n_lone = 0;
    for (std::size_t i = 0; i < idx.size(); ++i) {
        const std::size_t t = std::size_t(idx[i]), f = std::size_t(face[i]);
        if (f < f_right0) {
            tex[t * 3 + 1] = 0.8f;   // green, covered
            mask[t] = 255;
            ++n_left;
        } else if (f < f_decoy0) {
            ++n_right;   // unseen
        } else if (f < f_lone) {
            tex[t * 3 + 2] = 0.9f;   // blue, covered
            mask[t] = 255;
            ++n_decoy;
        } else {
            ++n_lone;   // unseen, no covered neighbour anywhere
        }
    }
    Expect(n_left > 500 && n_right > 500 && n_decoy > 200 && n_lone > 50, "all charts rasterised");

    std::size_t filled = 0;
    const std::vector<std::uint8_t> out = r.inpaint_mesh(tex, mask, &filled);
    Expect(filled == n_right + n_lone, "every unseen triangle texel filled (" + std::to_string(filled) + ")");
    std::size_t black = 0, not_green = 0, lone_bad = 0;
    // mean colour of the covered texels
    const double total = double(n_left + n_decoy);
    const double mg = 0.8 * n_left / total * 255, mb = 0.9 * n_decoy / total * 255;
    for (std::size_t i = 0; i < idx.size(); ++i) {
        const std::size_t t = std::size_t(idx[i]), f = std::size_t(face[i]);
        const int R = out[t * 3], G = out[t * 3 + 1], B = out[t * 3 + 2];
        if (R + G + B == 0) ++black;
        if (f >= f_right0 && f < f_decoy0 && !(R <= 2 && std::abs(G - 204) <= 2 && B <= 2)) ++not_green;
        if (f >= f_lone && !(std::abs(G - mg) <= 2 && std::abs(B - mb) <= 2)) ++lone_bad;
    }
    Expect(black == 0, "no triangle texel keeps the empty colour (" + std::to_string(black) + ")");
    Expect(not_green == 0, "unseen half takes its 3D neighbour's colour (" + std::to_string(not_green) + " off)");
    Expect(lone_bad == 0, "part nothing covers takes the mean colour (" + std::to_string(lone_bad) + " off)");
    // covered texels unchanged
    std::size_t changed = 0;
    for (std::size_t i = 0; i < idx.size(); ++i) {
        const std::size_t t = std::size_t(idx[i]);
        if (mask[t] && (out[t * 3 + 1] != std::uint8_t(tex[t * 3 + 1] * 255.f) || out[t * 3 + 2] != std::uint8_t(tex[t * 3 + 2] * 255.f))) ++changed;
    }
    Expect(changed == 0, "covered texels unchanged");
    // gutter filled too (NS): nothing black left anywhere next to a chart
    std::size_t gutter_black = 0;
    for (int y = 1; y + 1 < kT; ++y)
        for (int x = 1; x + 1 < kT; ++x) {
            const std::size_t t = std::size_t(y) * kT + x;
            if (out[t * 3] + out[t * 3 + 1] + out[t * 3 + 2] == 0) ++gutter_black;
        }
    Expect(gutter_black == 0, "gutter inpainted");

    // the original texture_inpaint for comparison: UV-space NS pulls the decoy's blue into the unseen half
    const std::vector<std::uint8_t> orig = r.inpaint(tex, mask);
    std::size_t orig_blue = 0;
    for (std::size_t i = 0; i < idx.size(); ++i) {
        const std::size_t t = std::size_t(idx[i]), f = std::size_t(face[i]);
        if (f >= f_right0 && f < f_decoy0 && orig[t * 3 + 2] > 40) ++orig_blue;
    }
    std::cout << "original inpaint: " << orig_blue << " of " << n_right << " unseen texels bluish; mesh fill: " << filled
              << " filled, 0 bluish\n";

    // nothing unseen: the fill changes nothing and reports 0
    std::vector<std::uint8_t> all(T2, 0);
    for (auto t : idx) all[std::size_t(t)] = 255;
    std::size_t f0 = 99;
    (void)r.inpaint_mesh(tex, all, &f0);
    Expect(f0 == 0, "fully covered: nothing filled");

    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "hy3dpaint fill test: ok\n";
    return 0;
}
