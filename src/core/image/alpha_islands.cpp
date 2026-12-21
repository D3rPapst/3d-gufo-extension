// Detached alpha islands (see alpha_islands.hpp).
// AI-assisted (Claude Code), 2026-12-21.
#include "src/core/image/alpha_islands.hpp"

#include <algorithm>

namespace gufo::models::gufo3d {

AlphaIslandStats drop_alpha_islands(std::vector<std::uint8_t>* rgba, int width, int height, double keep_ratio) {
    AlphaIslandStats st;
    if (width <= 0 || height <= 0) return st;
    const std::size_t n = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    if (rgba->size() < n * 4) return st;
    std::vector<std::uint8_t>& px = *rgba;
    std::vector<std::int32_t> label(n, -1);
    std::vector<std::size_t> area;
    std::vector<std::uint32_t> stack;
    for (std::size_t start = 0; start < n; ++start) {
        if (px[start * 4 + 3] == 0 || label[start] >= 0) continue;
        const auto id = static_cast<std::int32_t>(area.size());
        std::size_t count = 0;
        label[start] = id;
        stack.push_back(static_cast<std::uint32_t>(start));
        while (!stack.empty()) {
            const std::size_t i = stack.back();
            stack.pop_back();
            ++count;
            const int x = static_cast<int>(i % static_cast<std::size_t>(width)), y = static_cast<int>(i / static_cast<std::size_t>(width));
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx, ny = y + dy;
                    if ((dx == 0 && dy == 0) || nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
                    const std::size_t j = static_cast<std::size_t>(ny) * static_cast<std::size_t>(width) + static_cast<std::size_t>(nx);
                    if (px[j * 4 + 3] == 0 || label[j] >= 0) continue;
                    label[j] = id;
                    stack.push_back(static_cast<std::uint32_t>(j));
                }
        }
        area.push_back(count);
    }
    st.islands = area.size();
    if (area.size() < 2) return st;
    const std::size_t largest = *std::max_element(area.begin(), area.end());
    const double keep = keep_ratio * static_cast<double>(largest);
    std::vector<std::uint8_t> drop(area.size(), 0);
    for (std::size_t k = 0; k < area.size(); ++k)
        if (static_cast<double>(area[k]) < keep) { drop[k] = 1; ++st.dropped; st.dropped_pixels += area[k]; }
    if (st.dropped == 0) return st;
    for (std::size_t i = 0; i < n; ++i)
        if (label[i] >= 0 && drop[static_cast<std::size_t>(label[i])]) px[i * 4 + 3] = 0;
    return st;
}

}  // namespace gufo::models::gufo3d
