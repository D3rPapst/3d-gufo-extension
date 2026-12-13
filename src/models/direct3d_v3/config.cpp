// Direct3D-V3: stage configs (see config.hpp).
// Written with AI assistance (Claude Code), 2026-12-13.
#include "src/models/direct3d_v3/config.hpp"

#include <exception>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include <gufo/ext/json.hpp>

namespace gufo::direct3d_v3 {

StageConfig DefaultStage(int resolution) {
    StageConfig s;
    s.resolution = resolution;
    s.image_size = resolution;
    s.window = resolution / 16;   // 32 / 64 / 96: half the patch grid
    s.shift = s.window / 2;
    s.mc_threshold = resolution == 512 ? 0.1f : 0.f;
    return s;
}

bool LoadStageConfig(const std::filesystem::path& file, StageConfig* stage, DitShape* shape, std::string* error) {
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        if (error) *error = "Direct3D-V3: cannot read " + file.string();
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    try {
        const json::Value root = json::parse(text);
        const json::Value* den = root.find("denoiser");
        const json::Value* smp = root.find("sampling");
        if (!root.is_object() || den == nullptr || smp == nullptr) throw std::runtime_error("no denoiser / sampling");
        StageConfig s = DefaultStage(static_cast<int>(root.member_size("resolution", 0)));
        s.image_size = static_cast<int>(root.member_size("image_size", static_cast<std::size_t>(s.image_size)));
        s.mc_threshold = static_cast<float>(root.member_double("mc_threshold", s.mc_threshold));
        s.window = static_cast<int>(den->member_size("window_size", static_cast<std::size_t>(s.window)));
        s.shift = static_cast<int>(den->member_size("shift_window", static_cast<std::size_t>(s.shift)));
        s.steps = static_cast<int>(smp->member_size("steps", 15));
        s.guidance = static_cast<float>(smp->member_double("guidance_scale", 4.0));
        if (const json::Value* c = smp->find("cfg_interval"); c && c->size() == 2) {
            s.cfg_low = static_cast<float>(c->items()[0].as_double(0.1));
            s.cfg_high = static_cast<float>(c->items()[1].as_double(0.9));
        }
        if (const json::Value* c = smp->find("clamp_range"); c && c->size() == 2) {
            s.clamp_lo = static_cast<float>(c->items()[0].as_double(-1.0));
            s.clamp_hi = static_cast<float>(c->items()[1].as_double(1.0));
        }
        DitShape d;
        d.width = static_cast<int>(den->member_size("hidden_size", 0));
        d.heads = static_cast<int>(den->member_size("num_heads", 0));
        d.depth = static_cast<int>(den->member_size("depth", 0));
        d.patch = static_cast<int>(den->member_size("patch_size", 0));
        d.context = static_cast<int>(den->member_size("context_dim", 0));
        d.decoder_channels = static_cast<int>(den->member_size("decoder_hidden_size", 0));
        d.decoder_blocks = static_cast<int>(den->member_size("num_decoder_blocks", 0));
        d.time_factor = static_cast<float>(den->member_double("time_factor", 1000.0));
        const DitShape ref;
        const json::Value* qkn = den->find("qk_norm");
        const json::Value* qkb = den->find("qkv_bias");
        if (d.width != ref.width || d.heads != ref.heads || d.depth != ref.depth || d.patch != ref.patch ||
            d.context != ref.context || d.decoder_channels != ref.decoder_channels ||
            d.decoder_blocks != ref.decoder_blocks || den->member_size("in_channels", 0) != 1 || !qkn ||
            !qkn->as_bool(false) || !qkb || qkb->as_bool(true))
            throw std::runtime_error("denoiser is not the released SparseDiT (1536 x 22, 16 heads, patch 8, qk_norm, no qkv bias)");
        if (s.resolution != 512 && s.resolution != 1024 && s.resolution != 1536)
            throw std::runtime_error("resolution must be 512, 1024 or 1536");
        if (s.window <= 0 || s.steps < 1) throw std::runtime_error("bad window or steps");
        *stage = s;
        if (shape) *shape = d;
        return true;
    } catch (const std::exception& e) {
        if (error) *error = "Direct3D-V3: " + file.string() + ": " + e.what();
        return false;
    }
}

}  // namespace gufo::direct3d_v3
