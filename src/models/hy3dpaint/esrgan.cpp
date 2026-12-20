// Hunyuan3D-2.1 Paint: RealESRGAN_x4plus (BasicSR RRDBNet, 23 RRDB blocks, 64 features, growth 32)
// on HIP, the view upscaler of the paint pipeline (imageSuperNet). The dense blocks keep their
// growing concatenation in one [H * W, 192] buffer; convolutions read its first channels.
// Written with AI assistance (Claude Code), 2026-12-20.
#include "src/models/hy3dpaint/nets.hpp"

namespace gufo::hy3dpaint {

std::unique_ptr<Esrgan> Esrgan::Create(const std::filesystem::path& file, gpu::Context* c, std::string* error) {
    std::unique_ptr<Esrgan> e(new Esrgan());
    e->c_ = c;
    if (!e->w_.Load(file, {}, error)) return nullptr;
    return e;
}

void Esrgan::upscale(const float* rgb, int H, int W, float* out) {
    gpu::Context& c = *c_;
    const std::size_t HW = std::size_t(H) * W;
    constexpr int F = 64, G = 32, CAT = F + 4 * G;
    gpu::F32 feat(HW * F), x(HW * F), cat(HW * CAT), t(HW * F);
    gpu::conv2d(c, rgb, 1, H, W, 3, w_.lin("conv_first"), 3, 1, 1, feat.data());
    gpu::copy(x.data(), feat.data(), x.size());
    gpu::F32 rrdb_in(HW * F);
    for (int b = 0; b < 23; ++b) {
        gpu::copy(rrdb_in.data(), x.data(), x.size());
        for (int d = 1; d <= 3; ++d) {
            const std::string p = "body." + std::to_string(b) + ".rdb" + std::to_string(d);
            gpu::copy_columns(cat.data(), CAT, 0, x.data(), F, HW);
            for (int i = 1; i <= 4; ++i) {
                const int ci = F + (i - 1) * G;
                gpu::conv2d(c, cat.data(), 1, H, W, ci, w_.lin(p + ".conv" + std::to_string(i)), 3, 1, 1, t.data(), false, false,
                            -1, CAT);
                gpu::leaky_relu(t.data(), 0.2f, HW * G);
                gpu::copy_columns(cat.data(), CAT, ci, t.data(), G, HW);
            }
            gpu::conv2d(c, cat.data(), 1, H, W, CAT, w_.lin(p + ".conv5"), 3, 1, 1, t.data());
            gpu::scale(t.data(), 0.2f, HW * F);
            gpu::add(t.data(), x.data(), HW * F);   // x5 * 0.2 + x
            gpu::copy(x.data(), t.data(), HW * F);
        }
        gpu::scale(x.data(), 0.2f, HW * F);
        gpu::add(x.data(), rrdb_in.data(), HW * F);   // out * 0.2 + x
    }
    gpu::conv2d(c, x.data(), 1, H, W, F, w_.lin("conv_body"), 3, 1, 1, t.data());
    gpu::add(feat.data(), t.data(), HW * F);
    gpu::F32 u1(HW * 4 * F), u2(HW * 16 * F), hr(HW * 16 * F);
    gpu::conv2d(c, feat.data(), 1, H, W, F, w_.lin("conv_up1"), 3, 1, 1, u1.data(), true);
    gpu::leaky_relu(u1.data(), 0.2f, u1.size());
    gpu::conv2d(c, u1.data(), 1, 2 * H, 2 * W, F, w_.lin("conv_up2"), 3, 1, 1, u2.data(), true);
    gpu::leaky_relu(u2.data(), 0.2f, u2.size());
    gpu::conv2d(c, u2.data(), 1, 4 * H, 4 * W, F, w_.lin("conv_hr"), 3, 1, 1, hr.data());
    gpu::leaky_relu(hr.data(), 0.2f, hr.size());
    gpu::conv2d(c, hr.data(), 1, 4 * H, 4 * W, F, w_.lin("conv_last"), 3, 1, 1, out);
}

}  // namespace gufo::hy3dpaint
