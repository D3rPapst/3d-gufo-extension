// Hunyuan3D-2.1 Paint: diffusers UniPCMultistepScheduler as the paint pipeline configures it
// (from the DDIM config: scaled_linear betas 0.00085..0.012, 1000 steps, rescale_betas_zero_snr with
// alphas_cumprod[-1] = 2^-24, v_prediction; timestep_spacing "trailing", solver_order 2, bh2,
// predict_x0, lower_order_final, final_sigmas_type "zero"). Host side: the coefficients per step;
// the caller applies them element-wise (x_t = a * x + b * m0 + c * m1 ...).
// Written with AI assistance (Claude Code), 2026-12-20.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace gufo::hy3dpaint {

class UniPC {
public:
    explicit UniPC(int steps) {
        const int T = 1000;
        std::vector<double> betas(T);
        // torch.linspace(sqrt(b0), sqrt(b1), T, float32) ** 2
        const float a = std::sqrt(0.00085f), b = std::sqrt(0.012f);
        for (int i = 0; i < T; ++i) {
            const float v = a + (b - a) * float(i) / float(T - 1);
            betas[i] = double(v * v);
        }
        // rescale_zero_terminal_snr
        std::vector<double> ac(T);
        double p = 1;
        for (int i = 0; i < T; ++i) ac[i] = (p *= 1 - betas[i]);
        std::vector<double> s(T);
        for (int i = 0; i < T; ++i) s[i] = std::sqrt(ac[i]);
        const double s0 = s[0], sT = s[T - 1];
        for (int i = 0; i < T; ++i) s[i] = (s[i] - sT) * s0 / (s0 - sT);
        for (int i = 0; i < T; ++i) ac[i] = s[i] * s[i];
        // betas -> alphas_cumprod again (as torch: cumprod of 1 - betas), last = 2^-24
        std::vector<double> alphas(T);
        alphas[0] = ac[0];
        for (int i = 1; i < T; ++i) alphas[i] = ac[i] / ac[i - 1];
        p = 1;
        for (int i = 0; i < T; ++i) ac[i] = (p *= alphas[i]);
        ac[T - 1] = std::pow(2.0, -24);
        std::vector<double> sig(T);
        for (int i = 0; i < T; ++i) sig[i] = float(std::sqrt((1 - ac[i]) / ac[i]));
        // trailing timesteps
        const double ratio = double(T) / steps;
        for (int i = 0; i < steps; ++i) timesteps.push_back(int(std::nearbyint(T - i * ratio)) - 1);
        for (int t : timesteps) sigmas.push_back(float(sig[t]));
        sigmas.push_back(0.0);
    }

    std::vector<int> timesteps;
    std::vector<double> sigmas;

    // Coefficients of one step (step index i, called once per step in order).
    // x0 = ca * sample + cb * model_output (v prediction).
    // corrector (when has_corr): sample' = k_x * last_sample + k_m0 * m_prev + k_d * (m_this - m_prev)
    //   + k_d1 * D1 (order 2: D1 = (m_prevprev - m_prev) / r)
    // predictor: x_next = p_x * sample' + p_m0 * m_this + p_d1 * (m_prev - m_this) / r
    struct Step {
        double ca = 0, cb = 0;
        bool has_corr = false;
        int corr_order = 1;
        double c_x = 0, c_m0 = 0, c_d1 = 0, c_dt = 0, c_r = 1;
        int pred_order = 1;
        double p_x = 0, p_m0 = 0, p_d1 = 0, p_r = 1;
    };

    Step step(int i) {
        Step s;
        const auto at = [](double sig) { return 1.0 / std::sqrt(sig * sig + 1.0); };
        const auto lam = [&](double sig) {
            const double a = at(sig), st = sig * a;
            return std::log(a) - std::log(st);
        };
        const double sg = sigmas[i];
        s.ca = at(sg);
        s.cb = -sg * at(sg);
        const int n = int(timesteps.size());
        // corrector (uses the previous step's order)
        if (i > 0) {
            s.has_corr = true;
            s.corr_order = this_order_;
            const double st = sigmas[i], ss0 = sigmas[i - 1];
            const double alpha_t = at(st), sigma_t = st * alpha_t, sigma_s0 = ss0 * at(ss0);
            const double h = lam(st) - lam(ss0);
            const double hh = -h, h_phi_1 = std::expm1(hh), B_h = std::expm1(hh);
            s.c_x = sigma_t / sigma_s0;
            s.c_m0 = -alpha_t * h_phi_1;
            if (s.corr_order == 1) {
                const double rho = 0.5;
                s.c_dt = -alpha_t * B_h * rho;
            } else {
                const double rk = (lam(sigmas[i - 2]) - lam(ss0)) / h;
                s.c_r = rk;
                // R = [[1, 1], [rk, 1]], b = [hphi2 / B_h, hphi3 * 2 / B_h]
                double h_phi_k = h_phi_1 / hh - 1;
                const double b1 = h_phi_k * 1 / B_h;
                h_phi_k = h_phi_k / hh - 1.0 / 2;
                const double b2 = h_phi_k * 2 / B_h;
                // solve [[1,1],[rk,1]] [r0, r1] = [b1, b2]
                const double det = 1 - rk;
                const double r0 = (b1 - b2) / det, r1 = (b2 - rk * b1) / det;
                s.c_d1 = -alpha_t * B_h * r0;
                s.c_dt = -alpha_t * B_h * r1;
            }
        }
        // predictor order
        int order = std::min(2, n - i);
        order = std::min(order, lower_ + 1);
        this_order_ = order;
        s.pred_order = order;
        const double st = sigmas[i + 1], ss0 = sigmas[i];
        const double alpha_t = st > 0 ? at(st) : 1.0, sigma_t = st * alpha_t, sigma_s0 = ss0 * at(ss0);
        const double lt = st > 0 ? lam(st) : INFINITY;
        const double h = lt - lam(ss0);
        const double hh = -h;
        const double h_phi_1 = std::expm1(hh), B_h = std::expm1(hh);
        s.p_x = sigma_t / sigma_s0;
        s.p_m0 = -alpha_t * h_phi_1;
        if (order == 2) {
            const double rk = (lam(sigmas[i - 1]) - lam(ss0)) / h;
            s.p_r = rk;
            s.p_d1 = -alpha_t * B_h * 0.5;
        }
        if (lower_ < 2) ++lower_;
        return s;
    }

private:
    int this_order_ = 1;
    int lower_ = 0;
};

}  // namespace gufo::hy3dpaint
