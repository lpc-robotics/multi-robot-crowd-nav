// M2-Stage2 Zero-Dependency C++17 Batch Tensor Kernel for 5-Mode ActionConditionalSDE.
// Evaluates (K_actions, B_mode_ped_slots, M_particles) over H steps with register-resident
// state integration and exact IEEE-754 double numerical equivalence (< 1e-13) to frozen AG-R1.
// Portable across x86_64 workstations and ARM64 NVIDIA Jetson Orin NX / Jetson Nano.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr double DT = 0.1;
constexpr double PERSON_RADIUS = 0.4;
constexpr double ROBOT_RADIUS = 0.35;
constexpr double MIN_GAP_R = PERSON_RADIUS + ROBOT_RADIUS;
constexpr double MIN_GAP_H = 2.0 * PERSON_RADIUS;

inline double clip_scalar(double x, double lo, double hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline double norm2(double x, double y) noexcept {
    return std::sqrt(x * x + y * y);
}

inline void clip_vec2(double & x, double & y, double max_norm) noexcept {
    const double n2 = x * x + y * y;
    if (n2 > max_norm * max_norm && n2 > 1e-24) {
        const double s = max_norm / std::sqrt(n2);
        x *= s;
        y *= s;
    }
}

}  // namespace

extern "C" {

int sde_batch_kernel_version() {
    return 2;
}

int rollout_sde_batch_f64(
    int K,
    int B,
    int N_peds,
    int M_p,
    int steps,
    int n_r,
    int n_h,
    int deterministic,
    const int32_t * slot_modes,      // (B,) in {0..4}
    const int32_t * slot_peds,       // (B,) in {0..N_peds-1}
    const double * p0_b,             // (B, 2)
    const double * v0_init_b,        // (B, 2) clipped to 1.6
    const double * v0_raw_b,         // (B, 2) unclipped alpha*v_inst+(1-alpha)*v
    const double * v_cont_tb,        // (steps, B, 2)
    const double * bounds_b,         // (B, 4): [xmin, xmax, ymin, ymax]
    const double * params_b,         // (B, 21) per-slot precomputed parameters
    const double * origin_gate_b,    // (B,)
    const uint8_t * r_val_kb,        // (K, B, n_r)
    const double * r_pos_tkb,        // (steps, K, B, n_r, 2)
    const double * r_vel_tkb,        // (steps, K, B, n_r, 2)
    const double * r_spd_tkb,        // (steps, K, B, n_r)
    const double * r_dir_tkb,        // (steps, K, B, n_r, 2)
    const double * w_attn_kb,        // (K, B, n_r) normalized attention weights
    const uint8_t * nh_valid_b,      // (B, n_h)
    const double * nb_pos_tb,        // (steps, B, n_h, 2)
    const double * nb_vel_b,         // (B, n_h, 2)
    const double * noise_tnm,        // (steps, N_peds, M_p, 2, 2) or nullptr
    double * paths_out,              // (K, B, M_p, steps, 2)
    double * vels_out                // (K, B, M_p, steps, 2)
) {
    if (K <= 0 || B <= 0 || M_p <= 0 || steps <= 0) {
        return 0;
    }

    const double wall_nx[4] = {1.0, -1.0, 0.0, 0.0};
    const double wall_ny[4] = {0.0, 0.0, 1.0, -1.0};

    #pragma omp parallel for collapse(2) schedule(static) if (K * B * M_p >= 512)
    for (int k = 0; k < K; ++k) {
        for (int b = 0; b < B; ++b) {
            const int mode = slot_modes[b];
            const int ped = slot_peds[b];
            const double * prm = params_b + static_cast<std::size_t>(b) * 21;
            const double lam         = prm[0];
            const double psi1        = prm[1];
            const double psi2        = prm[2];
            const double sv          = prm[3];
            const double rho         = prm[4];
            const double spc         = prm[5];
            const double spar        = prm[6];
            const double sperp       = prm[7];
            const double siso        = prm[8];
            const double beta_v      = prm[9];
            const double g_main      = prm[10];
            const double d_ref       = prm[11];
            const double k_slow      = prm[12];
            const double g_tail      = prm[13];
            const double sigma_sca   = prm[14];
            const double cpa_r_gain  = prm[15];
            const double cpa_h_gain  = prm[16];
            const double body_gain   = prm[17];
            const double human_gain  = prm[18];
            const double wall_gain   = prm[19];

            const double b_xmin = bounds_b[b * 4 + 0];
            const double b_xmax = bounds_b[b * 4 + 1];
            const double b_ymin = bounds_b[b * 4 + 2];
            const double b_ymax = bounds_b[b * 4 + 3];

            const double p0x = p0_b[b * 2 + 0];
            const double p0y = p0_b[b * 2 + 1];
            const double v0ix = v0_init_b[b * 2 + 0];
            const double v0iy = v0_init_b[b * 2 + 1];
            const double v0rx = v0_raw_b[b * 2 + 0];
            const double v0ry = v0_raw_b[b * 2 + 1];
            const double gate_0 = origin_gate_b[b];

            const std::size_t kb_idx = (static_cast<std::size_t>(k) * B + b);
            const uint8_t * r_val = (n_r > 0) ? (r_val_kb + kb_idx * n_r) : nullptr;
            const double * w_attn = (n_r > 0) ? (w_attn_kb + kb_idx * n_r) : nullptr;
            bool any_rob = false;
            for (int r = 0; r < n_r; ++r) {
                if (r_val[r]) {
                    any_rob = true;
                    break;
                }
            }

            const uint8_t * nh_val = (n_h > 0) ? (nh_valid_b + static_cast<std::size_t>(b) * n_h) : nullptr;
            const double * nb_vel = (n_h > 0) ? (nb_vel_b + static_cast<std::size_t>(b) * n_h * 2) : nullptr;

            for (int m = 0; m < M_p; ++m) {
                double px = p0x;
                double py = p0y;
                double vx = v0ix;
                double vy = v0iy;

                const std::size_t out_base = ((kb_idx * M_p + m) * steps) * 2;

                for (int t = 0; t < steps; ++t) {
                    const double vcx = v_cont_tb[(static_cast<std::size_t>(t) * B + b) * 2 + 0];
                    const double vcy = v_cont_tb[(static_cast<std::size_t>(t) * B + b) * 2 + 1];

                    const std::size_t tkb_r = ((static_cast<std::size_t>(t) * K + k) * B + b) * n_r;
                    const double * rp_t = (n_r > 0) ? (r_pos_tkb + tkb_r * 2) : nullptr;
                    const double * rv_t = (n_r > 0) ? (r_vel_tkb + tkb_r * 2) : nullptr;
                    const double * rs_t = (n_r > 0) ? (r_spd_tkb + tkb_r) : nullptr;
                    const double * rd_t = (n_r > 0) ? (r_dir_tkb + tkb_r * 2) : nullptr;

                    // 1) Desired velocity v_star
                    double vsx = 0.0;
                    double vsy = 0.0;

                    if (mode == 0) {  // Pass
                        double max_gain = 0.0;
                        for (int r = 0; r < n_r; ++r) {
                            if (!r_val[r]) continue;
                            const double drx = px - rp_t[r * 2 + 0];
                            const double dry = py - rp_t[r * 2 + 1];
                            const double dist = norm2(drx, dry);
                            const double closing = (drx * (rv_t[r * 2 + 0] - vx) + dry * (rv_t[r * 2 + 1] - vy)) / std::max(dist, 0.1);
                            const double tg = clip_scalar(closing / 0.45, 0.0, 1.0) * clip_scalar((4.0 - dist) / 2.2, 0.0, 1.0);
                            if (tg > max_gain) max_gain = tg;
                        }
                        const double sf = clip_scalar(1.0 - k_slow * max_gain, 0.25, 1.0);
                        vsx = (beta_v * sf) * vcx;
                        vsy = (beta_v * sf) * vcy;
                    } else if (mode == 1) {  // Surprised
                        bool has_close = false;
                        for (int r = 0; r < n_r; ++r) {
                            if (!r_val[r]) continue;
                            const double dist = norm2(px - rp_t[r * 2 + 0], py - rp_t[r * 2 + 1]);
                            if (dist < 8.0) {
                                has_close = true;
                                break;
                            }
                        }
                        if (has_close) {
                            vsx = beta_v * v0rx;
                            vsy = beta_v * v0ry;
                        } else {
                            vsx = 0.92 * vcx;
                            vsy = 0.92 * vcy;
                        }
                    } else if (mode == 2) {  // Curious
                        if (any_rob) {
                            double vrx = 0.0, vry = 0.0;
                            for (int r = 0; r < n_r; ++r) {
                                if (!r_val[r]) continue;
                                const double torx = rp_t[r * 2 + 0] - px;
                                const double tory = rp_t[r * 2 + 1] - py;
                                const double dist = norm2(torx, tory);
                                const double inv_d = 1.0 / std::max(dist, 1e-9);
                                const double gap = dist - MIN_GAP_R;
                                const double spd_des = clip_scalar(g_main * (gap - d_ref), -0.35, k_slow);
                                const double ws = w_attn[r] * spd_des;
                                vrx += ws * (torx * inv_d);
                                vry += ws * (tory * inv_d);
                            }
                            vsx = vrx + beta_v * vcx;
                            vsy = vry + beta_v * vcy;
                        } else {
                            vsx = 0.95 * vcx;
                            vsy = 0.95 * vcy;
                        }
                    } else if (mode == 3) {  // Scared (r_val==1: direct FOV/0.5s mem; r_val==2: 360-deg dynamic closing tail only)
                        if (any_rob) {
                            double aggx = 0.0, aggy = 0.0;
                            double max_spd = 0.0;
                            for (int r = 0; r < n_r; ++r) {
                                const uint8_t rv_flag = r_val[r];
                                if (!rv_flag) continue;
                                const double awx = px - rp_t[r * 2 + 0];
                                const double awy = py - rp_t[r * 2 + 1];
                                const double dist = norm2(awx, awy);
                                const double inv_d = 1.0 / std::max(dist, 1e-9);
                                const double uax = awx * inv_d;
                                const double uay = awy * inv_d;
                                const double gap = dist - MIN_GAP_R;
                                const double g_pos = std::max(0.0, gap);
                                const double deficit = (rv_flag == 1) ? std::max(0.0, d_ref - gap) : 0.0;
                                double w_th = 0.0;
                                double spd_r = 0.0;
                                if (g_tail > 0.0) {
                                    const double rob_close = (awx * rv_t[r * 2 + 0] + awy * rv_t[r * 2 + 1]) / std::max(dist, 0.1);
                                    const double rel_close = (awx * (rv_t[r * 2 + 0] - vx) + awy * (rv_t[r * 2 + 1] - vy)) / std::max(dist, 0.1);
                                    const double d_close = (rv_flag == 2) ? std::max(rob_close, rel_close) : rel_close;
                                    const double tail_spd = (d_close > 0.02)
                                        ? (g_tail * std::exp(-g_pos / sigma_sca) * d_close)
                                        : 0.0;
                                    const double w_base = (deficit > 0.0) ? std::exp(-0.5 * (g_pos / 2.8) * (g_pos / 2.8)) : 0.0;
                                    w_th = std::max(w_base, tail_spd / std::max(k_slow, 1e-6));
                                    spd_r = clip_scalar(g_main * deficit + tail_spd, 0.0, k_slow);
                                } else {
                                    w_th = (deficit > 0.0) ? std::exp(-0.5 * (g_pos / 2.8) * (g_pos / 2.8)) : 0.0;
                                    spd_r = clip_scalar(g_main * deficit, 0.0, k_slow);
                                }
                                aggx += w_th * uax;
                                aggy += w_th * uay;
                                if (spd_r > max_spd) max_spd = spd_r;
                            }
                            const double agg_n = norm2(aggx, aggy);
                            double vex = 0.0, vey = 0.0;
                            if (agg_n > 1e-6) {
                                const double inv_an = max_spd / std::max(agg_n, 1e-9);
                                vex = aggx * inv_an;
                                vey = aggy * inv_an;
                            }
                            vsx = vex + beta_v * vcx;
                            vsy = vey + beta_v * vcy;
                        } else {
                            vsx = 0.90 * vcx;
                            vsy = 0.90 * vcy;
                        }
                    } else {  // Threatening (mode == 4)
                        if (any_rob) {
                            double vchx = 0.0, vchy = 0.0;
                            double vffx = 0.0, vffy = 0.0;
                            for (int r = 0; r < n_r; ++r) {
                                if (!r_val[r]) continue;
                                const double off = d_ref + 1.0 * rs_t[r];
                                const double qfx = rp_t[r * 2 + 0] + off * rd_t[r * 2 + 0];
                                const double qfy = rp_t[r * 2 + 1] + off * rd_t[r * 2 + 1];
                                const double tofx = qfx - px;
                                const double tofy = qfy - py;
                                const double dist_f = norm2(tofx, tofy);
                                const double inv_df = 1.0 / std::max(dist_f, 1e-9);
                                const double spd_f = g_main * std::tanh(dist_f / 0.75);
                                const double w = w_attn[r];
                                vchx += (w * spd_f) * (tofx * inv_df);
                                vchy += (w * spd_f) * (tofy * inv_df);
                                const double near_f = std::exp(-0.5 * (dist_f / 1.2) * (dist_f / 1.2));
                                vffx += (w * near_f) * rv_t[r * 2 + 0];
                                vffy += (w * near_f) * rv_t[r * 2 + 1];
                            }
                            double vfx = vchx + 0.35 * vffx;
                            double vfy = vchy + 0.35 * vffy;
                            clip_vec2(vfx, vfy, 1.35);
                            const double vtx = gate_0 * vfx + (1.0 - gate_0) * vcx;
                            const double vty = gate_0 * vfy + (1.0 - gate_0) * vcy;
                            vsx = vtx + beta_v * vcx;
                            vsy = vty + beta_v * vcy;
                        } else {
                            vsx = 0.92 * vcx;
                            vsy = 0.92 * vcy;
                        }
                    }

                    clip_vec2(vsx, vsy, 1.55);

                    // 2) CPA & short-range robot forces
                    double cpa_rx = 0.0, cpa_ry = 0.0;
                    double body_rx = 0.0, body_ry = 0.0;
                    for (int r = 0; r < n_r; ++r) {
                        const uint8_t rv_flag = r_val[r];
                        if (!rv_flag) continue;
                        const double drx = px - rp_t[r * 2 + 0];
                        const double dry = py - rp_t[r * 2 + 1];
                        const double dist = norm2(drx, dry);
                        const double inv_d = 1.0 / std::max(dist, 1e-9);
                        const double gap = dist - MIN_GAP_R;
                        if (rv_flag == 1 || gap < 0.35) {
                            const double b_mag = std::exp(clip_scalar((0.15 - gap) / 0.22, -30.0, 3.0));
                            body_rx += b_mag * (drx * inv_d);
                            body_ry += b_mag * (dry * inv_d);
                        }

                        const double rvx = vx - rv_t[r * 2 + 0];
                        const double rvy = vy - rv_t[r * 2 + 1];
                        const double dot = drx * rvx + dry * rvy;
                        if (dot < -1e-4 && rv_flag == 1) {
                            const double v2 = rvx * rvx + rvy * rvy;
                            const double tcpa = clip_scalar(-dot / std::max(v2, 1e-6), 0.0, 1.6);
                            const double rcx = drx + tcpa * rvx;
                            const double rcy = dry + tcpa * rvy;
                            const double dcpa = norm2(rcx, rcy);
                            double dcx, dcy;
                            if (dcpa > 0.05) {
                                const double inv_dc = 1.0 / std::max(dcpa, 1e-9);
                                dcx = rcx * inv_dc;
                                dcy = rcy * inv_dc;
                            } else {
                                const double inv_rv = 1.0 / std::max(std::sqrt(v2), 1e-9);
                                dcx = rvy * inv_rv;
                                dcy = -rvx * inv_rv;
                            }
                            const double gcpa = std::max(0.0, dcpa - MIN_GAP_R);
                            const double w_cpa = std::exp(-0.5 * (gcpa / 0.95) * (gcpa / 0.95) - tcpa / 0.9)
                                               * clip_scalar(-dot / std::max(dist, 0.2), 0.0, 2.0);
                            cpa_rx += w_cpa * dcx;
                            cpa_ry += w_cpa * dcy;
                        }
                    }

                    // 3) CPA & short-range neighbor forces
                    double cpa_hx = 0.0, cpa_hy = 0.0;
                    double hum_fx = 0.0, hum_fy = 0.0;
                    if (n_h > 0) {
                        const double * nbp_t = nb_pos_tb + (static_cast<std::size_t>(t) * B + b) * n_h * 2;
                        for (int h = 0; h < n_h; ++h) {
                            if (!nh_val[h]) continue;
                            const double dhx = px - nbp_t[h * 2 + 0];
                            const double dhy = py - nbp_t[h * 2 + 1];
                            const double dist = norm2(dhx, dhy);
                            const double inv_d = 1.0 / std::max(dist, 1e-9);
                            const double gap = dist - MIN_GAP_H;
                            const double h_mag = std::exp(clip_scalar(-gap / 0.55, -30.0, 3.0));
                            hum_fx += h_mag * (dhx * inv_d);
                            hum_fy += h_mag * (dhy * inv_d);

                            const double rvx = vx - nb_vel[h * 2 + 0];
                            const double rvy = vy - nb_vel[h * 2 + 1];
                            const double dot = dhx * rvx + dhy * rvy;
                            if (dot < -1e-4) {
                                const double v2 = rvx * rvx + rvy * rvy;
                                const double tcpa = clip_scalar(-dot / std::max(v2, 1e-6), 0.0, 1.4);
                                const double rcx = dhx + tcpa * rvx;
                                const double rcy = dhy + tcpa * rvy;
                                const double dcpa = norm2(rcx, rcy);
                                double dcx, dcy;
                                if (dcpa > 0.05) {
                                    const double inv_dc = 1.0 / std::max(dcpa, 1e-9);
                                    dcx = rcx * inv_dc;
                                    dcy = rcy * inv_dc;
                                } else {
                                    const double inv_rv = 1.0 / std::max(std::sqrt(v2), 1e-9);
                                    dcx = rvy * inv_rv;
                                    dcy = -rvx * inv_rv;
                                }
                                const double gcpa = std::max(0.0, dcpa - MIN_GAP_H);
                                const double w_cpa = std::exp(-0.5 * (gcpa / 0.80) * (gcpa / 0.80) - tcpa / 0.8)
                                                   * clip_scalar(-dot / std::max(dist, 0.2), 0.0, 2.0);
                                cpa_hx += w_cpa * dcx;
                                cpa_hy += w_cpa * dcy;
                            }
                        }
                    }

                    // 4) Wall repulsion
                    const double ds_w[4] = {px - b_xmin, b_xmax - px, py - b_ymin, b_ymax - py};
                    int nearest_w = 0;
                    double d_wall = ds_w[0];
                    for (int iw = 1; iw < 4; ++iw) {
                        if (ds_w[iw] < d_wall) {
                            d_wall = ds_w[iw];
                            nearest_w = iw;
                        }
                    }
                    const double w_mag = std::exp(clip_scalar(-(d_wall - PERSON_RADIUS) / 0.35, -30.0, 4.0));
                    const double wall_fx = w_mag * wall_nx[nearest_w];
                    const double wall_fy = w_mag * wall_ny[nearest_w];

                    const double a_env_x = cpa_r_gain * cpa_rx + cpa_h_gain * cpa_hx + body_gain * body_rx + human_gain * hum_fx + wall_gain * wall_fx;
                    const double a_env_y = cpa_r_gain * cpa_ry + cpa_h_gain * cpa_hy + body_gain * body_ry + human_gain * hum_fy + wall_gain * wall_fy;

                    double acc_x = lam * (vsx - vx) + a_env_x;
                    double acc_y = lam * (vsy - vy) + a_env_y;
                    clip_vec2(acc_x, acc_y, 3.0);

                    double p_next_x = px + DT * vx + psi2 * acc_x;
                    double p_next_y = py + DT * vy + psi2 * acc_y;
                    double v_next_x = vx + psi1 * acc_x;
                    double v_next_y = vy + psi1 * acc_y;

                    if (!deterministic && noise_tnm != nullptr) {
                        const std::size_t nz_idx = ((static_cast<std::size_t>(t) * N_peds + ped) * M_p + m) * 4;
                        const double z10 = noise_tnm[nz_idx + 0];
                        const double z11 = noise_tnm[nz_idx + 1];
                        const double z20 = noise_tnm[nz_idx + 2];
                        const double z21 = noise_tnm[nz_idx + 3];

                        const double spd = norm2(vx, vy);
                        const bool moving = spd >= 0.1;
                        const double sc0 = moving ? spar : siso;
                        const double sc1 = moving ? sperp : siso;

                        const double dvl0 = sc0 * (sv * z10);
                        const double dvl1 = sc1 * (sv * z11);
                        const double dpl0 = sc0 * (rho * z10 + spc * z20);
                        const double dpl1 = sc1 * (rho * z11 + spc * z21);

                        const double tx = moving ? (vx / std::max(spd, 1e-9)) : 1.0;
                        const double ty = moving ? (vy / std::max(spd, 1e-9)) : 0.0;

                        v_next_x += tx * dvl0 - ty * dvl1;
                        v_next_y += ty * dvl0 + tx * dvl1;
                        p_next_x += tx * dpl0 - ty * dpl1;
                        p_next_y += ty * dpl0 + tx * dpl1;
                    }

                    clip_vec2(v_next_x, v_next_y, 1.6);
                    px = clip_scalar(p_next_x, b_xmin + PERSON_RADIUS, b_xmax - PERSON_RADIUS);
                    py = clip_scalar(p_next_y, b_ymin + PERSON_RADIUS, b_ymax - PERSON_RADIUS);
                    vx = v_next_x;
                    vy = v_next_y;

                    paths_out[out_base + t * 2 + 0] = px;
                    paths_out[out_base + t * 2 + 1] = py;
                    vels_out[out_base + t * 2 + 0] = vx;
                    vels_out[out_base + t * 2 + 1] = vy;
                }
            }
        }
    }
    return 0;
}

}  // extern "C"
