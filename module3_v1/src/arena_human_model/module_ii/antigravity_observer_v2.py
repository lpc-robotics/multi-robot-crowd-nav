"""Streaming inference for the locked v2_full52_up five-mode observer."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.special import logsumexp

from . import MODEL_DIR


def safe_sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def wrap_angle(a: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(a), np.cos(a))


class CausalFeatureState:
    """Single-frame-at-a-time 10 Hz causal feature computer (zero future access by construction)."""

    def __init__(self, use_body: bool = True, v1_compat: bool = False):
        self.use_body = bool(use_body)
        self.v1_compat = bool(v1_compat)
        self.reset()

    def reset(self):
        self.t_idx = 0
        self.P_hist = deque(maxlen=12)
        self.R_hist = deque(maxlen=3)
        self.yaw_hist = deque(maxlen=3)
        self.v6_hist = deque(maxlen=11)
        self.s1_hist = deque(maxlen=6)
        self.s3_hist = deque(maxlen=7)
        self.vrad_hist = deque(maxlen=4)
        self.closing_hist = deque(maxlen=9)
        self.track_last = None
        self.btrack_last = None
        self.streak = None
        self.v3_prev = None
        self.idx_prev = None
        self.bearing_prev = None
        self.ref_speed = None
        self.stop_dur = None
        self.front_dwell = None
        self.close_dwell = None
        self.robot_8m_age = None
        self.retreat_mem = None
        self.min_rob_mem = None
        self.contagion_mem = None
        self.gaze_dwell = None

    def step(self, p_xy: np.ndarray, r_xy: np.ndarray, r_yaw: np.ndarray, p_body: np.ndarray | None = None):
        p = np.asarray(p_xy, dtype=float)
        r = np.asarray(r_xy, dtype=float).reshape(-1, 2)
        th = np.asarray(r_yaw, dtype=float).reshape(-1)
        N, M = len(p), len(r)
        if M == 0:
            raise ValueError('Task B requires at least one observing robot')
        b_in = np.asarray(p_body, dtype=float) if (self.use_body and p_body is not None) else None

        seen_t = (np.linalg.norm(p[:, None, :] - r[None, :, :], axis=-1).min(axis=-1) <= 12.0)
        t = self.t_idx

        if t == 0:
            track_t = np.where(seen_t[:, None], p, np.nan)
            btrack_t = np.where(seen_t, b_in, np.nan) if b_in is not None else np.full(N, np.nan)
            streak_t = seen_t.astype(int)
            self.ref_speed = np.zeros(N, dtype=float)
            self.stop_dur = np.zeros(N, dtype=float)
            self.front_dwell = np.zeros(N, dtype=float)
            self.close_dwell = np.zeros(N, dtype=float)
            self.robot_8m_age = np.zeros((N, M), dtype=float)
            self.retreat_mem = np.zeros(N, dtype=float)
            self.min_rob_mem = np.full(N, 12.0, dtype=float)
            self.contagion_mem = np.zeros(N, dtype=float)
            self.gaze_dwell = np.zeros(N, dtype=float)
        else:
            track_t = self.track_last.copy()
            track_t[seen_t] = p[seen_t]
            btrack_t = self.btrack_last.copy()
            if b_in is not None:
                btrack_t[seen_t] = b_in[seen_t]
            streak_t = np.where(seen_t, self.streak + 1, 0)

        obs_v = streak_t >= 2
        sgo_v = streak_t >= 6

        self.P_hist.append(track_t.copy())
        self.R_hist.append(r.copy())
        self.yaw_hist.append(th.copy())
        H_len = len(self.P_hist)

        v1 = np.zeros((N, 2), dtype=float)
        if t >= 1:
            m2 = streak_t >= 2
            v1[m2] = (self.P_hist[-1][m2] - self.P_hist[-2][m2]) * 10.0
        v3 = v1.copy()
        if H_len >= 3:
            m3 = streak_t >= 3
            v3[m3] = (self.P_hist[-1][m3] - self.P_hist[-3][m3]) / 0.2
        v6 = v3.copy()
        if H_len >= 6:
            m6 = streak_t >= 6
            ols = np.zeros((N, 2), dtype=float)
            for i, w in enumerate((np.arange(6) - 2.5) / 1.75):
                ols += w * self.P_hist[-6 + i]
            v6[m6] = ols[m6]

        s1 = np.linalg.norm(v1, axis=-1)
        s3 = np.linalg.norm(v3, axis=-1)
        s6 = np.linalg.norm(v6, axis=-1)

        if t >= 1:
            rv = (self.R_hist[-1] - self.R_hist[-2]) * 10.0
            ryaw_rate = wrap_angle(self.yaw_hist[-1] - self.yaw_hist[-2]) * 10.0
        else:
            rv = np.zeros_like(r)
            ryaw_rate = np.zeros_like(th)
        rspeed = np.linalg.norm(rv, axis=-1)

        e_yaw = np.stack([np.cos(th), np.sin(th)], axis=-1)
        translating = np.clip((rspeed - 0.04) / 0.14, 0.0, 1.0)
        e_vel = rv / np.maximum(rspeed[:, None], 1e-6)
        e_rob = np.where((rspeed[:, None] >= 0.08), e_vel, e_yaw)
        e_rob = e_rob / np.maximum(np.linalg.norm(e_rob, axis=-1, keepdims=True), 1e-6)
        spin_suppress = np.exp(-0.8 * np.abs(ryaw_rate) / (rspeed + 0.12))

        safe_tr = np.where(np.isfinite(track_t), track_t, 1000.0)
        rel = safe_tr[:, None, :] - r[None, :, :]
        dist_pr = np.linalg.norm(rel, axis=-1)
        front_pt = r + (0.85 + 0.9 * rspeed)[:, None] * e_rob
        rel_front = front_pt[None, :, :] - safe_tr[:, None, :]
        dist_front = np.linalg.norm(rel_front, axis=-1)

        er_x, er_y = e_rob[None, :, 0], e_rob[None, :, 1]
        long_r = rel[..., 0] * er_x + rel[..., 1] * er_y
        lat_r = -rel[..., 0] * er_y + rel[..., 1] * er_x
        sig_long = safe_sigmoid((long_r - 0.25) / 0.25) * safe_sigmoid(-(long_r - 3.0) / 0.4)
        front_cone_all = translating[None, :] * spin_suppress[None, :] * sig_long * np.exp(-0.5 * (lat_r / 0.85) ** 2)

        idx = (dist_pr - 0.8 * front_cone_all).argmin(axis=-1)
        jn = np.arange(N)
        d_near = dist_pr[jn, idx]
        rel_near = rel[jn, idx]
        u_rp = rel_near / np.maximum(d_near[:, None], 1e-6)
        rv_near = rv[idx]
        rs_near = rspeed[idx]
        spin_near = spin_suppress[idx]
        trans_near = translating[idx]
        long_near = long_r[jn, idx]
        lat_near = lat_r[jn, idx]
        df_near = dist_front[jn, idx]
        uf_near = rel_front[jn, idx] / np.maximum(df_near[:, None], 1e-6)
        fcone_near = front_cone_all[jn, idx]

        v_rad_person = (v3 * u_rp).sum(axis=-1)
        align_rad = v_rad_person / np.maximum(s3, 0.08) * (s3 >= 0.08)
        dv_rel = v3 - rv_near
        closing = -(rel_near * dv_rel).sum(axis=-1) / np.maximum(d_near, 0.1)
        v_to_front = (v3 * uf_near).sum(axis=-1) * trans_near * spin_near
        align_front = (v_to_front / np.maximum(s3, 0.08)) * (s3 >= 0.08)
        ex_n, ey_n = e_rob[idx, 0], e_rob[idx, 1]
        vl_rel = dv_rel[:, 0] * ex_n + dv_rel[:, 1] * ey_n
        vt_rel = (-dv_rel[:, 0] * ey_n + dv_rel[:, 1] * ex_n) * spin_near

        a_ttc = ((v3[:, None, :] - rv[None, :, :]) ** 2).sum(-1)
        b_ttc = 2.0 * ((v3[:, None, :] - rv[None, :, :]) * rel).sum(-1)
        c_ttc = dist_pr ** 2 - 0.85 ** 2
        disc = b_ttc ** 2 - 4.0 * a_ttc * c_ttc
        ttc = (-b_ttc - np.sqrt(np.maximum(0.0, disc))) / np.maximum(2.0 * a_ttc, 1e-12)
        ttc = np.where(c_ttc <= 0, 0.0, np.where((a_ttc > 1e-12) & (b_ttc < 0) & (disc >= 0) & (ttc >= 0), ttc, np.inf))
        inv_ttc = 1.0 / (ttc.min(axis=-1) + 0.1)
        min_path_d = np.minimum.reduce([
            np.linalg.norm(rel - rv[None, :, :] * (h * 0.1), axis=-1).min(axis=-1)
            for h in range(11)
        ])
        second_prox = np.exp(-np.minimum(np.sort(dist_pr, axis=-1)[:, 1] ** 2, 200.0) / 12.0) if M >= 2 else np.zeros(N)

        sep_hh = safe_tr[:, None, :] - safe_tr[None, :, :]
        dist_hh = np.linalg.norm(sep_hh, axis=-1)
        valid_other = seen_t[None, :] & (~np.eye(N, dtype=bool))
        other_slow = np.clip(1.0 - s3[None, :] / 0.30, 0.0, 1.0) * valid_other
        near_stopped_hh = (np.exp(-np.minimum((dist_hh / 1.25) ** 2, 100.0)) * other_slow).max(axis=-1) if N > 1 else np.zeros(N)
        queue_block = np.clip(1.0 - s3 / 0.30, 0.0, 1.0) * near_stopped_hh

        other_flee = np.clip(v_rad_person[None, :], 0.0, 1.5) * np.exp(-np.minimum((d_near[None, :] / 3.5) ** 2, 100.0)) * valid_other
        inst_flee_contagion = (np.exp(-np.minimum((dist_hh / 3.0) ** 2, 100.0)) * other_flee).max(axis=-1) if N > 1 else np.zeros(N)

        in_8m = (dist_pr <= 8.5) & seen_t[:, None]
        self.robot_8m_age = np.where(in_8m, np.minimum(self.robot_8m_age + 0.1, 25.0), np.maximum(self.robot_8m_age - 0.2, 0.0))
        age_near = self.robot_8m_age[jn, idx]
        novel_robot = (age_near > 0.0) * np.exp(-np.maximum(age_near - 0.8, 0.0) / 2.2)

        if t >= 1:
            self.ref_speed = np.where(obs_v, np.maximum(self.ref_speed * 0.993, s3), self.ref_speed * 0.98)
            self.stop_dur = np.where(obs_v & (s1 < 0.13), np.minimum(self.stop_dur + 0.1, 10.0), np.maximum(self.stop_dur - 0.3, 0.0))
            same_rob = idx == self.idx_prev
            if self.v1_compat:
                self.front_dwell = np.where(obs_v & same_rob & (fcone_near > 0.15),
                                            np.minimum(self.front_dwell + 0.1 * fcone_near, 8.0),
                                            self.front_dwell * 0.75)
            else:
                fleeing_front = v_rad_person > 0.30
                self.front_dwell = np.where(obs_v & same_rob & (fcone_near > 0.15) & (~fleeing_front),
                                            np.minimum(self.front_dwell + 0.1 * fcone_near, 8.0),
                                            self.front_dwell * 0.35)
            self.close_dwell = np.where(obs_v & (d_near < 3.5), np.minimum(self.close_dwell + 0.1, 15.0), np.maximum(self.close_dwell - 0.2, 0.0))
            self.min_rob_mem = np.where(obs_v, np.minimum(self.min_rob_mem + 0.025, d_near), 12.0)

            v_tang = np.sqrt(np.maximum(0.0, s3 ** 2 - v_rad_person ** 2))
            charging = obs_v & (v_rad_person > 0.10) & (d_near < 4.8) & (v_tang < 0.50)
            holding_standoff = obs_v & (d_near < 4.9) & (v_rad_person > -0.28) & (v_tang < 0.32)
            self.retreat_mem = np.where(
                charging,
                np.minimum(self.retreat_mem + 0.35 * np.maximum(v_rad_person, 0.1) + 0.08, 8.0),
                np.where(holding_standoff, self.retreat_mem * 0.997, self.retreat_mem * 0.60),
            )
            near_threat = obs_v & (d_near < 5.0) & (v_rad_person >= -0.05)
            self.contagion_mem = np.where(
                near_threat,
                np.maximum(self.contagion_mem * 0.985, inst_flee_contagion),
                self.contagion_mem * 0.65,
            )

        drop_abs = np.clip(self.ref_speed - s3, 0.0, None)
        drop_rel = drop_abs / np.maximum(self.ref_speed, 0.35)
        if t >= 1:
            s1_prev_list = list(self.s1_hist)
            s3_prev_list = list(self.s3_hist)
            s_prev1 = s1_prev_list[-1]
            s_prev3 = s1_prev_list[-3] if len(s1_prev_list) >= 3 else s1_prev_list[0]
            s_prev6 = s3_prev_list[-6] if len(s3_prev_list) >= 6 else s3_prev_list[0]
            brake_01 = np.clip((s_prev1 - s1) * 10.0, -5.0, 8.0) * (streak_t >= 3) * (d_near < 8.5)
            brake_03 = np.clip(s_prev3 - s1, -2.0, 2.5) * (streak_t >= 3)
            brake_06 = np.clip(s_prev6 - s3, -2.0, 2.5) * (streak_t >= 5)
        else:
            brake_01 = np.zeros(N)
            brake_03 = np.zeros(N)
            brake_06 = np.zeros(N)

        if t >= 2:
            s1_valid_hist = list(self.s1_hist)[1:] if t <= 5 else list(self.s1_hist)[-5:]
            min_recent_s = np.min(np.stack(s1_valid_hist, axis=0), axis=0)
            surge_04 = np.clip(s1 - min_recent_s, 0.0, 2.0) * (streak_t >= 3) * (d_near < 4.8)

            vrad_valid = list(self.vrad_hist)
            vrad_prev3 = vrad_valid[-3] if len(vrad_valid) >= 3 else vrad_valid[1]
            rad_accel = np.clip(v_rad_person - vrad_prev3, -3.0, 3.0) * (streak_t >= 4)

            v6_valid = list(self.v6_hist)
            vh = v6_valid[-10] if len(v6_valid) >= 10 else v6_valid[1]
            sh = np.linalg.norm(vh, axis=-1)
            cos_vh = (v3 * vh).sum(axis=-1) / (np.maximum(s3, 0.1) * np.maximum(sh, 0.1))
            deflect = np.where((s3 >= 0.22) & (sh >= 0.15) & (streak_t >= 6), 1.0 - np.clip(cos_vh, -1.0, 1.0), 0.0)
            escape_deflect = deflect * np.clip(align_rad, 0.0, 1.0) * (d_near < 4.8)
        else:
            surge_04 = np.zeros(N)
            rad_accel = np.zeros(N)
            escape_deflect = np.zeros(N)

        close_escape = np.clip(v_rad_person, 0.0, 2.0) * np.exp(-np.minimum((d_near / 2.2) ** 2, 100.0))
        recent_min_prox = np.exp(-np.minimum((self.min_rob_mem / 2.2) ** 2, 100.0))

        w_len = np.minimum(streak_t - 1, 10)
        straightness = np.ones(N, dtype=float)
        net_speed_1s = s3.copy()
        if H_len >= 3:
            P_arr = np.stack(list(self.P_hist), axis=0)
            for j in range(N):
                k_back = int(w_len[j])
                if k_back >= 2:
                    seg = P_arr[-1 - k_back:, j]
                    plen = np.linalg.norm(np.diff(seg, axis=0), axis=-1).sum()
                    ndisp = np.linalg.norm(seg[-1] - seg[0])
                    straightness[j] = ndisp / max(plen, 0.05)
                    net_speed_1s[j] = ndisp / (k_back * 0.1)

        if t >= 1:
            accel_mag = np.linalg.norm(v3 - self.v3_prev, axis=-1) * 10.0 * (streak_t >= 3)
            vp = self.v3_prev
            s3_prev = self.s3_hist[-1]
            turn_r = np.arctan2(vp[:, 0] * v3[:, 1] - vp[:, 1] * v3[:, 0], (vp * v3).sum(-1)) * 10.0
            turn_r = np.where((s3_prev >= 0.1) & (s3 >= 0.1) & (streak_t >= 4), np.abs(turn_r), 0.0)
        else:
            accel_mag = np.zeros(N)
            turn_r = np.zeros(N)

        self.closing_hist.append(closing.copy())
        prior_closing = np.stack(list(self.closing_hist), axis=0).max(axis=0) if t >= 1 else np.zeros(N)

        bearing_cur = np.arctan2(-rel[..., 1], -rel[..., 0])
        if self.use_body and b_in is not None:
            b_cur = np.where(np.isfinite(btrack_t), btrack_t, 0.0)
            err_all = np.abs(wrap_angle(bearing_cur - b_cur[:, None]))
            gaze_score = np.where(dist_pr <= 8.5, err_all, err_all + 10.0)
            g_idx = gaze_score.argmin(axis=-1)
            err_g = wrap_angle(bearing_cur[jn, g_idx] - b_cur)
            d_g = dist_pr[jn, g_idx]
            err_near = wrap_angle(bearing_cur[jn, idx] - b_cur)
            cos_b_rob = np.cos(err_near)
            facing_tight = np.exp(-((err_g / 0.16) ** 2)) * (d_g < 8.5)
            if t >= 1:
                b_prev = np.where(np.isfinite(self.btrack_last), self.btrack_last, b_cur)
                dyaw_b = wrap_angle(b_cur - b_prev) * 10.0 * obs_v
                abs_dyaw_b = np.minimum(np.abs(dyaw_b), 6.0)
                err_g_prev = wrap_angle(self.bearing_prev[jn, g_idx] - b_prev)
                slew_to_rob = np.clip((np.abs(err_g_prev) - np.abs(err_g)) * 10.0, -4.0, 4.0) * obs_v * (d_g < 8.5)
                gaze_locked_now = obs_v & (s1 < 0.15) & (d_g < 8.5) & ((np.abs(err_g) < 0.20) | (slew_to_rob > 0.35))
                self.gaze_dwell = np.where(gaze_locked_now, np.minimum(self.gaze_dwell + 0.1, 8.0), np.maximum(self.gaze_dwell - 0.25, 0.0))
            else:
                abs_dyaw_b = np.zeros(N)
                slew_to_rob = np.zeros(N)
            stopped_gaze = (s1 < 0.15) * (d_g < 8.5) * np.maximum(facing_tight, np.clip(slew_to_rob / 0.8, 0.0, 1.0))
            log_gaze_d = np.log1p(self.gaze_dwell)
        else:
            cos_b_rob = np.zeros(N)
            facing_tight = np.zeros(N)
            abs_dyaw_b = np.zeros(N)
            slew_to_rob = np.zeros(N)
            stopped_gaze = np.zeros(N)
            log_gaze_d = np.zeros(N)

        ft = np.stack([
            s1, s3, s6, net_speed_1s, straightness,
            np.minimum(accel_mag, 8.0), np.minimum(turn_r, 6.0),
            self.ref_speed, drop_abs, drop_rel, brake_03, brake_06,
            np.log1p(self.stop_dur), (s1 < 0.13).astype(float),
            np.minimum(d_near, 12.0), np.exp(-np.minimum((d_near / 2.5) ** 2, 100.0)),
            np.minimum(min_path_d, 12.0), np.minimum(inv_ttc, 10.0),
            v_rad_person, align_rad, closing,
            drop_rel * np.clip(prior_closing, 0, 3.0),
            drop_rel * novel_robot, novel_robot,
            np.log1p(age_near), np.log1p(self.close_dwell),
            rs_near * spin_near, np.minimum(df_near, 12.0),
            v_to_front, align_front, fcone_near, np.log1p(self.front_dwell),
            np.clip(long_near, -6.0, 6.0) * trans_near,
            np.abs(np.clip(lat_near, -6.0, 6.0)),
            vl_rel, np.abs(vt_rel), queue_block, second_prox,
            surge_04, rad_accel, escape_deflect,
            np.log1p(self.retreat_mem), recent_min_prox, self.contagion_mem,
            brake_01, close_escape,
            cos_b_rob, facing_tight, abs_dyaw_b,
            slew_to_rob, stopped_gaze, log_gaze_d,
        ], axis=-1)
        ft = np.where(obs_v[:, None], ft, 0.0)

        self.track_last = track_t
        self.btrack_last = btrack_t
        self.streak = streak_t
        self.v3_prev = v3.copy()
        self.idx_prev = idx.copy()
        self.bearing_prev = bearing_cur.copy()
        self.v6_hist.append(v6.copy())
        self.s1_hist.append(s1.copy())
        self.s3_hist.append(s3.copy())
        self.vrad_hist.append(v_rad_person.copy())
        self.t_idx += 1
        return ft, obs_v, sgo_v, idx


def predict_log_prob_v2(emission: dict, x: np.ndarray, obs_valid: np.ndarray, bias_delta: np.ndarray | None = None) -> np.ndarray:
    Z = np.clip((x - emission['mean']) / emission['std'], -8.0, 8.0)
    H = np.tanh(emission['b1'] + Z @ emission['W1'])
    logits = emission['b2'] + H @ emission['W2'] + Z @ emission['W_skip']
    if bias_delta is not None:
        logits = logits + np.asarray(bias_delta, dtype=float)
    log_p = logits - logsumexp(logits, axis=-1, keepdims=True)
    return np.where(obs_valid[..., None], log_p, np.nan)


class OnlineFiveModeEstimatorV2:
    """Frame-by-frame 10 Hz estimator. Keep pedestrian and robot slots in stable order."""

    @classmethod
    def _load_bundle(cls, model_path) -> dict:
        with model_path.open("rb") as stream, np.load(stream, allow_pickle=False) as weights:
            emission = {key: weights[key] for key in ("mean", "std", "W1", "b1", "W2", "b2", "W_skip")}
            return dict(
                emission=emission,
                ctmc={"Q": weights["ctmc_Q"], "init_prior": weights["ctmc_init_prior"]},
                dim=int(weights["dim"].item()),
                use_body=bool(weights["use_body"].item()),
                tau=float(weights["tau"].item()),
                q_scale=float(weights["q_scale"].item()),
                bias_delta=weights["bias_delta"],
            )

    @classmethod
    def from_file(cls, path=None, *, fallback_pos_path=None):
        """Load the selected 52-feature (Tier-1) or 38/46-feature (Tier-0) observer weights."""
        model = MODEL_DIR.joinpath("v2_full52_up.npz") if path is None else Path(path)
        bundle = cls._load_bundle(model)
        if bundle["use_body"]:
            fb = MODEL_DIR.joinpath("v2_pos46_up.npz") if fallback_pos_path is None else Path(fallback_pos_path)
            if fb.is_file():
                bundle["fallback_pos"] = cls._load_bundle(fb)
        return cls(bundle)

    @classmethod
    def for_tier(cls, tier: str = "tier1", *, tier0_variant: str = "v1_ag38_mlp24") -> "OnlineFiveModeEstimatorV2":
        """Instantiate observer matching Module I sensor contract ('tier1' or 'tier0')."""
        if tier == "tier1":
            return cls.from_file(MODEL_DIR.joinpath("v2_full52_up.npz"))
        if tier == "tier0":
            fname = f"{tier0_variant}.npz" if not tier0_variant.endswith(".npz") else tier0_variant
            return cls.from_file(MODEL_DIR.joinpath(fname))
        raise ValueError(f"Unknown sensor tier: {tier!r}")

    def __init__(self, bundle: dict):
        self.emission = bundle['emission']
        self.ctmc = bundle['ctmc']
        self.dim = int(bundle['dim'])
        self.use_body = bool(bundle['use_body'])
        self.tau = float(bundle['tau'])
        self.q_scale = float(bundle['q_scale'])
        self.bias_delta = np.asarray(bundle['bias_delta'], dtype=float)
        self.fallback_pos = bundle.get('fallback_pos')
        self.transition = expm(0.1 * self.q_scale * self.ctmc['Q'])
        self.fstate = CausalFeatureState(use_body=self.use_body, v1_compat=(self.dim == 38))
        self.reset()

    def reset(self):
        self.fstate.reset()
        self.time = None
        self.belief = None

    def update(self, stamp_s: float, people_xy: np.ndarray, robot_xy: np.ndarray,
               robot_yaw: np.ndarray, people_body: np.ndarray | None = None) -> np.ndarray:
        if self.time is not None and not np.isclose(stamp_s - self.time, 0.1, atol=1e-7, rtol=0.0):
            raise ValueError('Expected consecutive 10 Hz samples')
        body_arg = people_body if self.use_body else None
        ft, obs_v, _, _ = self.fstate.step(people_xy, robot_xy, robot_yaw, body_arg)
        if self.time is None:
            self.belief = np.broadcast_to(self.ctmc['init_prior'], (len(people_xy), 5)).copy()
            self.time = stamp_s
            return self.belief.copy()
        pred = self.belief @ self.transition
        if obs_v.any():
            if self.use_body and self.fallback_pos is not None:
                has_body = (
                    np.isfinite(np.asarray(people_body, dtype=float))
                    if people_body is not None
                    else np.zeros(len(people_xy), dtype=bool)
                )
                body_valid = obs_v & has_body
                pos_only_valid = obs_v & (~has_body)
                if body_valid.any():
                    lp_b = predict_log_prob_v2(self.emission, ft[None, :, :self.dim], body_valid[None, :], self.bias_delta)[0]
                    lw_b = np.log(np.maximum(pred[body_valid], 1e-15)) + lp_b[body_valid] / self.tau
                    lw_b -= logsumexp(lw_b, axis=-1, keepdims=True)
                    pred[body_valid] = np.exp(lw_b)
                if pos_only_valid.any():
                    fb = self.fallback_pos
                    lp_p = predict_log_prob_v2(fb['emission'], ft[None, :, :fb['dim']], pos_only_valid[None, :], fb['bias_delta'])[0]
                    lw_p = np.log(np.maximum(pred[pos_only_valid], 1e-15)) + lp_p[pos_only_valid] / fb['tau']
                    lw_p -= logsumexp(lw_p, axis=-1, keepdims=True)
                    pred[pos_only_valid] = np.exp(lw_p)
            else:
                lp = predict_log_prob_v2(self.emission, ft[None, :, :self.dim], obs_v[None, :], self.bias_delta)[0]
                log_w = np.log(np.maximum(pred[obs_v], 1e-15)) + lp[obs_v] / self.tau
                log_w -= logsumexp(log_w, axis=-1, keepdims=True)
                pred[obs_v] = np.exp(log_w)
        self.belief = pred
        self.time = stamp_s
        return self.belief.copy()
