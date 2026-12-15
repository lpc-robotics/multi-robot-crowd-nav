"""Module II Sensor-Robust 5-Mode Causal Online Classifier (sensor_mode_v4).

Design goals (directly eliminating every root cause of legacy v3_pos23 collapse on real sensors):
  1. Consumes smooth AdaptiveKalmanTracker outputs (xy, vel, accel, turn_rate) instead of
     amplified 0.1 s finite differences -> zero 5 Hz square-wave velocity spikes.
  2. Anti-ratchet `sustained_walk_speed`: requires >= 3 consecutive walking frames
     (`spd_02 >= 0.22` and `net_spd_10 >= 0.18`), eliminating single-frame max-latching
     on stationary pedestrians.
  3. Explicit `stopped_before_8m` feature separating pre-existing ArrivalDwell ordinary stops
     (S4/S5/S6) from fresh robot-induced Surprised braking.
  4. Population-size invariant 27-feature representation (zero N=1 vs N=14 dataset-ID leaks!)
     combining v3_pos23's proven kinematic/robot-interaction features with Kalman-smoothed
     latent drive (`drive_radial`, `log_drive_mag`) and 3.0 s causal lags (0, 1, 4, 12, 30).
  5. Full multi-robot context (ego + 24B peer beacons) + compact regularized 3-member
     temporal residual tanh MLP + CTMC smoothing.
  6. Dynamic track-ID streaming wrapper (`OnlineSensorFiveModeV4`) with bit-exact
     equivalence to batch `SensorCausalFeatureState`.
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import numpy as np
from scipy.special import softmax

MODES_5 = ("Pass", "Surprised", "Curious", "Scared", "Threatening")
V4_LAGS = (0, 1, 4, 12, 30)  # 3.0 s causal lookback at 10 Hz

V4_FEATURE_NAMES = [
    # 0..9: Kalman kinematics, anti-ratchet braking & ArrivalDwell ordinary-stop gate
    "kf_speed",
    "kf_speed_02s",
    "kf_speed_05s",
    "net_speed_10s",
    "sustained_walk_speed",
    "speed_drop_abs",
    "speed_drop_rel",
    "log_stop_dur",
    "is_stopped_soft",
    "stopped_before_8m",
    # 10..22: Multi-robot proximity, closing, novelty & front-intercept geometry
    "robot_dist",
    "robot_close_kernel",
    "min_path_dist_1s",
    "radial_vel",
    "closing_speed",
    "drop_x_prior_closing",
    "drop_x_novel_robot",
    "log_robot_8m_age",
    "log_close_dwell",
    "front_pt_dist",
    "cos_align_front_pt",
    "abs_robot_lat",
    "log_front_dwell",
    # 23..26: Multi-robot beacon, Scared standoff memory & Kalman-smoothed latent drive
    "second_robot_prox",
    "log_retreat_standoff_mem",
    "drive_radial",
    "log_drive_mag",
]
N_V4_FEATURES = len(V4_FEATURE_NAMES)
assert N_V4_FEATURES == 27

_DRIVE_DECAY = 0.9 ** 4  # 0.6561 nominal 10 Hz velocity persistence in multi_sfm


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _wrap_angle(a: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(a), np.cos(a))


class SensorCausalFeatureState:
    """Fixed-slot 10 Hz causal feature extractor (used in batch training & parity tests)."""

    def __init__(self, max_fov_m: float = 12.0):
        self.max_fov_m = float(max_fov_m)
        self.reset()

    def reset(self) -> None:
        self.t_idx = 0
        self.p_hist: deque[np.ndarray] = deque(maxlen=12)
        self.spd_hist: deque[np.ndarray] = deque(maxlen=7)
        self.close_hist: deque[np.ndarray] = deque(maxlen=9)
        self.r_yaw_prev: np.ndarray | None = None
        self.v_prev: np.ndarray | None = None
        self.streak: np.ndarray | None = None
        self.walk_streak: np.ndarray | None = None
        self.sustained_speed: np.ndarray | None = None
        self.stop_dur: np.ndarray | None = None
        self.stopped_before_8m: np.ndarray | None = None
        self.robot_8m_age: np.ndarray | None = None
        self.close_dwell: np.ndarray | None = None
        self.front_dwell: np.ndarray | None = None
        self.retreat_mem: np.ndarray | None = None
        self.idx_prev: np.ndarray | None = None

    def step(
        self,
        people_xy: np.ndarray,
        people_vel: np.ndarray,
        people_accel: np.ndarray,
        people_turn_rate: np.ndarray,
        visible_mask: np.ndarray,
        robot_xy: np.ndarray,
        robot_yaw: np.ndarray,
        robot_vel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance 1 causal 10 Hz tick. Returns (features [N, 27], valid [N])."""
        p = np.asarray(people_xy, dtype=float).reshape(-1, 2)
        v = np.asarray(people_vel, dtype=float).reshape(-1, 2)
        vis = np.asarray(visible_mask, dtype=bool).reshape(-1)
        r = np.asarray(robot_xy, dtype=float).reshape(-1, 2)
        ryaw = np.asarray(robot_yaw, dtype=float).reshape(-1)
        rv = np.asarray(robot_vel, dtype=float).reshape(-1, 2)
        n, m = len(p), len(r)
        if m == 0:
            raise ValueError("At least one robot pose is required")

        finite_p = np.all(np.isfinite(p), axis=-1)
        safe_p = np.where(finite_p[:, None], p, 0.0)
        rel_all = safe_p[:, None, :] - r[None, :, :]
        dist_all = np.linalg.norm(rel_all, axis=-1)
        seen = vis & finite_p & (dist_all.min(axis=-1) <= self.max_fov_m)

        if self.t_idx == 0 or self.streak is None or len(self.streak) != n:
            self.streak = seen.astype(int)
            self.walk_streak = np.zeros(n, dtype=int)
            self.sustained_speed = np.zeros(n, dtype=float)
            self.stop_dur = np.zeros(n, dtype=float)
            self.stopped_before_8m = np.zeros(n, dtype=float)
            self.robot_8m_age = np.zeros((n, m), dtype=float)
            self.close_dwell = np.zeros(n, dtype=float)
            self.front_dwell = np.zeros(n, dtype=float)
            self.retreat_mem = np.zeros(n, dtype=float)
            self.idx_prev = np.full(n, -1, dtype=int)
            self.v_prev = np.zeros((n, 2), dtype=float)
            self.r_yaw_prev = ryaw.copy()
        else:
            self.streak = np.where(seen, self.streak + 1, 0)
            if self.robot_8m_age.shape[1] != m:
                new_age = np.zeros((n, m), dtype=float)
                k_cp = min(m, self.robot_8m_age.shape[1])
                new_age[:, :k_cp] = self.robot_8m_age[:, :k_cp]
                self.robot_8m_age = new_age

        obs_ok = self.streak >= 2
        v_clean = np.where(seen[:, None] & np.all(np.isfinite(v), axis=-1, keepdims=True), v, 0.0)
        spd = np.linalg.norm(v_clean, axis=-1)

        # Kalman-smoothed latent desired velocity (recovers sis_cf_v2 v* cleanly without 0.1s diff spikes!)
        v_prev = self.v_prev if (self.v_prev is not None and len(self.v_prev) == n) else np.zeros_like(v_clean)
        drive = np.where((self.streak >= 3)[:, None], (v_clean - _DRIVE_DECAY * v_prev) / (1.0 - _DRIVE_DECAY), 0.0)
        drive = np.clip(drive, -2.5, 2.5)
        self.v_prev = np.where(seen[:, None], v_clean, 0.0)

        p_track = np.where(seen[:, None], p, np.nan)
        self.p_hist.append(p_track.copy())
        self.spd_hist.append(spd.copy())

        s_arr = np.stack(list(self.spd_hist), axis=0)
        spd_02 = np.mean(s_arr[-min(2, len(s_arr)) :], axis=0)
        spd_05 = np.mean(s_arr[-min(5, len(s_arr)) :], axis=0)

        # 1.0 s net displacement speed
        net_spd_10 = spd_02.copy()
        h_len = len(self.p_hist)
        if h_len >= 3:
            p_stack = np.stack(list(self.p_hist), axis=0)
            for i in range(n):
                k_back = min(int(self.streak[i]) - 1, min(10, h_len - 1))
                if k_back >= 2:
                    seg = p_stack[-1 - k_back :, i, :]
                    if np.all(np.isfinite(seg)):
                        net_spd_10[i] = float(np.linalg.norm(seg[-1] - seg[0])) / (k_back * 0.1)

        # Anti-ratchet sustained walking speed (requires >= 3 consecutive walking frames)
        walking_now = seen & (spd_02 >= 0.22) & (net_spd_10 >= 0.18)
        self.walk_streak = np.where(walking_now, self.walk_streak + 1, 0)
        target_ref = np.minimum(1.5, np.maximum(spd_02, net_spd_10))
        self.sustained_speed = np.where(
            self.streak <= 1,
            0.0,
            np.where(
                self.walk_streak >= 3,
                np.maximum(self.sustained_speed * 0.985, 0.65 * self.sustained_speed + 0.35 * target_ref),
                self.sustained_speed * np.where(seen, 0.985, 0.92),
            ),
        )

        # Smooth stop duration & soft stop indicator
        is_stopped_soft = _sigmoid((0.12 - spd) / 0.03) * seen
        self.stop_dur = np.where(
            seen & (spd < 0.14),
            np.minimum(self.stop_dur + 0.1, 15.0),
            np.where(seen, np.maximum(self.stop_dur - 0.35, 0.0), 0.0),
        )

        # Robot motion geometry (multi-robot ego + 24B beacons)
        rspeed = np.linalg.norm(rv, axis=-1)
        if self.r_yaw_prev is not None and len(self.r_yaw_prev) == m:
            ryaw_rate = _wrap_angle(ryaw - self.r_yaw_prev) * 10.0
        else:
            ryaw_rate = np.zeros(m, dtype=float)
        self.r_yaw_prev = ryaw.copy()

        e_yaw = np.stack([np.cos(ryaw), np.sin(ryaw)], axis=-1)
        e_vel = rv / np.maximum(rspeed[:, None], 1e-6)
        e_rob = np.where(rspeed[:, None] >= 0.10, e_vel, e_yaw)
        e_rob = e_rob / np.maximum(np.linalg.norm(e_rob, axis=-1, keepdims=True), 1e-6)
        translating = np.clip((rspeed - 0.03) / 0.12, 0.0, 1.0)
        spin_suppress = np.exp(-0.75 * np.abs(ryaw_rate) / (rspeed + 0.14))

        front_pt = r + (0.90 + 0.95 * rspeed)[:, None] * e_rob
        rel = safe_p[:, None, :] - r[None, :, :]
        dist_pr = np.linalg.norm(rel, axis=-1)
        rel_front = front_pt[None, :, :] - safe_p[:, None, :]
        dist_front = np.linalg.norm(rel_front, axis=-1)

        er_x, er_y = e_rob[None, :, 0], e_rob[None, :, 1]
        long_r = rel[..., 0] * er_x + rel[..., 1] * er_y
        lat_r = -rel[..., 0] * er_y + rel[..., 1] * er_x
        sig_long = _sigmoid((long_r - 0.25) / 0.25) * _sigmoid(-(long_r - 3.2) / 0.45)
        front_cone_all = translating[None, :] * spin_suppress[None, :] * sig_long * np.exp(-0.5 * (lat_r / 0.90) ** 2)

        idx = (dist_pr - 0.8 * front_cone_all).argmin(axis=-1)
        jn = np.arange(n)
        d_near = dist_pr[jn, idx]
        rel_near = rel[jn, idx]
        u_rp = rel_near / np.maximum(d_near[:, None], 1e-6)
        df_near = dist_front[jn, idx]
        uf_near = rel_front[jn, idx] / np.maximum(df_near[:, None], 1e-6)
        rv_near = rv[idx]
        lat_near = np.abs(lat_r[jn, idx])
        fcone_near = front_cone_all[jn, idx]
        trans_near = translating[idx]
        spin_near = spin_suppress[idx]

        # Pre-existing ordinary stop gate (100% population-invariant)
        in_8m = (dist_pr <= 8.5) & seen[:, None]
        any_in_8m_prev = self.robot_8m_age.max(axis=-1) > 0.0
        any_in_8m_now = in_8m.any(axis=-1)
        newly_entered_8m = any_in_8m_now & (~any_in_8m_prev)
        self.stopped_before_8m = np.where(
            ~seen,
            0.0,
            np.where(
                spd >= 0.25,
                0.0,
                np.where(
                    newly_entered_8m,
                    (self.stop_dur >= 0.6).astype(float),
                    np.where(
                        (self.streak <= 2) & (spd < 0.10) & (self.sustained_speed < 0.15),
                        1.0,
                        self.stopped_before_8m,
                    ),
                ),
            ),
        )
        self.robot_8m_age = np.where(
            in_8m,
            np.minimum(self.robot_8m_age + 0.1, 25.0),
            np.maximum(self.robot_8m_age - 0.2, 0.0),
        )
        age_near = self.robot_8m_age[jn, idx]
        novel_robot = (age_near > 0.0) * np.exp(-np.maximum(age_near - 0.8, 0.0) / 2.2)

        v_rad = (v_clean * u_rp).sum(axis=-1)
        drive_rad = (drive * u_rp).sum(axis=-1)
        drive_mag = np.linalg.norm(drive, axis=-1)
        dv_rel = v_clean - rv_near
        closing = -(rel_near * dv_rel).sum(axis=-1) / np.maximum(d_near, 0.15)
        self.close_hist.append(closing.copy())
        prior_closing = np.max(np.stack(list(self.close_hist), axis=0), axis=0)

        v_to_front = (v_clean * uf_near).sum(axis=-1) * trans_near * spin_near
        cos_align_front = (v_to_front / np.maximum(spd, 0.10)) * (spd >= 0.10)

        min_path_d = np.minimum.reduce([
            np.linalg.norm(rel - rv[None, :, :] * (h * 0.1), axis=-1).min(axis=-1)
            for h in range(11)
        ])
        second_prox = (
            np.exp(-np.minimum(np.sort(dist_pr, axis=-1)[:, 1] ** 2, 200.0) / 12.0)
            if m >= 2
            else np.zeros(n, dtype=float)
        )

        # Temporal dwell & standoff memories (exact proven v2/v3 standoff retention!)
        same_rob = idx == self.idx_prev
        fleeing_front = v_rad > 0.28
        self.front_dwell = np.where(
            obs_ok & same_rob & (fcone_near > 0.12) & (~fleeing_front),
            np.minimum(self.front_dwell + 0.1 * fcone_near, 8.0),
            self.front_dwell * 0.40,
        )
        self.close_dwell = np.where(
            obs_ok & (d_near < 3.5),
            np.minimum(self.close_dwell + 0.1, 15.0),
            np.maximum(self.close_dwell - 0.2, 0.0),
        )
        v_tang = np.sqrt(np.maximum(0.0, spd * spd - v_rad * v_rad))
        charging_retreat = obs_ok & (v_rad > 0.10) & (d_near < 5.5) & (v_tang < 0.55)
        holding_standoff = obs_ok & (d_near < 5.5) & (v_rad > -0.25) & (v_tang < 0.35)
        self.retreat_mem = np.where(
            charging_retreat,
            np.minimum(self.retreat_mem + 0.35 * np.maximum(v_rad, 0.10) + 0.08, 8.0),
            np.where(holding_standoff, self.retreat_mem * 0.996, self.retreat_mem * 0.65),
        )

        drop_abs = np.clip(self.sustained_speed - spd, 0.0, 2.0)
        drop_rel = drop_abs / np.maximum(self.sustained_speed, 0.35)
        fresh_brake_gate = 1.0 - self.stopped_before_8m

        feats = np.column_stack([
            spd,
            spd_02,
            spd_05,
            net_spd_10,
            self.sustained_speed,
            drop_abs,
            drop_rel,
            np.log1p(self.stop_dur),
            is_stopped_soft,
            self.stopped_before_8m,
            np.clip(d_near, 0.0, 12.0),
            np.exp(-np.minimum((d_near / 2.2) ** 2, 100.0)),
            np.clip(min_path_d, 0.0, 12.0),
            np.clip(v_rad, -2.0, 2.0),
            np.clip(closing, -2.5, 2.5),
            drop_rel * np.clip(prior_closing, 0.0, 2.0) * fresh_brake_gate,
            drop_rel * novel_robot * fresh_brake_gate,
            np.log1p(age_near),
            np.log1p(self.close_dwell),
            np.clip(df_near, 0.0, 12.0),
            np.clip(cos_align_front, -1.0, 1.0),
            np.clip(lat_near, 0.0, 10.0),
            np.log1p(self.front_dwell),
            second_prox,
            np.log1p(self.retreat_mem),
            np.clip(drive_rad, -2.5, 2.5),
            np.log1p(12.0 * np.clip(drive_mag, 0.0, 2.5)),
        ])

        self.idx_prev = idx.copy()
        self.t_idx += 1
        return np.where(seen[:, None], np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0), 0.0), obs_ok


def build_causal_windows(x_seq: np.ndarray, valid_seq: np.ndarray) -> np.ndarray:
    """Assemble causal lag-tap feature tensors (T, N, len(V4_LAGS), F) truncating at gaps."""
    t_len, n_p = valid_seq.shape
    age = np.zeros(n_p, dtype=int)
    last_start = np.empty((t_len, n_p), dtype=int)
    for t in range(t_len):
        age = np.where(valid_seq[t], age + 1, 0)
        last_start[t] = t - np.maximum(0, age - 1)
    lags = np.asarray(V4_LAGS, dtype=int)
    idx = np.maximum(np.arange(t_len)[:, None, None] - lags[None, None, :], last_start[:, :, None])
    return x_seq[idx, np.arange(n_p)[None, :, None]]


def predict_v4_logits(weights: dict, x_win: np.ndarray) -> np.ndarray:
    """Pure NumPy ensemble inference for 3-member temporal residual tanh MLP."""
    if weights["enc"].ndim == 3:
        keys = ("enc", "enc_b", "hidden", "hidden_b", "out", "out_b", "skip")
        n_m = len(weights["enc"])
        total = None
        for i in range(n_m):
            m = {"mean": weights["mean"], "std": weights["std"], **{k: weights[k][i] for k in keys}}
            lg = predict_v4_logits(m, x_win)
            total = lg if total is None else (total + lg)
        return total / float(n_m)
    z = np.clip((x_win - weights["mean"]) / weights["std"], -8.0, 8.0)
    h = np.tanh(z @ weights["enc"] + weights["enc_b"])
    joined = h.reshape(*h.shape[:-2], -1)
    h2 = np.tanh(joined @ weights["hidden"] + weights["hidden_b"])
    return h2 @ weights["out"] + weights["out_b"] + h[..., 0, :] @ weights["skip"]


def calibrated_readout(p: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(np.log(np.maximum(p, 1e-30)) / float(temperature), axis=-1)


class OnlineSensorFiveModeV4:
    """Streaming dynamic-track-ID wrapper for `sensor_mode_v4` over `AdaptiveKalmanTracker` outputs."""

    corrected = False
    DEFAULT_MODEL_PATH = (
        Path(__file__).resolve().parents[4] / "models/baseline/sensor_mode_v4.npz"
    )

    def __init__(self, weights: dict, readout_temperature: float = 1.0):
        self.w = dict(weights)
        self.readout_temperature = float(readout_temperature)
        self.reset()

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> "OnlineSensorFiveModeV4":
        p = cls.DEFAULT_MODEL_PATH if path is None else Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"v4 model weights not found: {p}")
        with np.load(p) as data:
            w = {k: data[k] for k in data.files}
        rt = float(w.get("readout_temperature", 1.0))
        return cls(w, readout_temperature=rt)

    def reset(self) -> None:
        self._stamp = None
        self._times = {}
        self._prev_names = ()
        self._feat_hist: dict[int, deque[np.ndarray]] = {}
        self._age: dict[int, int] = {}
        self._belief: dict[int, np.ndarray] = {}
        self._p_hist: dict[int, deque[np.ndarray]] = {}
        self._spd_hist: dict[int, deque[float]] = {}
        self._close_hist: dict[int, deque[float]] = {}
        self._v_prev: dict[int, np.ndarray] = {}
        self._streak: dict[int, int] = {}
        self._walk_streak: dict[int, int] = {}
        self._sustained_speed: dict[int, float] = {}
        self._stop_dur: dict[int, float] = {}
        self._stopped_before_8m: dict[int, float] = {}
        self._robot_8m_age: dict[int, dict[int, float]] = {}
        self._close_dwell: dict[int, float] = {}
        self._front_dwell: dict[int, float] = {}
        self._retreat_mem: dict[int, float] = {}
        self._idx_prev: dict[int, int] = {}
        self._r_yaw_prev: np.ndarray | None = None

    def _drop_track(self, tid: int) -> None:
        for d in (
            self._times, self._feat_hist, self._age, self._belief, self._p_hist, self._spd_hist,
            self._close_hist, self._v_prev, self._streak, self._walk_streak,
            self._sustained_speed, self._stop_dur, self._stopped_before_8m,
            self._robot_8m_age, self._close_dwell, self._front_dwell,
            self._retreat_mem, self._idx_prev,
        ):
            d.pop(tid, None)

    def _ensure_track(self, tid: int) -> None:
        if tid in self._belief:
            return
        self._times[tid] = deque(maxlen=64)
        self._feat_hist[tid] = deque(maxlen=64 if self.corrected else max(V4_LAGS)+1)
        self._age[tid] = 0
        self._belief[tid] = np.asarray(self.w["init"], dtype=float).copy()
        self._p_hist[tid] = deque(maxlen=12)
        self._spd_hist[tid] = deque(maxlen=7)
        self._close_hist[tid] = deque(maxlen=9)
        self._v_prev[tid] = np.zeros(2, dtype=float)
        self._streak[tid] = 0
        self._walk_streak[tid] = 0
        self._sustained_speed[tid] = 0.0
        self._stop_dur[tid] = 0.0
        self._stopped_before_8m[tid] = 0.0
        self._robot_8m_age[tid] = {}
        self._close_dwell[tid] = 0.0
        self._front_dwell[tid] = 0.0
        self._retreat_mem[tid] = 0.0
        self._idx_prev[tid] = -1

    def update(
        self,
        stamp_s: float,
        tracks: dict,
        robot_xy: np.ndarray,
        robot_yaw: np.ndarray,
        robot_vel: np.ndarray,
        robot_ids=None,
    ) -> dict[int, list[float]]:
        """Update posteriors for all currently active tracks (handles dynamic IDs + full M-robot context)."""
        if self.corrected and self._stamp is not None and (stamp_s < self._stamp or stamp_s-self._stamp>1.2):
            self.reset()
        dt = .1 if not self.corrected or self._stamp is None else max(.001, stamp_s-self._stamp)
        self._stamp = stamp_s
        step = dt/.1
        transition = self.w["transition"]
        if self.corrected and abs(step-1)>1e-4:
            nsteps = int(step)
            transition = np.linalg.matrix_power(transition,nsteps) @ ((1-step+nsteps)*np.eye(5)+(step-nsteps)*transition)
        names = tuple(range(len(robot_xy))) if robot_ids is None else tuple(robot_ids)
        active_ids = sorted(tracks.keys())
        for old_id in list(self._belief.keys()):
            if old_id not in tracks:
                self._drop_track(old_id)
        if not active_ids or len(robot_xy) == 0:
            return {}

        for tid in active_ids:
            self._ensure_track(tid)

        r = np.asarray(robot_xy, dtype=float).reshape(-1, 2)
        ryaw = np.asarray(robot_yaw, dtype=float).reshape(-1)
        rv = np.asarray(robot_vel, dtype=float).reshape(-1, 2)
        n, m = len(active_ids), len(r)

        rspeed = np.linalg.norm(rv, axis=-1)
        if self._r_yaw_prev is not None and len(self._r_yaw_prev) == m and (not self.corrected or names==self._prev_names):
            ryaw_rate = _wrap_angle(ryaw - self._r_yaw_prev) / dt
        else:
            ryaw_rate = np.zeros(m, dtype=float)
        self._prev_names = names
        self._r_yaw_prev = ryaw.copy()
        unknown = ~np.isfinite(ryaw)
        ryaw_rate = np.nan_to_num(ryaw_rate)
        ryaw = np.nan_to_num(ryaw)

        e_yaw = np.stack([np.cos(ryaw), np.sin(ryaw)], axis=-1)
        if self.corrected: e_yaw[unknown]=0.
        e_vel = rv / np.maximum(rspeed[:, None], 1e-6)
        e_rob = np.where(rspeed[:, None] >= 0.10, e_vel, e_yaw)
        e_rob = e_rob / np.maximum(np.linalg.norm(e_rob, axis=-1, keepdims=True), 1e-6)
        translating = np.clip((rspeed - 0.03) / 0.12, 0.0, 1.0)
        spin_suppress = np.exp(-0.75 * np.abs(ryaw_rate) / (rspeed + 0.14))
        front_pt = r + (0.90 + 0.95 * rspeed)[:, None] * e_rob

        p = np.asarray([tracks[tid].xy for tid in active_ids], dtype=float)
        v = np.asarray([tracks[tid].vel for tid in active_ids], dtype=float)
        seen = np.asarray([bool(tracks[tid].coast_frames <= 3) for tid in active_ids], dtype=bool)
        spd = np.linalg.norm(v, axis=-1)

        rel = p[:, None, :] - r[None, :, :]
        dist_pr = np.linalg.norm(rel, axis=-1)
        rel_front = front_pt[None, :, :] - p[:, None, :]
        dist_front = np.linalg.norm(rel_front, axis=-1)

        er_x, er_y = e_rob[None, :, 0], e_rob[None, :, 1]
        long_r = rel[..., 0] * er_x + rel[..., 1] * er_y
        lat_r = -rel[..., 0] * er_y + rel[..., 1] * er_x
        sig_long = _sigmoid((long_r - 0.25) / 0.25) * _sigmoid(-(long_r - 3.2) / 0.45)
        front_cone_all = translating[None, :] * spin_suppress[None, :] * sig_long * np.exp(-0.5 * (lat_r / 0.90) ** 2)

        idx_near = (dist_pr - 0.8 * front_cone_all).argmin(axis=-1)
        jn = np.arange(n)
        d_near = dist_pr[jn, idx_near]
        rel_near = rel[jn, idx_near]
        u_rp = rel_near / np.maximum(d_near[:, None], 1e-6)
        v_rad = (v * u_rp).sum(axis=-1)
        closing = -(rel_near * (v - rv[idx_near])).sum(axis=-1) / np.maximum(d_near, 0.15)
        min_path_d = np.minimum.reduce([
            np.linalg.norm(rel - rv[None, :, :] * (h * 0.1), axis=-1).min(axis=-1)
            for h in range(11)
        ])
        second_prox = (
            np.exp(-np.minimum(np.sort(dist_pr, axis=-1)[:, 1] ** 2, 200.0) / 12.0)
            if m >= 2
            else np.zeros(n, dtype=float)
        )

        windows = []
        valid_ids = []
        outputs: dict[int, list[float]] = {}
        lags = np.asarray(V4_LAGS, dtype=int)

        for k_i, tid in enumerate(active_ids):
            is_seen = bool(seen[k_i])
            if self.corrected and not tracks[tid].measured_this_tick:
                self._belief[tid] = self._belief[tid] @ transition
                self._streak[tid] = 0
                self._walk_streak[tid] = 0
                self._stop_dur[tid] = 0.
                self._sustained_speed[tid] *= .92**step
                continue
            times = self._times[tid]
            times.append(stamp_s)
            self._streak[tid] = (self._streak[tid] + 1) if is_seen else 0
            st = self._streak[tid]
            obs_ok = st >= 2

            v_cur = v[k_i] if is_seen else np.zeros(2, dtype=float)
            if st >= 3:
                drv = np.clip((v_cur - _DRIVE_DECAY * self._v_prev[tid]) / (1.0 - _DRIVE_DECAY), -2.5, 2.5)
            else:
                drv = np.zeros(2, dtype=float)
            self._v_prev[tid] = v_cur.copy()

            self._p_hist[tid].append(p[k_i].copy() if is_seen else np.full(2, np.nan))
            self._spd_hist[tid].append(float(spd[k_i]) if is_seen else 0.0)
            self._close_hist[tid].append(float(closing[k_i]))

            sh = list(self._spd_hist[tid])
            spd_02 = float(np.mean(sh[-min(2, len(sh)) :]))
            spd_05 = float(np.mean(sh[-min(5, len(sh)) :]))

            if self.corrected:
                recent = np.asarray(list(times)[-len(sh):])
                spd_02 = float(np.mean(np.asarray(sh)[recent > stamp_s-.2+1e-5]))
                spd_05 = float(np.mean(np.asarray(sh)[recent > stamp_s-.5+1e-5]))
            net_spd_10 = spd_02
            ph = list(self._p_hist[tid])
            kb = min(st - 1, min(10, len(ph) - 1))
            if kb >= 2:
                seg = np.asarray(ph[-1 - kb :], dtype=float)
                if np.all(np.isfinite(seg)):
                    net_spd_10 = float(np.linalg.norm(seg[-1] - seg[0])) / (max(.001,times[-1]-times[-1-kb]) if self.corrected else kb*.1)

            if is_seen and spd_02 >= 0.22 and net_spd_10 >= 0.18:
                self._walk_streak[tid] += 1
            else:
                self._walk_streak[tid] = 0

            if st <= 1 and not self.corrected:
                self._sustained_speed[tid] = 0.0
            elif self._walk_streak[tid] >= 3:
                t_ref = min(1.5, max(spd_02, net_spd_10))
                self._sustained_speed[tid] = max(
                    self._sustained_speed[tid] * 0.985**step,
                    0.65 * self._sustained_speed[tid] + 0.35 * t_ref,
                )
            else:
                self._sustained_speed[tid] *= (0.985 if is_seen else 0.92)**step

            if is_seen and spd[k_i] < 0.14:
                self._stop_dur[tid] = min(self._stop_dur[tid] + dt, 15.0)
            elif is_seen:
                self._stop_dur[tid] = max(self._stop_dur[tid] - 0.35*step, 0.0)
            else:
                self._stop_dur[tid] = 0.0

            ages = self._robot_8m_age[tid]
            if self.corrected:
                for missing in set(ages).difference(names):
                    ages[missing] = max(0., ages[missing]-2*dt)
            any_prev = any(val > 0.0 for val in ages.values())
            any_now = False
            for rj in range(m):
                key = names[rj]
                in8 = is_seen and (dist_pr[k_i, rj] <= (8. if self.corrected else 8.5))
                if in8:
                    any_now = True
                    ages[key] = min(ages.get(key, 0.0) + dt, 25.0)
                else:
                    ages[key] = max(ages.get(key, 0.0) - 0.2*step, 0.0)

            if not is_seen:
                self._stopped_before_8m[tid] = 0.0
            elif spd[k_i] >= 0.25:
                self._stopped_before_8m[tid] = 0.0
            elif any_now and not any_prev:
                self._stopped_before_8m[tid] = 1.0 if self._stop_dur[tid] >= 0.6 else 0.0
            elif not self.corrected and st <= 2 and spd[k_i] < 0.10 and self._sustained_speed[tid] < 0.15:
                self._stopped_before_8m[tid] = 1.0

            rob_i = int(idx_near[k_i])
            age_n = ages.get(names[rob_i], 0.0)
            novel_r = (1.0 if age_n > 0.0 else 0.0) * math.exp(-max(age_n - 0.8, 0.0) / 2.2)

            fcone_n = float(front_cone_all[k_i, rob_i])
            if obs_ok and (names[rob_i] == self._idx_prev[tid]) and fcone_n > 0.12 and not (v_rad[k_i] > 0.28):
                self._front_dwell[tid] = min(self._front_dwell[tid] + dt * fcone_n, 8.0)
            else:
                self._front_dwell[tid] *= 0.40**step

            if obs_ok and d_near[k_i] < 3.5:
                self._close_dwell[tid] = min(self._close_dwell[tid] + dt, 15.0)
            else:
                self._close_dwell[tid] = max(self._close_dwell[tid] - 0.2*step, 0.0)

            v_tang = math.sqrt(max(0.0, float(spd[k_i] ** 2 - v_rad[k_i] ** 2)))
            if obs_ok and v_rad[k_i] > 0.10 and d_near[k_i] < 5.5 and v_tang < 0.55:
                self._retreat_mem[tid] = min(self._retreat_mem[tid] + step*(0.35 * max(float(v_rad[k_i]), 0.10) + 0.08), 8.0)
            elif obs_ok and d_near[k_i] < 5.5 and v_rad[k_i] > -0.25 and v_tang < 0.35:
                self._retreat_mem[tid] *= 0.996**step
            else:
                self._retreat_mem[tid] *= 0.65**step

            drop_abs = max(0.0, min(2.0, self._sustained_speed[tid] - float(spd[k_i])))
            drop_rel = drop_abs / max(self._sustained_speed[tid], 0.35)
            fresh_gate = 1.0 - self._stopped_before_8m[tid]
            prior_cl = max(self._close_hist[tid])
            uf_n = rel_front[k_i, rob_i] / max(float(dist_front[k_i, rob_i]), 1e-6)
            v_to_f = float(np.dot(v[k_i], uf_n) * translating[rob_i] * spin_suppress[rob_i])
            cos_f = (v_to_f / max(float(spd[k_i]), 0.10)) if spd[k_i] >= 0.10 else 0.0
            drv_rad = float(np.dot(drv, u_rp[k_i]))
            drv_mag = float(np.linalg.norm(drv))

            fv = np.array([
                spd[k_i],
                spd_02,
                spd_05,
                net_spd_10,
                self._sustained_speed[tid],
                drop_abs,
                drop_rel,
                math.log1p(self._stop_dur[tid]),
                float(_sigmoid(np.array((0.12 - spd[k_i]) / 0.03))) if is_seen else 0.0,
                self._stopped_before_8m[tid],
                min(12.0, d_near[k_i]),
                math.exp(-min((d_near[k_i] / 2.2) ** 2, 100.0)),
                min(12.0, min_path_d[k_i]),
                float(np.clip(v_rad[k_i], -2.0, 2.0)),
                float(np.clip(closing[k_i], -2.5, 2.5)),
                drop_rel * float(np.clip(prior_cl, 0.0, 2.0)) * fresh_gate,
                drop_rel * novel_r * fresh_gate,
                math.log1p(age_n),
                math.log1p(self._close_dwell[tid]),
                min(12.0, dist_front[k_i, rob_i]),
                float(np.clip(cos_f, -1.0, 1.0)),
                min(10.0, abs(lat_r[k_i, rob_i])),
                math.log1p(self._front_dwell[tid]),
                second_prox[k_i],
                math.log1p(self._retreat_mem[tid]),
                float(np.clip(drv_rad, -2.5, 2.5)),
                math.log1p(12.0 * min(2.5, drv_mag)),
            ], dtype=float)
            fv = np.nan_to_num(fv, nan=0.0, posinf=0.0, neginf=0.0) if is_seen else np.zeros(N_V4_FEATURES, dtype=float)

            self._idx_prev[tid] = names[rob_i]
            self._feat_hist[tid].append(fv)
            self._age[tid] = (self._age[tid] + 1) if obs_ok else 0

            if obs_ok:
                h_arr = np.stack(list(self._feat_hist[tid]), axis=0)
                idx_t = len(h_arr) - 1 - np.minimum(max(self._age[tid] - 1, 0), lags)
                if self.corrected:
                    idx_t = np.maximum(0,np.searchsorted(list(times),stamp_s-.1*lags+1e-6,side="right")-1)
                windows.append(h_arr[idx_t])
                valid_ids.append(tid)
            else:
                pred = self._belief[tid] @ transition
                self._belief[tid] = pred

        if valid_ids:
            w_batch = np.stack(windows, axis=0)  # (K, 5, 27)
            logits = predict_v4_logits(self.w, w_batch) / float(self.w["temperature"])
            strength = float(self.w["strength"])
            trans = transition
            for j, tid in enumerate(valid_ids):
                pred = self._belief[tid] @ trans
                post = softmax(logits[j] + strength * np.log(np.maximum(pred, 1e-15)))
                self._belief[tid] = post
                ro = calibrated_readout(post, self.readout_temperature)
                outputs[tid] = ro.tolist()
        return outputs
