"""External marginal calibration, used without touching the frozen action kernel."""
import json
import numpy as np

from .encounter import MODEL


def quality_cell(speed, q, measured):
    return int(np.searchsorted([.16, .52], speed, side='right'))*4 + 2*int(not measured) + int(max(q)>=.8)


def adjust(pos_std):
    return 1.65*np.maximum(0., np.asarray(pos_std)-.06)


class QualityBand:
    def __init__(self, point, model=MODEL):
        self.point = point
        self.table = np.array(json.loads((model/'bands.json').read_text())['p90_m'])
        if self.table.shape != (12, 20) or not np.isfinite(self.table).all() or self.table.min() <= 0:
            raise ValueError('invalid observation error quantiles')

    def predict_tracks(self, confirmed_tracks, mode_probs, robot_xy, robot_yaw, robot_vel, *, ego_cmd_vw=None):
        if any(i not in mode_probs for i in confirmed_tracks):
            raise ValueError('missing mode posterior')
        data = self.point.predict_tracks(confirmed_tracks, mode_probs, robot_xy, robot_yaw, robot_vel,
                                         ego_cmd_vw=ego_cmd_vw)
        for i, fc in data.items():
            tr = confirmed_tracks[i]
            cell = quality_cell(tr.speed, mode_probs[i], tr.measured_this_tick)
            fc['r90'] = np.hypot(self.table[cell], adjust(tr.pos_std)).round(4).tolist()
        return data
