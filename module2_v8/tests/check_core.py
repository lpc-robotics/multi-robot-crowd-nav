"""Offline smoke test. No ROS graph, simulator, training data or labels required."""
from pathlib import Path

import numpy as np

from arena_human_model.io import ROOT
from arena_human_model.module_ii.encounter import EncounterEstimator
from arena_human_model.module_ii.online_sde import BatchSDE
from arena_human_model.module_ii.quality_band import QualityBand
from arena_module2_perception.continuity import ContinuityTracker
from arena_module2_perception.lidar3d_detector import Detection
from arena_module2_perception.peer_beacon import PeerBeacon
from arena_module2_validation.encounter_risk import review
from arena_module2_validation.field import occupancy
from arena_module2_validation.guard import BOX


def main():
    assert ROOT == Path(__file__).resolve().parents[1]
    tracker = ContinuityTracker.load()
    estimator = EncounterEstimator()
    engine = BatchSDE()
    band = QualityBand(engine)
    robots = (np.array([[1., 2.], [5., 1.]]), np.array([.1, np.nan]),
              np.array([[.1, .01], [0., 0.]]))
    for i in range(25):
        t = i * .1
        observed = not 14 <= i < 18
        det = Detection((4. + .02*i, 2.), .06, 3., 1.3, .2, 35, .25)
        tracks = tracker.update(t, {'lidar3d': [det] if observed else []})
        confirmed = {k: tr for k, tr in tracks.items() if tr.confirmed}
        q = estimator.update(t, confirmed, *robots, ['robot_1', 'robot_2'])
        if i < 3:
            continue
        assert len(confirmed) == 1 and set(confirmed) == set(q)
        k, tr = next(iter(confirmed.items()))
        assert tr.measured_this_tick == observed and np.min(q[k]) >= 0
        if not observed:
            assert estimator.provenance[k] == 'propagated'
        np.testing.assert_allclose(np.sum(q[k]), 1.)
        fc = band.predict_tracks(confirmed, q, *robots)[k]
        assert np.shape(fc['mean_xy']) == np.shape(fc['mean_vel']) == (20, 2)
        assert len(fc['r90']) == 20 and np.min(np.diff(fc['r90'])) >= 0
    controls = [[.46, 0.], [.44, .45], [.46, 0.]]
    p, v = engine.predict_batch_actions([tr.xy], [tr.vel], [tr.turn_rate], *robots,
                                        actions=controls, particles=8)
    assert p.shape == v.shape == (3, 5, 1, 8, 20, 2)
    for a in (p, v):
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a[0], a[2])
    assert occupancy(p, np.asarray([q[k]]), BOX).shape == (3, 20, 5)
    packet = PeerBeacon('robot_2', 655.34, 5., 1., 0.).pack_24b(2)
    beacon = PeerBeacon.unpack(packet, 655.38, 'robot_2')
    assert len(packet) == 24 and np.isnan(beacon.yaw)
    assert review({'tracks': []}) == {'status': 'unavailable'}
    print('PASS v8 tracker, posterior, dropout, intervals, CRN particles, field, beacon and empty state')


if __name__ == '__main__':
    main()
