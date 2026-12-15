"""Exercise the packaged ROS message and observer pipeline without initializing DDS."""
from time import perf_counter

import numpy as np
from rclpy.serialization import deserialize_message, serialize_message

from arena_human_model.io import ROOT
from arena_module2_perception import peer_beacon_node, v8_display, v8_node
from arena_module2_perception.lidar3d_detector import Detection
from arena_module2_perception.online_observer_node import RobotPerceptionPipeline
from arena_module2_perception.peer_beacon import PeerBeacon
from arena_module2_perception.static_map_filter import StaticMapFilter
from arena_module2_validation.encounter_risk import review


def main():
    wire = peer_beacon_node.Wire
    raw = PeerBeacon('robot_1', 1., 2., 3., 0.).pack_24b(1)
    cdr = serialize_message(wire(payload=list(raw)))
    assert len(cdr) == 28 and bytes(deserialize_message(cdr, wire).payload) == raw
    grid = StaticMapFilter.from_map_yaml(ROOT.parent/'config/maps/map.yaml', inflate_m=.28)
    pipe = RobotPerceptionPipeline('robot_1', [], grid, classifier_mode='v5', enable_sde=True)
    try:
        v8_node.configure(pipe)
        for i in range(12):
            t = i * .1
            det = Detection((4.+.02*i, 2.), .06, 3., 1.3, .2, 35, .25)
            tracks = pipe.tracker.update(t, {'lidar3d': [det]})
            row = pipe._finalize_step(t, (t, 1., 2., .1, .1, .01), np.array([[1., 2.]]),
                                      np.array([.1]), np.array([[.1, .01]]), {}, tracks,
                                      n_raw_pts=35, n_fg_pts=35, n_dets=1, sync_dt_ms=0.,
                                      t0=perf_counter())
            assert row['estimator'] == 'v8' and row['review'] == review(row)
        assert row['n_tracks'] == 1 and row['review']['status'] == 'observed'
        assert len(row['tracks'][0]['forecast_xy']) == 20
        for name in ('entry', 'blocked'):
            assert not row['review'][name] or row['review'][name+'_review']
        print('PASS ROS message (24 B, 28 B CDR), pipeline, 20-step output and review')
    finally:
        pipe.close()


if __name__ == '__main__':
    main()
