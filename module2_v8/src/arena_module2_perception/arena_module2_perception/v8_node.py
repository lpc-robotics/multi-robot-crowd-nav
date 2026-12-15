"""Helios-only ROS entry for the v8 tracker, posterior and independent review."""
import argparse
import json
from time import perf_counter

import rclpy
from arena_human_model.module_ii.encounter import EncounterEstimator
from arena_human_model.module_ii.quality_band import QualityBand
from arena_human_model.module_ii.sensor_mode_v5 import Velocity
from arena_module2_validation.encounter_risk import load, review

from .continuity import ContinuityTracker
from .online_observer_node import Module2OnlineObserverNode


def configure(pipe):
    pipe.velocity = Velocity('kf')
    pipe.tracker = ContinuityTracker.load()
    pipe.v4_est = EncounterEstimator()
    pipe.sde_runner = QualityBand(pipe.sde_runner)
    models = load()
    finish = pipe._finalize_step

    def with_review(*args, **kwargs):
        # The immutable base method normally serializes before returning.
        # Defer only that write, so the recorded and transmitted rows agree.
        log = pipe.log_fp
        try:
            pipe.log_fp = None
            row = finish(*args, **kwargs)
        finally:
            pipe.log_fp = log
        start = perf_counter()
        row['estimator'] = 'v8'
        for tr in row['tracks']:
            tr['restored_id'] = tr['id'] in pipe.tracker.returned
        row['suppressed_coasts'] = len(pipe.tracker.suppressed)
        row['review'] = review(row, models=models)
        row['review_ms'] = round((perf_counter()-start)*1000., 4)
        row['processing_ms'] = round((perf_counter()-kwargs['t0'])*1000., 2)
        row['wall_monotonic_s'] = perf_counter()
        if log is not None:
            log.write(json.dumps(row, allow_nan=False)+'\n')
        return row

    pipe._finalize_step = with_review


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--robots', required=True)
    parser.add_argument('--map-yaml', required=True)
    parser.add_argument('--mount-z', type=float, default=.3485)
    parser.add_argument('--sensor-mode', choices=['lidar3d'], required=True)
    parser.add_argument('--classifier', choices=['v8'], required=True)
    parser.add_argument('--enable-sde', action='store_true', required=True)
    parser.set_defaults(points_topic_template='/{robot}/lidar/points', map_inflate=.28,
        upper_fov_deg=15., v4_model=None, sde_model=None, log_dir='', viz_points_stride=2)
    args, ros = parser.parse_known_args()
    if not abs(args.mount_z-.3485) < 1.e-6:
        raise ValueError('invalid mount height')
    args.classifier = 'v5'  # select the shared improved acquisition path
    rclpy.init(args=ros)
    node = Module2OnlineObserverNode(args)
    try:
        for pipe in node.pipelines.values():
            configure(pipe)
        node.get_logger().info('v8 ready: Helios only, frozen SDE, marginal bands, advisory corridor scores')
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close_all()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__': main()
