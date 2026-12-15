"""Standalone firewall-clean ROS 2 Module I/II online perception, tracking, 5-mode & SDE node.

Strict Perception Firewall (TRO V2.1 Module I):
  - Subscribes ONLY to onboard sensor & localization topics:
      /{robot}/lidar/points (PointCloud2, RoboSense Helios-32 / rsLiDAR_sdk compatible)
      /{robot}/lidar        (LaserScan, Tier-0 2D fallback)
      /{robot}/odom         (ego pose)
      /{peer}/module2/beacon (24B low-bandwidth teammate pose/vel)
      /{robot}/cmd_vel_nav & /{robot}/cmd_vel_external (ego control plan for AG-R1)
      /map                  (known static occupancy grid)
  - NEVER subscribes to /multirobot/hunav/actual_people or /multirobot/hunav/psychology.
"""
from __future__ import annotations

import argparse
from arena_multi_hunav_msgs.msg import PeerBeacon as Wire
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import Header, String

from .lidar2d_detector import Lidar2DPedestrianDetector
from .lidar3d_detector import (
    Detection,
    Lidar3DPedestrianDetector,
    parse_pointcloud2_xyz,
    transform_sensor_to_map,
)
from .peer_beacon import PeerBeacon, PoseBuffer, wrap_angle
from .static_map_filter import StaticMapFilter
from .tracker import AdaptiveKalmanTracker, TrackState

MODES_5 = ("Pass", "Surprised", "Curious", "Scared", "Threatening")


def _stamp_s(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _make_pointcloud2(stamp_msg, frame_id: str, xyz: np.ndarray) -> PointCloud2:
    pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    msg = PointCloud2()
    msg.header = Header(stamp=stamp_msg, frame_id=frame_id)
    msg.height = 1
    msg.width = int(len(pts))
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg


class RobotPerceptionPipeline:
    """Per-robot stateful perception + tracking + mode estimation + SDE rollout pipeline."""

    def __init__(
        self,
        robot: str,
        peers: list[str],
        map_filter: StaticMapFilter,
        *,
        sensor_mode: str = "lidar3d",
        mount_z: float = 0.3485,
        upper_fov_deg: float = 15.0,
        classifier_mode: str = "none",
        enable_sde: bool = False,
        v4_model_path: str | None = None,
        sde_model_path: str | None = None,
        log_path: Path | None = None,
    ):
        self.robot = robot
        self.peers = list(peers)
        self.sensor_mode = sensor_mode
        self.map_filter = map_filter
        self.det3d = Lidar3DPedestrianDetector(
            map_filter,
            mount_xyz=(0.0, 0.0, mount_z),
            upper_fov_deg=upper_fov_deg,
        )
        self.det2d = Lidar2DPedestrianDetector(map_filter)
        self.improved=classifier_mode in ('v5','engineering')
        self.tracker = AdaptiveKalmanTracker(max_coast_s=1.8,gate_grow_per_s=.7) if self.improved else AdaptiveKalmanTracker()
        from arena_human_model.module_ii.sensor_mode_v5 import Velocity
        self.velocity=Velocity()
        self.odom_buf = PoseBuffer(maxlen=300)
        self.peer_bufs: dict[str, PoseBuffer] = {p: PoseBuffer(maxlen=100) for p in peers}
        self.heading_cache = {}
        self.last_cmd: tuple[float, float, float] = (-1.0, 0.0, 0.0)  # (t, v, w)
        self.last_sensor_t: float | None = None
        self.tick_count: int = 0
        # Motion-compensated 100 ms 360-deg sweep accumulator:
        # Isaac RTX PointCloud2 publishes half-sweeps at 20 Hz (50 ms physics_dt),
        # while rsLiDAR_sdk publishes full 360-deg sweeps at 10 Hz. Accumulating
        # map-transformed packets over each 100 ms window handles BOTH seamlessly
        # AND performs true per-packet motion deskewing during turns!
        self._sweep_chunks: list[tuple[float, np.ndarray]] = []
        self._sweep_start_t: float | None = None

        # Optional pluggable classifiers & SDE (lazily loaded when enabled in Stage 2+)
        self.classifier_mode = classifier_mode
        self.v4_est = None
        self.sde_runner = None
        self._init_models(v4_model_path, sde_model_path, enable_sde)

        self.log_fp = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self.input_fp = log_path.with_name("inputs_"+robot+".jsonl").open("a",buffering=1)
            self.log_fp = log_path.open("a", encoding="utf-8", buffering=1)

    def _init_models(self, v4_path: str | None, sde_path: str | None, enable_sde: bool) -> None:
        if self.classifier_mode == "v4":
            from arena_human_model.module_ii.sensor_mode_v4 import OnlineSensorFiveModeV4
            self.v4_est = OnlineSensorFiveModeV4.from_file(v4_path)
        if self.improved:
            from arena_human_model.module_ii.sensor_mode_v5 import OnlineSensorFiveModeV5
            self.v4_est=OnlineSensorFiveModeV5.load(engineering=self.classifier_mode=="engineering")
        if enable_sde and self.classifier_mode=="v5":
            from arena_human_model.module_ii.online_sde import BatchSDE
            self.sde_runner=BatchSDE(sde_path,self.map_filter.world_bounds)
        elif enable_sde:
            from arena_human_model.module_ii.action_sde import OnlineVectorizedSDE
            self.sde_runner = OnlineVectorizedSDE.from_file(
                sde_path, world_bounds=self.map_filter.world_bounds
            )

    def close(self) -> None:
        if self.log_fp is not None:
            self.log_fp.close()
            self.input_fp.close()
            self.log_fp = None

    def on_odom(self, stamp_s: float, x: float, y: float, yaw: float, vx: float, vy: float) -> None:
        self.odom_buf.push(stamp_s, x, y, yaw, vx, vy)

    def on_peer_beacon(self, beacon: PeerBeacon) -> None:
        buf = self.peer_bufs.get(beacon.robot)
        if buf is not None:
            if buf.latest and beacon.stamp_s <= buf.latest[0]:
                return
            if math.isfinite(beacon.yaw):
                self.heading_cache[beacon.robot]=(beacon.yaw, beacon.stamp_s)
            heading = self.heading_cache.get(beacon.robot,(0., -1.))[0]
            buf.push(beacon.stamp_s, beacon.x, beacon.y, heading, beacon.vx, beacon.vy)

    def on_cmd_vel(self, stamp_s: float, linear_x: float, angular_z: float) -> None:
        self.last_cmd = (float(stamp_s), float(linear_x), float(angular_z))

    def _gather_robots(self, stamp_s: float, ego_pose: tuple[float, float, float, float, float, float]):
        """Return (all_robot_xy, all_robot_yaw, all_robot_vel, peer_xy_only, peer_dict)."""
        _, ex, ey, eyaw, evx, evy = ego_pose
        r_xy = [[ex, ey]]
        r_yaw = [eyaw]
        r_vel = [[evx, evy]]
        peer_xy = []
        peer_dict = {}
        for p in self.peers:
            pose = self.peer_bufs[p].at(stamp_s, max_extrap_s=0.35)
            if pose is not None:
                _, px, py, pyaw, pvx, pvy = pose
                r_xy.append([px, py])
                r_yaw.append(pyaw)
                r_vel.append([pvx, pvy])
                peer_xy.append([px, py])
                peer_dict[p] = [px, py, pyaw, pvx, pvy]
                if not 0 <= stamp_s-self.heading_cache.get(p, (0.,-1.))[1] <= .35:
                    peer_dict[p][2] = None
                    if self.improved:r_yaw[-1]=np.nan
        return (
            np.asarray(r_xy, dtype=np.float64),
            np.asarray(r_yaw, dtype=np.float64),
            np.asarray(r_vel, dtype=np.float64),
            np.asarray(peer_xy, dtype=np.float64).reshape(-1, 2),
            peer_dict,
        )

    def step_pointcloud(
        self, stamp_s: float, xyz_sensor: np.ndarray
    ) -> tuple[dict | None, np.ndarray]:
        t0 = perf_counter()
        ego_pose = self.odom_buf.at(stamp_s, max_extrap_s=0.12)
        if ego_pose is None:
            return None, np.empty((0, 3), dtype=np.float32)

        # Reset sweep buffer & tracker on clock reset / large gap
        if self._sweep_start_t is not None and (stamp_s < self._sweep_start_t - 0.05 or stamp_s - self._sweep_start_t > 1.2):
            self._sweep_chunks.clear()
            self._sweep_start_t = None

        _, ex, ey, eyaw, _, _ = ego_pose
        # Deskew this packet into map frame using its OWN exact interpolated ego pose
        xyz_map_pkt = transform_sensor_to_map(
            xyz_sensor,
            robot_xy=(ex, ey),
            robot_yaw=eyaw,
            mount_xyz=self.det3d.mount_xyz,
            mount_yaw=self.det3d.mount_yaw,
        )
        if self._sweep_start_t is None:
            self._sweep_start_t = stamp_s
        self._sweep_chunks.append((stamp_s, xyz_map_pkt))

        # Wait until we accumulate a full 10 Hz (100 ms) 360-deg sweep:
        # - For 20 Hz Isaac half-sweeps (dt=0.05s): 2 packets span 0.05s; trigger when
        #   elapsed since last emitted tick >= 0.095s AND we have accumulated the sweep.
        # - For 10 Hz rsLiDAR_sdk full-sweeps (dt=0.10s): triggers immediately on every packet!
        if self.last_sensor_t is not None and 0.0 <= (stamp_s - self.last_sensor_t) < 0.095:
            return None, np.empty((0, 3), dtype=np.float32)
        # On the very first tick of a 20 Hz stream, wait one 50 ms packet to assemble a full 360-deg sweep
        if self.last_sensor_t is None and len(self._sweep_chunks) < 2 and (stamp_s - self._sweep_start_t) < 0.045:
            return None, np.empty((0, 3), dtype=np.float32)

        # Concatenate all deskewed packets from this 100 ms sweep window
        xyz_map_full = (
            self._sweep_chunks[0][1]
            if len(self._sweep_chunks) == 1
            else np.concatenate([c[1] for c in self._sweep_chunks], axis=0)
        )
        self._sweep_chunks.clear()
        self._sweep_start_t = None

        latest = self.odom_buf.latest
        sync_dt_ms = (stamp_s - latest[0]) * 1000.0 if latest is not None else 0.0

        if self.last_sensor_t is not None and (stamp_s < self.last_sensor_t - 0.05 or stamp_s - self.last_sensor_t > 1.2):
            self.tracker.reset()
            self.velocity.hist.clear()
            if self.v4_est is not None:
                self.v4_est.reset()
        self.last_sensor_t = stamp_s

        r_xy, r_yaw, r_vel, peer_xy, peer_dict = self._gather_robots(stamp_s, ego_pose)
        dets, fg_map = self.det3d.detect_from_map_points(
            xyz_map_full, ego_xy=(ex, ey), peer_xy=peer_xy
        )
        if self.log_fp is not None:
            inputs = dict(stamp_s=stamp_s, ego=list(ego_pose), peers=peer_dict,
                         cmd=self.last_cmd, detections=[[ *z.xy,z.sigma,z.dist,z.z_top,z.z_min,z.n_pts,z.span] for z in dets])
            self.input_fp.write(json.dumps(inputs,allow_nan=False)+"\n")
        tracks = self.tracker.update(stamp_s, {"lidar3d":dets})
        row = self._finalize_step(
            stamp_s, ego_pose, r_xy, r_yaw, r_vel, peer_dict, tracks,
            n_raw_pts=len(xyz_map_full), n_fg_pts=len(fg_map), n_dets=len(dets),
            sync_dt_ms=sync_dt_ms, t0=t0,
        )
        return row, fg_map

    def step_laserscan(
        self,
        stamp_s: float,
        ranges: np.ndarray,
        angle_min: float,
        angle_increment: float,
        range_min: float,
        range_max: float,
    ) -> dict | None:
        t0 = perf_counter()
        ego_pose = self.odom_buf.at(stamp_s, max_extrap_s=0.12)
        if ego_pose is None:
            return None
        latest = self.odom_buf.latest
        sync_dt_ms = (stamp_s - latest[0]) * 1000.0 if latest is not None else 0.0

        if self.last_sensor_t is not None and (stamp_s < self.last_sensor_t - 0.05 or stamp_s - self.last_sensor_t > 1.2):
            self.tracker.reset()
            self.velocity.hist.clear()
            if self.v4_est is not None:
                self.v4_est.reset()
        self.last_sensor_t = stamp_s

        r_xy, r_yaw, r_vel, peer_xy, peer_dict = self._gather_robots(stamp_s, ego_pose)
        _, ex, ey, eyaw, _, _ = ego_pose
        dets = self.det2d.detect(
            ranges, angle_min, angle_increment, range_min, range_max,
            robot_xy=(ex, ey), robot_yaw=eyaw, peer_xy=peer_xy,
        )
        tracks = self.tracker.update(stamp_s, {"lidar2d": dets})
        return self._finalize_step(
            stamp_s, ego_pose, r_xy, r_yaw, r_vel, peer_dict, tracks,
            n_raw_pts=len(ranges), n_fg_pts=0, n_dets=len(dets),
            sync_dt_ms=sync_dt_ms, t0=t0,
        )

    def _finalize_step(
        self,
        stamp_s: float,
        ego_pose,
        r_xy: np.ndarray,
        r_yaw: np.ndarray,
        r_vel: np.ndarray,
        peer_dict: dict,
        tracks: dict[int, TrackState],
        *,
        n_raw_pts: int,
        n_fg_pts: int,
        n_dets: int,
        sync_dt_ms: float,
        t0: float,
    ) -> dict:
        confirmed = {tid: tr for tid, tr in tracks.items() if tr.confirmed}
        if self.improved:
            self.velocity.apply(stamp_s,confirmed)
        primary_probs={}
        if self.v4_est is not None:
            primary_probs=self.v4_est.update(stamp_s,confirmed,r_xy,r_yaw,r_vel,[self.robot,*peer_dict])
        # Batched vectorized AG-R1 2nd-order SDE rollout
        forecasts: dict[int, dict] = {}
        if self.sde_runner is not None and confirmed:
            # Ego cmd_vel plan if recent (< 0.5 s), else constant velocity from ego_pose
            cmd_t, cmd_v, cmd_w = self.last_cmd
            ego_cmd = (cmd_v, cmd_w) if (0 <= stamp_s - cmd_t <= 0.5) else None
            forecasts = self.sde_runner.predict_tracks(
                confirmed_tracks=confirmed,
                mode_probs=primary_probs,
                robot_xy=r_xy,
                robot_yaw=r_yaw if self.classifier_mode=="v5" else np.nan_to_num(r_yaw),
                robot_vel=r_vel,
                ego_cmd_vw=ego_cmd,
            )

        track_rows = []
        for tid, tr in sorted(confirmed.items()):
            q = primary_probs.get(tid)
            mode_name = MODES_5[int(np.argmax(q))] if q is not None else None
            mode_conf = float(np.max(q)) if q is not None else None
            fc = forecasts.get(tid)
            entry = dict(
                id=int(tid),
                xy=[round(float(tr.xy[0]), 4), round(float(tr.xy[1]), 4)],
                vel=[round(float(tr.vel[0]), 4), round(float(tr.vel[1]), 4)],
                speed=round(float(tr.speed), 4),
                turn_rate=round(float(tr.turn_rate), 4),
                pos_std=round(float(tr.pos_std), 4),
                age=int(tr.age_frames),
                streak=int(tr.hit_streak),
                coast=int(tr.coast_frames),
                measured=bool(tr.measured_this_tick),
                z_top=round(float(tr.last_z_top), 3) if math.isfinite(tr.last_z_top) else None,
                sources=list(tr.sources),
                probs=[round(float(v), 5) for v in q] if q is not None else None,
                mode=mode_name,
                conf=round(mode_conf, 4) if mode_conf is not None else None,
            )
            if self.improved:
                entry.update(last_seen_s=round(tr.last_seen_s,6),age_since_update_s=round(max(0.,stamp_s-tr.last_seen_s),5),
                    posterior_source=self.v4_est.provenance[tid],ambiguous=self.v4_est.ambiguous[tid],
                    entropy_nats=round(float(-np.dot(q,np.log(q))),5),kf_covariance=tr.covariance.round(7).tolist())
                if fc is not None:entry['forecast_vel']=fc['mean_vel'] if 'mean_vel' in fc else None
            if fc is not None:
                entry["forecast_xy"] = fc["mean_xy"]
                entry["conformal_r90"] = fc["r90"]
            track_rows.append(entry)

        proc_ms = (perf_counter() - t0) * 1000.0
        _, ex, ey, eyaw, evx, evy = ego_pose
        row = dict(
            wall_monotonic_s=perf_counter(),
            robot=self.robot,
            stamp_s=round(float(stamp_s), 6),
            sensor_mode=self.sensor_mode,
            odom=[round(ex, 4), round(ey, 4), round(eyaw, 4), round(evx, 4), round(evy, 4)],
            peers=peer_dict,
            beacon_age_s={p:round(max(0.,stamp_s-self.peer_bufs[p].latest[0]),4) for p in peer_dict},
            n_raw_pts=int(n_raw_pts),
            n_fg_pts=int(n_fg_pts),
            n_dets=int(n_dets),
            n_tracks=len(track_rows),
            sync_dt_ms=round(float(sync_dt_ms), 2),
            processing_ms=round(float(proc_ms), 2),
            mode_order=list(MODES_5),
            tracks=track_rows,
        )
        if self.log_fp is not None:
            self.log_fp.write(json.dumps(row, allow_nan=False) + "\n")
        self.tick_count += 1
        return row


class Module2OnlineObserverNode(Node):
    """Multi-robot standalone ROS 2 host spinning one independent pipeline per robot."""

    def __init__(self, args):
        super().__init__("module2_online_observer")
        self.robot_names = [r.strip() for r in args.robots.split(",") if r.strip()]
        self.sensor_mode = args.sensor_mode
        self.viz_points_stride = max(1, int(args.viz_points_stride))

        map_filter = (
            StaticMapFilter.from_map_yaml(args.map_yaml, inflate_m=args.map_inflate)
            if args.map_yaml and Path(args.map_yaml).is_file()
            else StaticMapFilter.from_rect_arena()
        )
        run_dir = Path(args.log_dir) if args.log_dir else (
            Path(os.environ["ARENA_MULTI_RUN_DIR"]) if os.environ.get("ARENA_MULTI_RUN_DIR") else None
        )

        self.pipelines: dict[str, RobotPerceptionPipeline] = {}
        self.state_pubs: dict[str, any] = {}
        self.pts_pubs: dict[str, any] = {}
        self.subs = []

        # Also accept live /map updates if latched OccupancyGrid arrives
        map_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.subs.append(
            self.create_subscription(OccupancyGrid, "/map", self._on_map, map_qos)
        )

        for name in self.robot_names:
            peers = [p for p in self.robot_names if p != name]
            log_path = (run_dir / f"module2_{name}.jsonl") if run_dir is not None else None
            pipe = RobotPerceptionPipeline(
                robot=name,
                peers=peers,
                map_filter=map_filter,
                sensor_mode=args.sensor_mode,
                mount_z=args.mount_z,
                upper_fov_deg=args.upper_fov_deg,
                classifier_mode=args.classifier,
                enable_sde=args.enable_sde,
                v4_model_path=args.v4_model,
                sde_model_path=args.sde_model,
                log_path=log_path,
            )
            self.pipelines[name] = pipe
            self.state_pubs[name] = self.create_publisher(String, f"/{name}/module2/state", 10)
            self.pts_pubs[name] = self.create_publisher(
                PointCloud2, f"/{name}/module2/points_viz", qos_profile_sensor_data
            )

            self.subs.append(
                self.create_subscription(
                    Odometry, f"/{name}/odom",
                    lambda msg, r=name: self._on_odom(r, msg),
                    qos_profile_sensor_data,
                )
            )
            for cmd_topic in (f"/{name}/cmd_vel_nav", f"/{name}/cmd_vel_external"):
                self.subs.append(
                    self.create_subscription(
                        Twist, cmd_topic,
                        lambda msg, r=name: self._on_cmd(r, msg),
                        10,
                    )
                )
            for peer in peers:
                self.subs.append(
                    self.create_subscription(
                        Wire, f"/{peer}/module2/beacon",
                        lambda msg, r=name, p=peer: self._on_beacon(r, p, msg),
                        10,
                    )
                )

            if args.sensor_mode in ("lidar3d",):
                topic = args.points_topic_template.format(robot=name)
                self.subs.append(
                    self.create_subscription(
                        PointCloud2, topic,
                        lambda msg, r=name: self._on_points(r, msg),
                        qos_profile_sensor_data,
                    )
                )
            elif args.sensor_mode == "lidar2d":
                self.subs.append(
                    self.create_subscription(
                        LaserScan, f"/{name}/lidar",
                        lambda msg, r=name: self._on_scan(r, msg),
                        qos_profile_sensor_data,
                    )
                )

        self.get_logger().info(
            f"Module II online observer ready: robots={self.robot_names}, "
            f"sensor_mode={args.sensor_mode}, classifier={args.classifier}, sde={args.enable_sde}"
        )

    def _on_map(self, msg: OccupancyGrid) -> None:
        mf = StaticMapFilter.from_occupancy_grid_msg(msg)
        for pipe in self.pipelines.values():
            pipe.map_filter = mf
            pipe.det3d.map_filter = mf
            pipe.det2d.map_filter = mf

    def _on_odom(self, robot: str, msg: Odometry) -> None:
        t = _stamp_s(msg.header.stamp)
        p = msg.pose.pose.position
        yaw = wrap_angle(_yaw_from_quat(msg.pose.pose.orientation))
        v_lin = float(msg.twist.twist.linear.x)
        self.pipelines[robot].on_odom(
            t, float(p.x), float(p.y), yaw, v_lin * math.cos(yaw), v_lin * math.sin(yaw)
        )

    def _on_cmd(self, robot: str, msg: Twist) -> None:
        latest = self.pipelines[robot].odom_buf.latest
        t = latest[0] if latest is not None else 0.0
        self.pipelines[robot].on_cmd_vel(t, float(msg.linear.x), float(msg.angular.z))

    def _on_beacon(self, robot: str, peer: str, msg: Wire) -> None:
        try:
            latest = self.pipelines[robot].odom_buf.latest
            if latest is None: return
            b = PeerBeacon.unpack(bytes(msg.payload), latest[0], peer)
        except Exception:
            return
        self.pipelines[robot].on_peer_beacon(b)

    def _on_points(self, robot: str, msg: PointCloud2) -> None:
        t = _stamp_s(msg.header.stamp)
        xyz = parse_pointcloud2_xyz(msg)
        row, fg_map = self.pipelines[robot].step_pointcloud(t, xyz)
        if row is None:
            return
        self.state_pubs[robot].publish(String(data=json.dumps(row, allow_nan=False)))
        if self.pts_pubs[robot].get_subscription_count() > 0 and len(fg_map) > 0:
            sub = fg_map[:: self.viz_points_stride]
            self.pts_pubs[robot].publish(_make_pointcloud2(msg.header.stamp, "map", sub))

    def _on_scan(self, robot: str, msg: LaserScan) -> None:
        t = _stamp_s(msg.header.stamp)
        row = self.pipelines[robot].step_laserscan(
            t,
            np.asarray(msg.ranges, dtype=np.float64),
            float(msg.angle_min),
            float(msg.angle_increment),
            float(msg.range_min),
            float(msg.range_max),
        )
        if row is not None:
            self.state_pubs[robot].publish(String(data=json.dumps(row, allow_nan=False)))

    def close_all(self) -> None:
        for pipe in self.pipelines.values():
            pipe.close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robots", required=True)
    parser.add_argument("--sensor-mode", choices=("lidar3d", "lidar2d"), default="lidar3d")
    parser.add_argument("--points-topic-template", default="/{robot}/lidar/points")
    parser.add_argument("--map-yaml", default="")
    parser.add_argument("--map-inflate", type=float, default=0.28)
    parser.add_argument("--mount-z", type=float, default=0.3485)
    parser.add_argument("--upper-fov-deg", type=float, default=15.0)
    parser.add_argument("--classifier", choices=("none", "v4", "engineering", "v5"), default="none")
    parser.add_argument("--enable-sde", action="store_true")
    parser.add_argument("--v4-model", default=None)
    parser.add_argument("--sde-model", default=None)
    parser.add_argument("--log-dir", default="")
    parser.add_argument("--viz-points-stride", type=int, default=2)
    args, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = Module2OnlineObserverNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close_all()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
