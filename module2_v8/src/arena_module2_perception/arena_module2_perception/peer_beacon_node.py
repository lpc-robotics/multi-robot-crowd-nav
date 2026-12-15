"""Standalone ROS 2 node broadcasting 24B-semantic low-bandwidth peer beacons at 10 Hz."""
from __future__ import annotations

import argparse

import math
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from arena_multi_hunav_msgs.msg import PeerBeacon as Wire

from .peer_beacon import PeerBeacon, wrap_angle


def _stamp_s(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PeerBeaconNode(Node):
    """Subscribes to /{robot}/odom for each robot and broadcasts 24B peer beacons at 10 Hz."""

    def __init__(self, robot_names: list[str], rate_hz: float = 10.0):
        super().__init__("module2_peer_beacon")
        self.robot_names = list(robot_names)
        self.min_dt = 1.0 / max(1.0, float(rate_hz))
        self.last_pub_s: dict[str, float] = {}
        self.prev_pose: dict[str, tuple[float, float, float]] = {}
        self.pubs: dict[str, any] = {}
        self.subs = []

        for idx, name in enumerate(self.robot_names):
            self.pubs[name] = self.create_publisher(Wire, f"/{name}/module2/beacon", 10)
            self.subs.append(
                self.create_subscription(
                    Odometry,
                    f"/{name}/odom",
                    lambda msg, r=name, i=idx: self._on_odom(r, i, msg),
                    qos_profile_sensor_data,
                )
            )
        self.get_logger().info(f"Module II 24B peer beacon active for robots={self.robot_names}")

    def _on_odom(self, robot: str, robot_idx: int, msg: Odometry) -> None:
        t = _stamp_s(msg.header.stamp)
        last_t = self.last_pub_s.get(robot, -1e9)
        if t < last_t - 0.5:
            # Clock reset
            self.last_pub_s.pop(robot, None)
            self.prev_pose.pop(robot, None)
            last_t = -1e9
        if t - last_t < self.min_dt - 1e-4:
            return

        p = msg.pose.pose.position
        yaw = wrap_angle(_yaw_from_quat(msg.pose.pose.orientation))
        if not all(math.isfinite(v) for v in (t, p.x, p.y, yaw)):
            return

        vx = float(msg.twist.twist.linear.x) * math.cos(yaw)
        vy = float(msg.twist.twist.linear.x) * math.sin(yaw)
        prev = self.prev_pose.get(robot)
        if prev is not None and 0.02 <= (t - prev[0]) <= 0.35:
            dt = t - prev[0]
            # Use finite-diff world velocity as clean cross-check (works in both ideal & physical chassis)
            vx = (float(p.x) - prev[1]) / dt
            vy = (float(p.y) - prev[2]) / dt
        self.prev_pose[robot] = (t, float(p.x), float(p.y))
        self.last_pub_s[robot] = t

        beacon = PeerBeacon(
            robot=robot,
            stamp_s=t,
            x=float(p.x),
            y=float(p.y),
            yaw=yaw,
            vx=vx,
            vy=vy,
            tau_rem_s=None,
        )
        data = beacon.pack_24b(robot_idx=int(robot.rsplit("_",1)[1]))
        self.pubs[robot].publish(Wire(payload=list(data)))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robots", required=True, help="Comma-separated robot names")
    parser.add_argument("--rate-hz", type=float, default=10.0)
    args, ros_args = parser.parse_known_args(argv)
    names = [n.strip() for n in args.robots.split(",") if n.strip()]
    rclpy.init(args=ros_args)
    node = PeerBeaconNode(names, rate_hz=args.rate_hz)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
