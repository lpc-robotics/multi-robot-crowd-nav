"""Lightweight high-FPS Foxglove-only visualization node for Module II (zero Isaac UI load).

Publishes compact MarkerArrays exclusively over ROS 2 topics for Foxglove:
  /{robot}/module2/markers     - estimated positions (mode-colored), Kalman vel arrows,
                                 concise labels, 2s AG-R1 trajectories, 90% conformal rings,
                                 10 m FOV ring, 24B peer beacon line
  /multirobot/module2/gt_markers - optional side-by-side ground-truth white spheres & labels
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import numpy as np
import rclpy
from arena_people_msgs.msg import Pedestrians
from geometry_msgs.msg import Point
from rclpy.node import Node
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

MODE_COLORS = {
    "Pass": (0.25, 0.72, 1.00),
    "Surprised": (1.00, 0.85, 0.15),
    "Curious": (0.20, 0.90, 0.42),
    "Scared": (1.00, 0.25, 0.25),
    "Threatening": (0.85, 0.30, 1.00),
    None: (0.75, 0.75, 0.75),
}

ROBOT_COLORS = [
    (0.18, 0.85, 0.95),
    (0.98, 0.55, 0.82),
    (0.98, 0.76, 0.28),
    (0.55, 0.95, 0.45),
]


def _make_marker(ns: str, mid: int, mtype: int, stamp_s: float, rgb: tuple[float, float, float], alpha: float = 1.0) -> Marker:
    m = Marker()
    m.header.frame_id = "map"
    sec, nsec = divmod(max(0, round(float(stamp_s) * 1e9)), 10**9)
    m.header.stamp.sec = int(sec)
    m.header.stamp.nanosec = int(nsec)
    m.ns = ns
    m.id = int(mid)
    m.type = mtype
    m.action = Marker.ADD
    m.pose.orientation.w = 1.0
    m.color.r, m.color.g, m.color.b, m.color.a = float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha)
    m.lifetime.nanosec = 500_000_000
    return m


def _circle_points(cx: float, cy: float, radius: float, z: float = 0.08, n_seg: int = 24) -> list[Point]:
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    return [Point(x=float(cx + radius * math.cos(a)), y=float(cy + radius * math.sin(a)), z=z) for a in ang]


class Module2FoxgloveVizNode(Node):
    def __init__(self, robot_names: list[str], show_gt: bool = True):
        super().__init__("module2_foxglove_viz")
        self.robot_names = list(robot_names)
        self.previous_measurement = {r: {} for r in robot_names}
        self.show_gt = bool(show_gt)
        self.prev_keys: dict[str, set[tuple[str, int]]] = {r: set() for r in robot_names}
        self.prev_gt_keys: set[tuple[str, int]] = set()
        self.mode_hist: deque = deque(maxlen=16)

        self.marker_pubs = {
            r: self.create_publisher(MarkerArray, f"/{r}/module2/markers", 5) for r in robot_names
        }
        self.gt_pub = self.create_publisher(MarkerArray, "/multirobot/module2/gt_markers", 5)

        self.subs = []
        for idx, r in enumerate(robot_names):
            self.subs.append(
                self.create_subscription(
                    String,
                    f"/{r}/module2/state",
                    lambda msg, name=r, i=idx: self._on_state(name, i, msg),
                    5,
                )
            )
        if self.show_gt:
            self.subs.append(
                self.create_subscription(String, "/multirobot/hunav/psychology", self._on_psych, 2)
            )
            self.subs.append(
                self.create_subscription(Pedestrians, "/multirobot/hunav/actual_people", self._on_people, 2)
            )
        self.get_logger().info(f"Module II Foxglove viz ready for {robot_names} (show_gt={self.show_gt})")

    def _publish_with_cleanup(self, pub, stamp_s: float, items: list[Marker], prev_keys: set[tuple[str, int]]) -> set[tuple[str, int]]:
        cur_keys = {(m.ns, m.id) for m in items}
        for ns, mid in prev_keys - cur_keys:
            d = _make_marker(ns, mid, Marker.SPHERE, stamp_s, (1.0, 1.0, 1.0), 0.0)
            d.action = Marker.DELETE
            items.append(d)
        pub.publish(MarkerArray(markers=items))
        return cur_keys

    def _on_psych(self, msg: String) -> None:
        try:
            r = json.loads(msg.data)
            if "people" in r and "agents" in r:
                modes = {
                    p["name"]: (int(i), r["agents"][i]["intent"]["mode"].title())
                    for i, p in r["people"].items()
                }
                self.mode_hist.append((r["stamp_ns"] * 1e-9, modes))
        except Exception:
            pass

    def _on_people(self, msg: Pedestrians) -> None:
        if msg.header.frame_id != "map":
            return
        t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        modes = {}
        if self.mode_hist:
            m_t, m_dict = min(self.mode_hist, key=lambda e: abs(e[0] - t))
            if abs(m_t - t) <= 0.12:
                modes = m_dict
        items: list[Marker] = []
        for idx, ped in enumerate(msg.pedestrians):
            px, py = float(ped.pose.position.x), float(ped.pose.position.y)
            pid, m_str = modes.get(ped.name, (idx + 1, ""))
            if m_str in ("Regular", "Impassive"):
                m_disp = f"Pass({m_str[:3]})"
            else:
                m_disp = m_str
            sp = _make_marker("gt_pos", pid, Marker.SPHERE, t, (0.95, 0.95, 0.95), 0.85)
            sp.pose.position = Point(x=px, y=py, z=0.22)
            sp.scale.x = sp.scale.y = sp.scale.z = 0.22
            items.append(sp)

            lbl = _make_marker("gt_lbl", pid, Marker.TEXT_VIEW_FACING, t, (0.95, 0.95, 0.95), 0.9)
            lbl.pose.position = Point(x=px, y=py, z=2.30)
            lbl.scale.z = 0.24
            lbl.text = f"GT {ped.name} {m_disp}".strip()
            items.append(lbl)
        self.prev_gt_keys = self._publish_with_cleanup(self.gt_pub, t, items, self.prev_gt_keys)

    def _on_state(self, robot: str, robot_idx: int, msg: String) -> None:
        try:
            row = json.loads(msg.data)
        except Exception:
            return
        t = float(row["stamp_s"])
        rx, ry = float(row["odom"][0]), float(row["odom"][1])
        rc = ROBOT_COLORS[robot_idx % len(ROBOT_COLORS)]
        items: list[Marker] = []

        # 10 m perception range ring
        fov = _make_marker("fov_ring", 0, Marker.LINE_STRIP, t, rc, 0.35)
        fov.scale.x = 0.03
        fov.points = _circle_points(rx, ry, 10.0, z=0.05, n_seg=48)
        items.append(fov)

        # Robot tag
        rtag = _make_marker("robot_tag", 0, Marker.TEXT_VIEW_FACING, t, rc, 0.95)
        rtag.pose.position = Point(x=rx, y=ry, z=0.85)
        rtag.scale.z = 0.28
        rtag.text = f"{robot} ({row.get('processing_ms', 0):.1f}ms)"
        items.append(rtag)

        # 24B peer beacon links
        for p_idx, (pname, pstate) in enumerate(sorted(row.get("peers", {}).items())):
            link = _make_marker("peer_beacon", p_idx, Marker.LINE_STRIP, t, (1.0, 0.85, 0.3), 0.55)
            link.scale.x = 0.04
            link.points = [Point(x=rx, y=ry, z=0.35), Point(x=float(pstate[0]), y=float(pstate[1]), z=0.35)]
            items.append(link)
            age = row.get("beacon_age_s", {}).get(pname)
            if age is not None:
                label = _make_marker("beacon_age", p_idx, Marker.TEXT_VIEW_FACING, t, (1., .85, .3))
                label.pose.position = Point(x=(rx+float(pstate[0]))/2, y=(ry+float(pstate[1]))/2, z=.6)
                label.scale.z = .20
                label.text = f"{pname} 24B | {1000*age:.0f} ms"
                items.append(label)

        # Per-track visualization
        for tr in row.get("tracks", []):
            tid = int(tr["id"])
            x, y = float(tr["xy"][0]), float(tr["xy"][1])
            vx, vy = float(tr["vel"][0]), float(tr["vel"][1])
            spd = float(tr["speed"])
            mode = tr.get("mode")
            conf = tr.get("conf")
            color = MODE_COLORS.get(mode, MODE_COLORS[None])

            # Mode-colored body sphere
            sp = _make_marker("track_pos", tid, Marker.SPHERE, t, color, 0.95 if tr.get("measured") else 0.55)
            sp.pose.position = Point(x=x, y=y, z=0.55)
            sp.scale.x = sp.scale.y = sp.scale.z = 0.28
            items.append(sp)

            # Kalman velocity arrow
            if spd >= 0.06:
                arr = _make_marker("track_vel", tid, Marker.ARROW, t, color, 0.9)
                arr.scale.x = 0.05
                arr.scale.y = 0.11
                arr.scale.z = 0.15
                arr.points = [Point(x=x, y=y, z=0.55), Point(x=x + vx, y=y + vy, z=0.55)]
                items.append(arr)

            # Concise label
            lbl = _make_marker("track_lbl", tid, Marker.TEXT_VIEW_FACING, t, color, 0.95)
            lbl.pose.position = Point(x=x, y=y, z=1.85 if robot_idx == 0 else 1.50)
            lbl.scale.z = 0.24
            m_txt = f"{mode} {conf:.0%}" if (mode and conf is not None) else "Track"
            if tr.get("ambiguous"):
                m_txt = f"? p(S)={tr['probs'][1]:.2f} H={tr['entropy_nats']:.2f}"
            if not tr.get("measured",True):m_txt += f" +{tr.get('age_since_update_s',0.):.1f}s"
            elif self.previous_measurement[robot].get(tid) is False:
                m_txt += " reacquired"
            lbl.text = f"{robot} #{tid} | {m_txt} | {spd:.2f}m/s"
            items.append(lbl)

            # 2 s AG-R1 predicted trajectory & 2D Conformal 90% safety circles at 1s and 2s
            fc_xy = tr.get("forecast_xy")
            if fc_xy and len(fc_xy) >= 2:
                line = _make_marker("sde_traj", tid, Marker.LINE_STRIP, t, rc, 0.92)
                line.scale.x = 0.055
                line.points = [Point(x=x, y=y, z=0.14)] + [
                    Point(x=float(pt[0]), y=float(pt[1]), z=0.14) for pt in fc_xy
                ]
                items.append(line)

                r90 = tr.get("conformal_r90")
                if r90 and len(r90) == len(fc_xy):
                    for step_idx, tag_off in ((9, 0), (len(fc_xy) - 1, 10000)):
                        if step_idx < len(fc_xy):
                            cx, cy = float(fc_xy[step_idx][0]), float(fc_xy[step_idx][1])
                            rad = float(r90[step_idx])
                            ring = _make_marker(
                                "conformal_r90", tid + tag_off, Marker.LINE_STRIP, t, color, 0.42
                            )
                            ring.scale.x = 0.025
                            ring.points = _circle_points(cx, cy, rad, z=0.10, n_seg=20)
                            items.append(ring)

        self.previous_measurement[robot] = {p["id"]:p.get("measured",True) for p in row["tracks"]}
        self.prev_keys[robot] = self._publish_with_cleanup(
            self.marker_pubs[robot], t, items, self.prev_keys[robot]
        )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robots", required=True)
    parser.add_argument("--no-gt", action="store_true")
    args, ros_args = parser.parse_known_args(argv)
    names = [n.strip() for n in args.robots.split(",") if n.strip()]
    rclpy.init(args=ros_args)
    node = Module2FoxgloveVizNode(names, show_gt=not args.no_gt)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
