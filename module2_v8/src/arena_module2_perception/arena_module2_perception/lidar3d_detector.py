"""Distance-adaptive 3D LiDAR pedestrian detector designed for low-mount Helios 5515.

Key physical design for Jackal's default low mount (z_L ~= 0.35 m) + Helios 5515 (+15 deg upper FOV):
  At range d, the highest visible z is z_fov_top(d) = z_L + d * tan(15 deg) ~= 0.35 + 0.268 * d.
  - d = 0.8 m -> z_max ~= 0.56 m (lower legs / knees only)
  - d = 1.5 m -> z_max ~= 0.75 m (legs / thighs -> two separate leg columns!)
  - d = 3.0 m -> z_max ~= 1.15 m (waist / chest)
  - d >= 5.0 m -> z_max >= 1.69 m (full torso + head)
Therefore this detector NEVER uses a fixed head/shoulder height gate; instead it uses:
  1. FOV-aware distance-adaptive minimum cluster height validation.
  2. Close-range (d < 2.8 m) leg-pair merging so two legs are never split into two people.
  3. Mid/far-range crowded-blob splitting on the upper torso band so nearby people do not merge.
  4. Smooth upper-band centroid (no hard step-jump across 2 m transition).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy import ndimage

from .static_map_filter import StaticMapFilter


@dataclass(frozen=True)
class Detection:
    xy: tuple[float, float]
    sigma: float
    dist: float
    z_top: float
    z_min: float
    n_pts: int
    span: float
    source: str = "lidar3d"
    body_yaw: float = float("nan")


def parse_pointcloud2_xyz(msg) -> np.ndarray:
    """Fast NumPy extractor for sensor_msgs/PointCloud2 (Isaac RTX LiDAR & rsLiDAR_sdk)."""
    n_pts = int(msg.width) * int(msg.height)
    if n_pts <= 0 or not msg.data:
        return np.empty((0, 3), dtype=np.float32)

    offsets = {f.name: (int(f.offset), int(f.datatype)) for f in msg.fields}
    if not all(k in offsets for k in ("x", "y", "z")):
        return np.empty((0, 3), dtype=np.float32)

    # Datatype 7 = FLOAT32, 8 = FLOAT64 in sensor_msgs/PointField
    dt_map = {7: "f4", 8: "f8"}
    endian = ">" if msg.is_bigendian else "<"
    step = int(msg.point_step)
    raw = memoryview(msg.data)
    if len(raw) < n_pts * step:
        n_pts = len(raw) // step
    if n_pts <= 0:
        return np.empty((0, 3), dtype=np.float32)

    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [endian + dt_map[offsets[k][1]] for k in ("x", "y", "z")],
            "offsets": [offsets[k][0] for k in ("x", "y", "z")],
            "itemsize": step,
        }
    )
    arr = np.frombuffer(raw, dtype=dtype, count=n_pts)
    xyz = np.empty((n_pts, 3), dtype=np.float32)
    xyz[:, 0] = arr["x"]
    xyz[:, 1] = arr["y"]
    xyz[:, 2] = arr["z"]
    finite = np.isfinite(xyz).all(axis=1)
    return xyz[finite]


def transform_sensor_to_map(
    xyz_sensor: np.ndarray,
    robot_xy: tuple[float, float],
    robot_yaw: float,
    mount_xyz: tuple[float, float, float] = (0.0, 0.0, 0.3485),
    mount_yaw: float = 0.0,
) -> np.ndarray:
    """Transform planar-mounted 3D LiDAR points from sensor frame to map frame."""
    if len(xyz_sensor) == 0:
        return np.empty((0, 3), dtype=np.float32)
    yaw = float(robot_yaw) + float(mount_yaw)
    c = math.cos(yaw)
    s = math.sin(yaw)
    rc = math.cos(float(robot_yaw))
    rs = math.sin(float(robot_yaw))
    mx, my, mz = (float(mount_xyz[0]), float(mount_xyz[1]), float(mount_xyz[2]))
    ox = float(robot_xy[0]) + rc * mx - rs * my
    oy = float(robot_xy[1]) + rs * mx + rc * my

    pts = np.asarray(xyz_sensor, dtype=np.float32)
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 0] * c - pts[:, 1] * s + ox
    out[:, 1] = pts[:, 0] * s + pts[:, 1] * c + oy
    out[:, 2] = pts[:, 2] + mz
    return out


class Lidar3DPedestrianDetector:
    """Low-mount Helios 5515/1615 distance-adaptive 3D pedestrian cluster detector."""

    def __init__(
        self,
        map_filter: StaticMapFilter,
        *,
        mount_xyz: tuple[float, float, float] = (0.0, 0.0, 0.3485),
        mount_yaw: float = 0.0,
        upper_fov_deg: float = 15.0,
        min_range_m: float = 0.42,
        max_range_m: float = 12.0,
        grid_res_m: float = 0.08,
        z_floor_m: float = 0.14,
        z_ceil_m: float = 2.15,
        peer_mask_radius_m: float = 0.58,
    ):
        self.map_filter = map_filter
        self.mount_xyz = tuple(float(v) for v in mount_xyz)
        self.mount_yaw = float(mount_yaw)
        self.upper_fov_rad = math.radians(float(upper_fov_deg))
        self.tan_upper = math.tan(self.upper_fov_rad)
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.grid_res_m = float(grid_res_m)
        self.z_floor_m = float(z_floor_m)
        self.z_ceil_m = float(z_ceil_m)
        self.peer_mask_radius_m = float(peer_mask_radius_m)

    def fov_top_z(self, dist_m: float) -> float:
        return self.mount_xyz[2] + max(0.0, float(dist_m)) * self.tan_upper

    def _split_wide_cluster(self, pts: np.ndarray, depth: int = 0) -> list[np.ndarray]:
        """Split merged crowd blobs using upper-core re-clustering or 1D PCA bimodality."""
        if len(pts) < 12 or depth >= 2:
            return [pts]
        span = float(np.linalg.norm(np.ptp(pts[:, :2], axis=0)))
        if span <= 0.78:
            return [pts]

        # First attempt: re-cluster on the upper 50% core band (torsos separate before feet/arms)
        z_top = float(np.quantile(pts[:, 2], 0.98))
        z_cut = max(0.50, z_top - 0.65)
        core = pts[pts[:, 2] >= z_cut]
        if len(core) >= 8:
            lo = core[:, :2].min(axis=0) - 0.02
            res = 0.07
            cell = np.floor((core[:, :2] - lo) / res).astype(np.int32)
            shape = tuple((cell.max(axis=0) + 2).tolist())
            if shape[0] <= 128 and shape[1] <= 128:
                grid = np.zeros(shape, dtype=bool)
                grid[cell[:, 0], cell[:, 1]] = True
                lbl, n = ndimage.label(grid, np.ones((3, 3), dtype=int))
                if n >= 2:
                    # Assign every point in pts to nearest core component centroid
                    comp_centers = []
                    for cid in range(1, n + 1):
                        sub = core[lbl[cell[:, 0], cell[:, 1]] == cid]
                        if len(sub) >= 3:
                            comp_centers.append(np.median(sub[:, :2], axis=0))
                    if len(comp_centers) >= 2:
                        centers = np.asarray(comp_centers, dtype=np.float32)
                        d2 = ((pts[:, None, :2] - centers[None, :, :]) ** 2).sum(axis=-1)
                        assign = np.argmin(d2, axis=1)
                        out = []
                        for k in range(len(centers)):
                            part = pts[assign == k]
                            if len(part) >= 4:
                                out.extend(self._split_wide_cluster(part, depth + 1))
                        if len(out) >= 2:
                            return out

        # Fallback: 2-means split along principal horizontal axis if clearly wider than 1 person (>0.90m)
        if span > 0.90:
            xy = pts[:, :2]
            mean = xy.mean(axis=0)
            centered = xy - mean
            vals, vecs = np.linalg.eigh(np.cov(centered.T))
            proj = centered @ vecs[:, -1]
            c0, c1 = float(np.quantile(proj, 0.25)), float(np.quantile(proj, 0.75))
            if c1 - c0 > 0.40:
                for _ in range(6):
                    m = np.abs(proj - c0) <= np.abs(proj - c1)
                    if not np.any(m) or np.all(m):
                        break
                    c0 = float(proj[m].mean())
                    c1 = float(proj[~m].mean())
                if abs(c1 - c0) >= 0.42:
                    m = np.abs(proj - c0) <= np.abs(proj - c1)
                    if m.sum() >= 4 and (~m).sum() >= 4:
                        return self._split_wide_cluster(pts[m], depth + 1) + self._split_wide_cluster(
                            pts[~m], depth + 1
                        )
        return [pts]

    def _merge_close_leg_pairs(
        self, clusters: list[np.ndarray], ego_xy: np.ndarray
    ) -> list[np.ndarray]:
        """Merge split left/right leg columns at close range (low-mount Helios 5515)."""
        if len(clusters) < 2:
            return clusters
        metas = []
        for pts in clusters:
            xy = pts[:, :2]
            c = np.median(xy, axis=0)
            d = float(np.hypot(c[0] - ego_xy[0], c[1] - ego_xy[1]))
            span = float(np.linalg.norm(np.ptp(xy, axis=0)))
            z_top = float(np.quantile(pts[:, 2], 0.98))
            # A leg column is narrow (<0.38 m) and either close (<3.0 m) or truncated below hip (<1.10 m)
            leg_like = (span <= 0.38) and ((d <= 3.0) or (z_top <= 1.10))
            metas.append((c, d, span, z_top, leg_like))

        # Build valid pair candidates sorted by horizontal distance
        pairs = []
        n = len(clusters)
        for i in range(n):
            ci, di, _, _, li = metas[i]
            if not li:
                continue
            for j in range(i + 1, n):
                cj, dj, _, _, lj = metas[j]
                if not lj:
                    continue
                sep = float(np.hypot(ci[0] - cj[0], ci[1] - cj[1]))
                if sep > 0.50 or abs(di - dj) > 0.38:
                    continue
                merged_xy = np.vstack((clusters[i][:, :2], clusters[j][:, :2]))
                comb_span = float(np.linalg.norm(np.ptp(merged_xy, axis=0)))
                if comb_span <= 0.68:
                    pairs.append((sep, i, j))
        pairs.sort(key=lambda item: item[0])

        used = set()
        result = []
        for _, i, j in pairs:
            if i in used or j in used:
                continue
            result.append(np.vstack((clusters[i], clusters[j])))
            used.add(i)
            used.add(j)
        for idx, pts in enumerate(clusters):
            if idx not in used:
                result.append(pts)
        return result

    def detect_from_map_points(
        self,
        xyz_map: np.ndarray,
        ego_xy: tuple[float, float],
        peer_xy: np.ndarray | None = None,
    ) -> tuple[list[Detection], np.ndarray]:
        """Run full detection on map-frame 3D points; returns (detections, foreground_xyz)."""
        ego = np.asarray(ego_xy, dtype=np.float32)
        fg = self.map_filter.filter_foreground_points(
            xyz_map,
            ego,
            peer_xy=peer_xy,
            z_min=self.z_floor_m,
            z_max=self.z_ceil_m,
            min_range=self.min_range_m,
            max_range=self.max_range_m,
            peer_mask_radius=self.peer_mask_radius_m,
        )
        if len(fg) < 4:
            return [], fg

        # Local 2.5D grid around ego robot
        res = self.grid_res_m
        half = self.max_range_m + 0.5
        lower = ego - half
        grid_n = int(math.ceil(2.0 * half / res)) + 1
        cell = np.floor((fg[:, :2] - lower) / res).astype(np.int32)
        in_g = (cell[:, 0] >= 0) & (cell[:, 0] < grid_n) & (cell[:, 1] >= 0) & (cell[:, 1] < grid_n)
        fg = fg[in_g]
        cell = cell[in_g]
        if len(fg) < 4:
            return [], fg

        occ = np.zeros((grid_n, grid_n), dtype=bool)
        occ[cell[:, 0], cell[:, 1]] = True
        # 1-cell 4-connected dilation bridges <= 16 cm horizontal gaps without over-merging crowds
        dilated = ndimage.binary_dilation(occ, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool))
        labels, n_comp = ndimage.label(dilated, np.ones((3, 3), dtype=int))
        pt_labels = labels[cell[:, 0], cell[:, 1]]

        # Group points per component via argsort (O(N log N), much faster than scanning N times)
        order = np.argsort(pt_labels)
        sorted_lbl = pt_labels[order]
        sorted_fg = fg[order]
        cuts = np.flatnonzero(np.diff(sorted_lbl)) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [len(sorted_lbl)]))

        raw_clusters: list[np.ndarray] = []
        for s, e in zip(starts, ends):
            if sorted_lbl[s] == 0 or (e - s) < 3:
                continue
            pts = sorted_fg[s:e]
            span = float(np.linalg.norm(np.ptp(pts[:, :2], axis=0)))
            if span > 3.0:
                continue
            if span > 0.78:
                raw_clusters.extend(self._split_wide_cluster(pts))
            else:
                raw_clusters.append(pts)

        merged_clusters = self._merge_close_leg_pairs(raw_clusters, ego)

        detections: list[Detection] = []
        for pts in merged_clusters:
            n_pts = len(pts)
            xy = pts[:, :2]
            z = pts[:, 2]
            z_top = float(np.quantile(z, 0.98))
            z_min = float(np.quantile(z, 0.05))
            span = float(np.linalg.norm(np.ptp(xy, axis=0)))
            rough_c = np.median(xy, axis=0)
            dist = float(np.hypot(rough_c[0] - ego[0], rough_c[1] - ego[1]))

            # Distance-adaptive point count & FOV-aware height gate
            min_pts = max(4, min(14, int(round(32.0 / max(dist, 1.0)))))
            if n_pts < min_pts:
                continue
            if not (0.06 <= span <= 0.88):
                continue

            z_vis = min(1.75, self.fov_top_z(dist) - 0.06)
            min_z_top = max(0.30, min(1.08, 0.62 * z_vis))
            if not (min_z_top <= z_top <= 2.12):
                continue
            # Reject flat floating noise slabs (require vertical extent consistent with standing body/legs)
            vert_span = z_top - z_min
            min_vert = max(0.12, min(0.55, 0.40 * (z_vis - self.z_floor_m)))
            if vert_span < min_vert and dist < 7.5:
                continue

            # Smooth cross-distance centroid: upper 55% of visible height band
            z_band_lo = z_min + 0.45 * max(0.05, z_top - z_min)
            band = pts[z >= z_band_lo, :2]
            if len(band) < 3:
                band = xy
            center = np.median(band, axis=0).astype(np.float64)

            # Compensate front-surface laser hit bias toward body center along sensor ray
            ray = center - ego.astype(np.float64)
            ray_norm = float(np.linalg.norm(ray))
            if ray_norm > 0.05:
                # Narrow single-leg column has smaller radius (~0.06 m) than full torso (~0.10 m)
                radial_bias = 0.065 if span < 0.22 else 0.10
                center = center + radial_bias * (ray / ray_norm)

            # Distance-adaptive measurement noise sigma (tighter on torso, slightly looser at close legs or far range)
            if dist < 2.0:
                sigma = 0.065
            else:
                sigma = float(np.clip(0.035 + 0.004 * dist, 0.035, 0.085))

            detections.append(
                Detection(
                    xy=(float(center[0]), float(center[1])),
                    sigma=sigma,
                    dist=dist,
                    z_top=z_top,
                    z_min=z_min,
                    n_pts=n_pts,
                    span=span,
                    source="lidar3d",
                )
            )
        return detections, fg

    def detect_from_sensor_points(
        self,
        xyz_sensor: np.ndarray,
        robot_xy: tuple[float, float],
        robot_yaw: float,
        peer_xy: np.ndarray | None = None,
    ) -> tuple[list[Detection], np.ndarray]:
        xyz_map = transform_sensor_to_map(
            xyz_sensor,
            robot_xy=robot_xy,
            robot_yaw=robot_yaw,
            mount_xyz=self.mount_xyz,
            mount_yaw=self.mount_yaw,
        )
        return self.detect_from_map_points(xyz_map, robot_xy, peer_xy=peer_xy)
