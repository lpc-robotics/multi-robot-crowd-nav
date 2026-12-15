"""Known static map obstacle filter & dynamic robot self/peer point masking."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy import ndimage
import yaml


def _read_pgm_or_png(image_path: Path) -> np.ndarray:
    """Load grayscale occupancy image without requiring OpenCV."""
    try:
        from PIL import Image
        arr = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
        return arr
    except Exception:
        import matplotlib.image as mpimg
        arr = mpimg.imread(str(image_path))
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return arr


class StaticMapFilter:
    """Fast O(N) known-map static obstacle + floor/ceiling + ego/peer robot filter."""

    def __init__(
        self,
        occupied_grid: np.ndarray,
        origin_xy: tuple[float, float],
        resolution: float,
        inflate_m: float = 0.28,
        world_bounds: tuple[float, float, float, float] | None = None,
    ):
        self.origin_x = float(origin_xy[0])
        self.origin_y = float(origin_xy[1])
        self.resolution = float(resolution)
        self.inflate_m = float(inflate_m)
        occ = np.asarray(occupied_grid, dtype=bool)
        if inflate_m > 0.0:
            radius_cells = max(1, int(np.ceil(inflate_m / self.resolution)))
            yy, xx = np.ogrid[-radius_cells : radius_cells + 1, -radius_cells : radius_cells + 1]
            struct = (xx * xx + yy * yy) <= (radius_cells * radius_cells)
            occ = ndimage.binary_dilation(occ, structure=struct)
        self.occupied = occ
        self.height, self.width = occ.shape
        if world_bounds is not None:
            self.world_bounds = tuple(float(v) for v in world_bounds)
        else:
            self.world_bounds = (
                self.origin_x,
                self.origin_x + self.width * self.resolution,
                self.origin_y,
                self.origin_y + self.height * self.resolution,
            )

    @classmethod
    def from_map_yaml(
        cls,
        map_yaml_path: str | Path,
        inflate_m: float = 0.28,
        world_bounds: tuple[float, float, float, float] | None = None,
    ) -> "StaticMapFilter":
        path = Path(map_yaml_path).resolve()
        meta = yaml.safe_load(path.read_text(encoding="utf-8"))
        img_path = Path(meta["image"])
        if not img_path.is_absolute():
            img_path = path.parent / img_path
        img = _read_pgm_or_png(img_path)
        negate = int(meta.get("negate", 0))
        occ_thresh = float(meta.get("occupied_thresh", 0.65))
        if negate:
            occ_prob = img.astype(np.float32) / 255.0
        else:
            occ_prob = (255.0 - img.astype(np.float32)) / 255.0
        # ROS map image row 0 is max-y; flip vertically so row 0 corresponds to origin_y.
        occupied = np.flipud(occ_prob >= occ_thresh)
        origin = meta.get("origin", [0.0, 0.0, 0.0])
        return cls(
            occupied_grid=occupied,
            origin_xy=(float(origin[0]), float(origin[1])),
            resolution=float(meta["resolution"]),
            inflate_m=inflate_m,
            world_bounds=world_bounds,
        )

    @classmethod
    def from_occupancy_grid_msg(
        cls,
        msg,
        inflate_m: float = 0.28,
        world_bounds: tuple[float, float, float, float] | None = None,
    ) -> "StaticMapFilter":
        width = int(msg.info.width)
        height = int(msg.info.height)
        data = np.asarray(msg.data, dtype=np.int16).reshape((height, width))
        occupied = data >= 50
        return cls(
            occupied_grid=occupied,
            origin_xy=(float(msg.info.origin.position.x), float(msg.info.origin.position.y)),
            resolution=float(msg.info.resolution),
            inflate_m=inflate_m,
            world_bounds=world_bounds,
        )

    @classmethod
    def from_rect_arena(
        cls,
        width_m: float = 30.0,
        height_m: float = 23.0,
        wall_margin_m: float = 0.30,
        resolution: float = 0.05,
    ) -> "StaticMapFilter":
        """Analytic fallback if no occupancy grid file is available."""
        nx = int(np.ceil((width_m + 1.0) / resolution))
        ny = int(np.ceil((height_m + 1.0) / resolution))
        occ = np.ones((ny, nx), dtype=bool)
        x0 = int(np.floor((0.5 + wall_margin_m) / resolution))
        x1 = int(np.ceil((0.5 + width_m - wall_margin_m) / resolution))
        y0 = int(np.floor((0.5 + wall_margin_m) / resolution))
        y1 = int(np.ceil((0.5 + height_m - wall_margin_m) / resolution))
        occ[max(0, y0) : min(ny, y1), max(0, x0) : min(nx, x1)] = False
        return cls(
            occupied_grid=occ,
            origin_xy=(-0.5, -0.5),
            resolution=resolution,
            inflate_m=0.0,
            world_bounds=(0.0, width_m, 0.0, height_m),
        )

    def is_static_occupied(self, xy: np.ndarray) -> np.ndarray:
        """Return boolean mask (True = static wall/obstacle or out-of-map)."""
        if len(xy) == 0:
            return np.zeros((0,), dtype=bool)
        cols = np.floor((xy[:, 0] - self.origin_x) / self.resolution).astype(np.int32)
        rows = np.floor((xy[:, 1] - self.origin_y) / self.resolution).astype(np.int32)
        in_bounds = (cols >= 0) & (cols < self.width) & (rows >= 0) & (rows < self.height)
        occ = np.ones((len(xy),), dtype=bool)
        valid_idx = np.flatnonzero(in_bounds)
        if len(valid_idx):
            occ[valid_idx] = self.occupied[rows[valid_idx], cols[valid_idx]]
        return occ

    def filter_foreground_points(
        self,
        xyz_map: np.ndarray,
        ego_xy: np.ndarray,
        peer_xy: np.ndarray | None = None,
        *,
        z_min: float = 0.14,
        z_max: float = 2.15,
        min_range: float = 0.42,
        max_range: float = 12.0,
        peer_mask_radius: float = 0.58,
    ) -> np.ndarray:
        """Keep only dynamic foreground points in map frame (pedestrians)."""
        if len(xyz_map) == 0:
            return np.empty((0, 3), dtype=np.float32)
        pts = np.asarray(xyz_map, dtype=np.float32)
        finite = np.isfinite(pts).all(axis=1)
        keep = finite & (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)
        if not np.any(keep):
            return np.empty((0, 3), dtype=np.float32)
        pts = pts[keep]

        d_ego = np.hypot(pts[:, 0] - float(ego_xy[0]), pts[:, 1] - float(ego_xy[1]))
        in_r = (d_ego >= min_range) & (d_ego <= max_range)
        if not np.any(in_r):
            return np.empty((0, 3), dtype=np.float32)
        pts = pts[in_r]

        # Remove known static walls / obstacles.
        dyn = ~self.is_static_occupied(pts[:, :2])
        if not np.any(dyn):
            return np.empty((0, 3), dtype=np.float32)
        pts = pts[dyn]

        # Remove teammate robot chassis returns using 24B peer beacons.
        if peer_xy is not None and len(peer_xy) > 0:
            peers = np.asarray(peer_xy, dtype=np.float32).reshape(-1, 2)
            r2 = float(peer_mask_radius) ** 2
            keep_p = np.ones((len(pts),), dtype=bool)
            for px, py in peers:
                if np.isfinite(px) and np.isfinite(py):
                    keep_p &= ((pts[:, 0] - px) ** 2 + (pts[:, 1] - py) ** 2) > r2
            pts = pts[keep_p]

        return pts
