"""2.5D map: for every 10 cm square, can you walk there, how tall is the thing on it, or is it unknown?"""
from __future__ import annotations

import numpy as np

UNKNOWN, WALKED, OPEN_FLOOR, OBSTACLE, WALL = range(5)
NAMES = ["unknown", "walked", "open floor", "obstacle", "wall"]


class Map25D:
    def __init__(self, scan, cell: float = 0.10, depth: str = "smooth"):
        self.cell = cell
        pts = [f.points(depth) for f in scan.frames]
        pts = np.concatenate(pts) if pts else np.zeros((0, 3))
        walk = []
        for _, p, h in scan.walk:
            n = np.linalg.norm(h)
            walk.append(p[:2] - (h / n * 0.30 if n > 0.2 else 0))  # the phone is held ahead of the body
        walk = np.array(walk).reshape(-1, 2)
        every = np.concatenate([pts[:, :2], walk]) if len(pts) else walk
        if not len(every):
            raise ValueError("This scan has no depth and no walking path.")
        lo, hi = np.percentile(every, [0.2, 99.8], axis=0)
        if len(walk):
            lo, hi = np.minimum(lo, walk.min(0)), np.maximum(hi, walk.max(0))
        self.origin = lo - 0.5
        self.shape = tuple(np.ceil((hi - lo + 1.0) / cell).astype(int))
        nx, ny = self.shape
        bins = np.zeros((nx, ny, 24), np.int32)
        ij = np.floor((pts[:, :2] - self.origin) / cell).astype(int)
        k = np.floor(pts[:, 2] / 0.10).astype(int)
        ok = (ij >= 0).all(1) & (ij < [nx, ny]).all(1) & (k >= -2) & (k < 24)
        np.add.at(bins, (ij[ok, 0], ij[ok, 1], np.maximum(k[ok], 0)), 1)
        solid = bins >= 4
        floor = solid[:, :, 0].copy()
        solid[:, :, 0] = False
        any_ = solid.any(2)
        self.top = np.where(any_, (24 - np.argmax(solid[:, :, ::-1], 2)) * 0.10, 0.0)
        self.underside = np.where(any_, np.argmax(solid, 2) * 0.10, 0.0)
        self.kind = np.full(self.shape, UNKNOWN)
        self.kind[floor] = OPEN_FLOOR
        self.kind[any_] = OBSTACLE
        self.kind[self.top >= 1.7] = WALL
        r = int(0.20 / cell)
        for x, y in walk:
            i, j = ((np.array([x, y]) - self.origin) / cell).astype(int)
            for a in range(-r, r + 1):
                for b in range(-r, r + 1):
                    if a * a + b * b <= r * r and 0 <= i + a < nx and 0 <= j + b < ny:
                        self.kind[i + a, j + b] = WALKED
        self.walk = walk

    def cells(self, kind: int) -> np.ndarray:
        """Centres of all cells of one kind."""
        return (np.argwhere(self.kind == kind) + 0.5) * self.cell + self.origin

    def near_walkable(self, xy: np.ndarray, reach: float = 0.6) -> np.ndarray:
        """True where a phone could plausibly be: within arm's reach of floor someone has walked on."""
        if not hasattr(self, "_near"):
            import cv2

            free = (self.kind != WALKED).astype(np.uint8)
            self._near = cv2.distanceTransform(free, cv2.DIST_L2, 5) * self.cell
        ij = np.floor((np.atleast_2d(xy) - self.origin) / self.cell).astype(int)
        ok = (ij >= 0).all(1) & (ij < self.shape).all(1)
        out = np.zeros(len(ij), bool)
        out[ok] = self._near[ij[ok, 0], ij[ok, 1]] <= reach
        return out

    def image(self, scale: int = 6) -> np.ndarray:
        import cv2

        colour = np.array([[30, 24, 18], [113, 204, 46], [58, 84, 28], [60, 160, 240], [255, 225, 92]], np.uint8)
        img = colour[self.kind].copy()
        low = (self.kind == OBSTACLE) & (self.top <= 0.55)
        img[low] = (70, 200, 240)
        return cv2.resize(img.transpose(1, 0, 2)[::-1], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    def pixel(self, xy, scale: int = 6) -> tuple[int, int]:
        i, j = (np.asarray(xy)[:2] - self.origin) / self.cell
        return int(i * scale), int((self.shape[1] - j) * scale)
