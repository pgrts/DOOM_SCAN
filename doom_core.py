"""DOOM_SCAN 2.5D heightmap core: WALKABLE (z = 0) + OOB_HEIGHT (measured z_max).

Pure Python standard library (zero external dependencies) so it runs identically
in host Python 3.10-3.14 and inside Blender 5.2 LTS (Python 3.13) / Blender 4.x.

Design:
  - 2.5 labels:
      1. WALKABLE (z = 0.0): carved from the Pixel 8a's 6DoF walking trail.
      2. OOB_HEIGHT (z_min..z_max): per-cell measured height from live WebXR
         ARCore depth-sensing (or an offline GTX 1660 point cloud), taking the
         90th-percentile height per cell so walls (~2.5m), couches (~0.85m),
         desks (~0.75m), and floor clutter (~0.25m) reconstruct 1:1 with zero
         manual tagging.
      3. Optional simple station boxes (post-pass carve-out labels on top of
         the solid 1:1 heightmap).

Coordinate conventions:
  - WebXR / Three.js input: right-handed, Y-up, -Z forward.
  - Blender / DOOM world:   right-handed, Z-up, +Y forward.
  - Rigid transform (+90 deg around X, det = +1, no mirroring):
        world_x = webxr_x
        world_y = -webxr_z
        world_z = webxr_y - floor_y
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

# 4 inches in meters: default minimum obstacle elevation above floor_y
OOB_HEIGHT_THRESHOLD_M = 0.1016

# Cell classification codes
CELL_UNMEASURED_OOB = 0
CELL_WALKABLE = 1
CELL_MEASURED_OOB = 2

# Tri-state Fog-of-War occupancy codes
OCC_UNKNOWN = -1
OCC_EMPTY = 0
OCC_SOLID = 1


@dataclass(frozen=True)
class WalkableSample:
    """Single 6DoF phone footprint point in Blender XY ground coordinates."""

    x: float
    y: float
    radius: float = 0.28
    t: float = 0.0


@dataclass(frozen=True)
class DepthSample:
    """Single measured 3D obstacle point (Blender XY + height above floor_y)."""

    x: float
    y: float
    z: float  # height above floor (meters)


@dataclass(frozen=True)
class StationBox:
    """Optional simple post-pass labeled bounding box carved on top of the 1:1 heightmap."""

    id: str
    label: str  # e.g. "couch", "desk", "bed", "station"
    x: float
    y: float
    z_min: float
    z_max: float
    size_x: float
    size_y: float
    yaw_rad: float = 0.0


@dataclass
class NormalizedScan:
    """Normalized 2.5D scan in Blender Z-up coordinates (floor at Z = 0)."""

    schema_version: str = "2.0"
    scan_id: str = "apartment_scan"
    updated_at: str = ""
    floor_y: float = 0.0
    oob_height_threshold_m: float = OOB_HEIGHT_THRESHOLD_M
    walkable: list[WalkableSample] = field(default_factory=list)
    depth_points: list[DepthSample] = field(default_factory=list)
    stations: list[StationBox] = field(default_factory=list)


@dataclass(frozen=True)
class BlockoutParams:
    """Clean parameterized controls for the 1:1 2.5D DOOM heightmap blockout."""

    cell_size: float = 0.10  # 10cm crisp corners & furniture edges
    walkable_radius: float = 0.28  # phone/body footprint radius
    capsule_max_step: float = 1.20
    oob_margin: float = 0.40  # outer border padding in meters
    height_quantize_m: float = 0.10  # vertical snap step so flat surfaces greedy-merge cleanly
    height_percentile: float = 0.90  # 90th-percentile height per cell (kills depth spikes)
    min_depth_hits: int = 1  # minimum depth samples in a cell to trust its height
    min_oob_height: float = OOB_HEIGHT_THRESHOLD_M  # ignore <4" noise on the floor
    max_oob_height: float = 2.80  # clamp ceiling/wall outlier spikes
    default_wall_height: float = 2.40  # fallback height for unmeasured outer OOB border
    unmeasured_oob_mode: str = "perimeter"  # "perimeter" | "solid" | "none"
    floor_thickness: float = 0.10
    include_stations: bool = True
    include_4in_curb: bool = False  # clean 1:1 geometry by default; optional neon curb
    hide_default_cube: bool = True  # hide Blender's default startup Cube at (0,0,0)
    center_origin: bool = False
    smooth_pinholes: bool = True
    smooth_heights: bool = True  # 3x3 edge-preserving median on measured heights
    collection_name: str = "DOOM_SCAN"
    doom_palette: str = "heightmap"  # "heightmap" | "iceblock" | "doom_classic"

    def clamped(self) -> "BlockoutParams":
        cell = max(0.05, min(0.50, float(self.cell_size)))
        rad = max(0.10, min(1.00, float(self.walkable_radius)))
        margin = max(cell, min(2.00, float(self.oob_margin)))
        q_step = max(0.02, min(0.50, float(self.height_quantize_m)))
        pct = max(0.50, min(0.99, float(self.height_percentile)))
        min_h = max(0.04, min(0.50, float(self.min_oob_height)))
        max_h = max(0.60, min(5.00, float(self.max_oob_height)))
        def_h = max(min_h, min(max_h, float(self.default_wall_height)))
        unm = (
            self.unmeasured_oob_mode
            if self.unmeasured_oob_mode in ("perimeter", "solid", "none")
            else "perimeter"
        )
        pal = (
            self.doom_palette
            if self.doom_palette in ("heightmap", "iceblock", "doom_classic")
            else "heightmap"
        )
        return BlockoutParams(
            cell_size=cell,
            walkable_radius=rad,
            capsule_max_step=max(0.1, min(5.0, float(self.capsule_max_step))),
            oob_margin=margin,
            height_quantize_m=q_step,
            height_percentile=pct,
            min_depth_hits=max(1, min(10, int(self.min_depth_hits))),
            min_oob_height=min_h,
            max_oob_height=max_h,
            default_wall_height=def_h,
            unmeasured_oob_mode=unm,
            floor_thickness=max(0.02, min(0.40, float(self.floor_thickness))),
            include_stations=bool(self.include_stations),
            include_4in_curb=bool(self.include_4in_curb),
            hide_default_cube=bool(self.hide_default_cube),
            center_origin=bool(self.center_origin),
            smooth_pinholes=bool(self.smooth_pinholes),
            smooth_heights=bool(self.smooth_heights),
            collection_name=str(self.collection_name or "DOOM_SCAN"),
            doom_palette=pal,
        )


@dataclass(frozen=True)
class HeightBlock:
    """Greedy-merged axis-aligned 2.5D prism (z_min..z_max) in world meters."""

    gx: int
    gy: int
    gw: int
    gh: int
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    z_min: float
    z_max: float
    measured: bool = True  # True = real depth-measured OOB_HEIGHT; False = unmeasured border wall

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def depth(self) -> float:
        return self.max_y - self.min_y

    @property
    def height(self) -> float:
        return self.z_max - self.z_min

    @property
    def center_x(self) -> float:
        return 0.5 * (self.min_x + self.max_x)

    @property
    def center_y(self) -> float:
        return 0.5 * (self.min_y + self.max_y)

    @property
    def area(self) -> float:
        return self.width * self.depth


@dataclass(frozen=True)
class WallSegment2D:
    """Merged boundary edge between WALKABLE and OOB (normal points into walkable)."""

    x0: float
    y0: float
    x1: float
    y1: float
    nx: float
    ny: float
    height: float

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)


@dataclass
class SolvedHeightmap:
    """Complete solved 2.5D WALKABLE + OOB_HEIGHT scan ready for Blender, 2D/3D preview, and AR."""

    params: BlockoutParams
    origin_x: float
    origin_y: float
    offset_x: float
    offset_y: float
    nx: int
    ny: int
    cell_size: float
    floor_y: float
    cell_kind: list[list[int]]  # CELL_UNMEASURED_OOB | CELL_WALKABLE | CELL_MEASURED_OOB
    cell_z_max: list[list[float]]  # quantized measured height (0.0 if walkable/unmeasured)
    walkable_blocks: list[HeightBlock]
    oob_blocks: list[HeightBlock]
    boundary_walls: list[WallSegment2D]
    stations: list[StationBox]
    path_points: list[tuple[float, float]]
    raw_depth_count: int

    def stats(self) -> dict[str, Any]:
        walk_cells = 0
        measured_oob_cells = 0
        unmeasured_oob_cells = 0
        max_measured_h = 0.0
        measured_heights: list[float] = []

        for gy in range(self.ny):
            row_k = self.cell_kind[gy]
            row_z = self.cell_z_max[gy]
            for gx in range(self.nx):
                k = row_k[gx]
                if k == CELL_WALKABLE:
                    walk_cells += 1
                elif k == CELL_MEASURED_OOB:
                    measured_oob_cells += 1
                    h = row_z[gx]
                    measured_heights.append(h)
                    if h > max_measured_h:
                        max_measured_h = h
                else:
                    unmeasured_oob_cells += 1

        cell_area = self.cell_size * self.cell_size
        measured_blocks = sum(1 for b in self.oob_blocks if b.measured)
        border_blocks = sum(1 for b in self.oob_blocks if not b.measured)
        distinct_heights = len({round(b.z_max, 2) for b in self.oob_blocks if b.measured})
        total_emitted_oob_cells = sum(b.gw * b.gh for b in self.oob_blocks)

        return {
            "grid_dimensions": [self.nx, self.ny],
            "cell_size_m": self.cell_size,
            "bounds_m": {
                "min_x": round(self.origin_x, 3),
                "min_y": round(self.origin_y, 3),
                "max_x": round(self.origin_x + self.nx * self.cell_size, 3),
                "max_y": round(self.origin_y + self.ny * self.cell_size, 3),
                "width": round(self.nx * self.cell_size, 3),
                "depth": round(self.ny * self.cell_size, 3),
            },
            "walkable_cells": walk_cells,
            "measured_oob_cells": measured_oob_cells,
            "unmeasured_oob_cells": unmeasured_oob_cells,
            "walkable_area_m2": round(walk_cells * cell_area, 2),
            "measured_oob_area_m2": round(measured_oob_cells * cell_area, 2),
            "walkable_blocks": len(self.walkable_blocks),
            "oob_blocks": len(self.oob_blocks),
            "measured_oob_blocks": measured_blocks,
            "border_oob_blocks": border_blocks,
            "distinct_height_levels": distinct_heights,
            "max_measured_height_m": round(max_measured_h, 2),
            "mean_measured_height_m": round(
                sum(measured_heights) / len(measured_heights), 2
            )
            if measured_heights
            else 0.0,
            "compression_ratio": round(
                total_emitted_oob_cells / max(1, len(self.oob_blocks)), 2
            ),
            "boundary_wall_segments": len(self.boundary_walls),
            "stations": len(self.stations),
            "depth_points_total": self.raw_depth_count,
            "path_samples": len(self.path_points),
        }

    def to_preview_dict(self) -> dict[str, Any]:
        """Compact JSON for the PC 2D/3D heightmap viewer."""
        return {
            "stats": self.stats(),
            "params": asdict(self.params),
            "walkable_blocks": [
                {
                    "min_x": round(b.min_x, 3),
                    "min_y": round(b.min_y, 3),
                    "max_x": round(b.max_x, 3),
                    "max_y": round(b.max_y, 3),
                }
                for b in self.walkable_blocks
            ],
            "oob_blocks": [
                {
                    "min_x": round(b.min_x, 3),
                    "min_y": round(b.min_y, 3),
                    "max_x": round(b.max_x, 3),
                    "max_y": round(b.max_y, 3),
                    "z_min": round(b.z_min, 3),
                    "z_max": round(b.z_max, 3),
                    "measured": b.measured,
                }
                for b in self.oob_blocks
            ],
            "boundary_walls": [
                {
                    "x0": round(w.x0, 3),
                    "y0": round(w.y0, 3),
                    "x1": round(w.x1, 3),
                    "y1": round(w.y1, 3),
                    "nx": w.nx,
                    "ny": w.ny,
                    "h": round(w.height, 2),
                }
                for w in self.boundary_walls
            ],
            "stations": [asdict(s) for s in self.stations],
            "path_points": [[round(x, 3), round(y, 3)] for x, y in self.path_points],
        }

    def to_ar_feedback_dict(self) -> dict[str, Any]:
        """Ultra-compact payload in WebXR Y-up coords for live AR 2.5D wireframe overlay."""
        ox, oy = self.offset_x, self.offset_y
        fy = self.floor_y

        # Each wall carries its ACTUAL measured height [x0, z0, x1, z1, h]
        ar_walls = [
            [
                round(w.x0 + ox, 3),
                round(-(w.y0 + oy), 3),
                round(w.x1 + ox, 3),
                round(-(w.y1 + oy), 3),
                round(w.height, 2),
            ]
            for w in self.boundary_walls
        ]

        # Top caps of largest measured OOB blocks (capped at 120 for 60fps mobile AR)
        measured_sorted = sorted(
            (b for b in self.oob_blocks if b.measured),
            key=lambda b: b.area,
            reverse=True,
        )[:120]
        ar_blocks = [
            [
                round(b.center_x + ox, 3),
                round(-(b.center_y + oy), 3),
                round(b.width, 3),
                round(b.depth, 3),
                round(b.z_max, 2),
            ]
            for b in measured_sorted
        ]

        st = self.stats()
        return {
            "floor_y": round(fy, 3),
            "walls": ar_walls,
            "blocks": ar_blocks,
            "stats": {
                "walkable_area_m2": st["walkable_area_m2"],
                "measured_oob_area_m2": st["measured_oob_area_m2"],
                "oob_blocks": st["oob_blocks"],
                "distinct_height_levels": st["distinct_height_levels"],
                "max_measured_height_m": st["max_measured_height_m"],
                "depth_points_total": st["depth_points_total"],
                "wall_segments": st["boundary_wall_segments"],
            },
        }


def webxr_xz_to_blender_xy(x: float, z: float) -> tuple[float, float]:
    """Convert WebXR (X right, -Z forward) ground point to Blender (X right, +Y forward)."""
    return float(x), -float(z)


def apply_scan_delta(existing_raw: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """Merge an incremental phone delta (walkable_append + depth_append) into raw scan JSON."""
    merged: dict[str, Any] = {
        "schema_version": "2.0",
        "scan_id": str(delta.get("scan_id", existing_raw.get("scan_id", "pixel8a_live"))),
        "coord_system": str(delta.get("coord_system", existing_raw.get("coord_system", "webxr_y_up"))),
        "floor_y": delta["floor_y"] if delta.get("floor_y") is not None else existing_raw.get("floor_y", 0.0),
        "oob_height_threshold_m": delta.get(
            "oob_height_threshold_m", existing_raw.get("oob_height_threshold_m", OOB_HEIGHT_THRESHOLD_M)
        ),
        "walkable": list(existing_raw.get("walkable", []) or []),
        "depth_points": list(existing_raw.get("depth_points", []) or []),
        "stations": list(existing_raw.get("stations", []) or []),
    }

    if delta.get("reset"):
        merged["walkable"] = []
        merged["depth_points"] = []
        merged["stations"] = []

    if isinstance(delta.get("walkable"), list):
        merged["walkable"] = list(delta["walkable"])
    if isinstance(delta.get("walkable_append"), list):
        merged["walkable"].extend(delta["walkable_append"])

    if isinstance(delta.get("depth_points"), list):
        merged["depth_points"] = list(delta["depth_points"])
    if isinstance(delta.get("depth_append"), list):
        merged["depth_points"].extend(delta["depth_append"])

    # Keep total raw depth points bounded (~60,000 pts = ~1.2MB) so JSON stays snappy
    if len(merged["depth_points"]) > 60_000:
        step = len(merged["depth_points"]) / 60_000
        merged["depth_points"] = [
            merged["depth_points"][int(i * step)] for i in range(60_000)
        ]

    if isinstance(delta.get("stations"), list):
        merged["stations"] = list(delta["stations"])
    if isinstance(delta.get("stations_append"), list):
        merged["stations"].extend(delta["stations_append"])

    return merged


def normalize_scan(raw: dict[str, Any]) -> NormalizedScan:
    """Parse WebXR v2.0 depth scans, legacy v1.0 scans, or Blender point-cloud scans."""
    coord_system = str(raw.get("coord_system", "webxr_y_up"))
    is_blender = coord_system == "blender_z_up"
    floor_y = float(raw.get("floor_y", 0.0) or 0.0)
    threshold = float(raw.get("oob_height_threshold_m", OOB_HEIGHT_THRESHOLD_M) or OOB_HEIGHT_THRESHOLD_M)

    def to_xy(px: float, py_or_z: float) -> tuple[float, float]:
        return (float(px), float(py_or_z)) if is_blender else webxr_xz_to_blender_xy(px, py_or_z)

    walkable_out: list[WalkableSample] = []
    for item in raw.get("walkable", []) or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            wx, wy = to_xy(float(item[0]), float(item[1]))
            rad = float(item[2]) if len(item) >= 3 else 0.28
            walkable_out.append(WalkableSample(x=wx, y=wy, radius=rad))
        elif isinstance(item, dict):
            px = float(item.get("x", 0.0))
            pz = float(item.get("y" if is_blender else "z", item.get("z", 0.0)))
            wx, wy = to_xy(px, pz)
            rad = float(item.get("r", item.get("radius", 0.28)))
            t = float(item.get("t", 0.0))
            walkable_out.append(WalkableSample(x=wx, y=wy, radius=rad, t=t))

    depth_out: list[DepthSample] = []
    for item in raw.get("depth_points", []) or []:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            # Compact format: [webxr_x, webxr_z, height_above_floor] (or [bx, by, bz] in blender_z_up)
            wx, wy = to_xy(float(item[0]), float(item[1]))
            h = float(item[2])
            if math.isfinite(wx) and math.isfinite(wy) and math.isfinite(h):
                depth_out.append(DepthSample(x=wx, y=wy, z=h))
        elif isinstance(item, dict):
            px = float(item.get("x", 0.0))
            pz = float(item.get("y" if is_blender else "z", item.get("z", 0.0)))
            wx, wy = to_xy(px, pz)
            h = float(item.get("h", item.get("z_max", item.get("height", 0.0))))
            if math.isfinite(wx) and math.isfinite(wy) and math.isfinite(h):
                depth_out.append(DepthSample(x=wx, y=wy, z=h))

    # Optional legacy/post-pass simple station bounding boxes
    stations_out: list[StationBox] = []
    for idx, entry in enumerate(raw.get("stations", []) or []):
        if not isinstance(entry, dict):
            continue
        center = entry.get("center", [entry.get("x", 0.0), entry.get("z", 0.0)])
        if isinstance(center, (list, tuple)) and len(center) >= 2:
            wx, wy = to_xy(float(center[0]), float(center[1]))
        else:
            wx, wy = 0.0, 0.0
        size = entry.get("size", [0.85, 0.85, 0.85])
        sx = float(size[0]) if len(size) >= 1 else 0.85
        sy = float(size[1]) if len(size) >= 2 else 0.85
        sz = float(size[2]) if len(size) >= 3 else 0.85
        z_min = float(entry.get("z_min", 0.0))
        z_max = float(entry.get("z_max", z_min + sz))
        stations_out.append(
            StationBox(
                id=str(entry.get("id", f"station_{idx + 1}")),
                label=str(entry.get("label", entry.get("class", "station"))),
                x=wx,
                y=wy,
                z_min=z_min,
                z_max=max(z_min + 0.05, z_max),
                size_x=max(0.10, sx),
                size_y=max(0.10, sy),
                yaw_rad=float(entry.get("yaw_rad", 0.0) or 0.0),
            )
        )

    return NormalizedScan(
        schema_version=str(raw.get("schema_version", "2.0")),
        scan_id=str(raw.get("scan_id", "apartment_scan")),
        updated_at=str(raw.get("updated_at", "")),
        floor_y=floor_y,
        oob_height_threshold_m=threshold,
        walkable=walkable_out,
        depth_points=depth_out,
        stations=stations_out,
    )


def load_scan_file(path: str | Path) -> NormalizedScan:
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return normalize_scan(raw)


def _point_to_segment_dist_sq(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    cx = ax + t * dx
    cy = ay + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.floor(pct * (len(s) - 1)))))
    return s[idx]


def _quantize_height(h: float, step: float) -> float:
    return round(round(h / step) * step, 4)


def greedy_merge_heightmap(
    height_key_grid: list[list[tuple[bool, float] | None]],
    origin_x: float,
    origin_y: float,
    cell_size: float,
) -> list[HeightBlock]:
    """Greedy maximal-rectangle merger grouped by (measured, quantized_z_max).

    Adjacent cells with the same quantized height merge into a single clean prism:
    a 2m couch at 0.85m becomes 1 box instead of 200 tiny 0.10m pillars!
    """
    ny = len(height_key_grid)
    nx = len(height_key_grid[0]) if ny else 0
    visited = [[False] * nx for _ in range(ny)]
    blocks: list[HeightBlock] = []

    for gy in range(ny):
        for gx in range(nx):
            if visited[gy][gx]:
                continue
            key = height_key_grid[gy][gx]
            if key is None:
                continue
            measured, z_max = key

            gw = 1
            while gx + gw < nx and not visited[gy][gx + gw] and height_key_grid[gy][gx + gw] == key:
                gw += 1

            gh = 1
            while gy + gh < ny:
                if all(
                    not visited[gy + gh][gx + dx] and height_key_grid[gy + gh][gx + dx] == key
                    for dx in range(gw)
                ):
                    gh += 1
                else:
                    break

            for dy in range(gh):
                for dx in range(gw):
                    visited[gy + dy][gx + dx] = True

            blocks.append(
                HeightBlock(
                    gx=gx,
                    gy=gy,
                    gw=gw,
                    gh=gh,
                    min_x=origin_x + gx * cell_size,
                    min_y=origin_y + gy * cell_size,
                    max_x=origin_x + (gx + gw) * cell_size,
                    max_y=origin_y + (gy + gh) * cell_size,
                    z_min=0.0,
                    z_max=z_max,
                    measured=measured,
                )
            )
    return blocks


def _extract_boundary_walls(
    cell_kind: list[list[int]],
    cell_z_max: list[list[float]],
    origin_x: float,
    origin_y: float,
    cell_size: float,
    default_wall_height: float,
) -> list[WallSegment2D]:
    """Extract & merge WALKABLE-to-OOB boundary edges tagged with adjacent OOB height."""
    ny = len(cell_kind)
    nx = len(cell_kind[0]) if ny else 0
    walls: list[WallSegment2D] = []

    def is_walk(gx: int, gy: int) -> bool:
        if gx < 0 or gy < 0 or gx >= nx or gy >= ny:
            return False
        return cell_kind[gy][gx] == CELL_WALKABLE

    def oob_h(gx: int, gy: int) -> float:
        if gx < 0 or gy < 0 or gx >= nx or gy >= ny:
            return default_wall_height
        z = cell_z_max[gy][gx]
        return z if z > 0.0 else default_wall_height

    # Horizontal boundary runs
    for gy in range(ny + 1):
        for normal_y in (1, -1):
            run_start: int | None = None
            run_h = 0.0
            for gx in range(nx + 1):
                has_edge = False
                edge_h = 0.0
                if gx < nx:
                    if normal_y == 1:
                        has_edge = is_walk(gx, gy) and not is_walk(gx, gy - 1)
                        edge_h = oob_h(gx, gy - 1) if has_edge else 0.0
                    else:
                        has_edge = is_walk(gx, gy - 1) and not is_walk(gx, gy)
                        edge_h = oob_h(gx, gy) if has_edge else 0.0
                if has_edge and run_start is None:
                    run_start = gx
                    run_h = edge_h
                elif has_edge and run_start is not None and abs(edge_h - run_h) > 0.05:
                    y = origin_y + gy * cell_size
                    walls.append(
                        WallSegment2D(
                            x0=origin_x + run_start * cell_size,
                            y0=y,
                            x1=origin_x + gx * cell_size,
                            y1=y,
                            nx=0.0,
                            ny=float(normal_y),
                            height=run_h,
                        )
                    )
                    run_start = gx
                    run_h = edge_h
                elif not has_edge and run_start is not None:
                    y = origin_y + gy * cell_size
                    walls.append(
                        WallSegment2D(
                            x0=origin_x + run_start * cell_size,
                            y0=y,
                            x1=origin_x + gx * cell_size,
                            y1=y,
                            nx=0.0,
                            ny=float(normal_y),
                            height=run_h,
                        )
                    )
                    run_start = None

    # Vertical boundary runs
    for gx in range(nx + 1):
        for normal_x in (1, -1):
            run_start = None
            run_h = 0.0
            for gy in range(ny + 1):
                has_edge = False
                edge_h = 0.0
                if gy < ny:
                    if normal_x == 1:
                        has_edge = is_walk(gx, gy) and not is_walk(gx - 1, gy)
                        edge_h = oob_h(gx - 1, gy) if has_edge else 0.0
                    else:
                        has_edge = is_walk(gx - 1, gy) and not is_walk(gx, gy)
                        edge_h = oob_h(gx, gy) if has_edge else 0.0
                if has_edge and run_start is None:
                    run_start = gy
                    run_h = edge_h
                elif has_edge and run_start is not None and abs(edge_h - run_h) > 0.05:
                    x = origin_x + gx * cell_size
                    walls.append(
                        WallSegment2D(
                            x0=x,
                            y0=origin_y + run_start * cell_size,
                            x1=x,
                            y1=origin_y + gy * cell_size,
                            nx=float(normal_x),
                            ny=0.0,
                            height=run_h,
                        )
                    )
                    run_start = gy
                    run_h = edge_h
                elif not has_edge and run_start is not None:
                    x = origin_x + gx * cell_size
                    walls.append(
                        WallSegment2D(
                            x0=x,
                            y0=origin_y + run_start * cell_size,
                            x1=x,
                            y1=origin_y + gy * cell_size,
                            nx=float(normal_x),
                            ny=0.0,
                            height=run_h,
                        )
                    )
                    run_start = None

    return walls


def solve_heightmap(
    scan: NormalizedScan,
    params: BlockoutParams | None = None,
) -> SolvedHeightmap:
    """Solve crisp 2.5D WALKABLE (z = 0) + OOB_HEIGHT (90th-percentile z_max) heightmap."""
    p = (params or BlockoutParams()).clamped()
    cell = p.cell_size

    xs: list[float] = []
    ys: list[float] = []
    for w in scan.walkable:
        r = max(p.walkable_radius, w.radius)
        xs.extend([w.x - r, w.x + r])
        ys.extend([w.y - r, w.y + r])
    for dp in scan.depth_points:
        if p.min_oob_height <= dp.z <= p.max_oob_height + 0.5:
            xs.append(dp.x)
            ys.append(dp.y)
    for st in scan.stations:
        half = 0.5 * math.hypot(st.size_x, st.size_y)
        xs.extend([st.x - half, st.x + half])
        ys.extend([st.y - half, st.y + half])

    if not xs:
        xs = [-1.0, 1.0]
        ys = [-1.0, 1.0]

    raw_min_x, raw_max_x = min(xs), max(xs)
    raw_min_y, raw_max_y = min(ys), max(ys)

    offset_x = 0.5 * (raw_min_x + raw_max_x) if p.center_origin else 0.0
    offset_y = 0.5 * (raw_min_y + raw_max_y) if p.center_origin else 0.0

    origin_x = math.floor((raw_min_x - offset_x - p.oob_margin) / cell) * cell
    origin_y = math.floor((raw_min_y - offset_y - p.oob_margin) / cell) * cell
    max_x = math.ceil((raw_max_x - offset_x + p.oob_margin) / cell) * cell
    max_y = math.ceil((raw_max_y - offset_y + p.oob_margin) / cell) * cell

    nx = max(3, int(round((max_x - origin_x) / cell)))
    ny = max(3, int(round((max_y - origin_y) / cell)))

    # Cap pathological grids (e.g. tracking glitch)
    if nx * ny > 160_000:
        scale = math.sqrt((nx * ny) / 160_000)
        cell = round(cell * scale, 3)
        nx = max(3, int(math.ceil((max_x - origin_x) / cell)))
        ny = max(3, int(math.ceil((max_y - origin_y) / cell)))

    cell_kind: list[list[int]] = [[CELL_UNMEASURED_OOB] * nx for _ in range(ny)]
    cell_z_max: list[list[float]] = [[0.0] * nx for _ in range(ny)]

    shifted_walk = [
        WalkableSample(
            x=w.x - offset_x,
            y=w.y - offset_y,
            radius=max(p.walkable_radius, w.radius),
            t=w.t,
        )
        for w in scan.walkable
    ]

    # 1. Carve WALKABLE disks + swept capsules between consecutive breadcrumbs
    def stamp_disk(cx: float, cy: float, radius: float) -> None:
        r_sq = radius * radius
        gx0 = max(1, int(math.floor((cx - radius - origin_x) / cell)))
        gx1 = min(nx - 2, int(math.ceil((cx + radius - origin_x) / cell)))
        gy0 = max(1, int(math.floor((cy - radius - origin_y) / cell)))
        gy1 = min(ny - 2, int(math.ceil((cy + radius - origin_y) / cell)))
        for gy in range(gy0, gy1 + 1):
            py = origin_y + (gy + 0.5) * cell
            dy_sq = (py - cy) ** 2
            row = cell_kind[gy]
            for gx in range(gx0, gx1 + 1):
                px = origin_x + (gx + 0.5) * cell
                if (px - cx) ** 2 + dy_sq <= r_sq:
                    row[gx] = CELL_WALKABLE

    def stamp_capsule(ax: float, ay: float, bx: float, by: float, radius: float) -> None:
        r_sq = radius * radius
        gx0 = max(1, int(math.floor((min(ax, bx) - radius - origin_x) / cell)))
        gx1 = min(nx - 2, int(math.ceil((max(ax, bx) + radius - origin_x) / cell)))
        gy0 = max(1, int(math.floor((min(ay, by) - radius - origin_y) / cell)))
        gy1 = min(ny - 2, int(math.ceil((max(ay, by) + radius - origin_y) / cell)))
        for gy in range(gy0, gy1 + 1):
            py = origin_y + (gy + 0.5) * cell
            row = cell_kind[gy]
            for gx in range(gx0, gx1 + 1):
                if row[gx] == CELL_WALKABLE:
                    continue
                px = origin_x + (gx + 0.5) * cell
                if _point_to_segment_dist_sq(px, py, ax, ay, bx, by) <= r_sq:
                    row[gx] = CELL_WALKABLE

    prev: WalkableSample | None = None
    for s in shifted_walk:
        stamp_disk(s.x, s.y, s.radius)
        if prev is not None:
            step = math.hypot(s.x - prev.x, s.y - prev.y)
            if 0.01 < step <= p.capsule_max_step:
                stamp_capsule(prev.x, prev.y, s.x, s.y, min(prev.radius, s.radius))
        prev = s

    # Fill isolated 1-cell pinholes surrounded on all 4 cardinal sides by WALKABLE
    if p.smooth_pinholes:
        pinholes: list[tuple[int, int]] = []
        for gy in range(1, ny - 1):
            for gx in range(1, nx - 1):
                if cell_kind[gy][gx] != CELL_WALKABLE:
                    if (
                        cell_kind[gy - 1][gx] == CELL_WALKABLE
                        and cell_kind[gy + 1][gx] == CELL_WALKABLE
                        and cell_kind[gy][gx - 1] == CELL_WALKABLE
                        and cell_kind[gy][gx + 1] == CELL_WALKABLE
                    ):
                        pinholes.append((gx, gy))
        for gx, gy in pinholes:
            cell_kind[gy][gx] = CELL_WALKABLE

    # 2. Bin real 3D depth points into (gx, gy) cells outside WALKABLE
    #    and compute 90th-percentile z_max per cell!
    buckets: dict[tuple[int, int], list[float]] = {}
    for dp in scan.depth_points:
        if dp.z < p.min_oob_height:
            continue
        clamped_z = min(p.max_oob_height, dp.z)
        gx = int(math.floor((dp.x - offset_x - origin_x) / cell))
        gy = int(math.floor((dp.y - offset_y - origin_y) / cell))
        if 0 <= gx < nx and 0 <= gy < ny:
            if cell_kind[gy][gx] == CELL_WALKABLE:
                # Walkable trail always wins (prevents stray body/hand depth hits blocking floor)
                continue
            key = (gx, gy)
            lst = buckets.get(key)
            if lst is None:
                buckets[key] = [clamped_z]
            elif len(lst) < 64:
                lst.append(clamped_z)

    raw_measured_z: list[list[float]] = [[0.0] * nx for _ in range(ny)]
    for (gx, gy), heights in buckets.items():
        if len(heights) < p.min_depth_hits:
            continue
        h_val = _percentile(heights, p.height_percentile)
        if h_val >= p.min_oob_height:
            cell_kind[gy][gx] = CELL_MEASURED_OOB
            raw_measured_z[gy][gx] = h_val

    # Edge-preserving 3x3 median filter over measured OOB cells kills ARCore depth speckle
    for gy in range(ny):
        for gx in range(nx):
            if cell_kind[gy][gx] != CELL_MEASURED_OOB:
                continue
            if p.smooth_heights:
                nbrs: list[float] = []
                for dy in (-1, 0, 1):
                    ny_i = gy + dy
                    if ny_i < 0 or ny_i >= ny:
                        continue
                    for dx in (-1, 0, 1):
                        nx_i = gx + dx
                        if 0 <= nx_i < nx and cell_kind[ny_i][nx_i] == CELL_MEASURED_OOB:
                            nbrs.append(raw_measured_z[ny_i][nx_i])
                nbrs.sort()
                h_smooth = nbrs[len(nbrs) // 2]
            else:
                h_smooth = raw_measured_z[gy][gx]
            cell_z_max[gy][gx] = _quantize_height(h_smooth, p.height_quantize_m)

    # 3. Greedy-merge WALKABLE floor blocks
    walk_key_grid: list[list[tuple[bool, float] | None]] = [
        [(True, 0.0) if cell_kind[gy][gx] == CELL_WALKABLE else None for gx in range(nx)]
        for gy in range(ny)
    ]
    walkable_blocks = greedy_merge_heightmap(walk_key_grid, origin_x, origin_y, cell)

    # 4. Build OOB height key grid (real measured heights + optional unmeasured border)
    oob_key_grid: list[list[tuple[bool, float] | None]] = [[None] * nx for _ in range(ny)]
    has_any_depth = len(buckets) > 0
    default_q_h = _quantize_height(p.default_wall_height, p.height_quantize_m)

    # Determine which unmeasured cells are within 1-2 cells of walkable (for perimeter mode)
    for gy in range(ny):
        for gx in range(nx):
            k = cell_kind[gy][gx]
            if k == CELL_MEASURED_OOB:
                oob_key_grid[gy][gx] = (True, cell_z_max[gy][gx])
            elif k == CELL_UNMEASURED_OOB:
                if p.unmeasured_oob_mode == "solid":
                    oob_key_grid[gy][gx] = (False, default_q_h)
                elif p.unmeasured_oob_mode == "perimeter":
                    # Only emit unmeasured border wall right next to WALKABLE (or if zero depth yet)
                    near_walk = False
                    rad_cells = 1 if has_any_depth else 2
                    for dy in range(-rad_cells, rad_cells + 1):
                        ny_i = gy + dy
                        if ny_i < 0 or ny_i >= ny:
                            continue
                        row_k = cell_kind[ny_i]
                        for dx in range(-rad_cells, rad_cells + 1):
                            nx_i = gx + dx
                            if 0 <= nx_i < nx and row_k[nx_i] == CELL_WALKABLE:
                                near_walk = True
                                break
                        if near_walk:
                            break
                    if near_walk:
                        oob_key_grid[gy][gx] = (False, default_q_h)
                # "none" -> omit unmeasured cells entirely (100% pure depth-measured OOB!)

    oob_blocks = greedy_merge_heightmap(oob_key_grid, origin_x, origin_y, cell)

    # 5. Extract merged boundary walls tagged with actual adjacent OOB height
    boundary_walls = _extract_boundary_walls(
        cell_kind, cell_z_max, origin_x, origin_y, cell, default_q_h
    )

    shifted_stations = (
        [
            StationBox(
                id=s.id,
                label=s.label,
                x=s.x - offset_x,
                y=s.y - offset_y,
                z_min=s.z_min,
                z_max=s.z_max,
                size_x=s.size_x,
                size_y=s.size_y,
                yaw_rad=s.yaw_rad,
            )
            for s in scan.stations
        ]
        if p.include_stations
        else []
    )

    return SolvedHeightmap(
        params=p,
        origin_x=origin_x,
        origin_y=origin_y,
        offset_x=offset_x,
        offset_y=offset_y,
        nx=nx,
        ny=ny,
        cell_size=cell,
        floor_y=scan.floor_y,
        cell_kind=cell_kind,
        cell_z_max=cell_z_max,
        walkable_blocks=walkable_blocks,
        oob_blocks=oob_blocks,
        boundary_walls=boundary_walls,
        stations=shifted_stations,
        path_points=[(w.x, w.y) for w in shifted_walk],
        raw_depth_count=len(scan.depth_points),
    )


# Backwards-compatible alias
solve_blockout = solve_heightmap


def ingest_point_cloud_to_depth_points(
    points_xyz: list[list[float]],
    floor_z: float = 0.0,
    coord_system: str = "blender_z_up",
    min_h: float = OOB_HEIGHT_THRESHOLD_M,
    max_h: float = 3.0,
) -> list[list[float]]:
    """Convert an offline depth/point-cloud array (e.g. Depth Anything / VGGT / MASt3R)
    into compact [webxr_x, webxr_z, height] depth_points ready for apartment_scan.json."""
    out: list[list[float]] = []
    for pt in points_xyz:
        if len(pt) < 3:
            continue
        if coord_system == "blender_z_up":
            wx, wy, wz = float(pt[0]), float(pt[1]), float(pt[2])
            h = wz - floor_z
            if min_h <= h <= max_h:
                out.append([round(wx, 3), round(-wy, 3), round(h, 3)])
        else:
            wx, wy, wz = float(pt[0]), float(pt[1]), float(pt[2])
            h = wy - floor_z
            if min_h <= h <= max_h:
                out.append([round(wx, 3), round(wz, 3), round(h, 3)])
    return out


def generate_sample_apartment_scan() -> dict[str, Any]:
    """Build a realistic 2.5D sample apartment with real multi-height depth_points:
    walls (~2.5m), bookshelf (~1.8m), couch (~0.85m), desk (~0.75m), bed (~0.60m),
    coffee table (~0.45m), and floor clutter (~0.25m)."""
    walkable: list[dict[str, Any]] = []
    depth_points: list[list[float]] = []
    t = 0.0

    def walk_segment(x0: float, z0: float, x1: float, z1: float, step: float = 0.16) -> None:
        nonlocal t
        dist = math.hypot(x1 - x0, z1 - z0)
        n = max(1, int(math.ceil(dist / step)))
        for i in range(n + 1):
            u = i / n
            walkable.append(
                {
                    "x": round(x0 + (x1 - x0) * u, 3),
                    "z": round(z0 + (z1 - z0) * u, 3),
                    "r": 0.28,
                    "t": round(t, 2),
                }
            )
            t += 0.2

    def fill_depth_box(
        min_x: float, max_x: float, min_z: float, max_z: float, height: float, step: float = 0.10
    ) -> None:
        """Populate realistic WebXR depth hits over an obstacle footprint (WebXR X, Z, height)."""
        nx_s = max(1, int(round((max_x - min_x) / step)))
        nz_s = max(1, int(round((max_z - min_z) / step)))
        for ix in range(nx_s + 1):
            x = min_x + (max_x - min_x) * (ix / max(1, nx_s))
            for iz in range(nz_s + 1):
                z = min_z + (max_z - min_z) * (iz / max(1, nz_s))
                # Slight realistic sensor jitter (+/- 1cm)
                jitter = ((ix * 7 + iz * 13) % 5 - 2) * 0.005
                depth_points.append([round(x, 3), round(z, 3), round(max(0.12, height + jitter), 3)])

    # Entry hallway -> living room loop around coffee table -> doorway -> bedroom
    walk_segment(0.0, 0.0, 0.0, -1.8)
    walk_segment(0.0, -1.8, 2.8, -1.8)
    walk_segment(2.8, -1.8, 2.8, -4.4)
    walk_segment(2.8, -4.4, 0.2, -4.4)
    walk_segment(0.2, -4.4, 0.2, -2.0)
    walk_segment(0.2, -2.0, 2.4, -2.0)
    walk_segment(2.4, -2.0, 2.4, -2.5)
    walk_segment(2.4, -2.5, 0.2, -2.5)
    # Doorway into bedroom
    walk_segment(2.8, -3.2, 4.3, -3.2)
    walk_segment(4.3, -3.2, 4.3, -1.5)
    walk_segment(4.3, -1.5, 5.2, -1.5)
    walk_segment(5.2, -1.5, 5.2, -4.2)
    walk_segment(5.2, -4.2, 4.3, -4.2)
    walk_segment(4.3, -4.2, 4.3, -3.2)

    # 1. Outer & divider walls (2.50m)
    fill_depth_box(-0.70, -0.45, -5.60, 0.40, 2.50)  # West wall
    fill_depth_box(6.75, 7.00, -5.60, -0.60, 2.50)   # East wall
    fill_depth_box(-0.70, 7.00, -5.60, -5.35, 2.50)  # North/back wall
    fill_depth_box(-0.70, 3.40, -1.30, -1.05, 2.50)  # Hallway divider
    fill_depth_box(3.30, 3.60, -5.35, -3.65, 2.50)   # Bedroom divider south of doorway
    fill_depth_box(3.30, 3.60, -2.75, -0.60, 2.50)   # Bedroom divider north of doorway
    fill_depth_box(3.30, 7.00, -0.85, -0.60, 2.50)   # Bedroom front wall

    # 2. Real measured furniture heights (NO prop templates — pure 1:1 heightmap!)
    fill_depth_box(0.55, 2.45, -5.30, -4.65, 0.85)   # Couch (0.85m, with back cushion 0.95m)
    fill_depth_box(0.55, 2.45, -5.30, -5.05, 0.95)
    fill_depth_box(0.95, 2.05, -3.80, -3.15, 0.45)   # Coffee table in center of room (0.45m)
    fill_depth_box(-0.42, -0.02, -3.85, -3.15, 0.80) # Armchair (0.80m)
    fill_depth_box(2.15, 3.15, -1.55, -1.20, 1.80)   # Bookshelf (1.80m)
    fill_depth_box(5.55, 6.72, -4.05, -2.05, 0.60)   # Bed (0.60m)
    fill_depth_box(4.20, 5.50, -1.25, -0.85, 0.75)   # Desk (0.75m)
    fill_depth_box(0.30, 0.85, -0.95, -0.20, 0.25)   # Floor clutter / shoe rack (0.25m)

    return {
        "schema_version": "2.0",
        "scan_id": "sample_apartment_25d",
        "coord_system": "webxr_y_up",
        "floor_y": -1.25,
        "oob_height_threshold_m": OOB_HEIGHT_THRESHOLD_M,
        "walkable": walkable,
        "depth_points": depth_points,
        "stations": [],
    }


@dataclass(frozen=True)
class VerticalSpanBlock:
    """3D vertical span prism preserving overhangs, doorway portals, and furniture clearances."""

    gx: int
    gy: int
    gw: int
    gh: int
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    z_min: float
    z_max: float
    kind: str  # "overhang" | "under_furniture_clearance" | "doorway_portal" | "furniture_top"
    headroom_below_m: float = 0.0
    label: str = ""

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def depth(self) -> float:
        return self.max_y - self.min_y

    @property
    def height(self) -> float:
        return self.z_max - self.z_min

    @property
    def center_x(self) -> float:
        return 0.5 * (self.min_x + self.max_x)

    @property
    def center_y(self) -> float:
        return 0.5 * (self.min_y + self.max_y)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gx": self.gx,
            "gy": self.gy,
            "gw": self.gw,
            "gh": self.gh,
            "min_x": round(self.min_x, 3),
            "min_y": round(self.min_y, 3),
            "max_x": round(self.max_x, 3),
            "max_y": round(self.max_y, 3),
            "z_min": round(self.z_min, 3),
            "z_max": round(self.z_max, 3),
            "width": round(self.width, 3),
            "depth": round(self.depth, 3),
            "height": round(self.height, 3),
            "center_x": round(self.center_x, 3),
            "center_y": round(self.center_y, 3),
            "kind": self.kind,
            "headroom_below_m": round(self.headroom_below_m, 3),
            "label": self.label,
        }


@dataclass(frozen=True)
class HeadroomAnalysis:
    """Walkable, OOB, overhang, corridor-width, toy-soldier & Fog-of-War clearance report."""

    agent_standing_height_m: float
    agent_crouch_height_m: float
    ceiling_height_m: float
    standing_walkable_area_m2: float
    crouch_only_area_m2: float
    under_furniture_clearance_area_m2: float
    blocked_headroom_cells: int
    min_corridor_width_m: float
    overhang_blocks: list[VerticalSpanBlock]
    furniture_clearances: list[dict[str, Any]]
    quality_score: float
    warnings: list[str]
    toy_soldier_height_m: float = 0.11
    toy_soldier_radius_m: float = 0.035
    toy_soldier_under_furniture_area_m2: float = 0.0
    occupancy_summary: dict[str, int] = field(default_factory=dict)
    nbv_prompts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_standing_height_m": round(self.agent_standing_height_m, 3),
            "agent_crouch_height_m": round(self.agent_crouch_height_m, 3),
            "ceiling_height_m": round(self.ceiling_height_m, 3),
            "standing_walkable_area_m2": round(self.standing_walkable_area_m2, 3),
            "crouch_only_area_m2": round(self.crouch_only_area_m2, 3),
            "under_furniture_clearance_area_m2": round(self.under_furniture_clearance_area_m2, 3),
            "blocked_headroom_cells": int(self.blocked_headroom_cells),
            "min_corridor_width_m": round(self.min_corridor_width_m, 3),
            "overhang_blocks": [blk.to_dict() for blk in self.overhang_blocks],
            "furniture_clearances": list(self.furniture_clearances),
            "quality_score": round(self.quality_score, 4),
            "warnings": list(self.warnings),
            "toy_soldier_height_m": round(self.toy_soldier_height_m, 3),
            "toy_soldier_radius_m": round(self.toy_soldier_radius_m, 3),
            "toy_soldier_under_furniture_area_m2": round(
                self.toy_soldier_under_furniture_area_m2, 3
            ),
            "occupancy_summary": dict(self.occupancy_summary),
            "nbv_prompts": list(self.nbv_prompts),
        }


def _coerce_blockout_params(params: BlockoutParams | dict[str, Any] | None) -> BlockoutParams:
    if params is None:
        return BlockoutParams().clamped()
    if isinstance(params, BlockoutParams):
        return params.clamped()
    if isinstance(params, dict):
        valid_names = {f.name for f in fields(BlockoutParams)}
        filtered = {k: v for k, v in params.items() if k in valid_names}
        return BlockoutParams(**filtered).clamped()
    raise TypeError(f"Expected BlockoutParams, dict, or None, got {type(params).__name__}")


def _greedy_merge_vertical_spans(
    span_grid: list[list[tuple[str, float, float, float, str] | None]],
    origin_x: float,
    origin_y: float,
    cell_size: float,
) -> list[VerticalSpanBlock]:
    """Greedy maximal-rectangle merger for vertical span cells."""
    ny = len(span_grid)
    nx = len(span_grid[0]) if ny else 0
    visited = [[False] * nx for _ in range(ny)]
    blocks: list[VerticalSpanBlock] = []

    for gy in range(ny):
        for gx in range(nx):
            if visited[gy][gx]:
                continue
            key = span_grid[gy][gx]
            if key is None:
                continue
            kind, z_min, z_max, headroom_below, label = key

            gw = 1
            while gx + gw < nx and not visited[gy][gx + gw] and span_grid[gy][gx + gw] == key:
                gw += 1

            gh = 1
            while gy + gh < ny:
                if all(
                    not visited[gy + gh][gx + dx] and span_grid[gy + gh][gx + dx] == key
                    for dx in range(gw)
                ):
                    gh += 1
                else:
                    break

            for dy in range(gh):
                for dx in range(gw):
                    visited[gy + dy][gx + dx] = True

            blocks.append(
                VerticalSpanBlock(
                    gx=gx,
                    gy=gy,
                    gw=gw,
                    gh=gh,
                    min_x=origin_x + gx * cell_size,
                    min_y=origin_y + gy * cell_size,
                    max_x=origin_x + (gx + gw) * cell_size,
                    max_y=origin_y + (gy + gh) * cell_size,
                    z_min=z_min,
                    z_max=z_max,
                    kind=kind,
                    headroom_below_m=headroom_below,
                    label=label,
                )
            )
    return blocks


def _compute_oob_distance_field(cell_kind: list[list[int]]) -> list[list[float]]:
    """Compute exact 2D Euclidean distance (in cells) from each WALKABLE cell to nearest OOB."""
    ny = len(cell_kind)
    nx = len(cell_kind[0]) if ny else 0
    inf = 1e9
    dist_sq: list[list[float]] = [[inf] * nx for _ in range(ny)]
    nearest: list[list[tuple[int, int] | None]] = [[None] * nx for _ in range(ny)]
    q: deque[tuple[int, int]] = deque()

    for gy in range(ny):
        row = cell_kind[gy]
        for gx in range(nx):
            if row[gx] != CELL_WALKABLE:
                dist_sq[gy][gx] = 0.0
                nearest[gy][gx] = (gx, gy)
                q.append((gx, gy))

    while q:
        cx, cy = q.popleft()
        seed = nearest[cy][cx]
        if seed is None:
            continue
        sx, sy = seed
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx_i = cx + dx
            ny_i = cy + dy
            if 0 <= nx_i < nx and 0 <= ny_i < ny:
                d2 = float((nx_i - sx) * (nx_i - sx) + (ny_i - sy) * (ny_i - sy))
                if d2 + 1e-9 < dist_sq[ny_i][nx_i]:
                    dist_sq[ny_i][nx_i] = d2
                    nearest[ny_i][nx_i] = seed
                    q.append((nx_i, ny_i))

    return [
        [math.sqrt(dist_sq[gy][gx]) if dist_sq[gy][gx] < inf * 0.5 else 0.0 for gx in range(nx)]
        for gy in range(ny)
    ]


def _infer_furniture_label_from_height(z_max: float, area_m2: float) -> str:
    if 0.68 <= z_max <= 0.80:
        return "desk_or_table"
    if 0.81 <= z_max <= 1.05:
        return "couch_or_counter"
    if 0.52 <= z_max < 0.68 and area_m2 >= 0.80:
        return "bed"
    if 0.35 <= z_max <= 0.51:
        return "chair_or_coffee_table"
    if 1.40 <= z_max <= 2.05:
        return "bookshelf_or_cabinet"
    return "furniture_obstacle"


def _aabb_gap_2d(
    a_min_x: float,
    a_min_y: float,
    a_max_x: float,
    a_max_y: float,
    b_min_x: float,
    b_min_y: float,
    b_max_x: float,
    b_max_y: float,
) -> float:
    dx = max(0.0, max(a_min_x - b_max_x, b_min_x - a_max_x))
    dy = max(0.0, max(a_min_y - b_max_y, b_min_y - a_max_y))
    return math.hypot(dx, dy)


def analyze_walkable_headroom(
    scan: NormalizedScan | dict[str, Any],
    params: BlockoutParams | dict[str, Any] | None = None,
    agent_height_m: float = 1.75,
    crouch_height_m: float = 0.90,
    toy_soldier_height_m: float = 0.11,
    toy_soldier_radius_m: float = 0.035,
) -> HeadroomAnalysis:
    """Analyze walkable headroom, overhangs, under-furniture clearances, toy-soldier
    crawlspaces (10-12cm AR NPC), tri-state Fog-of-War occupancy, and corridor widths.
    """
    norm_scan = normalize_scan(scan) if isinstance(scan, dict) else scan
    p = _coerce_blockout_params(params)
    stand_h = max(0.50, float(agent_height_m))
    crouch_h = max(0.30, min(stand_h, float(crouch_height_m)))
    toy_h = max(0.04, float(toy_soldier_height_m))
    toy_r = max(0.01, float(toy_soldier_radius_m))

    solved = solve_heightmap(norm_scan, p)
    nx, ny, cell = solved.nx, solved.ny, solved.cell_size
    cell_area = cell * cell

    # 1. Estimate room ceiling height from measured tall walls/ceiling or fallback
    tall_zs = [
        solved.cell_z_max[gy][gx]
        for gy in range(ny)
        for gx in range(nx)
        if solved.cell_kind[gy][gx] == CELL_MEASURED_OOB and solved.cell_z_max[gy][gx] >= 2.05
    ]
    if tall_zs:
        ceiling_h = _percentile(tall_zs, 0.90)
    else:
        raw_tall = [dp.z for dp in norm_scan.depth_points if dp.z >= 2.05]
        if raw_tall:
            ceiling_h = min(p.max_oob_height, _percentile(raw_tall, 0.90))
        else:
            ceiling_h = max(p.default_wall_height, 2.40)

    # 2. Bin ALL depth points per cell (including overhead hits above WALKABLE cells
    #    and low-Z ground-contact hits for Fog-of-War occupancy classification)
    all_buckets: dict[tuple[int, int], list[float]] = {}
    low_z_observed_cells: set[tuple[int, int]] = set()
    for dp in norm_scan.depth_points:
        gx = int(math.floor((dp.x - solved.offset_x - solved.origin_x) / cell))
        gy = int(math.floor((dp.y - solved.offset_y - solved.origin_y) / cell))
        if not (0 <= gx < nx and 0 <= gy < ny):
            continue
        if 0.0 <= dp.z <= 0.30:
            low_z_observed_cells.add((gx, gy))
        if dp.z < p.min_oob_height:
            continue
        clamped_z = min(max(p.max_oob_height, ceiling_h + 0.5), dp.z)
        lst = all_buckets.get((gx, gy))
        if lst is None:
            all_buckets[(gx, gy)] = [clamped_z]
        elif len(lst) < 96:
            lst.append(clamped_z)

    # Tri-state Fog-of-War occupancy grid (OCC_UNKNOWN | OCC_EMPTY | OCC_SOLID)
    occ_grid: list[list[int]] = [[OCC_UNKNOWN] * nx for _ in range(ny)]
    for gy in range(ny):
        for gx in range(nx):
            k = solved.cell_kind[gy][gx]
            if k == CELL_WALKABLE:
                occ_grid[gy][gx] = OCC_EMPTY
            elif k == CELL_MEASURED_OOB:
                # Ground-contact measured cells are SOLID; top-only elevated cells remain
                # UNKNOWN underneath until low-Z rays confirm legs or empty space!
                if (gx, gy) in low_z_observed_cells or solved.cell_z_max[gy][gx] <= 0.32:
                    occ_grid[gy][gx] = OCC_SOLID
                else:
                    occ_grid[gy][gx] = OCC_UNKNOWN
            else:
                occ_grid[gy][gx] = OCC_UNKNOWN

    cell_headroom_cap: list[list[float]] = [[ceiling_h] * nx for _ in range(ny)]
    span_grid: list[list[tuple[str, float, float, float, str] | None]] = [
        [None] * nx for _ in range(ny)
    ]
    under_clearance_cells: set[tuple[int, int]] = set()
    toy_under_clearance_cells: set[tuple[int, int]] = set()
    q_step = max(0.05, min(0.10, p.height_quantize_m))

    for (gx, gy), zs in all_buckets.items():
        zs_sorted = sorted(zs)
        z_min_occ = _percentile(zs_sorted, 0.10) if len(zs_sorted) >= 4 else zs_sorted[0]
        z_max_occ = _percentile(zs_sorted, p.height_percentile)
        is_walk = solved.cell_kind[gy][gx] == CELL_WALKABLE

        gap_z_low = 0.0
        gap_z_high = 0.0
        max_gap = 0.0
        for idx in range(len(zs_sorted) - 1):
            g = zs_sorted[idx + 1] - zs_sorted[idx]
            if g > max_gap:
                max_gap = g
                gap_z_low = zs_sorted[idx]
                gap_z_high = zs_sorted[idx + 1]

        if is_walk:
            # Filter out 1-cell lateral grazing spills from immediately adjacent
            # furniture/wall cells at the exact same flat height (thin surface hit).
            is_grazing_spill = False
            if (z_max_occ - z_min_occ) <= 0.12:
                for dy_n in (-1, 0, 1):
                    ny_n = gy + dy_n
                    if not (0 <= ny_n < ny):
                        continue
                    for dx_n in (-1, 0, 1):
                        nx_n = gx + dx_n
                        if (dx_n == 0 and dy_n == 0) or not (0 <= nx_n < nx):
                            continue
                        if solved.cell_kind[ny_n][nx_n] == CELL_MEASURED_OOB:
                            if abs(solved.cell_z_max[ny_n][nx_n] - z_max_occ) <= 0.16:
                                is_grazing_spill = True
                                break
                    if is_grazing_spill:
                        break

            if is_grazing_spill:
                continue

            if z_min_occ >= 0.30:
                cell_headroom_cap[gy][gx] = min(cell_headroom_cap[gy][gx], z_min_occ)
                kind = "doorway_portal" if z_min_occ >= 1.70 else "overhang"
                qz_lo = _quantize_height(z_min_occ, q_step)
                qz_hi = max(qz_lo + 0.05, _quantize_height(z_max_occ, q_step))
                span_grid[gy][gx] = (kind, qz_lo, qz_hi, qz_lo, kind)
            elif max_gap >= 0.50 and gap_z_high >= 0.65:
                cell_headroom_cap[gy][gx] = min(cell_headroom_cap[gy][gx], gap_z_high)
                kind = "doorway_portal" if gap_z_high >= 1.70 else "overhang"
                qz_lo = _quantize_height(gap_z_high, q_step)
                qz_hi = max(qz_lo + 0.05, _quantize_height(z_max_occ, q_step))
                span_grid[gy][gx] = (kind, qz_lo, qz_hi, qz_lo, kind)
        else:
            if z_min_occ >= 1.15:
                cell_headroom_cap[gy][gx] = min(cell_headroom_cap[gy][gx], z_min_occ)
                kind = "doorway_portal" if z_min_occ >= 1.75 else "overhang"
                qz_lo = _quantize_height(z_min_occ, q_step)
                qz_hi = max(qz_lo + 0.05, _quantize_height(z_max_occ, q_step))
                span_grid[gy][gx] = (kind, qz_lo, qz_hi, qz_lo, kind)
                if z_min_occ >= toy_h:
                    toy_under_clearance_cells.add((gx, gy))
            elif 0.65 <= z_max_occ <= 0.82 and z_min_occ >= 0.35:
                under_z = min(z_min_occ, max(0.35, z_max_occ - 0.06))
                qz_lo = _quantize_height(under_z, q_step)
                qz_hi = max(qz_lo + 0.05, _quantize_height(z_max_occ, q_step))
                span_grid[gy][gx] = (
                    "under_furniture_clearance",
                    qz_lo,
                    qz_hi,
                    qz_lo,
                    "desk_or_table",
                )
                under_clearance_cells.add((gx, gy))
                if under_z >= toy_h:
                    toy_under_clearance_cells.add((gx, gy))
            elif 0.38 <= z_max_occ <= 0.50 and z_min_occ >= 0.32:
                # Chair seat / coffee table top with clear leg space underneath for toy soldiers
                under_z = min(z_min_occ, max(0.30, z_max_occ - 0.05))
                if under_z >= toy_h:
                    toy_under_clearance_cells.add((gx, gy))
            elif max_gap >= 0.50 and gap_z_high >= 1.25 and gap_z_low <= 0.40:
                qz_lo = _quantize_height(gap_z_high, q_step)
                qz_hi = max(qz_lo + 0.05, _quantize_height(z_max_occ, q_step))
                span_grid[gy][gx] = ("overhang", qz_lo, qz_hi, qz_lo, "overhang")

    # 3. Incorporate explicit station boxes
    station_blocks: list[VerticalSpanBlock] = []
    station_covered_cells: set[tuple[int, int]] = set()
    for st in solved.stations:
        low_lbl = st.label.strip().lower()
        half_x = 0.5 * st.size_x
        half_y = 0.5 * st.size_y
        min_x, max_x = st.x - half_x, st.x + half_x
        min_y, max_y = st.y - half_y, st.y + half_y
        gx0 = max(0, int(math.floor((min_x - solved.origin_x) / cell)))
        gy0 = max(0, int(math.floor((min_y - solved.origin_y) / cell)))
        gx1 = min(nx - 1, int(math.floor((max_x - solved.origin_x) / cell)))
        gy1 = min(ny - 1, int(math.floor((max_y - solved.origin_y) / cell)))
        gw = max(1, gx1 - gx0 + 1)
        gh = max(1, gy1 - gy0 + 1)

        for gy in range(gy0, gy0 + gh):
            for gx in range(gx0, gx0 + gw):
                station_covered_cells.add((gx, gy))

        is_door = any(k in low_lbl for k in ("door", "lintel", "portal"))
        is_desk_table = any(k in low_lbl for k in ("desk", "table", "counter"))
        is_chair = "chair" in low_lbl or "stool" in low_lbl
        is_couch_bed = any(k in low_lbl for k in ("couch", "sofa", "bed"))
        is_upper_overhang = (
            any(k in low_lbl for k in ("overhang", "upper", "beam", "soffit", "shelf"))
            and st.z_min >= 0.90
        ) or (st.z_min >= 1.15 and not is_door)

        if is_door:
            z_lo = st.z_min if st.z_min > 0.30 else min(2.03, max(1.75, ceiling_h - 0.35))
            z_hi = max(z_lo + 0.10, st.z_max)
            station_blocks.append(
                VerticalSpanBlock(
                    gx=gx0,
                    gy=gy0,
                    gw=gw,
                    gh=gh,
                    min_x=min_x,
                    min_y=min_y,
                    max_x=max_x,
                    max_y=max_y,
                    z_min=z_lo,
                    z_max=z_hi,
                    kind="doorway_portal",
                    headroom_below_m=z_lo,
                    label=st.label,
                )
            )
            for gy in range(gy0, gy0 + gh):
                for gx in range(gx0, gx0 + gw):
                    cell_headroom_cap[gy][gx] = min(cell_headroom_cap[gy][gx], z_lo)
                    span_grid[gy][gx] = None
        elif is_upper_overhang:
            z_lo = st.z_min
            z_hi = max(z_lo + 0.05, st.z_max)
            station_blocks.append(
                VerticalSpanBlock(
                    gx=gx0,
                    gy=gy0,
                    gw=gw,
                    gh=gh,
                    min_x=min_x,
                    min_y=min_y,
                    max_x=max_x,
                    max_y=max_y,
                    z_min=z_lo,
                    z_max=z_hi,
                    kind="overhang",
                    headroom_below_m=z_lo,
                    label=st.label,
                )
            )
            for gy in range(gy0, gy0 + gh):
                for gx in range(gx0, gx0 + gw):
                    cell_headroom_cap[gy][gx] = min(cell_headroom_cap[gy][gx], z_lo)
                    span_grid[gy][gx] = None
        elif is_desk_table and (st.z_min > 0.30 or 0.65 <= st.z_max <= 0.85):
            under_z = st.z_min if st.z_min > 0.30 else max(0.35, st.z_max - 0.06)
            z_hi = max(under_z + 0.04, st.z_max)
            station_blocks.append(
                VerticalSpanBlock(
                    gx=gx0,
                    gy=gy0,
                    gw=gw,
                    gh=gh,
                    min_x=min_x,
                    min_y=min_y,
                    max_x=max_x,
                    max_y=max_y,
                    z_min=under_z,
                    z_max=z_hi,
                    kind="under_furniture_clearance",
                    headroom_below_m=under_z,
                    label=st.label,
                )
            )
            for gy in range(gy0, gy0 + gh):
                for gx in range(gx0, gx0 + gw):
                    under_clearance_cells.add((gx, gy))
                    if under_z >= toy_h:
                        toy_under_clearance_cells.add((gx, gy))
                    span_grid[gy][gx] = None
        elif is_chair and (st.z_min > 0.12 or st.z_max >= 0.40):
            under_z = st.z_min if st.z_min > 0.12 else 0.40
            z_hi = max(under_z + 0.04, st.z_max)
            station_blocks.append(
                VerticalSpanBlock(
                    gx=gx0,
                    gy=gy0,
                    gw=gw,
                    gh=gh,
                    min_x=min_x,
                    min_y=min_y,
                    max_x=max_x,
                    max_y=max_y,
                    z_min=under_z,
                    z_max=z_hi,
                    kind="under_furniture_clearance",
                    headroom_below_m=under_z,
                    label=st.label,
                )
            )
            for gy in range(gy0, gy0 + gh):
                for gx in range(gx0, gx0 + gw):
                    under_clearance_cells.add((gx, gy))
                    if under_z >= toy_h:
                        toy_under_clearance_cells.add((gx, gy))
                    span_grid[gy][gx] = None
        elif st.z_min >= toy_h:
            kind_str = "under_furniture_clearance"
            station_blocks.append(
                VerticalSpanBlock(
                    gx=gx0,
                    gy=gy0,
                    gw=gw,
                    gh=gh,
                    min_x=min_x,
                    min_y=min_y,
                    max_x=max_x,
                    max_y=max_y,
                    z_min=st.z_min,
                    z_max=max(st.z_min + 0.04, st.z_max),
                    kind=kind_str,
                    headroom_below_m=st.z_min,
                    label=st.label,
                )
            )
            for gy in range(gy0, gy0 + gh):
                for gx in range(gx0, gx0 + gw):
                    if st.z_min > 0.30:
                        under_clearance_cells.add((gx, gy))
                    toy_under_clearance_cells.add((gx, gy))
                    span_grid[gy][gx] = None
        else:
            station_blocks.append(
                VerticalSpanBlock(
                    gx=gx0,
                    gy=gy0,
                    gw=gw,
                    gh=gh,
                    min_x=min_x,
                    min_y=min_y,
                    max_x=max_x,
                    max_y=max_y,
                    z_min=max(0.0, st.z_min),
                    z_max=st.z_max,
                    kind="furniture_top",
                    headroom_below_m=0.0,
                    label=st.label,
                )
            )
            if is_couch_bed and st.z_min >= toy_h:
                for gy in range(gy0, gy0 + gh):
                    for gx in range(gx0, gx0 + gw):
                        toy_under_clearance_cells.add((gx, gy))

    # 4. Detect doorway portals where a narrow walkable passage passes between tall walls
    has_explicit_door = any(b.kind == "doorway_portal" for b in station_blocks) or any(
        span_grid[gy][gx] is not None and span_grid[gy][gx][0] == "doorway_portal"
        for gy in range(ny)
        for gx in range(nx)
    )
    if not has_explicit_door and ceiling_h >= 2.15:
        portal_z_min = min(2.03, round(ceiling_h - 0.15, 2))
        portal_z_max = round(ceiling_h, 2)

        def _is_tall_wall(gx_i: int, gy_i: int) -> bool:
            return (
                solved.cell_kind[gy_i][gx_i] == CELL_MEASURED_OOB
                and solved.cell_z_max[gy_i][gx_i] >= 2.00
            )

        for gy in range(1, ny - 1):
            gx = 1
            while gx < nx - 1:
                if not _is_tall_wall(gx, gy) and _is_tall_wall(gx - 1, gy):
                    start = gx
                    has_walk = False
                    while gx < nx - 1 and not _is_tall_wall(gx, gy):
                        if solved.cell_kind[gy][gx] == CELL_WALKABLE:
                            has_walk = True
                        gx += 1
                    end = gx
                    w_m = (end - start) * cell
                    if has_walk and end < nx and _is_tall_wall(end, gy) and 0.65 <= w_m <= 1.25:
                        for px in range(start, end):
                            if span_grid[gy][px] is None:
                                span_grid[gy][px] = (
                                    "doorway_portal",
                                    portal_z_min,
                                    portal_z_max,
                                    portal_z_min,
                                    "doorway_portal",
                                )
                                cell_headroom_cap[gy][px] = min(
                                    cell_headroom_cap[gy][px], portal_z_min
                                )
                else:
                    gx += 1

        for gx in range(1, nx - 1):
            gy = 1
            while gy < ny - 1:
                if not _is_tall_wall(gx, gy) and _is_tall_wall(gx, gy - 1):
                    start = gy
                    has_walk = False
                    while gy < ny - 1 and not _is_tall_wall(gx, gy):
                        if solved.cell_kind[gy][gx] == CELL_WALKABLE:
                            has_walk = True
                        gy += 1
                    end = gy
                    w_m = (end - start) * cell
                    if has_walk and end < ny and _is_tall_wall(gx, end) and 0.65 <= w_m <= 1.25:
                        for py in range(start, end):
                            if span_grid[py][gx] is None:
                                span_grid[py][gx] = (
                                    "doorway_portal",
                                    portal_z_min,
                                    portal_z_max,
                                    portal_z_min,
                                    "doorway_portal",
                                )
                                cell_headroom_cap[py][gx] = min(
                                    cell_headroom_cap[py][gx], portal_z_min
                                )
                else:
                    gy += 1

    overhang_blocks = station_blocks + _greedy_merge_vertical_spans(
        span_grid, solved.origin_x, solved.origin_y, cell
    )

    # 5. Classify walkable cells into standing vs crouch-only vs blocked headroom
    standing_cells = 0
    crouch_only_cells = 0
    blocked_cells = 0
    for gy in range(ny):
        row_k = solved.cell_kind[gy]
        row_h = cell_headroom_cap[gy]
        for gx in range(nx):
            if row_k[gx] != CELL_WALKABLE:
                continue
            eff_h = row_h[gx]
            if eff_h >= stand_h:
                standing_cells += 1
            elif eff_h >= crouch_h:
                crouch_only_cells += 1
            else:
                blocked_cells += 1

    total_walk_cells = standing_cells + crouch_only_cells + blocked_cells
    standing_area_m2 = round(standing_cells * cell_area, 3)
    crouch_only_area_m2 = round(crouch_only_cells * cell_area, 3)
    under_furn_area_m2 = round(len(under_clearance_cells) * cell_area, 3)
    toy_under_area_m2 = round(len(toy_under_clearance_cells) * cell_area, 3)

    # 6. Compute 2D walkable corridor clearance widths via exact distance transform
    dist_grid = _compute_oob_distance_field(solved.cell_kind)

    corridor_samples: list[float] = []
    if solved.path_points:
        for px, py in solved.path_points:
            gx = int(math.floor((px - solved.origin_x) / cell))
            gy = int(math.floor((py - solved.origin_y) / cell))
            if not (0 <= gx < nx and 0 <= gy < ny):
                continue
            best_d = 0.0
            for dy in (-1, 0, 1):
                ny_i = gy + dy
                if 0 <= ny_i < ny:
                    for dx in (-1, 0, 1):
                        nx_i = gx + dx
                        if 0 <= nx_i < nx and solved.cell_kind[ny_i][nx_i] == CELL_WALKABLE:
                            if dist_grid[ny_i][nx_i] > best_d:
                                best_d = dist_grid[ny_i][nx_i]
            if best_d > 0.0:
                corridor_samples.append(2.0 * max(0.0, best_d - 0.5) * cell)

    if not corridor_samples and total_walk_cells > 0:
        for gy in range(1, ny - 1):
            for gx in range(1, nx - 1):
                if solved.cell_kind[gy][gx] != CELL_WALKABLE:
                    continue
                d = dist_grid[gy][gx]
                is_x_ridge = d >= dist_grid[gy][gx - 1] and d >= dist_grid[gy][gx + 1]
                is_y_ridge = d >= dist_grid[gy - 1][gx] and d >= dist_grid[gy + 1][gx]
                if (is_x_ridge or is_y_ridge) and d >= 1.0:
                    corridor_samples.append(2.0 * max(0.0, d - 0.5) * cell)

    min_corridor_width_m = round(min(corridor_samples), 3) if corridor_samples else 0.0

    # 7. Compute furniture clearances, toy-soldier under-clearance & Fog-of-War NBV cues
    obstacle_items: list[dict[str, Any]] = []
    for st in solved.stations:
        half_x = 0.5 * st.size_x
        half_y = 0.5 * st.size_y
        low_lbl = st.label.strip().lower()
        is_desk = any(k in low_lbl for k in ("desk", "table", "counter"))
        is_chair = "chair" in low_lbl or "stool" in low_lbl
        if st.z_min >= toy_h:
            under_z = st.z_min
        elif is_desk and 0.65 <= st.z_max <= 0.85:
            under_z = max(0.35, st.z_max - 0.06)
        elif is_chair and st.z_max >= 0.40:
            under_z = 0.40
        else:
            under_z = 0.0

        min_x_s, max_x_s = st.x - half_x, st.x + half_x
        min_y_s, max_y_s = st.y - half_y, st.y + half_y
        gx0 = max(0, int(math.floor((min_x_s - solved.origin_x) / cell)))
        gy0 = max(0, int(math.floor((min_y_s - solved.origin_y) / cell)))
        gx1 = min(nx - 1, int(math.floor((max_x_s - solved.origin_x) / cell)))
        gy1 = min(ny - 1, int(math.floor((max_y_s - solved.origin_y) / cell)))
        comp_cells = [(gx, gy) for gy in range(gy0, gy1 + 1) for gx in range(gx0, gx1 + 1)]
        obstacle_items.append(
            {
                "id": st.id,
                "label": st.label,
                "is_furniture": not any(k in low_lbl for k in ("wall", "door", "lintel", "portal")),
                "min_x": min_x_s,
                "min_y": min_y_s,
                "max_x": max_x_s,
                "max_y": max_y_s,
                "z_min": st.z_min,
                "z_max": st.z_max,
                "under_clearance_m": under_z,
                "cells": comp_cells,
            }
        )

    f_vis = [[False] * nx for _ in range(ny)]
    furn_idx = 0
    for gy in range(ny):
        for gx in range(nx):
            if f_vis[gy][gx]:
                continue
            if solved.cell_kind[gy][gx] != CELL_MEASURED_OOB:
                continue
            z0 = solved.cell_z_max[gy][gx]
            if not (0.20 <= z0 <= 2.05):
                continue
            if (gx, gy) in station_covered_cells:
                continue
            fq: deque[tuple[int, int]] = deque([(gx, gy)])
            f_vis[gy][gx] = True
            comp: list[tuple[int, int]] = []
            comp_zs: list[float] = []
            while fq:
                cx, cy = fq.popleft()
                comp.append((cx, cy))
                comp_zs.append(solved.cell_z_max[cy][cx])
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx_i, ny_i = cx + dx, cy + dy
                    if (
                        0 <= nx_i < nx
                        and 0 <= ny_i < ny
                        and not f_vis[ny_i][nx_i]
                        and solved.cell_kind[ny_i][nx_i] == CELL_MEASURED_OOB
                        and (nx_i, ny_i) not in station_covered_cells
                    ):
                        nz = solved.cell_z_max[ny_i][nx_i]
                        if 0.20 <= nz <= 2.05 and abs(nz - solved.cell_z_max[cy][cx]) <= 0.15:
                            f_vis[ny_i][nx_i] = True
                            fq.append((nx_i, ny_i))
            area = len(comp) * cell_area
            if area < 0.12:
                continue
            furn_idx += 1
            gxs = [c[0] for c in comp]
            gys = [c[1] for c in comp]
            z_top = _percentile(comp_zs, 0.85)
            lbl = _infer_furniture_label_from_height(z_top, area)
            has_under = any(c in under_clearance_cells for c in comp)
            if has_under or lbl == "desk_or_table":
                under_z = max(0.35, z_top - 0.06)
            elif lbl == "chair_or_coffee_table":
                under_z = max(0.30, z_top - 0.05)
            else:
                under_z = 0.0
            obstacle_items.append(
                {
                    "id": f"obj_{furn_idx:02d}",
                    "label": lbl,
                    "is_furniture": True,
                    "min_x": solved.origin_x + min(gxs) * cell,
                    "min_y": solved.origin_y + min(gys) * cell,
                    "max_x": solved.origin_x + (max(gxs) + 1) * cell,
                    "max_y": solved.origin_y + (max(gys) + 1) * cell,
                    "z_min": 0.0,
                    "z_max": z_top,
                    "under_clearance_m": under_z,
                    "cells": comp,
                }
            )

    for idx, blk in enumerate(solved.oob_blocks):
        if blk.measured and blk.z_max > 2.05:
            obstacle_items.append(
                {
                    "id": f"wall_{idx + 1}",
                    "label": "wall",
                    "is_furniture": False,
                    "min_x": blk.min_x,
                    "min_y": blk.min_y,
                    "max_x": blk.max_x,
                    "max_y": blk.max_y,
                    "z_min": blk.z_min,
                    "z_max": blk.z_max,
                    "under_clearance_m": 0.0,
                    "cells": [],
                }
            )

    furniture_clearances: list[dict[str, Any]] = []
    nbv_prompts: list[dict[str, Any]] = []
    unknown_under_total = 0

    for i, item in enumerate(obstacle_items):
        if not item["is_furniture"]:
            continue
        nearest_gap = float("inf")
        nearest_label = "none"
        for j, other in enumerate(obstacle_items):
            if i == j:
                continue
            gap = _aabb_gap_2d(
                item["min_x"],
                item["min_y"],
                item["max_x"],
                item["max_y"],
                other["min_x"],
                other["min_y"],
                other["max_x"],
                other["max_y"],
            )
            if gap >= 0.05 and gap < nearest_gap:
                nearest_gap = gap
                nearest_label = other["label"]

        gx0 = max(0, int(math.floor((item["min_x"] - solved.origin_x) / cell)) - 2)
        gy0 = max(0, int(math.floor((item["min_y"] - solved.origin_y) / cell)) - 2)
        gx1 = min(nx - 1, int(math.floor((item["max_x"] - solved.origin_x) / cell)) + 2)
        gy1 = min(ny - 1, int(math.floor((item["max_y"] - solved.origin_y) / cell)) + 2)
        adj_d = 0.0
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                if solved.cell_kind[gy][gx] == CELL_WALKABLE and dist_grid[gy][gx] > adj_d:
                    adj_d = dist_grid[gy][gx]
        adj_walk_w = round(2.0 * max(0.0, adj_d - 0.5) * cell, 3) if adj_d > 0.0 else 0.0

        # Fog-of-War: fraction of footprint cells beneath elevated cluster with no low-Z rays
        item_cells = item["cells"]
        if item_cells and item["z_max"] >= 0.35:
            unk_cnt = sum(1 for c in item_cells if c not in low_z_observed_cells)
            unknown_under_ratio = unk_cnt / len(item_cells)
            unknown_under_total += unk_cnt
        else:
            unknown_under_ratio = 0.0

        headroom_above = round(max(0.0, ceiling_h - item["z_max"]), 3)
        gap_val = round(nearest_gap, 3) if math.isfinite(nearest_gap) else 0.0
        under_c = round(item["under_clearance_m"], 3)
        toy_under_ok = bool(under_c >= toy_h)
        toy_gap_ok = bool(adj_walk_w >= 2.0 * toy_r or gap_val >= 2.0 * toy_r)

        furniture_clearances.append(
            {
                "id": item["id"],
                "cluster_id": item["id"],
                "label": item["label"],
                "bounds": {
                    "min_x": round(item["min_x"], 3),
                    "min_y": round(item["min_y"], 3),
                    "max_x": round(item["max_x"], 3),
                    "max_y": round(item["max_y"], 3),
                    "z_min": round(item["z_min"], 3),
                    "z_max": round(item["z_max"], 3),
                },
                "surface_height_m": round(item["z_max"], 3),
                "headroom_above_m": headroom_above,
                "under_clearance_m": under_c,
                "nearest_obstacle_clearance_m": gap_val,
                "nearest_obstacle_label": nearest_label,
                "adjacent_walkable_width_m": adj_walk_w,
                "passable": bool(adj_walk_w >= 0.55 or gap_val >= 0.60),
                "toy_soldier_passable_under": toy_under_ok,
                "toy_soldier_gap_passable": toy_gap_ok,
                "unknown_under_ratio": round(unknown_under_ratio, 3),
            }
        )

        if 0.35 <= item["z_max"] <= 1.25 and unknown_under_ratio >= 0.35:
            cx_m = 0.5 * (item["min_x"] + item["max_x"])
            cy_m = 0.5 * (item["min_y"] + item["max_y"])
            area_i = (item["max_x"] - item["min_x"]) * (item["max_y"] - item["min_y"])
            prio = round(min(1.0, unknown_under_ratio * (1.0 if area_i >= 0.25 else 0.75)), 3)
            nbv_prompts.append(
                {
                    "cluster_id": item["id"],
                    "label": item["label"],
                    "reason": "fog_of_war_under_furniture",
                    "unknown_under_ratio": round(unknown_under_ratio, 3),
                    "priority": prio,
                    "target_xy": [round(cx_m, 3), round(cy_m, 3)],
                    "prompt": (
                        f"Tilt down under cluster {item['id']} ({item['label']}) "
                        "to clear Fog of War"
                    ),
                }
            )

    nbv_prompts.sort(key=lambda x: x["priority"], reverse=True)

    solid_cells = sum(
        1 for gy in range(ny) for gx in range(nx) if occ_grid[gy][gx] == OCC_SOLID
    )
    empty_cells = sum(
        1 for gy in range(ny) for gx in range(nx) if occ_grid[gy][gx] == OCC_EMPTY
    )
    unknown_cells = sum(
        1 for gy in range(ny) for gx in range(nx) if occ_grid[gy][gx] == OCC_UNKNOWN
    )
    occupancy_summary = {
        "solid_cells": solid_cells,
        "empty_cells": empty_cells,
        "unknown_cells": unknown_cells,
        "unknown_under_furniture_cells": unknown_under_total,
    }

    # 8. Build actionable warnings & normalized quality score (0.0 .. 1.0)
    warnings: list[str] = []
    if total_walk_cells == 0 or standing_area_m2 <= 0.0:
        warnings.append("No standing-height walkable floor area detected.")
    if blocked_cells > 0:
        warnings.append(
            f"{blocked_cells} walkable cells have blocked headroom (< {crouch_h:.2f}m)."
        )
    if crouch_only_area_m2 > 0.0:
        warnings.append(
            f"{crouch_only_area_m2:.2f} m^2 of walkable area requires crouching "
            f"(< {stand_h:.2f}m headroom)."
        )
    if total_walk_cells > 0 and min_corridor_width_m < 0.60:
        warnings.append(
            f"Narrow corridor bottleneck detected ({min_corridor_width_m:.2f}m < 0.60m minimum passage)."
        )
    if ceiling_h < stand_h + 0.25:
        warnings.append(
            f"Low ceiling clearance ({ceiling_h:.2f}m vs {stand_h:.2f}m agent standing height)."
        )
    for fc in furniture_clearances:
        if fc["headroom_above_m"] < 0.60 and fc["surface_height_m"] <= 1.20:
            warnings.append(
                f"Low headroom above {fc['label']} ({fc['headroom_above_m']:.2f}m)."
            )

    if total_walk_cells == 0:
        quality_score = 0.0
    else:
        standing_ratio = standing_cells / total_walk_cells
        corridor_factor = min(1.0, min_corridor_width_m / 0.75)
        ceiling_factor = min(1.0, max(0.0, (ceiling_h - stand_h) / 0.50))
        blocked_penalty = min(0.45, 0.45 * (blocked_cells / total_walk_cells))
        raw_q = (
            0.45 * standing_ratio
            + 0.30 * corridor_factor
            + 0.25 * ceiling_factor
            - blocked_penalty
        )
        quality_score = round(max(0.0, min(1.0, raw_q)), 4)

    return HeadroomAnalysis(
        agent_standing_height_m=round(stand_h, 3),
        agent_crouch_height_m=round(crouch_h, 3),
        ceiling_height_m=round(ceiling_h, 3),
        standing_walkable_area_m2=standing_area_m2,
        crouch_only_area_m2=crouch_only_area_m2,
        under_furniture_clearance_area_m2=under_furn_area_m2,
        blocked_headroom_cells=blocked_cells,
        min_corridor_width_m=min_corridor_width_m,
        overhang_blocks=overhang_blocks,
        furniture_clearances=furniture_clearances,
        quality_score=quality_score,
        warnings=warnings,
        toy_soldier_height_m=round(toy_h, 3),
        toy_soldier_radius_m=round(toy_r, 3),
        toy_soldier_under_furniture_area_m2=toy_under_area_m2,
        occupancy_summary=occupancy_summary,
        nbv_prompts=nbv_prompts,
    )


def compute_ray_consistency_error(
    scan: NormalizedScan | dict[str, Any],
    camera_rays_or_samples: Sequence[Any] | None = None,
    params: BlockoutParams | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute ray-consistency error (``ray_error_m``) between camera rays/samples and solved map."""
    norm = normalize_scan(scan) if isinstance(scan, dict) else scan
    p = _coerce_blockout_params(params)
    solved = solve_heightmap(norm, p)
    cell = solved.cell_size

    residuals: list[float] = []
    punch_through_count = 0

    def sample_height_at(px: float, py: float) -> tuple[int, float] | None:
        gx = int(math.floor((px - solved.offset_x - solved.origin_x) / cell))
        gy = int(math.floor((py - solved.offset_y - solved.origin_y) / cell))
        if 0 <= gx < solved.nx and 0 <= gy < solved.ny:
            return solved.cell_kind[gy][gx], solved.cell_z_max[gy][gx]
        return None

    if not camera_rays_or_samples:
        for dp in norm.depth_points:
            info = sample_height_at(dp.x, dp.y)
            if info is None:
                continue
            kind, z_map = info
            if kind == CELL_MEASURED_OOB:
                residuals.append(abs(dp.z - z_map))
            elif kind == CELL_WALKABLE and dp.z >= p.min_oob_height:
                residuals.append(dp.z)
    else:
        for item in camera_rays_or_samples:
            if isinstance(item, dict) and "origin" in item and "hit" in item:
                ox, oy, oz = (
                    float(item["origin"][0]),
                    float(item["origin"][1]),
                    float(item["origin"][2]),
                )
                hx, hy, hz = (
                    float(item["hit"][0]),
                    float(item["hit"][1]),
                    float(item["hit"][2]),
                )
                hit_info = sample_height_at(hx, hy)
                if hit_info is not None:
                    kind, z_map = hit_info
                    expected_z = 0.0 if kind == CELL_WALKABLE else z_map
                    residuals.append(abs(hz - expected_z))

                # Free-space march from origin toward hit checking for punch-through
                dist = math.hypot(hx - ox, hy - oy)
                steps = max(1, int(dist / max(0.05, cell * 0.75)))
                for s in range(1, steps):
                    u = s / steps
                    if u > 0.90:
                        break
                    rx = ox + (hx - ox) * u
                    ry = oy + (hy - oy) * u
                    rz = oz + (hz - oz) * u
                    r_info = sample_height_at(rx, ry)
                    if r_info is not None:
                        r_kind, r_z = r_info
                        if r_kind == CELL_MEASURED_OOB and r_z > rz + 0.08:
                            punch_through_count += 1
                            residuals.append(r_z - rz)
            elif isinstance(item, dict) and "x" in item and "y" in item:
                px = float(item["x"])
                py = float(item["y"])
                pz = float(item.get("z", item.get("h", 0.0)))
                info = sample_height_at(px, py)
                if info is not None:
                    kind, z_map = info
                    expected_z = 0.0 if kind == CELL_WALKABLE else z_map
                    residuals.append(abs(pz - expected_z))
            elif isinstance(item, (list, tuple)) and len(item) >= 3:
                px, py, pz = float(item[0]), float(item[1]), float(item[2])
                info = sample_height_at(px, py)
                if info is not None:
                    kind, z_map = info
                    expected_z = 0.0 if kind == CELL_WALKABLE else z_map
                    residuals.append(abs(pz - expected_z))

    if not residuals:
        return {
            "ray_error_m": 0.0,
            "max_error_m": 0.0,
            "samples_evaluated": 0,
            "punch_through_count": 0,
        }

    mean_err = sum(residuals) / len(residuals)
    return {
        "ray_error_m": round(mean_err, 4),
        "max_error_m": round(max(residuals), 4),
        "samples_evaluated": len(residuals),
        "punch_through_count": punch_through_count,
    }


def _ray_intersects_aabb_3d(
    origin: tuple[float, float, float],
    hit: tuple[float, float, float],
    aabb: dict[str, float],
) -> bool:
    """Slab test for interior free-space segment (t in (0.05, 0.92)) vs 3D AABB."""
    t_min = 0.05
    t_max = 0.92
    axes = (
        (origin[0], hit[0] - origin[0], aabb["min_x"], aabb["max_x"]),
        (origin[1], hit[1] - origin[1], aabb["min_y"], aabb["max_y"]),
        (origin[2], hit[2] - origin[2], aabb["z_min"], aabb["z_max"]),
    )
    for o, d, b_min, b_max in axes:
        if abs(d) <= 1e-9:
            if o < b_min or o > b_max:
                return False
        else:
            t1 = (b_min - o) / d
            t2 = (b_max - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return t_max >= t_min


def _extract_cluster_aabb(cluster: dict[str, Any]) -> dict[str, float] | None:
    b = cluster.get("bounds", cluster.get("aabb", cluster))
    if not isinstance(b, dict):
        return None
    if all(k in b for k in ("min_x", "max_x", "min_y", "max_y")):
        return {
            "min_x": float(b["min_x"]),
            "max_x": float(b["max_x"]),
            "min_y": float(b["min_y"]),
            "max_y": float(b["max_y"]),
            "z_min": float(b.get("z_min", 0.0)),
            "z_max": float(b.get("z_max", 1.0)),
        }
    return None


def detect_moved_clusters(
    prev_clusters: Sequence[dict[str, Any]],
    new_free_space_rays_or_walkable: Sequence[Any],
    timestamp_ms: int | None = None,
    punch_through_threshold: float = 0.20,
) -> list[dict[str, Any]]:
    """Detect punch-through moved furniture so only invalidated clusters re-solve locally."""
    ts = int(timestamp_ms) if timestamp_ms is not None else int(time.time() * 1000)
    rays: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    walk_pts: list[tuple[float, float, float]] = []

    for item in new_free_space_rays_or_walkable:
        if isinstance(item, WalkableSample):
            walk_pts.append((item.x, item.y, item.radius))
        elif isinstance(item, dict) and "origin" in item and "hit" in item:
            orig = item["origin"]
            hit = item["hit"]
            if len(orig) >= 3 and len(hit) >= 3:
                rays.append(
                    (
                        (float(orig[0]), float(orig[1]), float(orig[2])),
                        (float(hit[0]), float(hit[1]), float(hit[2])),
                    )
                )
        elif isinstance(item, dict) and "x" in item:
            px = float(item["x"])
            py = float(item.get("y", -float(item.get("z", 0.0))))
            rad = float(item.get("r", item.get("radius", 0.25)))
            walk_pts.append((px, py, rad))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            px, py = float(item[0]), float(item[1])
            rad = float(item[2]) if len(item) >= 3 else 0.25
            walk_pts.append((px, py, rad))

    invalidated: list[dict[str, Any]] = []
    for idx, cl in enumerate(prev_clusters):
        if not isinstance(cl, dict):
            continue
        aabb = _extract_cluster_aabb(cl)
        if aabb is None:
            continue
        cid = str(cl.get("cluster_id", cl.get("id", f"cluster_{idx + 1}")))

        # Sample a 3x3 interior footprint grid to quantify punch-through fraction cleanly
        samples_xy: list[tuple[float, float]] = []
        for ix in (0.2, 0.5, 0.8):
            sx = aabb["min_x"] + ix * (aabb["max_x"] - aabb["min_x"])
            for iy in (0.2, 0.5, 0.8):
                sy = aabb["min_y"] + iy * (aabb["max_y"] - aabb["min_y"])
                samples_xy.append((sx, sy))

        walk_hit_samples = 0
        for sx, sy in samples_xy:
            if any(math.hypot(sx - wx, sy - wy) <= wr for wx, wy, wr in walk_pts):
                walk_hit_samples += 1
        walk_ratio = walk_hit_samples / len(samples_xy)

        ray_hits = sum(1 for orig, hit in rays if _ray_intersects_aabb_3d(orig, hit, aabb))
        ray_ratio = min(1.0, ray_hits / 3.0) if rays else 0.0

        punch_ratio = max(walk_ratio, ray_ratio)
        if punch_ratio >= punch_through_threshold:
            invalidated.append(
                {
                    "cluster_id": cid,
                    "timestamp_ms": ts,
                    "event": "invalidated_moved",
                    "old_aabb": {k: round(v, 4) for k, v in aabb.items()},
                    "punch_through_ratio": round(punch_ratio, 4),
                    "punch_through_hits": ray_hits + walk_hit_samples,
                }
            )

    return invalidated


def _extract_pose_xy_yaw_deg(pose: dict[str, Any]) -> tuple[float, float, float, float]:
    px = float(pose.get("x", 0.0))
    if "y" in pose and "z" in pose:
        py = float(pose["y"])
        pz = float(pose["z"])
    elif "y" in pose:
        py = float(pose["y"])
        pz = 0.0
    elif "z" in pose:
        py = -float(pose["z"])
        pz = 0.0
    else:
        py = 0.0
        pz = 0.0

    if "yaw_deg" in pose:
        yaw = float(pose["yaw_deg"])
    elif "rotation_deg" in pose:
        yaw = float(pose["rotation_deg"])
    elif "yaw_rad" in pose:
        yaw = math.degrees(float(pose["yaw_rad"]))
    else:
        yaw = 0.0
    return px, py, pz, yaw


def check_calibration_gate(
    prev_pose: dict[str, Any] | None,
    curr_pose: dict[str, Any],
    scan: NormalizedScan | dict[str, Any],
    min_translation_m: float = 0.20,
    min_rotation_deg: float = 15.0,
    camera_rays_or_samples: Sequence[Any] | None = None,
    prev_clusters: Sequence[dict[str, Any]] | None = None,
    timestamp_ms: int | None = None,
) -> dict[str, Any]:
    """Keyframe 6DoF movement calibration gate (~20cm translation or 15-deg rotation).

    When triggered, computes ray-consistency error, Fog-of-War Next-Best-View
    prompts, and punch-through moved-furniture invalidation delta records.
    """
    cx, cy, cz, cyaw = _extract_pose_xy_yaw_deg(curr_pose)
    if prev_pose is None:
        trans_m = float("inf")
        rot_deg = 0.0
        triggered = True
        reason = "initial_keyframe"
    else:
        px, py, pz, pyaw = _extract_pose_xy_yaw_deg(prev_pose)
        trans_m = math.sqrt((cx - px) ** 2 + (cy - py) ** 2 + (cz - pz) ** 2)
        raw_rot = abs(cyaw - pyaw) % 360.0
        rot_deg = min(raw_rot, 360.0 - raw_rot)
        if trans_m >= min_translation_m and rot_deg >= min_rotation_deg:
            triggered = True
            reason = "translation_and_rotation"
        elif trans_m >= min_translation_m:
            triggered = True
            reason = "translation_threshold"
        elif rot_deg >= min_rotation_deg:
            triggered = True
            reason = "rotation_threshold"
        else:
            triggered = False
            reason = "below_threshold"

    if not triggered:
        return {
            "triggered": False,
            "reason": reason,
            "translation_m": round(trans_m, 4),
            "rotation_deg": round(rot_deg, 3),
            "min_translation_m": float(min_translation_m),
            "min_rotation_deg": float(min_rotation_deg),
            "ray_error_m": 0.0,
            "punch_through_count": 0,
            "nbv_prompts": [],
            "fog_of_war_cells": 0,
            "moved_clusters": [],
        }

    norm = normalize_scan(scan) if isinstance(scan, dict) else scan
    ray_diag = compute_ray_consistency_error(norm, camera_rays_or_samples)
    headroom = analyze_walkable_headroom(norm)

    moved: list[dict[str, Any]] = []
    if prev_clusters:
        evidence: list[Any] = list(norm.walkable)
        if camera_rays_or_samples:
            evidence.extend(camera_rays_or_samples)
        moved = detect_moved_clusters(prev_clusters, evidence, timestamp_ms=timestamp_ms)

    return {
        "triggered": True,
        "reason": reason,
        "translation_m": round(trans_m, 4) if math.isfinite(trans_m) else 0.0,
        "rotation_deg": round(rot_deg, 3),
        "min_translation_m": float(min_translation_m),
        "min_rotation_deg": float(min_rotation_deg),
        "ray_error_m": ray_diag["ray_error_m"],
        "punch_through_count": ray_diag["punch_through_count"],
        "nbv_prompts": headroom.nbv_prompts,
        "fog_of_war_cells": headroom.occupancy_summary.get("unknown_cells", 0),
        "moved_clusters": moved,
    }
