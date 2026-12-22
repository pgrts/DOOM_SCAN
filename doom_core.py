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

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any

# 4 inches in meters: default minimum obstacle elevation above floor_y
OOB_HEIGHT_THRESHOLD_M = 0.1016

# Cell classification codes
CELL_UNMEASURED_OOB = 0
CELL_WALKABLE = 1
CELL_MEASURED_OOB = 2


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
