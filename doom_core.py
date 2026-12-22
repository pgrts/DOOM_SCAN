"""DOOM_SCAN core geometry, 3-label scan schema, and greedy OOB iceblock solver.

Pure Python standard library (zero external dependencies) so it runs identically
in host Python 3.10-3.14 and inside Blender 5.2 LTS (Python 3.13) / Blender 4.x.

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

# 4 inches in meters: default threshold above floor that counts as OOB clutter/obstacle
OOB_HEIGHT_THRESHOLD_M = 0.1016

# Default cell label codes in the 2D occupancy grid
CELL_OOB = 0
CELL_WALKABLE = 1
CELL_STATION = 2

STATION_PRESETS: dict[str, tuple[float, float, float]] = {
    "chair": (0.72, 0.72, 0.88),
    "couch": (1.95, 0.90, 0.85),
    "bed": (1.60, 2.05, 0.65),
    "desk": (1.35, 0.70, 0.76),
    "station": (0.80, 0.80, 0.85),
}


@dataclass(frozen=True)
class WalkableSample:
    """Single 6DoF phone footprint or swept floor point in Blender XY ground coords."""

    x: float
    y: float
    radius: float = 0.32
    z: float = 0.0
    t: float = 0.0
    source: str = "phone"  # "phone" | "brush"


@dataclass(frozen=True)
class BoxFeature:
    """Axis-oriented or yawed 3D box feature (station or explicit OOB mark) in Blender coords."""

    id: str
    label: str  # "station" | "oob"
    kind: str  # e.g. "chair", "couch", "bed", "clutter", "wall"
    x: float
    y: float
    z: float  # base elevation above floor_y
    size_x: float
    size_y: float
    size_z: float
    yaw_rad: float = 0.0


@dataclass
class NormalizedScan:
    """Normalized 3-label scan in Blender Z-up coordinates (floor at Z = 0)."""

    schema_version: str = "1.0"
    scan_id: str = "apartment_scan"
    updated_at: str = ""
    floor_y: float = 0.0
    oob_height_threshold_m: float = OOB_HEIGHT_THRESHOLD_M
    walkable: list[WalkableSample] = field(default_factory=list)
    oob_marks: list[BoxFeature] = field(default_factory=list)
    stations: list[BoxFeature] = field(default_factory=list)
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BlockoutParams:
    """Parameterized controls for the DOOM procedural blockout."""

    cell_size: float = 0.25
    walkable_radius: float = 0.34
    capsule_max_step: float = 1.25
    oob_margin: float = 0.75
    oob_height: float = 2.60
    floor_thickness: float = 0.12
    curb_height: float = OOB_HEIGHT_THRESHOLD_M  # 4 inches visual threshold trim
    ceiling_height: float = 2.60
    include_ceiling: bool = False
    station_mode: str = "separate"  # "separate" | "merge_into_oob" | "ignore"
    oob_mode: str = "iceblock"  # "iceblock" | "walls_only"
    lod: int = 1  # 0 = raw iceblock, 1 = DOOM sectors + trim, 2 = enhanced digital twin
    center_origin: bool = False
    smooth_pinholes: bool = True
    collection_name: str = "DOOM_SCAN"
    doom_palette: str = "iceblock"  # "iceblock" | "doom_classic" | "cyber_grid"

    def clamped(self) -> "BlockoutParams":
        cell = max(0.08, min(1.0, float(self.cell_size)))
        rad = max(0.10, min(1.5, float(self.walkable_radius)))
        margin = max(cell, min(3.0, float(self.oob_margin)))
        oob_h = max(0.4, min(6.0, float(self.oob_height)))
        ceil_h = max(oob_h, min(6.0, float(self.ceiling_height)))
        floor_t = max(0.02, min(0.5, float(self.floor_thickness)))
        curb_h = max(0.02, min(0.5, float(self.curb_height)))
        lod = max(0, min(2, int(self.lod)))
        station_mode = (
            self.station_mode
            if self.station_mode in ("separate", "merge_into_oob", "ignore")
            else "separate"
        )
        oob_mode = self.oob_mode if self.oob_mode in ("iceblock", "walls_only") else "iceblock"
        palette = (
            self.doom_palette
            if self.doom_palette in ("iceblock", "doom_classic", "cyber_grid")
            else "iceblock"
        )
        return BlockoutParams(
            cell_size=cell,
            walkable_radius=rad,
            capsule_max_step=max(0.1, min(5.0, float(self.capsule_max_step))),
            oob_margin=margin,
            oob_height=oob_h,
            floor_thickness=floor_t,
            curb_height=curb_h,
            ceiling_height=ceil_h,
            include_ceiling=bool(self.include_ceiling),
            station_mode=station_mode,
            oob_mode=oob_mode,
            lod=lod,
            center_origin=bool(self.center_origin),
            smooth_pinholes=bool(self.smooth_pinholes),
            collection_name=str(self.collection_name or "DOOM_SCAN"),
            doom_palette=palette,
        )


@dataclass(frozen=True)
class Rect2D:
    """Axis-aligned 2D rectangle in world XY meters (and integer grid coordinates)."""

    gx: int
    gy: int
    gw: int
    gh: int
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def depth(self) -> float:
        return self.max_y - self.min_y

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
    """Boundary edge between a walkable cell and an OOB cell (normal points into walkable)."""

    x0: float
    y0: float
    x1: float
    y1: float
    nx: float
    ny: float

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)


@dataclass
class SolvedBlockout:
    """Complete solved 2D/3D procedural DOOM blockout ready for Blender or preview."""

    params: BlockoutParams
    origin_x: float
    origin_y: float
    offset_x: float
    offset_y: float
    nx: int
    ny: int
    cell_size: float
    grid: list[list[int]]  # grid[gy][gx] in {CELL_OOB, CELL_WALKABLE, CELL_STATION}
    walkable_rects: list[Rect2D]
    oob_rects: list[Rect2D]
    boundary_walls: list[WallSegment2D]
    stations: list[BoxFeature]
    explicit_oob: list[BoxFeature]
    path_points: list[tuple[float, float]]

    def stats(self) -> dict[str, Any]:
        walkable_cells = sum(
            1 for row in self.grid for c in row if c == CELL_WALKABLE
        )
        oob_cells = sum(1 for row in self.grid for c in row if c == CELL_OOB)
        station_cells = sum(1 for row in self.grid for c in row if c == CELL_STATION)
        cell_area = self.cell_size * self.cell_size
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
            "walkable_cells": walkable_cells,
            "oob_cells": oob_cells,
            "station_cells": station_cells,
            "walkable_area_m2": round(walkable_cells * cell_area, 2),
            "oob_area_m2": round(oob_cells * cell_area, 2),
            "walkable_rects": len(self.walkable_rects),
            "oob_iceblocks": len(self.oob_rects),
            "compression_ratio": round(
                oob_cells / max(1, len(self.oob_rects)), 2
            ),
            "boundary_wall_segments": len(self.boundary_walls),
            "stations": len(self.stations),
            "path_samples": len(self.path_points),
        }

    def to_preview_dict(self) -> dict[str, Any]:
        """Compact JSON-serializable representation for the PC live 2D DOOM automap."""
        return {
            "stats": self.stats(),
            "params": asdict(self.params),
            "walkable_rects": [
                {
                    "min_x": round(r.min_x, 3),
                    "min_y": round(r.min_y, 3),
                    "max_x": round(r.max_x, 3),
                    "max_y": round(r.max_y, 3),
                }
                for r in self.walkable_rects
            ],
            "oob_rects": [
                {
                    "min_x": round(r.min_x, 3),
                    "min_y": round(r.min_y, 3),
                    "max_x": round(r.max_x, 3),
                    "max_y": round(r.max_y, 3),
                }
                for r in self.oob_rects
            ],
            "boundary_walls": [
                {
                    "x0": round(w.x0, 3),
                    "y0": round(w.y0, 3),
                    "x1": round(w.x1, 3),
                    "y1": round(w.y1, 3),
                    "nx": w.nx,
                    "ny": w.ny,
                }
                for w in self.boundary_walls
            ],
            "stations": [asdict(s) for s in self.stations],
            "explicit_oob": [asdict(o) for o in self.explicit_oob],
            "path_points": [[round(x, 3), round(y, 3)] for x, y in self.path_points],
        }


def webxr_xz_to_blender_xy(x: float, z: float) -> tuple[float, float]:
    """Convert WebXR (X right, -Z forward) ground point to Blender (X right, +Y forward)."""
    return float(x), -float(z)


def normalize_scan(raw: dict[str, Any]) -> NormalizedScan:
    """Parse raw WebXR or legacy 3-label scan JSON into Blender Z-up coordinates.

    Accepts both the rich v1 schema and the lightweight starter format:
      {"floor_y": 0, "walkable": [[x, z], ...], "stations": [{"id": ..., "center": [x, z], ...}]}
    """
    coord_system = str(raw.get("coord_system", "webxr_y_up"))
    is_blender_coords = coord_system == "blender_z_up"
    floor_y = float(raw.get("floor_y", 0.0) or 0.0)
    threshold = float(raw.get("oob_height_threshold_m", OOB_HEIGHT_THRESHOLD_M) or OOB_HEIGHT_THRESHOLD_M)

    def to_xy(px: float, py_or_z: float) -> tuple[float, float]:
        if is_blender_coords:
            return float(px), float(py_or_z)
        return webxr_xz_to_blender_xy(px, py_or_z)

    walkable_out: list[WalkableSample] = []
    for item in raw.get("walkable", []) or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            wx, wy = to_xy(float(item[0]), float(item[1]))
            rad = float(item[2]) if len(item) >= 3 else 0.32
            walkable_out.append(WalkableSample(x=wx, y=wy, radius=rad))
        elif isinstance(item, dict):
            px = float(item.get("x", 0.0))
            pz = float(item.get("y" if is_blender_coords else "z", item.get("z", 0.0)))
            wx, wy = to_xy(px, pz)
            rad = float(item.get("r", item.get("radius", 0.32)))
            elev = float(item.get("elev", 0.0))
            if not is_blender_coords and "y" in item and "z" in item:
                elev = max(0.0, float(item["y"]) - floor_y)
            t = float(item.get("t", 0.0))
            source = str(item.get("source", "phone"))
            walkable_out.append(WalkableSample(x=wx, y=wy, radius=rad, z=elev, t=t, source=source))

    def parse_boxes(entries: list[Any], label: str) -> list[BoxFeature]:
        out: list[BoxFeature] = []
        for idx, entry in enumerate(entries or []):
            if not isinstance(entry, dict):
                continue
            kind = str(entry.get("class", entry.get("kind", "chair" if label == "station" else "oob")))
            default_size = STATION_PRESETS.get(kind, (0.75, 0.75, 0.85))
            center = entry.get("center", [entry.get("x", 0.0), entry.get("z", 0.0)])
            if isinstance(center, (list, tuple)) and len(center) >= 2:
                wx, wy = to_xy(float(center[0]), float(center[1]))
            else:
                wx, wy = 0.0, 0.0
            size = entry.get("size", list(default_size))
            if isinstance(size, (list, tuple)) and len(size) >= 3:
                sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
            else:
                sx, sy, sz = default_size
            # Optional height above floor
            z_base = float(entry.get("z", 0.0))
            if not is_blender_coords and "y" in entry and entry["y"] is not None:
                z_base = max(0.0, float(entry["y"]) - floor_y)
            yaw = float(entry.get("yaw_rad", 0.0) or 0.0)
            fid = str(entry.get("id", f"{label}_{idx + 1}"))
            out.append(
                BoxFeature(
                    id=fid,
                    label=label,
                    kind=kind,
                    x=wx,
                    y=wy,
                    z=z_base,
                    size_x=max(0.1, sx),
                    size_y=max(0.1, sy),
                    size_z=max(0.1, sz),
                    yaw_rad=yaw,
                )
            )
        return out

    stations_out = parse_boxes(raw.get("stations", []), label="station")
    oob_out = parse_boxes(raw.get("oob_marks", raw.get("oob", [])), label="oob")

    return NormalizedScan(
        schema_version=str(raw.get("schema_version", "1.0")),
        scan_id=str(raw.get("scan_id", "apartment_scan")),
        updated_at=str(raw.get("updated_at", "")),
        floor_y=floor_y,
        oob_height_threshold_m=threshold,
        walkable=walkable_out,
        oob_marks=oob_out,
        stations=stations_out,
        raw_metadata={
            k: v
            for k, v in raw.items()
            if k not in ("walkable", "stations", "oob_marks", "oob")
        },
    )


def load_scan_file(path: str | Path) -> NormalizedScan:
    """Load and normalize a scan JSON file from disk."""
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


def _point_in_box_2d(px: float, py: float, box: BoxFeature) -> bool:
    dx = px - box.x
    dy = py - box.y
    c = math.cos(-box.yaw_rad)
    s = math.sin(-box.yaw_rad)
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return abs(lx) <= 0.5 * box.size_x and abs(ly) <= 0.5 * box.size_y


def greedy_merge_rectangles(
    grid: list[list[int]],
    target_value: int,
    origin_x: float,
    origin_y: float,
    cell_size: float,
    predicate: Any | None = None,
) -> list[Rect2D]:
    """Merge contiguous grid cells into maximal axis-aligned rectangles.

    Turns hundreds of tiny voxel cells into minimal monolithic OOB iceblocks or
    walkable slabs without wasting polygon count.
    """
    ny = len(grid)
    nx = len(grid[0]) if ny else 0
    visited = [[False] * nx for _ in range(ny)]
    rects: list[Rect2D] = []

    def matches(gx: int, gy: int) -> bool:
        if visited[gy][gx]:
            return False
        if predicate is not None:
            return bool(predicate(gx, gy, grid[gy][gx]))
        return grid[gy][gx] == target_value

    for gy in range(ny):
        for gx in range(nx):
            if not matches(gx, gy):
                continue
            # Expand width greedily along X
            gw = 1
            while gx + gw < nx and matches(gx + gw, gy):
                gw += 1
            # Expand height greedily along Y while entire row matches
            gh = 1
            while gy + gh < ny:
                if all(matches(gx + dx, gy + gh) for dx in range(gw)):
                    gh += 1
                else:
                    break
            for dy in range(gh):
                for dx in range(gw):
                    visited[gy + dy][gx + dx] = True
            rects.append(
                Rect2D(
                    gx=gx,
                    gy=gy,
                    gw=gw,
                    gh=gh,
                    min_x=origin_x + gx * cell_size,
                    min_y=origin_y + gy * cell_size,
                    max_x=origin_x + (gx + gw) * cell_size,
                    max_y=origin_y + (gy + gh) * cell_size,
                )
            )
    return rects


def _extract_merged_walls(
    grid: list[list[int]],
    origin_x: float,
    origin_y: float,
    cell_size: float,
) -> list[WallSegment2D]:
    """Extract and colinearly merge boundary edges between walkable and OOB cells."""
    ny = len(grid)
    nx = len(grid[0]) if ny else 0
    walls: list[WallSegment2D] = []

    def is_walk(gx: int, gy: int) -> bool:
        if gx < 0 or gy < 0 or gx >= nx or gy >= ny:
            return False
        return grid[gy][gx] == CELL_WALKABLE

    # Horizontal edges along y = gy (normal +1 if walkable above, -1 if walkable below)
    for gy in range(ny + 1):
        for normal_y in (1, -1):
            run_start: int | None = None
            for gx in range(nx + 1):
                has_edge = False
                if gx < nx:
                    if normal_y == 1:
                        has_edge = is_walk(gx, gy) and not is_walk(gx, gy - 1)
                    else:
                        has_edge = is_walk(gx, gy - 1) and not is_walk(gx, gy)
                if has_edge and run_start is None:
                    run_start = gx
                elif not has_edge and run_start is not None:
                    y = origin_y + gy * cell_size
                    x0 = origin_x + run_start * cell_size
                    x1 = origin_x + gx * cell_size
                    walls.append(WallSegment2D(x0=x0, y0=y, x1=x1, y1=y, nx=0.0, ny=float(normal_y)))
                    run_start = None

    # Vertical edges along x = gx (normal +1 if walkable right, -1 if walkable left)
    for gx in range(nx + 1):
        for normal_x in (1, -1):
            run_start = None
            for gy in range(ny + 1):
                has_edge = False
                if gy < ny:
                    if normal_x == 1:
                        has_edge = is_walk(gx, gy) and not is_walk(gx - 1, gy)
                    else:
                        has_edge = is_walk(gx - 1, gy) and not is_walk(gx, gy)
                if has_edge and run_start is None:
                    run_start = gy
                elif not has_edge and run_start is not None:
                    x = origin_x + gx * cell_size
                    y0 = origin_y + run_start * cell_size
                    y1 = origin_y + gy * cell_size
                    walls.append(WallSegment2D(x0=x, y0=y0, x1=x, y1=y1, nx=float(normal_x), ny=0.0))
                    run_start = None

    return walls


def solve_blockout(
    scan: NormalizedScan,
    params: BlockoutParams | None = None,
) -> SolvedBlockout:
    """Solve 3-label occupancy grid, greedy-merged OOB iceblocks, and DOOM boundary walls."""
    p = (params or BlockoutParams()).clamped()
    cell = p.cell_size

    # Collect all XY points to establish bounding box
    xs: list[float] = []
    ys: list[float] = []
    for w in scan.walkable:
        r = max(p.walkable_radius, w.radius)
        xs.extend([w.x - r, w.x + r])
        ys.extend([w.y - r, w.y + r])
    for b in scan.stations + scan.oob_marks:
        half = 0.5 * math.hypot(b.size_x, b.size_y)
        xs.extend([b.x - half, b.x + half])
        ys.extend([b.y - half, b.y + half])

    if not xs:
        # Empty scan: create a minimal 2m x 2m starter blockout
        xs = [-1.0, 1.0]
        ys = [-1.0, 1.0]

    raw_min_x, raw_max_x = min(xs), max(xs)
    raw_min_y, raw_max_y = min(ys), max(ys)

    offset_x = 0.5 * (raw_min_x + raw_max_x) if p.center_origin else 0.0
    offset_y = 0.5 * (raw_min_y + raw_max_y) if p.center_origin else 0.0

    # Snap grid origin cleanly to multiples of cell_size for flicker-free live scans
    origin_x = math.floor((raw_min_x - offset_x - p.oob_margin) / cell) * cell
    origin_y = math.floor((raw_min_y - offset_y - p.oob_margin) / cell) * cell
    max_x = math.ceil((raw_max_x - offset_x + p.oob_margin) / cell) * cell
    max_y = math.ceil((raw_max_y - offset_y + p.oob_margin) / cell) * cell

    nx = max(3, int(round((max_x - origin_x) / cell)))
    ny = max(3, int(round((max_y - origin_y) / cell)))

    # Cap pathological grids (e.g. tracking glitch jumping 500m away)
    if nx * ny > 120_000:
        scale = math.sqrt((nx * ny) / 120_000)
        cell = round(cell * scale, 3)
        nx = max(3, int(math.ceil((max_x - origin_x) / cell)))
        ny = max(3, int(math.ceil((max_y - origin_y) / cell)))

    # Initialize entire domain as OOB ("ICEBLOCK OF OOB")
    grid: list[list[int]] = [[CELL_OOB] * nx for _ in range(ny)]

    shifted_walk = [
        WalkableSample(
            x=w.x - offset_x,
            y=w.y - offset_y,
            radius=max(p.walkable_radius, w.radius),
            z=w.z,
            t=w.t,
            source=w.source,
        )
        for w in scan.walkable
    ]
    shifted_stations = [
        BoxFeature(
            id=s.id,
            label=s.label,
            kind=s.kind,
            x=s.x - offset_x,
            y=s.y - offset_y,
            z=s.z,
            size_x=s.size_x,
            size_y=s.size_y,
            size_z=s.size_z,
            yaw_rad=s.yaw_rad,
        )
        for s in scan.stations
    ]
    shifted_oob = [
        BoxFeature(
            id=o.id,
            label=o.label,
            kind=o.kind,
            x=o.x - offset_x,
            y=o.y - offset_y,
            z=o.z,
            size_x=o.size_x,
            size_y=o.size_y,
            size_z=o.size_z,
            yaw_rad=o.yaw_rad,
        )
        for o in scan.oob_marks
    ]

    # Carve out walkable disks for every sample
    def stamp_disk(cx: float, cy: float, radius: float) -> None:
        r_sq = radius * radius
        gx0 = max(1, int(math.floor((cx - radius - origin_x) / cell)))
        gx1 = min(nx - 2, int(math.ceil((cx + radius - origin_x) / cell)))
        gy0 = max(1, int(math.floor((cy - radius - origin_y) / cell)))
        gy1 = min(ny - 2, int(math.ceil((cy + radius - origin_y) / cell)))
        for gy in range(gy0, gy1 + 1):
            py = origin_y + (gy + 0.5) * cell
            dy_sq = (py - cy) ** 2
            row = grid[gy]
            for gx in range(gx0, gx1 + 1):
                px = origin_x + (gx + 0.5) * cell
                if (px - cx) ** 2 + dy_sq <= r_sq:
                    row[gx] = CELL_WALKABLE

    # Carve swept capsules between consecutive phone breadcrumbs so quick walks never split corridors
    def stamp_capsule(ax: float, ay: float, bx: float, by: float, radius: float) -> None:
        r_sq = radius * radius
        gx0 = max(1, int(math.floor((min(ax, bx) - radius - origin_x) / cell)))
        gx1 = min(nx - 2, int(math.ceil((max(ax, bx) + radius - origin_x) / cell)))
        gy0 = max(1, int(math.floor((min(ay, by) - radius - origin_y) / cell)))
        gy1 = min(ny - 2, int(math.ceil((max(ay, by) + radius - origin_y) / cell)))
        for gy in range(gy0, gy1 + 1):
            py = origin_y + (gy + 0.5) * cell
            row = grid[gy]
            for gx in range(gx0, gx1 + 1):
                if row[gx] == CELL_WALKABLE:
                    continue
                px = origin_x + (gx + 0.5) * cell
                if _point_to_segment_dist_sq(px, py, ax, ay, bx, by) <= r_sq:
                    row[gx] = CELL_WALKABLE

    prev_phone: WalkableSample | None = None
    for sample in shifted_walk:
        stamp_disk(sample.x, sample.y, sample.radius)
        if sample.source == "phone":
            if prev_phone is not None:
                step = math.hypot(sample.x - prev_phone.x, sample.y - prev_phone.y)
                if 0.01 < step <= p.capsule_max_step:
                    stamp_capsule(
                        prev_phone.x,
                        prev_phone.y,
                        sample.x,
                        sample.y,
                        min(prev_phone.radius, sample.radius),
                    )
            prev_phone = sample

    # Smooth isolated 1-cell OOB pinholes surrounded on all 4 cardinal sides by walkable
    # (preserves multi-cell OOB islands like coffee tables and walls!)
    if p.smooth_pinholes:
        to_fill: list[tuple[int, int]] = []
        for gy in range(1, ny - 1):
            for gx in range(1, nx - 1):
                if grid[gy][gx] == CELL_OOB:
                    if (
                        grid[gy - 1][gx] == CELL_WALKABLE
                        and grid[gy + 1][gx] == CELL_WALKABLE
                        and grid[gy][gx - 1] == CELL_WALKABLE
                        and grid[gy][gx + 1] == CELL_WALKABLE
                    ):
                        to_fill.append((gx, gy))
        for gx, gy in to_fill:
            grid[gy][gx] = CELL_WALKABLE

    # Stamp explicit OOB marks back into the OOB iceblock
    for box in shifted_oob:
        half = 0.5 * math.hypot(box.size_x, box.size_y) + cell
        gx0 = max(0, int(math.floor((box.x - half - origin_x) / cell)))
        gx1 = min(nx - 1, int(math.ceil((box.x + half - origin_x) / cell)))
        gy0 = max(0, int(math.floor((box.y - half - origin_y) / cell)))
        gy1 = min(ny - 1, int(math.ceil((box.y + half - origin_y) / cell)))
        for gy in range(gy0, gy1 + 1):
            py = origin_y + (gy + 0.5) * cell
            for gx in range(gx0, gx1 + 1):
                px = origin_x + (gx + 0.5) * cell
                if _point_in_box_2d(px, py, box):
                    grid[gy][gx] = CELL_OOB

    # Handle stations according to station_mode
    active_stations: list[BoxFeature] = []
    if p.station_mode == "merge_into_oob":
        # Treat stations as solid OOB iceblocks (minimal visual noise / compute)
        for box in shifted_stations:
            half = 0.5 * math.hypot(box.size_x, box.size_y) + cell
            gx0 = max(0, int(math.floor((box.x - half - origin_x) / cell)))
            gx1 = min(nx - 1, int(math.ceil((box.x + half - origin_x) / cell)))
            gy0 = max(0, int(math.floor((box.y - half - origin_y) / cell)))
            gy1 = min(ny - 1, int(math.ceil((box.y + half - origin_y) / cell)))
            for gy in range(gy0, gy1 + 1):
                py = origin_y + (gy + 0.5) * cell
                for gx in range(gx0, gx1 + 1):
                    px = origin_x + (gx + 0.5) * cell
                    if _point_in_box_2d(px, py, box):
                        grid[gy][gx] = CELL_OOB
    elif p.station_mode == "separate":
        active_stations = shifted_stations
        # Optionally tag station cells in grid for stats while keeping floor under them
        # (so stations sit cleanly on floor or border without carving weird holes)

    # Greedy rectangle merging for walkable slabs and OOB iceblocks
    walkable_rects = greedy_merge_rectangles(grid, CELL_WALKABLE, origin_x, origin_y, cell)

    if p.oob_mode == "walls_only":
        # Keep only OOB cells within 1-cell Chebyshev neighborhood of walkable space
        def is_border_oob(gx: int, gy: int, val: int) -> bool:
            if val != CELL_OOB:
                return False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx_i, ny_i = gx + dx, gy + dy
                    if 0 <= nx_i < nx and 0 <= ny_i < ny and grid[ny_i][nx_i] == CELL_WALKABLE:
                        return True
            return False

        oob_rects = greedy_merge_rectangles(
            grid, CELL_OOB, origin_x, origin_y, cell, predicate=is_border_oob
        )
    else:
        oob_rects = greedy_merge_rectangles(grid, CELL_OOB, origin_x, origin_y, cell)

    boundary_walls = _extract_merged_walls(grid, origin_x, origin_y, cell)
    path_points = [(w.x, w.y) for w in shifted_walk if w.source == "phone"]

    return SolvedBlockout(
        params=p,
        origin_x=origin_x,
        origin_y=origin_y,
        offset_x=offset_x,
        offset_y=offset_y,
        nx=nx,
        ny=ny,
        cell_size=cell,
        grid=grid,
        walkable_rects=walkable_rects,
        oob_rects=oob_rects,
        boundary_walls=boundary_walls,
        stations=active_stations,
        explicit_oob=shifted_oob,
        path_points=path_points,
    )


def generate_sample_apartment_scan() -> dict[str, Any]:
    """Build a realistic apartment WebXR scan (living room + hallway + bedroom + central OOB island)."""
    walkable: list[dict[str, Any]] = []
    t = 0.0

    def walk_segment(x0: float, z0: float, x1: float, z1: float, step: float = 0.20) -> None:
        nonlocal t
        dist = math.hypot(x1 - x0, z1 - z0)
        n = max(1, int(math.ceil(dist / step)))
        for i in range(n + 1):
            u = i / n
            walkable.append(
                {
                    "x": round(x0 + (x1 - x0) * u, 3),
                    "z": round(z0 + (z1 - z0) * u, 3),
                    "r": 0.34,
                    "t": round(t, 2),
                    "source": "phone",
                }
            )
            t += 0.25

    # Entry hallway -> living room loop around a central coffee table (stays as an OOB iceblock!)
    walk_segment(0.0, 0.0, 0.0, -2.0)
    walk_segment(0.0, -2.0, 2.8, -2.0)
    walk_segment(2.8, -2.0, 2.8, -4.6)
    walk_segment(2.8, -4.6, 0.2, -4.6)
    walk_segment(0.2, -4.6, 0.2, -2.2)
    # Fill open side of living room
    walk_segment(0.2, -2.2, 2.4, -2.2)
    walk_segment(2.4, -2.2, 2.4, -2.6)
    walk_segment(2.4, -2.6, 0.2, -2.6)
    # Narrow doorway into bedroom / office alcove
    walk_segment(2.8, -3.4, 4.4, -3.4)
    walk_segment(4.4, -3.4, 4.4, -1.6)
    walk_segment(4.4, -1.6, 5.4, -1.6)
    walk_segment(5.4, -1.6, 5.4, -4.2)
    walk_segment(5.4, -4.2, 4.4, -4.2)
    walk_segment(4.4, -4.2, 4.4, -3.4)

    return {
        "schema_version": "1.0",
        "scan_id": "sample_apartment",
        "coord_system": "webxr_y_up",
        "floor_y": -1.25,
        "oob_height_threshold_m": OOB_HEIGHT_THRESHOLD_M,
        "walkable": walkable,
        "oob_marks": [
            {
                "id": "oob_table",
                "class": "clutter",
                "center": [1.45, -3.55],
                "size": [0.95, 0.65, 0.48],
                "yaw_rad": 0.0,
            }
        ],
        "stations": [
            {
                "id": "station_1",
                "class": "couch",
                "center": [1.45, -5.05],
                "size": [1.95, 0.90, 0.85],
                "yaw_rad": 0.0,
            },
            {
                "id": "station_2",
                "class": "chair",
                "center": [-0.35, -3.55],
                "size": [0.75, 0.75, 0.88],
                "yaw_rad": 1.57,
            },
            {
                "id": "station_3",
                "class": "bed",
                "center": [6.15, -2.90],
                "size": [1.55, 2.00, 0.65],
                "yaw_rad": 0.0,
            },
        ],
    }
