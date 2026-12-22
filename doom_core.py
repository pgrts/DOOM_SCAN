"""DOOM_SCAN core geometry, 3-label scan schema, compound colliders, and DOOM 2.5D sectors.

Pure Python standard library (zero external dependencies) so it runs identically
in host Python 3.10-3.14 and inside Blender 5.2 LTS (Python 3.13) / Blender 4.x.

Coordinate conventions:
  - WebXR / Three.js input: right-handed, Y-up, -Z forward.
  - Blender / DOOM world:   right-handed, Z-up, +Y forward.
  - Rigid transform (+90 deg around X, det = +1, no mirroring):
        world_x = webxr_x
        world_y = -webxr_z
        world_z = webxr_y - floor_y
  - Inverse transform (Blender Z-up -> WebXR Y-up):
        webxr_x = world_x
        webxr_y = world_z + floor_y
        webxr_z = -world_y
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

# Default dimensions (size_x, size_y, size_z) and bottom clearance (meters) per class
FURNITURE_PRESETS: dict[str, dict[str, Any]] = {
    "chair": {
        "size": (0.72, 0.72, 0.90),
        "clearance_bottom": 0.44,
        "seat_height": 0.46,
        "slab_thickness": 0.07,
    },
    "couch": {
        "size": (1.95, 0.90, 0.86),
        "clearance_bottom": 0.12,
        "seat_height": 0.42,
        "slab_thickness": 0.16,
    },
    "bed": {
        "size": (1.55, 2.02, 0.65),
        "clearance_bottom": 0.26,
        "slab_thickness": 0.28,
    },
    "table": {
        "size": (1.15, 0.70, 0.74),
        "clearance_bottom": 0.68,
        "slab_thickness": 0.06,
    },
    "desk": {
        "size": (1.35, 0.70, 0.76),
        "clearance_bottom": 0.70,
        "slab_thickness": 0.06,
    },
    "shelf": {
        "size": (0.95, 0.36, 1.80),
        "clearance_bottom": 0.06,
        "slab_thickness": 0.04,
        "shelf_count": 4,
    },
    "dresser": {
        "size": (1.05, 0.48, 0.92),
        "clearance_bottom": 0.0,
        "slab_thickness": 0.0,
    },
    "station": {
        "size": (0.80, 0.80, 0.85),
        "clearance_bottom": 0.0,
        "slab_thickness": 0.08,
    },
}

# Backwards-compatible tuple lookup
STATION_PRESETS: dict[str, tuple[float, float, float]] = {
    k: tuple(v["size"]) for k, v in FURNITURE_PRESETS.items()
}

SECTOR_PRESETS: dict[str, dict[str, Any]] = {
    "closet": {
        "size": (1.40, 0.85),
        "floor_z": 0.0,
        "ceiling_z": 2.05,
        "shelf_z": 1.72,
        "rod_z": 1.58,
    },
    "doorway": {
        "size": (0.95, 0.35),
        "floor_z": 0.0,
        "ceiling_z": 2.04,
        "shelf_z": None,
        "rod_z": None,
    },
    "alcove": {
        "size": (1.30, 1.10),
        "floor_z": 0.0,
        "ceiling_z": 2.15,
        "shelf_z": None,
        "rod_z": None,
    },
    "low_ceiling": {
        "size": (1.60, 1.60),
        "floor_z": 0.0,
        "ceiling_z": 2.10,
        "shelf_z": None,
        "rod_z": None,
    },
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
    """Parameterized 3D furniture/station/OOB volume in Blender Z-up coordinates."""

    id: str
    label: str  # "station" | "oob"
    kind: str  # chair, couch, bed, table, desk, shelf, dresser, clutter, wall
    x: float
    y: float
    z: float  # base elevation above floor_y
    size_x: float
    size_y: float
    size_z: float
    yaw_rad: float = 0.0
    clearance_bottom: float = 0.0
    seat_height: float | None = None
    slab_thickness: float | None = None
    shelf_count: int = 4
    grappleable: bool = True


@dataclass(frozen=True)
class HeightSector:
    """DOOM 2.5D variable-headroom zone (closet, doorway lintel, low ceiling alcove)."""

    id: str
    kind: str  # "closet" | "doorway" | "alcove" | "low_ceiling"
    x: float
    y: float
    size_x: float
    size_y: float
    floor_z: float = 0.0
    ceiling_z: float = 2.05
    yaw_rad: float = 0.0
    shelf_z: float | None = None
    rod_z: float | None = None
    carve_walkable: bool = True


@dataclass(frozen=True)
class ColliderBox:
    """Single oriented solid physics sub-box (OBB) in Blender Z-up coordinates."""

    id: str
    parent_id: str
    label: str  # "floor" | "oob" | "station" | "sector" | "ceiling"
    kind: str  # "iceblock" | "bed" | "chair" | "table" | "shelf" | "closet" | ...
    part: str  # "mattress" | "leg" | "seat" | "backrest" | "lintel" | "rod" | ...
    x: float
    y: float
    z: float  # box center Z
    size_x: float
    size_y: float
    size_z: float
    yaw_rad: float = 0.0
    grappleable: bool = True

    @property
    def z_min(self) -> float:
        return self.z - 0.5 * self.size_z

    @property
    def z_max(self) -> float:
        return self.z + 0.5 * self.size_z


@dataclass(frozen=True)
class HidePocket:
    """Detected negative-space crawlspace or alcove (under bed, under desk, closet)."""

    id: str
    parent_id: str
    kind: str  # "under_bed" | "under_table" | "under_desk" | "closet_alcove"
    x: float
    y: float
    z_min: float
    z_max: float
    size_x: float
    size_y: float
    yaw_rad: float = 0.0


@dataclass
class NormalizedScan:
    """Normalized 3-label + headroom sector scan in Blender Z-up coordinates (floor at Z = 0)."""

    schema_version: str = "1.1"
    scan_id: str = "apartment_scan"
    updated_at: str = ""
    floor_y: float = 0.0
    measured_ceiling_z: float | None = None
    oob_height_threshold_m: float = OOB_HEIGHT_THRESHOLD_M
    walkable: list[WalkableSample] = field(default_factory=list)
    oob_marks: list[BoxFeature] = field(default_factory=list)
    stations: list[BoxFeature] = field(default_factory=list)
    sectors: list[HeightSector] = field(default_factory=list)
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BlockoutParams:
    """Parameterized controls for the DOOM procedural blockout & compound colliders."""

    cell_size: float = 0.25
    walkable_radius: float = 0.34
    capsule_max_step: float = 1.25
    oob_margin: float = 0.75
    oob_height: float = 2.60
    floor_thickness: float = 0.12
    curb_height: float = OOB_HEIGHT_THRESHOLD_M  # 4 inches visual threshold trim
    ceiling_height: float = 2.60
    include_ceiling: bool = False
    include_colliders: bool = True
    include_hide_zones: bool = False
    station_mode: str = "separate"  # "separate" | "merge_into_oob" | "ignore"
    oob_mode: str = "iceblock"  # "iceblock" | "walls_only"
    lod: int = 1  # 0 = raw iceblock, 1 = DOOM sectors + compound templates, 2 = enhanced digital twin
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
            include_colliders=bool(self.include_colliders),
            include_hide_zones=bool(self.include_hide_zones),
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
    """Complete solved 2D/3D procedural DOOM blockout, compound colliders, and sectors."""

    params: BlockoutParams
    origin_x: float
    origin_y: float
    offset_x: float
    offset_y: float
    nx: int
    ny: int
    cell_size: float
    floor_y: float
    grid: list[list[int]]  # grid[gy][gx] in {CELL_OOB, CELL_WALKABLE, CELL_STATION}
    walkable_rects: list[Rect2D]
    oob_rects: list[Rect2D]
    boundary_walls: list[WallSegment2D]
    stations: list[BoxFeature]
    explicit_oob: list[BoxFeature]
    sectors: list[HeightSector]
    colliders: list[ColliderBox]
    hide_pockets: list[HidePocket]
    path_points: list[tuple[float, float]]

    def stats(self) -> dict[str, Any]:
        walkable_cells = sum(1 for row in self.grid for c in row if c == CELL_WALKABLE)
        oob_cells = sum(1 for row in self.grid for c in row if c == CELL_OOB)
        station_cells = sum(1 for row in self.grid for c in row if c == CELL_STATION)
        cell_area = self.cell_size * self.cell_size
        furniture_colliders = sum(1 for c in self.colliders if c.label == "station")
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
            "compression_ratio": round(oob_cells / max(1, len(self.oob_rects)), 2),
            "boundary_wall_segments": len(self.boundary_walls),
            "stations": len(self.stations),
            "height_sectors": len(self.sectors),
            "compound_colliders": len(self.colliders),
            "furniture_sub_colliders": furniture_colliders,
            "hide_pockets": len(self.hide_pockets),
            "path_samples": len(self.path_points),
        }

    def to_preview_dict(self) -> dict[str, Any]:
        """JSON-serializable representation for PC 2D automap + 3D Ferret/Grapple sandbox."""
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
            "sectors": [asdict(sec) for sec in self.sectors],
            "colliders": [
                {
                    "id": c.id,
                    "parent_id": c.parent_id,
                    "label": c.label,
                    "kind": c.kind,
                    "part": c.part,
                    "x": round(c.x, 3),
                    "y": round(c.y, 3),
                    "z": round(c.z, 3),
                    "size_x": round(c.size_x, 3),
                    "size_y": round(c.size_y, 3),
                    "size_z": round(c.size_z, 3),
                    "yaw_rad": round(c.yaw_rad, 4),
                    "grappleable": c.grappleable,
                }
                for c in self.colliders
            ],
            "hide_pockets": [asdict(h) for h in self.hide_pockets],
            "path_points": [[round(x, 3), round(y, 3)] for x, y in self.path_points],
        }

    def to_ar_feedback_dict(self) -> dict[str, Any]:
        """Ultra-compact payload in WebXR Y-up coords for live AR wireframe overlay on Pixel 8a."""
        # Inverse shift so AR markers align with the live WebXR world origin
        ox, oy = self.offset_x, self.offset_y
        fy = self.floor_y

        # Compact flat wall arrays: [x0, z0, x1, z1] in WebXR space
        ar_walls = [
            [
                round(w.x0 + ox, 3),
                round(-(w.y0 + oy), 3),
                round(w.x1 + ox, 3),
                round(-(w.y1 + oy), 3),
            ]
            for w in self.boundary_walls
        ]

        # Only send furniture + sector compound sub-boxes (walls already cover OOB!)
        ar_boxes = [
            [
                round(c.x + ox, 3),
                round(c.z + fy, 3),
                round(-(c.y + oy), 3),
                round(c.size_x, 3),
                round(c.size_z, 3),  # WebXR Y size = Blender Z size
                round(c.size_y, 3),  # WebXR Z size = Blender Y size
                round(c.yaw_rad, 3),
                c.label,
                c.kind,
            ]
            for c in self.colliders
            if c.label in ("station", "sector")
        ]

        st = self.stats()
        return {
            "floor_y": round(fy, 3),
            "oob_height": round(self.params.oob_height, 2),
            "walls": ar_walls,
            "boxes": ar_boxes,
            "stats": {
                "oob_iceblocks": st["oob_iceblocks"],
                "walkable_area_m2": st["walkable_area_m2"],
                "compression_ratio": st["compression_ratio"],
                "wall_segments": st["boundary_wall_segments"],
                "stations": st["stations"],
                "sectors": st["height_sectors"],
            },
        }


def webxr_xz_to_blender_xy(x: float, z: float) -> tuple[float, float]:
    """Convert WebXR (X right, -Z forward) ground point to Blender (X right, +Y forward)."""
    return float(x), -float(z)


def _local_to_world_xy(
    origin_x: float, origin_y: float, lx: float, ly: float, yaw_rad: float
) -> tuple[float, float]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return origin_x + (lx * c - ly * s), origin_y + (lx * s + ly * c)


def decompose_box_feature(
    feature: BoxFeature, lod: int = 1
) -> tuple[list[ColliderBox], list[HidePocket]]:
    """Decompose a furniture/station BoxFeature into realistic compound physics sub-boxes.

    Preserves negative space (open air above chair seats, under beds/tables, shelf cubbies)
    so mini-ferrets and grappling hooks never clip invisible bounding-box air.
    """
    sx, sy, sz = feature.size_x, feature.size_y, feature.size_z
    z0 = feature.z
    yaw = feature.yaw_rad
    kind = feature.kind.lower()
    boxes: list[ColliderBox] = []
    pockets: list[HidePocket] = []

    def emit(
        part: str,
        lx: float,
        ly: float,
        cz: float,
        bsx: float,
        bsy: float,
        bsz: float,
        grappleable: bool = True,
    ) -> None:
        if bsx <= 0.005 or bsy <= 0.005 or bsz <= 0.005:
            return
        wx, wy = _local_to_world_xy(feature.x, feature.y, lx, ly, yaw)
        boxes.append(
            ColliderBox(
                id=f"{feature.id}_{part}_{len(boxes)}",
                parent_id=feature.id,
                label=feature.label,
                kind=kind,
                part=part,
                x=wx,
                y=wy,
                z=cz,
                size_x=bsx,
                size_y=bsy,
                size_z=bsz,
                yaw_rad=yaw,
                grappleable=grappleable and feature.grappleable,
            )
        )

    # LOD 0 or solid classes (dresser / generic station) -> single box
    if lod == 0 or kind in ("dresser", "clutter", "wall", "oob"):
        emit("solid", 0.0, 0.0, z0 + sz * 0.5, sx, sy, sz)
        return boxes, pockets

    if kind == "bed":
        clear = max(0.0, min(sz * 0.65, feature.clearance_bottom))
        mattress_h = max(0.14, sz - clear)
        head_t = max(0.09, min(0.16, sy * 0.07))
        head_h = max(sz * 1.28, sz + 0.22)
        leg_w = max(0.07, min(0.12, min(sx, sy) * 0.08))

        # Mattress + frame slab floating above clearance_bottom
        emit("mattress", 0.0, -head_t * 0.2, z0 + clear + mattress_h * 0.5, sx, sy - head_t * 0.5, mattress_h)
        # Headboard along +Y back edge
        emit("headboard", 0.0, sy * 0.5 - head_t * 0.5, z0 + head_h * 0.5, sx, head_t, head_h)
        # 4 corner legs leaving crawlspace open underneath!
        if clear >= 0.04:
            lx = sx * 0.5 - leg_w * 0.6
            ly = sy * 0.5 - leg_w * 0.6
            for dx in (-lx, lx):
                for dy in (-ly, ly):
                    emit("leg", dx, dy, z0 + clear * 0.5, leg_w, leg_w, clear)
            if clear >= 0.16:
                pockets.append(
                    HidePocket(
                        id=f"hide_{feature.id}",
                        parent_id=feature.id,
                        kind="under_bed",
                        x=feature.x,
                        y=feature.y,
                        z_min=z0,
                        z_max=z0 + clear,
                        size_x=max(0.2, sx - 2.4 * leg_w),
                        size_y=max(0.2, sy - 2.4 * leg_w),
                        yaw_rad=yaw,
                    )
                )
        return boxes, pockets

    if kind == "chair":
        seat_h = feature.seat_height if feature.seat_height is not None else max(0.32, sz * 0.48)
        seat_h = min(sz * 0.72, max(0.20, seat_h))
        seat_t = feature.slab_thickness if feature.slab_thickness is not None else max(0.055, sz * 0.085)
        back_t = max(0.065, min(0.14, sy * 0.14))
        leg_w = max(0.045, min(0.08, min(sx, sy) * 0.09))

        # Seat slab (air above seat is completely open!)
        emit("seat", 0.0, 0.0, z0 + seat_h - seat_t * 0.5, sx, sy, seat_t)
        # Backrest at +Y edge
        back_h = max(0.15, sz - seat_h)
        emit("backrest", 0.0, sy * 0.5 - back_t * 0.5, z0 + seat_h + back_h * 0.5, sx, back_t, back_h)
        # 4 corner legs under seat
        leg_h = max(0.08, seat_h - seat_t)
        lx = sx * 0.5 - leg_w * 0.6
        ly = sy * 0.5 - leg_w * 0.6
        for dx in (-lx, lx):
            for dy in (-ly, ly):
                emit("leg", dx, dy, z0 + leg_h * 0.5, leg_w, leg_w, leg_h)
        return boxes, pockets

    if kind == "couch":
        seat_h = feature.seat_height if feature.seat_height is not None else max(0.34, sz * 0.46)
        clear = max(0.0, min(seat_h * 0.45, feature.clearance_bottom))
        arm_w = max(0.12, min(0.22, sx * 0.11))
        back_t = max(0.14, min(0.26, sy * 0.22))
        arm_h = max(seat_h + 0.12, sz * 0.72)

        # Seat cushion/base
        emit(
            "seat",
            0.0,
            -back_t * 0.25,
            z0 + clear + (seat_h - clear) * 0.5,
            max(0.2, sx - 2.0 * arm_w),
            max(0.2, sy - back_t * 0.6),
            max(0.12, seat_h - clear),
        )
        # Backrest (+Y)
        emit("backrest", 0.0, sy * 0.5 - back_t * 0.5, z0 + clear + (sz - clear) * 0.5, sx, back_t, sz - clear)
        # Left & right armrests
        for side in (-1.0, 1.0):
            emit(
                "armrest",
                side * (sx * 0.5 - arm_w * 0.5),
                0.0,
                z0 + clear + (arm_h - clear) * 0.5,
                arm_w,
                sy,
                arm_h - clear,
            )
        # 4 stub legs if raised
        if clear >= 0.04:
            leg_w = 0.07
            lx = sx * 0.5 - leg_w
            ly = sy * 0.5 - leg_w
            for dx in (-lx, lx):
                for dy in (-ly, ly):
                    emit("leg", dx, dy, z0 + clear * 0.5, leg_w, leg_w, clear)
        return boxes, pockets

    if kind in ("table", "desk"):
        top_t = feature.slab_thickness if feature.slab_thickness is not None else max(0.045, sz * 0.08)
        clear = feature.clearance_bottom if feature.clearance_bottom > 0.05 else max(0.20, sz - top_t)
        clear = min(sz - top_t, max(0.12, clear))
        leg_w = max(0.05, min(0.09, min(sx, sy) * 0.09))

        # Top surface slab
        emit("tabletop", 0.0, 0.0, z0 + sz - top_t * 0.5, sx, sy, top_t)
        # 4 corner legs -> wide open under-table / under-desk tunnel
        lx = sx * 0.5 - leg_w * 0.65
        ly = sy * 0.5 - leg_w * 0.65
        for dx in (-lx, lx):
            for dy in (-ly, ly):
                emit("leg", dx, dy, z0 + clear * 0.5, leg_w, leg_w, clear)
        if clear >= 0.25:
            pockets.append(
                HidePocket(
                    id=f"hide_{feature.id}",
                    parent_id=feature.id,
                    kind=f"under_{kind}",
                    x=feature.x,
                    y=feature.y,
                    z_min=z0,
                    z_max=z0 + clear,
                    size_x=max(0.2, sx - 2.5 * leg_w),
                    size_y=max(0.2, sy - 2.5 * leg_w),
                    yaw_rad=yaw,
                )
            )
        return boxes, pockets

    if kind == "shelf":
        panel_t = max(0.03, min(0.06, feature.slab_thickness or 0.04))
        count = max(2, min(8, int(feature.shelf_count or 4)))
        clear = max(0.0, min(0.20, feature.clearance_bottom))

        # Left & right vertical side panels
        for side in (-1.0, 1.0):
            emit("side_panel", side * (sx * 0.5 - panel_t * 0.5), 0.0, z0 + sz * 0.5, panel_t, sy, sz)
        # Thin back panel (+Y edge)
        emit("back_panel", 0.0, sy * 0.5 - panel_t * 0.5, z0 + sz * 0.5, sx, panel_t, sz)
        # Horizontal shelf slats (leaving open cubbies between them!)
        inner_w = max(0.1, sx - 2.0 * panel_t)
        inner_d = max(0.08, sy - panel_t)
        usable_h = max(0.2, sz - clear - panel_t)
        for idx in range(count):
            frac = idx / max(1, count - 1)
            sz_pos = z0 + clear + panel_t * 0.5 + frac * usable_h
            emit(f"shelf_slat_{idx}", 0.0, -panel_t * 0.5, sz_pos, inner_w, inner_d, panel_t)
        return boxes, pockets

    # Fallback: single clean box
    emit("solid", 0.0, 0.0, z0 + sz * 0.5, sx, sy, sz)
    return boxes, pockets


def decompose_height_sector(
    sector: HeightSector, oob_height: float
) -> tuple[list[ColliderBox], list[HidePocket]]:
    """Decompose a DOOM 2.5D height sector (closet/doorway/alcove) into lintel + shelves + rod."""
    boxes: list[ColliderBox] = []
    pockets: list[HidePocket] = []
    yaw = sector.yaw_rad

    def emit(part: str, lx: float, ly: float, cz: float, bsx: float, bsy: float, bsz: float) -> None:
        if bsx <= 0.01 or bsy <= 0.01 or bsz <= 0.01:
            return
        wx, wy = _local_to_world_xy(sector.x, sector.y, lx, ly, yaw)
        boxes.append(
            ColliderBox(
                id=f"{sector.id}_{part}_{len(boxes)}",
                parent_id=sector.id,
                label="sector",
                kind=sector.kind,
                part=part,
                x=wx,
                y=wy,
                z=cz,
                size_x=bsx,
                size_y=bsy,
                size_z=bsz,
                yaw_rad=yaw,
                grappleable=True,
            )
        )

    # Dropped ceiling / lintel header slab between ceiling_z and oob_height
    header_h = max(0.08, oob_height - sector.ceiling_z)
    if sector.ceiling_z < oob_height - 0.03:
        emit(
            "lintel",
            0.0,
            0.0,
            sector.ceiling_z + header_h * 0.5,
            sector.size_x,
            sector.size_y,
            header_h,
        )

    # Raised floor step (if floor_z > 0)
    if sector.floor_z > 0.02:
        emit("step_floor", 0.0, 0.0, sector.floor_z * 0.5, sector.size_x, sector.size_y, sector.floor_z)

    # Closet upper shelf slab & horizontal grapple bar / clothes rod
    if sector.shelf_z is not None and sector.floor_z < sector.shelf_z < sector.ceiling_z:
        shelf_d = max(0.25, sector.size_y * 0.52)
        emit(
            "closet_shelf",
            0.0,
            sector.size_y * 0.5 - shelf_d * 0.5,
            sector.shelf_z,
            sector.size_x * 0.96,
            shelf_d,
            0.04,
        )

    if sector.rod_z is not None and sector.floor_z < sector.rod_z < sector.ceiling_z:
        emit(
            "grapple_rod",
            0.0,
            sector.size_y * 0.15,
            sector.rod_z,
            sector.size_x * 0.96,
            0.05,
            0.05,
        )

    if sector.kind in ("closet", "alcove"):
        pockets.append(
            HidePocket(
                id=f"hide_{sector.id}",
                parent_id=sector.id,
                kind=f"{sector.kind}_alcove",
                x=sector.x,
                y=sector.y,
                z_min=sector.floor_z,
                z_max=sector.ceiling_z,
                size_x=sector.size_x,
                size_y=sector.size_y,
                yaw_rad=yaw,
            )
        )

    return boxes, pockets


def raycast_colliders(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    colliders: list[ColliderBox],
    max_dist: float = 30.0,
    grapple_only: bool = False,
) -> dict[str, Any] | None:
    """Exact 3D ray-vs-OBB intersection against compound colliders (for grapple physics & tests)."""
    dx, dy, dz = direction
    mag = math.sqrt(dx * dx + dy * dy + dz * dz)
    if mag <= 1e-9:
        return None
    dx, dy, dz = dx / mag, dy / mag, dz / mag

    best_t = max_dist
    best_hit: dict[str, Any] | None = None
    ox, oy, oz = origin

    for box in colliders:
        if grapple_only and not box.grappleable:
            continue
        # Transform ray into box local frame (rotate -yaw around Z)
        rx, ry, rz = ox - box.x, oy - box.y, oz - box.z
        c = math.cos(-box.yaw_rad)
        s = math.sin(-box.yaw_rad)
        lox = rx * c - ry * s
        loy = rx * s + ry * c
        loz = rz
        ldx = dx * c - dy * s
        ldy = dx * s + dy * c
        ldz = dz

        hx, hy, hz = 0.5 * box.size_x, 0.5 * box.size_y, 0.5 * box.size_z
        tmin = 0.0
        tmax = best_t
        hit_axis = 0
        hit_sign = 1.0
        missed = False

        for axis, (lo, ld, half) in enumerate(((lox, ldx, hx), (loy, ldy, hy), (loz, ldz, hz))):
            if abs(ld) < 1e-9:
                if lo < -half or lo > half:
                    missed = True
                    break
            else:
                inv = 1.0 / ld
                t1 = (-half - lo) * inv
                t2 = (half - lo) * inv
                sign = -1.0
                if t1 > t2:
                    t1, t2 = t2, t1
                    sign = 1.0
                if t1 > tmin:
                    tmin = t1
                    hit_axis = axis
                    hit_sign = sign
                if t2 < tmax:
                    tmax = t2
                if tmin > tmax:
                    missed = True
                    break

        if not missed and 0.0 < tmin < best_t:
            best_t = tmin
            # World hit point + normal
            hx_w = ox + dx * tmin
            hy_w = oy + dy * tmin
            hz_w = oz + dz * tmin
            lnx = hit_sign if hit_axis == 0 else 0.0
            lny = hit_sign if hit_axis == 1 else 0.0
            lnz = hit_sign if hit_axis == 2 else 0.0
            cf = math.cos(box.yaw_rad)
            sf = math.sin(box.yaw_rad)
            wnx = lnx * cf - lny * sf
            wny = lnx * sf + lny * cf
            best_hit = {
                "distance": round(tmin, 4),
                "point": [round(hx_w, 4), round(hy_w, 4), round(hz_w, 4)],
                "normal": [round(wnx, 4), round(wny, 4), round(lnz, 4)],
                "collider": box,
            }

    return best_hit


def apply_scan_delta(existing_raw: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """Merge an incremental phone delta payload into the stored raw scan JSON."""
    merged = {
        "schema_version": str(delta.get("schema_version", existing_raw.get("schema_version", "1.1"))),
        "scan_id": str(delta.get("scan_id", existing_raw.get("scan_id", "pixel8a_live"))),
        "coord_system": str(delta.get("coord_system", existing_raw.get("coord_system", "webxr_y_up"))),
        "floor_y": delta["floor_y"] if delta.get("floor_y") is not None else existing_raw.get("floor_y", 0.0),
        "oob_height_threshold_m": delta.get(
            "oob_height_threshold_m", existing_raw.get("oob_height_threshold_m", OOB_HEIGHT_THRESHOLD_M)
        ),
        "walkable": list(existing_raw.get("walkable", []) or []),
        "oob_marks": list(existing_raw.get("oob_marks", []) or []),
        "stations": list(existing_raw.get("stations", []) or []),
        "furniture": list(existing_raw.get("furniture", []) or []),
        "sectors": list(existing_raw.get("sectors", []) or []),
    }
    if delta.get("measured_ceiling_z") is not None:
        merged["measured_ceiling_z"] = float(delta["measured_ceiling_z"])
    elif existing_raw.get("measured_ceiling_z") is not None:
        merged["measured_ceiling_z"] = existing_raw["measured_ceiling_z"]

    if delta.get("reset"):
        merged["walkable"] = []
        merged["oob_marks"] = []
        merged["stations"] = []
        merged["furniture"] = []
        merged["sectors"] = []

    if "walkable" in delta and isinstance(delta["walkable"], list):
        merged["walkable"] = list(delta["walkable"])
    if "walkable_append" in delta and isinstance(delta["walkable_append"], list):
        merged["walkable"].extend(delta["walkable_append"])

    for key in ("oob_marks", "stations", "furniture", "sectors"):
        if key in delta and isinstance(delta[key], list):
            merged[key] = list(delta[key])
        append_key = f"{key}_append"
        if append_key in delta and isinstance(delta[append_key], list):
            merged[key].extend(delta[append_key])

    if delta.get("pop_walkable"):
        n = min(len(merged["walkable"]), int(delta["pop_walkable"]))
        if n > 0:
            del merged["walkable"][-n:]

    return merged


def normalize_scan(raw: dict[str, Any]) -> NormalizedScan:
    """Parse raw WebXR or legacy 3-label scan JSON into Blender Z-up coordinates.

    Accepts:
      - Legacy starter format: {"floor_y": 0, "walkable": [[x, z], ...], "stations": [...]}
      - Drop 1 format: adds furniture[], sectors[] (closets/doorways/headroom), clearance_bottom.
    """
    coord_system = str(raw.get("coord_system", "webxr_y_up"))
    is_blender_coords = coord_system == "blender_z_up"
    floor_y = float(raw.get("floor_y", 0.0) or 0.0)
    threshold = float(raw.get("oob_height_threshold_m", OOB_HEIGHT_THRESHOLD_M) or OOB_HEIGHT_THRESHOLD_M)
    measured_ceil = (
        float(raw["measured_ceiling_z"]) if raw.get("measured_ceiling_z") is not None else None
    )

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
        seen_ids: set[str] = set()
        for idx, entry in enumerate(entries or []):
            if not isinstance(entry, dict):
                continue
            kind = str(entry.get("class", entry.get("kind", "chair" if label == "station" else "oob"))).lower()
            preset = FURNITURE_PRESETS.get(kind, FURNITURE_PRESETS["station"])
            default_size = preset["size"]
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
            z_base = float(entry.get("z", 0.0))
            if not is_blender_coords and "y" in entry and entry["y"] is not None:
                z_base = max(0.0, float(entry["y"]) - floor_y)
            yaw = float(entry.get("yaw_rad", entry.get("yaw", 0.0)) or 0.0)
            fid = str(entry.get("id", f"{label}_{idx + 1}"))
            if fid in seen_ids:
                fid = f"{fid}_{idx + 1}"
            seen_ids.add(fid)

            clearance = (
                float(entry["clearance_bottom"])
                if entry.get("clearance_bottom") is not None
                else float(preset.get("clearance_bottom", 0.0))
            )
            seat_h = (
                float(entry["seat_height"])
                if entry.get("seat_height") is not None
                else preset.get("seat_height")
            )
            slab_t = (
                float(entry["slab_thickness"])
                if entry.get("slab_thickness") is not None
                else preset.get("slab_thickness")
            )
            shelf_count = int(entry.get("shelf_count", preset.get("shelf_count", 4)) or 4)
            grappleable = bool(entry.get("grappleable", True))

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
                    clearance_bottom=max(0.0, clearance),
                    seat_height=seat_h,
                    slab_thickness=slab_t,
                    shelf_count=shelf_count,
                    grappleable=grappleable,
                )
            )
        return out

    # Merge legacy stations[] and Drop-1 furniture[] cleanly
    combined_furniture = list(raw.get("stations", []) or []) + list(raw.get("furniture", []) or [])
    stations_out = parse_boxes(combined_furniture, label="station")
    oob_out = parse_boxes(raw.get("oob_marks", raw.get("oob", [])), label="oob")

    sectors_out: list[HeightSector] = []
    for idx, entry in enumerate(raw.get("sectors", []) or []):
        if not isinstance(entry, dict):
            continue
        kind = str(entry.get("class", entry.get("kind", "closet"))).lower()
        preset = SECTOR_PRESETS.get(kind, SECTOR_PRESETS["closet"])
        center = entry.get("center", [entry.get("x", 0.0), entry.get("z", 0.0)])
        if isinstance(center, (list, tuple)) and len(center) >= 2:
            wx, wy = to_xy(float(center[0]), float(center[1]))
        else:
            wx, wy = 0.0, 0.0
        size = entry.get("size", list(preset["size"]))
        if isinstance(size, (list, tuple)) and len(size) >= 2:
            sx, sy = float(size[0]), float(size[1])
        else:
            sx, sy = preset["size"]
        floor_z = float(entry.get("floor_z", preset["floor_z"]))
        ceil_z = float(entry.get("ceiling_z", preset["ceiling_z"]))
        shelf_z = entry.get("shelf_z", preset["shelf_z"])
        rod_z = entry.get("rod_z", preset["rod_z"])
        sectors_out.append(
            HeightSector(
                id=str(entry.get("id", f"sector_{idx + 1}")),
                kind=kind,
                x=wx,
                y=wy,
                size_x=max(0.25, sx),
                size_y=max(0.20, sy),
                floor_z=max(0.0, floor_z),
                ceiling_z=max(0.6, ceil_z),
                yaw_rad=float(entry.get("yaw_rad", entry.get("yaw", 0.0)) or 0.0),
                shelf_z=float(shelf_z) if shelf_z is not None else None,
                rod_z=float(rod_z) if rod_z is not None else None,
                carve_walkable=bool(entry.get("carve_walkable", True)),
            )
        )

    return NormalizedScan(
        schema_version=str(raw.get("schema_version", "1.1")),
        scan_id=str(raw.get("scan_id", "apartment_scan")),
        updated_at=str(raw.get("updated_at", "")),
        floor_y=floor_y,
        measured_ceiling_z=measured_ceil,
        oob_height_threshold_m=threshold,
        walkable=walkable_out,
        oob_marks=oob_out,
        stations=stations_out,
        sectors=sectors_out,
        raw_metadata={
            k: v
            for k, v in raw.items()
            if k not in ("walkable", "stations", "furniture", "oob_marks", "oob", "sectors")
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


def _point_in_oriented_rect_2d(
    px: float, py: float, cx: float, cy: float, sx: float, sy: float, yaw_rad: float
) -> bool:
    dx = px - cx
    dy = py - cy
    c = math.cos(-yaw_rad)
    s = math.sin(-yaw_rad)
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return abs(lx) <= 0.5 * sx and abs(ly) <= 0.5 * sy


def greedy_merge_rectangles(
    grid: list[list[int]],
    target_value: int,
    origin_x: float,
    origin_y: float,
    cell_size: float,
    predicate: Any | None = None,
) -> list[Rect2D]:
    """Merge contiguous grid cells into maximal axis-aligned rectangles."""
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
            gw = 1
            while gx + gw < nx and matches(gx + gw, gy):
                gw += 1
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
    """Solve occupancy grid, greedy OOB iceblocks, DOOM 2.5D sectors, and compound colliders."""
    p = (params or BlockoutParams()).clamped()
    # Respect measured ceiling height from phone headroom tap if user hasn't explicitly overridden
    if scan.measured_ceiling_z is not None and abs(p.oob_height - 2.60) < 1e-4:
        clamped_h = max(1.6, min(4.5, scan.measured_ceiling_z))
        p = BlockoutParams(**{**asdict(p), "oob_height": clamped_h, "ceiling_height": clamped_h}).clamped()

    cell = p.cell_size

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
    for sec in scan.sectors:
        half = 0.5 * math.hypot(sec.size_x, sec.size_y)
        xs.extend([sec.x - half, sec.x + half])
        ys.extend([sec.y - half, sec.y + half])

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

    if nx * ny > 120_000:
        scale = math.sqrt((nx * ny) / 120_000)
        cell = round(cell * scale, 3)
        nx = max(3, int(math.ceil((max_x - origin_x) / cell)))
        ny = max(3, int(math.ceil((max_y - origin_y) / cell)))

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
            clearance_bottom=s.clearance_bottom,
            seat_height=s.seat_height,
            slab_thickness=s.slab_thickness,
            shelf_count=s.shelf_count,
            grappleable=s.grappleable,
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
            clearance_bottom=o.clearance_bottom,
            grappleable=o.grappleable,
        )
        for o in scan.oob_marks
    ]
    shifted_sectors = [
        HeightSector(
            id=sec.id,
            kind=sec.kind,
            x=sec.x - offset_x,
            y=sec.y - offset_y,
            size_x=sec.size_x,
            size_y=sec.size_y,
            floor_z=sec.floor_z,
            ceiling_z=sec.ceiling_z,
            yaw_rad=sec.yaw_rad,
            shelf_z=sec.shelf_z,
            rod_z=sec.rod_z,
            carve_walkable=sec.carve_walkable,
        )
        for sec in scan.sectors
    ]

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

    def stamp_oriented_rect(cx: float, cy: float, sx: float, sy: float, yaw: float, val: int) -> None:
        half = 0.5 * math.hypot(sx, sy) + cell
        gx0 = max(1 if val == CELL_WALKABLE else 0, int(math.floor((cx - half - origin_x) / cell)))
        gx1 = min(nx - 2 if val == CELL_WALKABLE else nx - 1, int(math.ceil((cx + half - origin_x) / cell)))
        gy0 = max(1 if val == CELL_WALKABLE else 0, int(math.floor((cy - half - origin_y) / cell)))
        gy1 = min(ny - 2 if val == CELL_WALKABLE else ny - 1, int(math.ceil((cy + half - origin_y) / cell)))
        for gy in range(gy0, gy1 + 1):
            py = origin_y + (gy + 0.5) * cell
            for gx in range(gx0, gx1 + 1):
                px = origin_x + (gx + 0.5) * cell
                if _point_in_oriented_rect_2d(px, py, cx, cy, sx, sy, yaw):
                    grid[gy][gx] = val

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

    # Carve floor underneath closets / doorways / low-ceiling sectors so ferrets can enter them
    for sec in shifted_sectors:
        if sec.carve_walkable:
            stamp_oriented_rect(sec.x, sec.y, sec.size_x, sec.size_y, sec.yaw_rad, CELL_WALKABLE)

    # Also carve walkable floor beneath separate compound furniture that has under-clearance
    # (beds/tables/chairs sitting slightly outside the walk trail should have floor under them, not solid OOB ice!)
    if p.station_mode == "separate":
        for st in shifted_stations:
            if st.clearance_bottom >= 0.08 or st.kind in ("bed", "chair", "table", "desk", "couch", "shelf"):
                stamp_oriented_rect(st.x, st.y, st.size_x, st.size_y, st.yaw_rad, CELL_WALKABLE)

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

    for box in shifted_oob:
        stamp_oriented_rect(box.x, box.y, box.size_x, box.size_y, box.yaw_rad, CELL_OOB)

    active_stations: list[BoxFeature] = []
    if p.station_mode == "merge_into_oob":
        for box in shifted_stations:
            stamp_oriented_rect(box.x, box.y, box.size_x, box.size_y, box.yaw_rad, CELL_OOB)
    elif p.station_mode == "separate":
        active_stations = shifted_stations

    walkable_rects = greedy_merge_rectangles(grid, CELL_WALKABLE, origin_x, origin_y, cell)

    if p.oob_mode == "walls_only":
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

    # Assemble full compound physics collider list + hide pockets
    colliders: list[ColliderBox] = []
    hide_pockets: list[HidePocket] = []

    for idx, r in enumerate(walkable_rects):
        colliders.append(
            ColliderBox(
                id=f"floor_{idx}",
                parent_id="DOOM_Walkable_Floor",
                label="floor",
                kind="walkable",
                part="floor_slab",
                x=r.center_x,
                y=r.center_y,
                z=-p.floor_thickness * 0.5,
                size_x=r.width,
                size_y=r.depth,
                size_z=p.floor_thickness,
                yaw_rad=0.0,
                grappleable=True,
            )
        )

    for idx, r in enumerate(oob_rects):
        colliders.append(
            ColliderBox(
                id=f"oob_{idx}",
                parent_id="DOOM_OOB_Iceblocks",
                label="oob",
                kind="iceblock",
                part="iceblock",
                x=r.center_x,
                y=r.center_y,
                z=p.oob_height * 0.5,
                size_x=r.width,
                size_y=r.depth,
                size_z=p.oob_height,
                yaw_rad=0.0,
                grappleable=True,
            )
        )

    for st in active_stations:
        sub_boxes, sub_pockets = decompose_box_feature(st, lod=p.lod)
        colliders.extend(sub_boxes)
        hide_pockets.extend(sub_pockets)

    for sec in shifted_sectors:
        sub_boxes, sub_pockets = decompose_height_sector(sec, p.oob_height)
        colliders.extend(sub_boxes)
        hide_pockets.extend(sub_pockets)

    if p.include_ceiling and walkable_rects:
        colliders.append(
            ColliderBox(
                id="ceiling_0",
                parent_id="DOOM_Ceiling_Slab",
                label="ceiling",
                kind="ceiling",
                part="ceiling_slab",
                x=origin_x + 0.5 * nx * cell,
                y=origin_y + 0.5 * ny * cell,
                z=p.ceiling_height + 0.06,
                size_x=nx * cell,
                size_y=ny * cell,
                size_z=0.12,
                yaw_rad=0.0,
                grappleable=True,
            )
        )

    return SolvedBlockout(
        params=p,
        origin_x=origin_x,
        origin_y=origin_y,
        offset_x=offset_x,
        offset_y=offset_y,
        nx=nx,
        ny=ny,
        cell_size=cell,
        floor_y=scan.floor_y,
        grid=grid,
        walkable_rects=walkable_rects,
        oob_rects=oob_rects,
        boundary_walls=boundary_walls,
        stations=active_stations,
        explicit_oob=shifted_oob,
        sectors=shifted_sectors,
        colliders=colliders,
        hide_pockets=hide_pockets,
        path_points=path_points,
    )


def generate_sample_apartment_scan() -> dict[str, Any]:
    """Build a realistic apartment scan showcasing walls, compound furniture, and a closet sector."""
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

    # Entry hallway -> living room loop around a central OOB ottoman/table island
    walk_segment(0.0, 0.0, 0.0, -2.0)
    walk_segment(0.0, -2.0, 2.8, -2.0)
    walk_segment(2.8, -2.0, 2.8, -4.6)
    walk_segment(2.8, -4.6, 0.2, -4.6)
    walk_segment(0.2, -4.6, 0.2, -2.2)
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
        "schema_version": "1.1",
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
                "size": [1.95, 0.90, 0.86],
                "clearance_bottom": 0.12,
                "yaw_rad": 0.0,
            },
            {
                "id": "station_2",
                "class": "chair",
                "center": [-0.35, -3.55],
                "size": [0.75, 0.75, 0.90],
                "clearance_bottom": 0.44,
                "yaw_rad": 1.57,
            },
            {
                "id": "station_3",
                "class": "bed",
                "center": [6.15, -2.90],
                "size": [1.55, 2.00, 0.65],
                "clearance_bottom": 0.26,
                "yaw_rad": 0.0,
            },
        ],
        "furniture": [
            {
                "id": "furn_desk",
                "class": "desk",
                "center": [4.90, -1.05],
                "size": [1.30, 0.68, 0.76],
                "clearance_bottom": 0.70,
                "yaw_rad": 0.0,
            },
            {
                "id": "furn_shelf",
                "class": "shelf",
                "center": [2.85, -1.40],
                "size": [0.95, 0.36, 1.80],
                "clearance_bottom": 0.06,
                "shelf_count": 4,
                "yaw_rad": 0.0,
            },
        ],
        "sectors": [
            {
                "id": "sector_doorway",
                "class": "doorway",
                "center": [3.55, -3.40],
                "size": [0.75, 0.85],
                "floor_z": 0.0,
                "ceiling_z": 2.04,
                "yaw_rad": 0.0,
            },
            {
                "id": "sector_closet",
                "class": "closet",
                "center": [4.90, -4.85],
                "size": [1.45, 0.85],
                "floor_z": 0.0,
                "ceiling_z": 2.05,
                "shelf_z": 1.72,
                "rod_z": 1.58,
                "yaw_rad": 0.0,
            },
        ],
    }
