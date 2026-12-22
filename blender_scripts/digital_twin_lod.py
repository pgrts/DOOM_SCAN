"""Game-ready Blender 5.2 LTS / 4.x Digital Twin LOD & Compound-Collider Generator.

Builds poly-budgeted, headroom-preserving digital twin environments with:
  - Multi-LOD hierarchy (LOD0 > LOD1 > LOD2) and Staged Capture LoD (L0..L3)
  - 4 parametric compound-collider archetypes:
      wall_plane | box_solid | slab_with_legs | under_clearance_cut
  - Preserved under-desk, doorway lintel, and 10-12cm toy-soldier clearances
  - Single-cluster hot-replacement (replace_single_cluster) without rebuilding the room
  - Bounds-locked L3 visual prop clamping (clamp_visual_mesh_to_collider)
  - Real BMesh optimization: bottom-face culling (z <= 0.005), vertex welding,
    coplanar face dissolution, strict final_tris <= target_max_tris enforcement,
    and pure-BMesh cubic UV projection (bm.loops.layers.uv)
  - Flat top-only TWIN_NavMesh_Walkable (z = 0.004) & UCX_TWIN_* wire colliders
  - Privacy-safe simplified multiplayer twin JSON export (zero camera frames)

Strict Blender 5.2 LTS / 4.x compliance:
  - Pure bpy + bmesh + Python stdlib (zero external packages).
  - NEVER writes Material.use_nodes when node_tree already exists.
  - NEVER touches Mesh.use_auto_smooth, Scene.node_tree, bgl, or read_factory_settings().
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from doom_core import (  # noqa: E402
    BlockoutParams,
    HeadroomAnalysis,
    HeightBlock,
    NormalizedScan,
    SolvedHeightmap,
    StationBox,
    VerticalSpanBlock,
    analyze_walkable_headroom,
    load_scan_file,
    normalize_scan,
    solve_heightmap,
)

RESULT_MARKER = "__DOOM_SCAN_RESULT__:"

COMPOUND_COLLIDER_ARCHETYPES: tuple[str, ...] = (
    "wall_plane",
    "box_solid",
    "slab_with_legs",
    "under_clearance_cut",
)

CAPTURE_STAGES: tuple[str, ...] = ("L0", "L1", "L2", "L3")

TWIN_PALETTES: dict[str, dict[str, dict[str, Any]]] = {
    "twin_clean": {
        "floor": {"rgba": (0.20, 0.24, 0.22, 1.0), "roughness": 0.80, "metallic": 0.04},
        "navmesh": {"rgba": (0.14, 0.72, 0.44, 0.55), "roughness": 0.45, "metallic": 0.0, "emission": 0.15},
        "walls": {"rgba": (0.76, 0.78, 0.80, 1.0), "roughness": 0.72, "metallic": 0.05},
        "portal": {"rgba": (0.28, 0.68, 0.90, 0.75), "roughness": 0.35, "metallic": 0.10},
        "asset_wood": {"rgba": (0.58, 0.40, 0.24, 1.0), "roughness": 0.58, "metallic": 0.04},
        "asset_fabric": {"rgba": (0.34, 0.42, 0.54, 1.0), "roughness": 0.86, "metallic": 0.0},
        "asset_metal": {"rgba": (0.48, 0.52, 0.56, 1.0), "roughness": 0.36, "metallic": 0.45},
        "collider": {"rgba": (0.18, 0.95, 0.55, 0.30), "roughness": 0.50, "metallic": 0.0},
        "origin": {"rgba": (1.00, 0.55, 0.12, 1.0), "roughness": 0.30, "metallic": 0.10, "emission": 0.65},
        "ceiling": {"rgba": (0.88, 0.88, 0.90, 0.45), "roughness": 0.85, "metallic": 0.0},
    },
    "heightmap": {
        "floor": {"rgba": (0.11, 0.36, 0.22, 1.0), "roughness": 0.78, "metallic": 0.04},
        "navmesh": {"rgba": (0.20, 0.88, 0.52, 0.55), "roughness": 0.40, "metallic": 0.0, "emission": 0.2},
        "walls": {"rgba": (0.18, 0.62, 0.84, 0.92), "roughness": 0.32, "metallic": 0.12},
        "portal": {"rgba": (0.94, 0.76, 0.22, 0.80), "roughness": 0.42, "metallic": 0.08},
        "asset_wood": {"rgba": (0.94, 0.48, 0.20, 1.0), "roughness": 0.50, "metallic": 0.08},
        "asset_fabric": {"rgba": (0.86, 0.38, 0.46, 1.0), "roughness": 0.65, "metallic": 0.05},
        "asset_metal": {"rgba": (0.36, 0.78, 0.92, 1.0), "roughness": 0.30, "metallic": 0.35},
        "collider": {"rgba": (0.28, 0.92, 1.00, 0.30), "roughness": 0.40, "metallic": 0.0},
        "origin": {"rgba": (1.00, 0.35, 0.65, 1.0), "roughness": 0.30, "metallic": 0.10, "emission": 0.6},
        "ceiling": {"rgba": (0.14, 0.34, 0.48, 0.40), "roughness": 0.40, "metallic": 0.08},
    },
    "doom_classic": {
        "floor": {"rgba": (0.25, 0.24, 0.22, 1.0), "roughness": 0.85, "metallic": 0.08},
        "navmesh": {"rgba": (0.25, 0.95, 0.45, 0.55), "roughness": 0.40, "metallic": 0.0, "emission": 0.2},
        "walls": {"rgba": (0.36, 0.38, 0.34, 1.0), "roughness": 0.78, "metallic": 0.18},
        "portal": {"rgba": (0.68, 0.22, 0.14, 0.85), "roughness": 0.50, "metallic": 0.25},
        "asset_wood": {"rgba": (0.48, 0.36, 0.24, 1.0), "roughness": 0.72, "metallic": 0.12},
        "asset_fabric": {"rgba": (0.44, 0.32, 0.30, 1.0), "roughness": 0.80, "metallic": 0.06},
        "asset_metal": {"rgba": (0.42, 0.45, 0.44, 1.0), "roughness": 0.42, "metallic": 0.45},
        "collider": {"rgba": (0.25, 0.95, 0.45, 0.30), "roughness": 0.45, "metallic": 0.0},
        "origin": {"rgba": (0.95, 0.35, 0.15, 1.0), "roughness": 0.35, "metallic": 0.15, "emission": 0.5},
        "ceiling": {"rgba": (0.22, 0.24, 0.23, 0.50), "roughness": 0.85, "metallic": 0.15},
    },
}


@dataclass(frozen=True)
class DigitalTwinParams:
    """Parameterized controls for Blender 5.2 game-ready digital twin LOD generation."""

    lod_level: int = 1  # 0 (hero), 1 (balanced game-ready), 2 (mobile/WebXR)
    capture_stage: str = "L2"  # "L0" (shell) | "L1" (box colliders) | "L2" (compound) | "L3" (clamped visual)
    lod_stage: str | None = None  # optional alias for capture_stage
    target_max_tris: int = 5000
    decimate_planar_deg: float = 3.0
    cull_bottom_faces: bool = True
    weld_distance_m: float = 0.002
    preserve_headroom: bool = True
    generate_colliders: bool = True
    generate_navmesh: bool = True
    uv_box_project: bool = True
    uv_scale: float = 1.0
    agent_height_m: float = 1.75
    crouch_height_m: float = 0.90
    toy_soldier_height_m: float = 0.11
    toy_soldier_radius_m: float = 0.035
    ceiling_height_m: float = 2.50
    include_ceiling_plane: bool = False
    hide_default_cube: bool = True
    collection_name: str = "DOOM_DIGITAL_TWIN"
    doom_palette: str = "twin_clean"

    def clamped(self) -> "DigitalTwinParams":
        lod = max(0, min(2, int(self.lod_level)))
        raw_stage = str(self.lod_stage if self.lod_stage is not None else self.capture_stage).upper().strip()
        stage = raw_stage if raw_stage in CAPTURE_STAGES else "L2"
        max_tris = max(80, min(250_000, int(self.target_max_tris)))
        planar = max(0.0, min(45.0, float(self.decimate_planar_deg)))
        weld = max(0.0, min(0.05, float(self.weld_distance_m)))
        uv_s = max(0.05, min(20.0, float(self.uv_scale)))
        stand_h = max(0.60, min(2.50, float(self.agent_height_m)))
        crouch_h = max(0.30, min(stand_h, float(self.crouch_height_m)))
        toy_h = max(0.04, min(0.40, float(self.toy_soldier_height_m)))
        toy_r = max(0.01, min(0.20, float(self.toy_soldier_radius_m)))
        ceil_h = max(1.80, min(6.00, float(self.ceiling_height_m)))
        pal = self.doom_palette if self.doom_palette in TWIN_PALETTES else "twin_clean"
        return DigitalTwinParams(
            lod_level=lod,
            capture_stage=stage,
            lod_stage=stage,
            target_max_tris=max_tris,
            decimate_planar_deg=planar,
            cull_bottom_faces=bool(self.cull_bottom_faces),
            weld_distance_m=weld,
            preserve_headroom=bool(self.preserve_headroom),
            generate_colliders=bool(self.generate_colliders),
            generate_navmesh=bool(self.generate_navmesh),
            uv_box_project=bool(self.uv_box_project),
            uv_scale=uv_s,
            agent_height_m=stand_h,
            crouch_height_m=crouch_h,
            toy_soldier_height_m=toy_h,
            toy_soldier_radius_m=toy_r,
            ceiling_height_m=ceil_h,
            include_ceiling_plane=bool(self.include_ceiling_plane),
            hide_default_cube=bool(self.hide_default_cube),
            collection_name=str(self.collection_name or "DOOM_DIGITAL_TWIN"),
            doom_palette=pal,
        )


def _coerce_twin_params(
    twin_params: DigitalTwinParams | dict[str, Any] | None,
) -> DigitalTwinParams:
    if twin_params is None:
        return DigitalTwinParams().clamped()
    if isinstance(twin_params, DigitalTwinParams):
        return twin_params.clamped()
    if isinstance(twin_params, dict):
        valid = {f.name for f in fields(DigitalTwinParams)}
        filtered = {k: v for k, v in twin_params.items() if k in valid}
        return DigitalTwinParams(**filtered).clamped()
    raise TypeError(f"Expected DigitalTwinParams, dict, or None, got {type(twin_params).__name__}")


def _coerce_blockout_params(
    blockout_params: BlockoutParams | dict[str, Any] | None,
) -> BlockoutParams:
    if blockout_params is None:
        return BlockoutParams().clamped()
    if isinstance(blockout_params, BlockoutParams):
        return blockout_params.clamped()
    if isinstance(blockout_params, dict):
        valid = {f.name for f in fields(BlockoutParams)}
        filtered = {k: v for k, v in blockout_params.items() if k in valid}
        return BlockoutParams(**filtered).clamped()
    raise TypeError(f"Expected BlockoutParams, dict, or None, got {type(blockout_params).__name__}")


def _get_custom_prop(obj: Any, key: str, default: Any = None) -> Any:
    """Read Blender ID custom property safely on both live Blender objects and minimal mocks."""
    try:
        return obj[key]
    except (KeyError, TypeError, AttributeError):
        return default


def _snap_manhattan_yaw(yaw_rad: float, tolerance_rad: float = 0.26) -> float:
    """Snap near-orthogonal wall yaw angles to exact Manhattan 90-degree multiples."""
    quarter = 0.5 * math.pi
    nearest = round(yaw_rad / quarter) * quarter
    if abs(yaw_rad - nearest) <= tolerance_rad:
        return 0.0 if abs(nearest) < 1e-6 else round(nearest, 6)
    return round(yaw_rad, 6)


def _normalize_bounds_dict(bounds: dict[str, Any] | None) -> dict[str, float]:
    """Normalize center/size or min/max bounds into a complete canonical dictionary."""
    b = dict(bounds or {})
    if "min_x" in b and "max_x" in b:
        min_x = float(b["min_x"])
        max_x = float(b["max_x"])
        cx = 0.5 * (min_x + max_x)
        sx = max(0.04, abs(max_x - min_x))
    else:
        cx = float(b.get("x", 0.0))
        sx = max(0.04, float(b.get("size_x", 0.60)))
        min_x = cx - 0.5 * sx
        max_x = cx + 0.5 * sx

    if "min_y" in b and "max_y" in b:
        min_y = float(b["min_y"])
        max_y = float(b["max_y"])
        cy = 0.5 * (min_y + max_y)
        sy = max(0.04, abs(max_y - min_y))
    else:
        cy = float(b.get("y", 0.0))
        sy = max(0.04, float(b.get("size_y", 0.60)))
        min_y = cy - 0.5 * sy
        max_y = cy + 0.5 * sy

    z_min = float(b.get("z_min", b.get("min_z", 0.0)))
    z_max = float(b.get("z_max", b.get("max_z", max(z_min + 0.10, 0.80))))
    if z_max <= z_min + 0.02:
        z_max = z_min + 0.05

    yaw_rad = float(b.get("yaw_rad", 0.0) or 0.0)
    return {
        "x": round(cx, 5),
        "y": round(cy, 5),
        "min_x": round(min_x, 5),
        "max_x": round(max_x, 5),
        "min_y": round(min_y, 5),
        "max_y": round(max_y, 5),
        "size_x": round(sx, 5),
        "size_y": round(sy, 5),
        "z_min": round(z_min, 5),
        "z_max": round(z_max, 5),
        "yaw_rad": round(yaw_rad, 6),
    }


def _make_part(
    tag: str,
    cx: float,
    cy: float,
    z_min: float,
    z_max: float,
    sx: float,
    sy: float,
    yaw_rad: float = 0.0,
    cull_bottom_faces: bool = True,
    material_index: int = 0,
) -> dict[str, Any]:
    sz = max(0.02, z_max - z_min)
    cz = z_min + 0.5 * sz
    bottom_culled = bool(cull_bottom_faces and z_min <= 0.005)
    tris = 10 if bottom_culled else 12
    return {
        "tag": tag,
        "cx": round(cx, 5),
        "cy": round(cy, 5),
        "cz": round(cz, 5),
        "sx": round(max(0.02, sx), 5),
        "sy": round(max(0.02, sy), 5),
        "sz": round(sz, 5),
        "z_min": round(z_min, 5),
        "z_max": round(z_min + sz, 5),
        "yaw_rad": round(yaw_rad, 6),
        "tris": tris,
        "bottom_culled": bottom_culled,
        "material_index": int(material_index),
    }


def _local_to_world_xy(
    cx: float, cy: float, lx: float, ly: float, yaw_rad: float
) -> tuple[float, float]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return cx + lx * c - ly * s, cy + lx * s + ly * c


def _add_box_to_bmesh(
    bm: Any,
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
    yaw_rad: float = 0.0,
    material_index: int = 0,
    omit_bottom: bool = False,
) -> None:
    """Append an axis-aligned or Z-rotated box to a BMesh with outward CCW winding."""
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
    local_corners = (
        (-hx, -hy, -hz),
        (hx, -hy, -hz),
        (hx, hy, -hz),
        (-hx, hy, -hz),
        (-hx, -hy, hz),
        (hx, -hy, hz),
        (hx, hy, hz),
        (-hx, hy, hz),
    )
    verts = [
        bm.verts.new((cx + (lx * cos_y - ly * sin_y), cy + (lx * sin_y + ly * cos_y), cz + lz))
        for lx, ly, lz in local_corners
    ]
    face_indices = [
        (4, 5, 6, 7),  # +Z top
        (0, 1, 5, 4),  # -Y front
        (2, 3, 7, 6),  # +Y back
        (0, 4, 7, 3),  # -X left
        (1, 2, 6, 5),  # +X right
    ]
    if not omit_bottom:
        face_indices.insert(0, (0, 3, 2, 1))  # -Z bottom

    for fi in face_indices:
        face = bm.faces.new((verts[fi[0]], verts[fi[1]], verts[fi[2]], verts[fi[3]]))
        if hasattr(face, "material_index"):
            face.material_index = material_index


def _emit_parts_to_bmesh(
    bm: Any,
    parts: Sequence[dict[str, Any]],
    *,
    defer_bottom_cull: bool = False,
    material_index_override: int | None = None,
) -> None:
    """Emit parametric part boxes into a BMesh.

    When defer_bottom_cull=True, all 6 faces are emitted so optimize_bmesh_game_ready
    can perform and report real bottom-face culling on the BMesh.
    """
    for p in parts:
        mat_idx = p.get("material_index", 0) if material_index_override is None else material_index_override
        _add_box_to_bmesh(
            bm,
            float(p["cx"]),
            float(p["cy"]),
            float(p["cz"]),
            float(p["sx"]),
            float(p["sy"]),
            float(p["sz"]),
            yaw_rad=float(p.get("yaw_rad", 0.0)),
            material_index=int(mat_idx),
            omit_bottom=(False if defer_bottom_cull else bool(p.get("bottom_culled", False))),
        )


def _bmesh_tri_count(bm: Any) -> int:
    return sum(max(0, len(f.verts) - 2) for f in bm.faces)


def apply_cubic_uv_projection(bm: Any, uv_scale: float = 1.0) -> int:
    """Pure-BMesh tri-planar cubic UV projection (safe in headless & Blender 5.2)."""
    uv_layer = bm.loops.layers.uv.verify()
    scale = max(0.05, float(uv_scale))
    bm.normal_update()
    loop_count = 0
    for f in bm.faces:
        nx = abs(float(f.normal[0]))
        ny = abs(float(f.normal[1]))
        nz = abs(float(f.normal[2]))
        for lp in f.loops:
            vx = float(lp.vert.co[0])
            vy = float(lp.vert.co[1])
            vz = float(lp.vert.co[2])
            if nz >= nx and nz >= ny:
                u, v = vx * scale, vy * scale
            elif nx >= ny:
                u, v = vy * scale, vz * scale
            else:
                u, v = vx * scale, vz * scale
            lp[uv_layer].uv = (round(u, 5), round(v, 5))
            loop_count += 1
    return loop_count


def optimize_bmesh_game_ready(
    bm: Any,
    bmesh_mod: Any = None,
    *,
    cull_bottom_faces: bool = True,
    weld_distance_m: float = 0.002,
    decimate_planar_deg: float = 3.0,
    uv_box_project: bool = True,
    uv_scale: float = 1.0,
    bottom_z_epsilon: float = 0.005,
) -> dict[str, Any]:
    """Optimize a BMesh for real-time engines: bottom-face culling, welding, planar dissolve & box UVs."""
    bm.normal_update()
    initial_tris = _bmesh_tri_count(bm)
    initial_verts = len(bm.verts)
    bottom_faces_culled = 0

    # 1. Cull invisible floor-contact bottom faces (z <= bottom_z_epsilon, normal pointing down)
    if cull_bottom_faces:
        to_remove = [
            f
            for f in list(bm.faces)
            if float(f.normal[2]) < -0.85
            and all(float(v.co[2]) <= bottom_z_epsilon for v in f.verts)
        ]
        for f in to_remove:
            bm.faces.remove(f)
            bottom_faces_culled += 1

    # 2. Weld duplicate/seam vertices
    ops = getattr(bmesh_mod, "ops", None) if bmesh_mod is not None else None
    if weld_distance_m > 0.0 and ops is not None and hasattr(ops, "remove_doubles") and len(bm.verts) >= 2:
        ops.remove_doubles(bm, verts=list(bm.verts), dist=float(weld_distance_m))
        # Drop any faces made degenerate by welding
        degen = [f for f in list(bm.faces) if len(set(f.verts)) < 3]
        for f in degen:
            bm.faces.remove(f)

    # 3. Dissolve coplanar faces within angle threshold
    if (
        decimate_planar_deg > 0.0
        and ops is not None
        and hasattr(ops, "dissolve_limit")
        and len(bm.verts) >= 3
    ):
        try:
            ops.dissolve_limit(
                bm,
                angle_limit=math.radians(float(decimate_planar_deg)),
                verts=list(bm.verts),
                edges=list(bm.edges),
            )
        except Exception:
            pass

    bm.normal_update()

    # 4. Pure-BMesh cubic UV projection
    uv_loops = 0
    if uv_box_project and len(bm.faces) > 0:
        uv_loops = apply_cubic_uv_projection(bm, uv_scale=uv_scale)

    final_tris = _bmesh_tri_count(bm)
    final_verts = len(bm.verts)
    return {
        "initial_tris": initial_tris,
        "final_tris": final_tris,
        "bottom_faces_culled": bottom_faces_culled,
        "initial_verts": initial_verts,
        "final_verts": final_verts,
        "verts_welded": max(0, initial_verts - final_verts),
        "uv_projected": bool(uv_box_project and uv_loops > 0),
        "uv_loops": uv_loops,
    }


def build_compound_collider_archetype(
    bm: Any = None,
    *,
    archetype: str = "box_solid",
    cluster_id: str = "cluster_01",
    bounds: dict[str, Any] | None = None,
    seat_height_m: float | None = None,
    leg_radius_m: float = 0.025,
    clearance_z_m: float = 0.14,
    carve_under: bool = True,
    cull_bottom_faces: bool = True,
    toy_soldier_height_m: float = 0.11,
    toy_soldier_radius_m: float = 0.035,
    slab_thickness_m: float = 0.05,
    material_index: int = 0,
    lod_level: int = 1,
    label: str = "",
    defer_bottom_cull: bool = False,
) -> dict[str, Any]:
    """Build one of the 4 parametric compound-collider archetypes (pure Python or into BMesh).

    Archetypes:
      - wall_plane: Manhattan-snapped architectural wall/divider slab.
      - box_solid: Floor-resting solid furniture/cabinet collider.
      - slab_with_legs: Floating tabletop/seat slab + 4 corner legs + optional backrest
        with open physical space underneath for 10-12cm toy soldiers.
      - under_clearance_cut: Suspended couch/bed/cabinet body with >=0.14m crawlspace
        carved underneath + short corner feet.
    """
    arch = archetype if archetype in COMPOUND_COLLIDER_ARCHETYPES else "box_solid"
    b = _normalize_bounds_dict(bounds)
    cx, cy = b["x"], b["y"]
    sx, sy = b["size_x"], b["size_y"]
    z_min, z_max = b["z_min"], b["z_max"]
    yaw = b["yaw_rad"]
    toy_h = max(0.04, float(toy_soldier_height_m))
    toy_d = 2.0 * max(0.01, float(toy_soldier_radius_m))
    leg_r = max(0.012, min(0.08, float(leg_radius_m)))
    parts: list[dict[str, Any]] = []
    clearance_below_m = max(0.0, z_min)
    toy_passable = False

    if arch == "wall_plane":
        yaw = _snap_manhattan_yaw(yaw)
        b["yaw_rad"] = yaw
        parts.append(
            _make_part(
                "wall_plane",
                cx,
                cy,
                z_min,
                z_max,
                sx,
                sy,
                yaw_rad=yaw,
                cull_bottom_faces=cull_bottom_faces,
                material_index=material_index,
            )
        )
        clearance_below_m = max(0.0, z_min)
        toy_passable = bool(clearance_below_m >= toy_h)

    elif arch == "box_solid" or not carve_under:
        parts.append(
            _make_part(
                "solid_body",
                cx,
                cy,
                z_min,
                z_max,
                sx,
                sy,
                yaw_rad=yaw,
                cull_bottom_faces=cull_bottom_faces,
                material_index=material_index,
            )
        )
        clearance_below_m = max(0.0, z_min)
        toy_passable = bool(clearance_below_m >= toy_h)

    elif arch == "slab_with_legs":
        slab_top = min(z_max, max(0.20, float(seat_height_m))) if seat_height_m is not None else z_max
        slab_t = min(0.08, max(0.03, float(slab_thickness_m)))
        slab_z_min = max(toy_h + 0.03, slab_top - slab_t)
        if slab_z_min >= slab_top - 0.02:
            slab_z_min = max(0.08, slab_top - 0.04)

        parts.append(
            _make_part(
                "top_slab",
                cx,
                cy,
                slab_z_min,
                slab_top,
                sx,
                sy,
                yaw_rad=yaw,
                cull_bottom_faces=False,  # floating underside remains visible/solid
                material_index=material_index,
            )
        )

        leg_w = max(0.025, min(0.10, 2.0 * leg_r))
        inset_x = max(0.0, 0.5 * sx - 0.65 * leg_w)
        inset_y = max(0.0, 0.5 * sy - 0.65 * leg_w)
        corners = (
            ("leg_1", -inset_x, -inset_y),
            ("leg_2", inset_x, -inset_y),
            ("leg_3", inset_x, inset_y),
            ("leg_4", -inset_x, inset_y),
        )
        for tag, lx, ly in corners:
            wx, wy = _local_to_world_xy(cx, cy, lx, ly, yaw)
            parts.append(
                _make_part(
                    tag,
                    wx,
                    wy,
                    0.0,
                    slab_z_min,
                    leg_w,
                    leg_w,
                    yaw_rad=yaw,
                    cull_bottom_faces=cull_bottom_faces,
                    material_index=material_index,
                )
            )

        # Chair/bench backrest if total z_max rises meaningfully above seat slab
        if z_max > slab_top + 0.08:
            back_t = max(0.04, min(0.09, sy * 0.14))
            bx, by = _local_to_world_xy(cx, cy, 0.0, 0.5 * sy - 0.5 * back_t, yaw)
            parts.append(
                _make_part(
                    "backrest",
                    bx,
                    by,
                    slab_top,
                    z_max,
                    sx,
                    back_t,
                    yaw_rad=yaw,
                    cull_bottom_faces=False,
                    material_index=material_index,
                )
            )

        clearance_below_m = slab_z_min
        leg_gap_x = sx - 2.0 * leg_w
        leg_gap_y = sy - 2.0 * leg_w
        toy_passable = bool(clearance_below_m >= toy_h and max(leg_gap_x, leg_gap_y) >= toy_d)

    else:  # "under_clearance_cut"
        cz = max(0.0, min(z_max - 0.10, float(clearance_z_m)))
        parts.append(
            _make_part(
                "suspended_body",
                cx,
                cy,
                cz,
                z_max,
                sx,
                sy,
                yaw_rad=yaw,
                cull_bottom_faces=(cull_bottom_faces and cz <= 0.005),
                material_index=material_index,
            )
        )
        if cz > 0.02 and lod_level < 2:
            foot_w = max(0.04, min(0.10, 2.0 * leg_r))
            inset_x = max(0.0, 0.5 * sx - 0.7 * foot_w)
            inset_y = max(0.0, 0.5 * sy - 0.7 * foot_w)
            for tag, lx, ly in (
                ("foot_1", -inset_x, -inset_y),
                ("foot_2", inset_x, -inset_y),
                ("foot_3", inset_x, inset_y),
                ("foot_4", -inset_x, inset_y),
            ):
                wx, wy = _local_to_world_xy(cx, cy, lx, ly, yaw)
                parts.append(
                    _make_part(
                        tag,
                        wx,
                        wy,
                        0.0,
                        cz,
                        foot_w,
                        foot_w,
                        yaw_rad=yaw,
                        cull_bottom_faces=cull_bottom_faces,
                        material_index=material_index,
                    )
                )
        clearance_below_m = cz
        toy_passable = bool(clearance_below_m >= toy_h)

    if bm is not None:
        _emit_parts_to_bmesh(bm, parts, defer_bottom_cull=defer_bottom_cull)

    total_tris = sum(int(p["tris"]) for p in parts)
    return {
        "ok": True,
        "cluster_id": str(cluster_id),
        "label": str(label or arch),
        "archetype": arch,
        "bounds": b,
        "parts": parts,
        "clearance_below_m": round(clearance_below_m, 4),
        "has_under_clearance": bool(clearance_below_m >= toy_h),
        "toy_soldier_passable": bool(toy_passable),
        "tri_count": int(total_tris),
        "updated_at": time.time(),
    }


def clamp_visual_mesh_to_collider(
    verts_or_mesh: Any,
    collider_aabb: dict[str, Any],
    *,
    snap_floor_z: bool = True,
) -> dict[str, Any]:
    """Hard-lock L3 visual mesh vertices strictly inside calibrated collider bounds & floor Z."""
    col = _normalize_bounds_dict(collider_aabb)
    c_min_x, c_max_x = col["min_x"], col["max_x"]
    c_min_y, c_max_y = col["min_y"], col["max_y"]
    c_min_z, c_max_z = col["z_min"], col["z_max"]

    # Extract raw vertices from list/sequence, Blender Object, or Blender Mesh
    raw_verts: list[tuple[float, float, float]] = []
    blender_mesh = None
    if hasattr(verts_or_mesh, "data") and hasattr(verts_or_mesh.data, "vertices"):
        blender_mesh = verts_or_mesh.data
    elif hasattr(verts_or_mesh, "vertices"):
        blender_mesh = verts_or_mesh

    if blender_mesh is not None:
        for v in blender_mesh.vertices:
            co = v.co if hasattr(v, "co") else v
            raw_verts.append((float(co[0]), float(co[1]), float(co[2])))
    else:
        for v in verts_or_mesh or []:
            raw_verts.append((float(v[0]), float(v[1]), float(v[2])))

    if not raw_verts:
        return {
            "ok": False,
            "error": "empty_vertices",
            "clamped_verts": [],
            "clamped_aabb": {
                "min_x": c_min_x,
                "max_x": c_max_x,
                "min_y": c_min_y,
                "max_y": c_max_y,
                "min_z": c_min_z,
                "max_z": c_max_z,
            },
            "strictly_within_collider": False,
            "floor_contact_snapped": False,
            "vertex_count": 0,
        }

    src_min_x = min(v[0] for v in raw_verts)
    src_max_x = max(v[0] for v in raw_verts)
    src_min_y = min(v[1] for v in raw_verts)
    src_max_y = max(v[1] for v in raw_verts)
    src_min_z = min(v[2] for v in raw_verts)
    src_max_z = max(v[2] for v in raw_verts)

    src_dx = src_max_x - src_min_x
    src_dy = src_max_y - src_min_y
    src_dz = src_max_z - src_min_z
    src_cx = 0.5 * (src_min_x + src_max_x)
    src_cy = 0.5 * (src_min_y + src_max_y)

    col_dx = max(1e-4, c_max_x - c_min_x)
    col_dy = max(1e-4, c_max_y - c_min_y)
    col_dz = max(1e-4, c_max_z - c_min_z)
    col_cx = 0.5 * (c_min_x + c_max_x)
    col_cy = 0.5 * (c_min_y + c_max_y)

    scale_candidates = []
    if src_dx > 1e-6:
        scale_candidates.append(col_dx / src_dx)
    if src_dy > 1e-6:
        scale_candidates.append(col_dy / src_dy)
    if src_dz > 1e-6:
        scale_candidates.append(col_dz / src_dz)
    uniform_scale = min(scale_candidates) if scale_candidates else 1.0

    target_base_z = c_min_z if snap_floor_z else max(c_min_z, min(c_max_z, src_min_z))

    clamped_verts: list[list[float]] = []
    for vx, vy, vz in raw_verts:
        nx = col_cx + (vx - src_cx) * uniform_scale
        ny = col_cy + (vy - src_cy) * uniform_scale
        nz = target_base_z + (vz - src_min_z) * uniform_scale
        # Hard-lock strictly within collider AABB
        nx = max(c_min_x, min(c_max_x, nx))
        ny = max(c_min_y, min(c_max_y, ny))
        nz = max(c_min_z, min(c_max_z, nz))
        clamped_verts.append([round(nx, 6), round(ny, 6), round(nz, 6)])

    # If a Blender mesh was provided, update vertex coordinates in place
    if blender_mesh is not None:
        if blender_mesh.vertices and hasattr(blender_mesh.vertices[0], "co"):
            for idx, v in enumerate(blender_mesh.vertices):
                v.co = tuple(clamped_verts[idx])
        else:
            blender_mesh.vertices = [tuple(pt) for pt in clamped_verts]
        if hasattr(blender_mesh, "update"):
            blender_mesh.update()

    out_min_x = min(v[0] for v in clamped_verts)
    out_max_x = max(v[0] for v in clamped_verts)
    out_min_y = min(v[1] for v in clamped_verts)
    out_max_y = max(v[1] for v in clamped_verts)
    out_min_z = min(v[2] for v in clamped_verts)
    out_max_z = max(v[2] for v in clamped_verts)

    eps = 1e-4
    strictly_within = (
        out_min_x >= c_min_x - eps
        and out_max_x <= c_max_x + eps
        and out_min_y >= c_min_y - eps
        and out_max_y <= c_max_y + eps
        and out_min_z >= c_min_z - eps
        and out_max_z <= c_max_z + eps
    )
    floor_snapped = abs(out_min_z - c_min_z) <= eps

    return {
        "ok": True,
        "clamped_verts": clamped_verts,
        "clamped_aabb": {
            "min_x": round(out_min_x, 5),
            "max_x": round(out_max_x, 5),
            "min_y": round(out_min_y, 5),
            "max_y": round(out_max_y, 5),
            "min_z": round(out_min_z, 5),
            "max_z": round(out_max_z, 5),
        },
        "collider_aabb": {
            "min_x": c_min_x,
            "max_x": c_max_x,
            "min_y": c_min_y,
            "max_y": c_max_y,
            "min_z": c_min_z,
            "max_z": c_max_z,
        },
        "uniform_scale_applied": round(uniform_scale, 6),
        "strictly_within_collider": bool(strictly_within),
        "floor_contact_snapped": bool(floor_snapped),
        "vertex_count": len(clamped_verts),
    }


def _decompose_station_asset(
    st: StationBox,
    tp: DigitalTwinParams,
    lod_level: int,
    *,
    ultra_compact: bool = False,
) -> dict[str, Any]:
    """Decompose a StationBox into headroom-preserving LOD parts & compound collider archetype."""
    lbl = st.label.strip().lower()
    bounds = {
        "x": st.x,
        "y": st.y,
        "size_x": st.size_x,
        "size_y": st.size_y,
        "z_min": st.z_min,
        "z_max": st.z_max,
        "yaw_rad": st.yaw_rad,
    }
    parts: list[dict[str, Any]] = []
    collider_parts: list[dict[str, Any]] = []
    archetype = "box_solid"
    material_role = "asset_wood"
    clearance_below_m = max(0.0, st.z_min)

    if not tp.preserve_headroom:
        # Solid floor-to-top crush mode when headroom preservation is disabled
        p = _make_part(
            "solid_body",
            st.x,
            st.y,
            0.0,
            st.z_max,
            st.size_x,
            st.size_y,
            yaw_rad=st.yaw_rad,
            cull_bottom_faces=tp.cull_bottom_faces,
        )
        parts = [p]
        collider_parts = [p]
        clearance_below_m = 0.0
    elif any(k in lbl for k in ("door", "lintel", "portal")):
        archetype = "wall_plane"
        material_role = "portal"
        lintel_z_min = max(1.95, st.z_min if st.z_min >= 1.70 else 2.03)
        lintel_z_max = max(lintel_z_min + 0.15, st.z_max, tp.ceiling_height_m)
        lintel = _make_part(
            "lintel",
            st.x,
            st.y,
            lintel_z_min,
            lintel_z_max,
            st.size_x,
            st.size_y,
            yaw_rad=st.yaw_rad,
            cull_bottom_faces=False,  # overhead lintel underside stays solid
        )
        parts.append(lintel)
        collider_parts.append(lintel)

        if lod_level <= 1 and not ultra_compact:
            # Thin side jambs along the wider horizontal opening axis, keeping walk-through open
            jamb_t = 0.06
            if st.size_y >= st.size_x:
                offset = max(0.0, 0.5 * st.size_y - 0.5 * jamb_t)
                for tag, ly in (("jamb_left", -offset), ("jamb_right", offset)):
                    wx, wy = _local_to_world_xy(st.x, st.y, 0.0, ly, st.yaw_rad)
                    jp = _make_part(
                        tag,
                        wx,
                        wy,
                        0.0,
                        lintel_z_min,
                        st.size_x,
                        jamb_t,
                        yaw_rad=st.yaw_rad,
                        cull_bottom_faces=tp.cull_bottom_faces,
                    )
                    parts.append(jp)
                    collider_parts.append(jp)
            else:
                offset = max(0.0, 0.5 * st.size_x - 0.5 * jamb_t)
                for tag, lx in (("jamb_left", -offset), ("jamb_right", offset)):
                    wx, wy = _local_to_world_xy(st.x, st.y, lx, 0.0, st.yaw_rad)
                    jp = _make_part(
                        tag,
                        wx,
                        wy,
                        0.0,
                        lintel_z_min,
                        jamb_t,
                        st.size_y,
                        yaw_rad=st.yaw_rad,
                        cull_bottom_faces=tp.cull_bottom_faces,
                    )
                    parts.append(jp)
                    collider_parts.append(jp)
        if lod_level == 0 and not ultra_compact:
            parts.append(
                _make_part(
                    "header_trim",
                    st.x,
                    st.y,
                    lintel_z_min - 0.03,
                    lintel_z_min + 0.03,
                    st.size_x + 0.03,
                    st.size_y + 0.03,
                    yaw_rad=st.yaw_rad,
                    cull_bottom_faces=False,
                )
            )
        clearance_below_m = lintel_z_min

    elif any(k in lbl for k in ("desk", "table", "counter")):
        archetype = "slab_with_legs"
        material_role = "asset_wood"
        top_z_max = max(0.58, st.z_max)
        slab_t = 0.05
        top_z_min = max(0.52, top_z_max - slab_t)
        tabletop = _make_part(
            "tabletop",
            st.x,
            st.y,
            top_z_min,
            top_z_max,
            st.size_x,
            st.size_y,
            yaw_rad=st.yaw_rad,
            cull_bottom_faces=False,
        )
        parts.append(tabletop)
        collider_parts.append(tabletop)

        leg_w = 0.05
        inset_x = max(0.0, 0.5 * st.size_x - 0.65 * leg_w)
        inset_y = max(0.0, 0.5 * st.size_y - 0.65 * leg_w)
        if lod_level == 2 or ultra_compact:
            # Minimal 2 side leg panels leave full under-desk tunnel open
            for tag, lx in (("leg_left", -inset_x), ("leg_right", inset_x)):
                wx, wy = _local_to_world_xy(st.x, st.y, lx, 0.0, st.yaw_rad)
                lp = _make_part(
                    tag,
                    wx,
                    wy,
                    0.0,
                    top_z_min,
                    leg_w,
                    st.size_y * 0.85,
                    yaw_rad=st.yaw_rad,
                    cull_bottom_faces=tp.cull_bottom_faces,
                )
                parts.append(lp)
                collider_parts.append(lp)
        else:
            for tag, lx, ly in (
                ("leg_1", -inset_x, -inset_y),
                ("leg_2", inset_x, -inset_y),
                ("leg_3", inset_x, inset_y),
                ("leg_4", -inset_x, inset_y),
            ):
                wx, wy = _local_to_world_xy(st.x, st.y, lx, ly, st.yaw_rad)
                lp = _make_part(
                    tag,
                    wx,
                    wy,
                    0.0,
                    top_z_min,
                    leg_w,
                    leg_w,
                    yaw_rad=st.yaw_rad,
                    cull_bottom_faces=tp.cull_bottom_faces,
                )
                parts.append(lp)
                collider_parts.append(lp)
            if lod_level == 0:
                # Modesty apron & rear crossbar for hero LOD0 detail (above knee clearance)
                ax, ay = _local_to_world_xy(st.x, st.y, 0.0, 0.5 * st.size_y - 0.03, st.yaw_rad)
                parts.append(
                    _make_part(
                        "apron_back",
                        ax,
                        ay,
                        max(0.55, top_z_min - 0.12),
                        top_z_min,
                        st.size_x - 2.0 * leg_w,
                        0.03,
                        yaw_rad=st.yaw_rad,
                        cull_bottom_faces=False,
                    )
                )
                parts.append(
                    _make_part(
                        "crossbar_low",
                        ax,
                        ay,
                        0.18,
                        0.23,
                        st.size_x - 2.0 * leg_w,
                        0.03,
                        yaw_rad=st.yaw_rad,
                        cull_bottom_faces=False,
                    )
                )
        clearance_below_m = top_z_min

    elif any(k in lbl for k in ("chair", "stool")):
        archetype = "slab_with_legs"
        material_role = "asset_fabric"
        spec = build_compound_collider_archetype(
            None,
            archetype="slab_with_legs",
            cluster_id=st.id,
            bounds=bounds,
            seat_height_m=min(0.46, max(0.38, st.z_max * 0.55)),
            leg_radius_m=0.025,
            carve_under=True,
            cull_bottom_faces=tp.cull_bottom_faces,
            toy_soldier_height_m=tp.toy_soldier_height_m,
            lod_level=lod_level,
        )
        parts = list(spec["parts"])
        collider_parts = list(spec["parts"])
        clearance_below_m = float(spec["clearance_below_m"])

    elif any(k in lbl for k in ("couch", "sofa", "bed")):
        archetype = "under_clearance_cut"
        material_role = "asset_fabric"
        cz = max(0.14, st.z_min)
        if lod_level == 2 or ultra_compact:
            body = _make_part(
                "suspended_body",
                st.x,
                st.y,
                cz,
                st.z_max,
                st.size_x,
                st.size_y,
                yaw_rad=st.yaw_rad,
                cull_bottom_faces=False,
            )
            parts.append(body)
            collider_parts.append(body)
        else:
            seat_top = min(st.z_max - 0.12, max(cz + 0.25, 0.46))
            body = _make_part(
                "suspended_body",
                st.x,
                st.y,
                cz,
                seat_top,
                st.size_x,
                st.size_y,
                yaw_rad=st.yaw_rad,
                cull_bottom_faces=False,
            )
            parts.append(body)
            collider_parts.append(body)
            back_t = max(0.12, min(0.24, st.size_y * 0.28))
            bx, by = _local_to_world_xy(st.x, st.y, 0.0, 0.5 * st.size_y - 0.5 * back_t, st.yaw_rad)
            back = _make_part(
                "backrest",
                bx,
                by,
                seat_top,
                st.z_max,
                st.size_x,
                back_t,
                yaw_rad=st.yaw_rad,
                cull_bottom_faces=False,
            )
            parts.append(back)
            collider_parts.append(back)

            foot_w = 0.06
            ix = max(0.0, 0.5 * st.size_x - 0.08)
            iy = max(0.0, 0.5 * st.size_y - 0.08)
            for tag, lx, ly in (
                ("foot_1", -ix, -iy),
                ("foot_2", ix, -iy),
                ("foot_3", ix, iy),
                ("foot_4", -ix, iy),
            ):
                wx, wy = _local_to_world_xy(st.x, st.y, lx, ly, st.yaw_rad)
                fp = _make_part(
                    tag,
                    wx,
                    wy,
                    0.0,
                    cz,
                    foot_w,
                    foot_w,
                    yaw_rad=st.yaw_rad,
                    cull_bottom_faces=tp.cull_bottom_faces,
                )
                parts.append(fp)
                collider_parts.append(fp)

            if lod_level == 0:
                arm_w = max(0.10, min(0.18, st.size_x * 0.12))
                arm_h = min(st.z_max - 0.08, seat_top + 0.22)
                for tag, lx in (
                    ("armrest_left", -0.5 * st.size_x + 0.5 * arm_w),
                    ("armrest_right", 0.5 * st.size_x - 0.5 * arm_w),
                ):
                    ax, ay = _local_to_world_xy(st.x, st.y, lx, 0.0, st.yaw_rad)
                    parts.append(
                        _make_part(
                            tag,
                            ax,
                            ay,
                            seat_top,
                            arm_h,
                            arm_w,
                            st.size_y,
                            yaw_rad=st.yaw_rad,
                            cull_bottom_faces=False,
                        )
                    )
        clearance_below_m = cz

    elif any(k in lbl for k in ("shelf", "bookshelf", "cabinet", "dresser", "wardrobe")):
        archetype = "box_solid"
        material_role = "asset_wood"
        solid_col = _make_part(
            "solid_body",
            st.x,
            st.y,
            st.z_min,
            st.z_max,
            st.size_x,
            st.size_y,
            yaw_rad=st.yaw_rad,
            cull_bottom_faces=tp.cull_bottom_faces,
        )
        collider_parts.append(solid_col)
        if lod_level == 2 or ultra_compact:
            parts.append(solid_col)
        elif lod_level == 1:
            parts.append(solid_col)
            parts.append(
                _make_part(
                    "top_cap",
                    st.x,
                    st.y,
                    st.z_max,
                    st.z_max + 0.03,
                    st.size_x + 0.02,
                    st.size_y + 0.02,
                    yaw_rad=st.yaw_rad,
                    cull_bottom_faces=False,
                )
            )
        else:
            # LOD0 multi-shelf cabinet frame
            parts.append(solid_col)
            shelf_count = 4
            for i in range(1, shelf_count + 1):
                sz_i = st.z_min + (st.z_max - st.z_min) * (i / (shelf_count + 1))
                parts.append(
                    _make_part(
                        f"shelf_{i}",
                        st.x,
                        st.y,
                        sz_i,
                        sz_i + 0.025,
                        st.size_x + 0.01,
                        st.size_y + 0.01,
                        yaw_rad=st.yaw_rad,
                        cull_bottom_faces=False,
                    )
                )
        clearance_below_m = max(0.0, st.z_min)

    else:
        spec = build_compound_collider_archetype(
            None,
            archetype="under_clearance_cut" if st.z_min >= tp.toy_soldier_height_m else "box_solid",
            cluster_id=st.id,
            bounds=bounds,
            clearance_z_m=max(st.z_min, 0.0),
            carve_under=st.z_min >= tp.toy_soldier_height_m,
            cull_bottom_faces=tp.cull_bottom_faces,
            toy_soldier_height_m=tp.toy_soldier_height_m,
            lod_level=lod_level,
        )
        archetype = spec["archetype"]
        parts = list(spec["parts"])
        collider_parts = list(spec["parts"])
        clearance_below_m = float(spec["clearance_below_m"])

    vis_tris = sum(int(p["tris"]) for p in parts)
    col_tris = sum(int(p["tris"]) for p in collider_parts)
    has_under = bool(clearance_below_m >= tp.toy_soldier_height_m)
    return {
        "id": st.id,
        "cluster_id": st.id,
        "label": st.label,
        "object_name": f"TWIN_Asset_{st.label}_{st.id}",
        "collider_name": f"UCX_TWIN_Asset_{st.label}_{st.id}",
        "archetype": archetype,
        "material_role": material_role,
        "bounds": _normalize_bounds_dict(bounds),
        "parts": parts,
        "collider_parts": collider_parts,
        "visual_tris": vis_tris,
        "collider_tris": col_tris,
        "clearance_below_m": round(clearance_below_m, 4),
        "has_under_clearance": has_under,
        "toy_soldier_passable": has_under,
    }


def _blockout_params_for_lod(
    base_bp: BlockoutParams,
    lod_level: int,
    *,
    extra_coarse_step: int = 0,
) -> BlockoutParams:
    """Derive LOD-scaled BlockoutParams so LOD0 > LOD1 > LOD2 naturally in geometry."""
    if lod_level == 0 and extra_coarse_step == 0:
        return base_bp.clamped()
    if lod_level == 1 and extra_coarse_step == 0:
        return BlockoutParams(
            **{
                **asdict(base_bp),
                "cell_size": max(base_bp.cell_size, 0.14),
                "height_quantize_m": max(base_bp.height_quantize_m, 0.20),
                "unmeasured_oob_mode": "none" if base_bp.unmeasured_oob_mode == "perimeter" else base_bp.unmeasured_oob_mode,
            }
        ).clamped()

    # LOD2 or extra coarsening steps for tight poly budgets
    cell_table = [0.22, 0.30, 0.40, 0.50]
    quant_table = [0.35, 0.45, 0.50, 0.50]
    idx = min(len(cell_table) - 1, max(0, extra_coarse_step))
    return BlockoutParams(
        **{
            **asdict(base_bp),
            "cell_size": max(base_bp.cell_size, cell_table[idx]),
            "height_quantize_m": max(base_bp.height_quantize_m, quant_table[idx]),
            "unmeasured_oob_mode": "none",
        }
    ).clamped()


def _station_overlaps_block(st: StationBox, blk: HeightBlock, pad: float = 0.05) -> bool:
    hx = 0.5 * st.size_x + pad
    hy = 0.5 * st.size_y + pad
    return not (
        blk.max_x < st.x - hx
        or blk.min_x > st.x + hx
        or blk.max_y < st.y - hy
        or blk.min_y > st.y + hy
    )


def _select_wall_blocks_for_stage(
    solved: SolvedHeightmap,
    tp: DigitalTwinParams,
    lod_level: int,
) -> list[HeightBlock]:
    """Select architectural wall/obstacle blocks (excluding footprints replaced by parametric assets)."""
    stage = tp.capture_stage
    blocks = list(solved.oob_blocks)
    if stage == "L0":
        # Fast L0 room shell: prioritize tall walls (>= 1.5m) or all measured blocks
        tall = [b for b in blocks if b.measured and b.z_max >= 1.50]
        return tall if tall else blocks

    # Filter out OOB blocks already represented by parametric station assets
    if solved.stations:
        filtered: list[HeightBlock] = []
        for b in blocks:
            replaced = any(
                _station_overlaps_block(st, b) and (b.z_max <= max(st.z_max + 0.25, 2.05) or "door" in st.label.lower())
                for st in solved.stations
            )
            if not replaced:
                filtered.append(b)
        blocks = filtered if filtered else blocks

    if lod_level == 1:
        # Drop tiny 1-cell noise slivers on LOD1
        pruned = [b for b in blocks if b.area >= 0.03 or b.z_max >= 1.50]
        if pruned:
            blocks = pruned
    elif lod_level >= 2:
        # Keep significant architectural structures & larger furniture masses on LOD2
        pruned = [b for b in blocks if b.area >= 0.08 or b.z_max >= 1.80]
        if pruned:
            blocks = pruned

    return blocks


def _build_twin_layout_spec(
    norm_scan: NormalizedScan,
    base_bp: BlockoutParams,
    tp: DigitalTwinParams,
    *,
    auto_enforce_budget: bool = True,
) -> dict[str, Any]:
    """Build the complete pure-Python layout & triangle plan shared by planner and Blender builder."""
    # Baseline raw unmerged voxel-cell box count (12 tris per cell + station raw boxes)
    base_solved = solve_heightmap(norm_scan, base_bp)
    base_stats = base_solved.stats()
    raw_box_tris = (
        max(1, int(base_stats["measured_oob_cells"]) + int(base_stats["border_oob_blocks"]) * 4) * 12
        + max(1, int(base_stats["walkable_cells"])) * 12
        + len(norm_scan.stations) * 96
    )

    headroom: HeadroomAnalysis = analyze_walkable_headroom(
        norm_scan,
        params=base_bp,
        agent_height_m=tp.agent_height_m,
        crouch_height_m=tp.crouch_height_m,
        toy_soldier_height_m=tp.toy_soldier_height_m,
        toy_soldier_radius_m=tp.toy_soldier_radius_m,
    )

    def _assemble_for(lod_lvl: int, coarse_step: int = 0, ultra_compact: bool = False) -> dict[str, Any]:
        lod_bp = _blockout_params_for_lod(base_bp, lod_lvl, extra_coarse_step=coarse_step)
        solved = solve_heightmap(norm_scan, lod_bp)
        wall_blocks = _select_wall_blocks_for_stage(solved, tp, lod_lvl)

        # Floor blocks: LOD0 uses all walkable blocks; LOD1/LOD2 use coarser grid; ultra_compact uses single bounding slab
        walk_blocks = list(solved.walkable_blocks)
        if ultra_compact and walk_blocks:
            min_x = min(b.min_x for b in walk_blocks)
            min_y = min(b.min_y for b in walk_blocks)
            max_x = max(b.max_x for b in walk_blocks)
            max_y = max(b.max_y for b in walk_blocks)
            walk_blocks = [
                HeightBlock(
                    gx=0,
                    gy=0,
                    gw=1,
                    gh=1,
                    min_x=min_x,
                    min_y=min_y,
                    max_x=max_x,
                    max_y=max_y,
                    z_min=0.0,
                    z_max=0.0,
                    measured=True,
                )
            ]

        faces_per_floor_block = 10 if tp.cull_bottom_faces else 12
        floor_tris = len(walk_blocks) * faces_per_floor_block
        navmesh_tris = (len(walk_blocks) * 2) if (tp.generate_navmesh and tp.capture_stage != "L0") else 0

        # Wall tris: LOD0 also adds thin architectural baseboard trim on major walls for crisp detail
        faces_per_wall = 10 if tp.cull_bottom_faces else 12
        wall_tris = len(wall_blocks) * faces_per_wall
        add_wall_trim = bool(lod_lvl == 0 and not ultra_compact and tp.capture_stage != "L0")
        trim_blocks = [b for b in wall_blocks if b.measured and b.z_max >= 2.0] if add_wall_trim else []
        wall_tris += len(trim_blocks) * faces_per_wall

        # Overhang / headroom portal blocks
        portal_blocks: list[VerticalSpanBlock] = []
        if tp.preserve_headroom and tp.capture_stage != "L0":
            portal_blocks = [
                ov for ov in headroom.overhang_blocks if ov.z_min > 0.05 and (ov.max_x - ov.min_x) > 0.02
            ]
            if ultra_compact and len(portal_blocks) > 2:
                portal_blocks = sorted(portal_blocks, key=lambda b: b.width * b.depth, reverse=True)[:2]
        portal_tris = len(portal_blocks) * 12

        # Parametric station assets (omitted in L0 fast shell stage)
        assets: list[dict[str, Any]] = []
        if tp.capture_stage != "L0":
            for st in solved.stations:
                assets.append(_decompose_station_asset(st, tp, lod_lvl, ultra_compact=ultra_compact))
        assets_tris = sum(int(a["visual_tris"]) for a in assets)

        # Optional ceiling plane (2 tris top/bottom single quad) & L0 origin beacon (10 tris)
        ceiling_tris = 2 if tp.include_ceiling_plane else 0
        origin_tris = 10 if tp.capture_stage == "L0" else 0

        total_tris = floor_tris + navmesh_tris + wall_tris + portal_tris + assets_tris + ceiling_tris + origin_tris
        collider_count = 0
        if tp.generate_colliders:
            collider_count = (1 if wall_blocks else 0) + len(assets)

        return {
            "lod_level": lod_lvl,
            "coarse_step": coarse_step,
            "ultra_compact": ultra_compact,
            "blockout_params": lod_bp,
            "solved": solved,
            "walk_blocks": walk_blocks,
            "wall_blocks": wall_blocks,
            "trim_blocks": trim_blocks,
            "portal_blocks": portal_blocks,
            "assets": assets,
            "floor_tris": floor_tris,
            "navmesh_tris": navmesh_tris,
            "wall_tris": wall_tris,
            "portal_tris": portal_tris,
            "assets_tris": assets_tris,
            "ceiling_tris": ceiling_tris,
            "origin_tris": origin_tris,
            "total_tris": total_tris,
            "collider_count": collider_count,
        }

    spec = _assemble_for(tp.lod_level, coarse_step=0, ultra_compact=False)
    unbudgeted_tris = spec["total_tris"]
    budget_enforced = False

    if auto_enforce_budget and spec["total_tris"] > tp.target_max_tris:
        budget_enforced = True
        # Step 1: Escalate LOD level & coarsening progressively
        candidates = []
        for lvl in range(min(2, tp.lod_level + 1), 3):
            candidates.append((lvl, 0, False))
        candidates.extend([(2, 1, False), (2, 2, False), (2, 3, False), (2, 3, True)])

        for lvl, c_step, u_comp in candidates:
            cand = _assemble_for(lvl, coarse_step=c_step, ultra_compact=u_comp)
            spec = cand
            if spec["total_tris"] <= tp.target_max_tris:
                break

        # Step 2: If still above tight target_max_tris, prioritize largest wall blocks to fit budget exactly
        if spec["total_tris"] > tp.target_max_tris and spec["wall_blocks"]:
            faces_per_wall = 10 if tp.cull_bottom_faces else 12
            fixed_tris = (
                spec["floor_tris"]
                + spec["navmesh_tris"]
                + spec["portal_tris"]
                + spec["assets_tris"]
                + spec["ceiling_tris"]
                + spec["origin_tris"]
            )
            wall_budget_tris = max(faces_per_wall, tp.target_max_tris - fixed_tris)
            max_wall_blocks = max(1, wall_budget_tris // faces_per_wall)
            sorted_walls = sorted(
                spec["wall_blocks"],
                key=lambda b: (b.z_max >= 1.8, b.area * b.height),
                reverse=True,
            )[:max_wall_blocks]
            spec["wall_blocks"] = sorted_walls
            spec["trim_blocks"] = []
            spec["wall_tris"] = len(sorted_walls) * faces_per_wall
            spec["total_tris"] = fixed_tris + spec["wall_tris"]

        # Step 3: Extreme budget fallback (e.g. target_max_tris < 120) — trim portals if still over
        if spec["total_tris"] > tp.target_max_tris and spec["portal_blocks"]:
            spec["portal_blocks"] = spec["portal_blocks"][:1]
            spec["portal_tris"] = len(spec["portal_blocks"]) * 12
            spec["total_tris"] = (
                spec["floor_tris"]
                + spec["navmesh_tris"]
                + spec["wall_tris"]
                + spec["portal_tris"]
                + spec["assets_tris"]
                + spec["ceiling_tris"]
                + spec["origin_tris"]
            )

    return {
        "raw_box_tris": raw_box_tris,
        "unbudgeted_tris": unbudgeted_tris,
        "budget_enforced": budget_enforced,
        "headroom": headroom,
        "spec": spec,
    }


def estimate_twin_plan_pure_python(
    scan_data: dict[str, Any] | NormalizedScan,
    blockout_params: BlockoutParams | dict[str, Any] | None = None,
    twin_params: DigitalTwinParams | dict[str, Any] | None = None,
    *,
    auto_enforce_budget: bool | None = None,
) -> dict[str, Any]:
    """Pure-Python LOD layout & triangle planner (zero bpy required)."""
    norm = scan_data if isinstance(scan_data, NormalizedScan) else normalize_scan(scan_data)
    base_bp = _coerce_blockout_params(blockout_params)
    raw_tp_dict = twin_params if isinstance(twin_params, dict) else {}
    tp = _coerce_twin_params(twin_params)

    # For dry_run diagnostic checks at LOD0, report raw LOD0 budget status so agent self-correction triggers;
    # otherwise always enforce target_max_tris deterministically.
    if auto_enforce_budget is None:
        is_dry_run_lod0 = bool(raw_tp_dict.get("dry_run")) and tp.lod_level == 0
        enforce = not is_dry_run_lod0
    else:
        enforce = bool(auto_enforce_budget)

    layout = _build_twin_layout_spec(norm, base_bp, tp, auto_enforce_budget=enforce)
    spec = layout["spec"]
    headroom: HeadroomAnalysis = layout["headroom"]
    raw_box_tris = int(layout["raw_box_tris"])
    opt_tris = int(spec["total_tris"])
    tri_reduction_pct = round(
        max(0.0, (raw_box_tris - opt_tris) / max(1, raw_box_tris) * 100.0), 2
    )
    within_budget = bool(opt_tris <= tp.target_max_tris)

    hr_dict = headroom.to_dict()
    return {
        "ok": True,
        "lod_level": tp.lod_level,
        "effective_lod_level": int(spec["lod_level"]),
        "capture_stage": tp.capture_stage,
        "target_max_tris": tp.target_max_tris,
        "raw_box_tris": raw_box_tris,
        "unbudgeted_tris": int(layout["unbudgeted_tris"]),
        "lod_optimized_tris": opt_tris,
        "tri_reduction_pct": tri_reduction_pct,
        "within_budget": within_budget,
        "budget_enforced": bool(layout["budget_enforced"]),
        "cull_bottom_faces": tp.cull_bottom_faces,
        "decimate_planar_deg": tp.decimate_planar_deg,
        "preserve_headroom": tp.preserve_headroom,
        "uv_box_project": tp.uv_box_project,
        "generate_navmesh": tp.generate_navmesh,
        "collider_count": int(spec["collider_count"]),
        "wall_block_count": len(spec["wall_blocks"]),
        "walkable_block_count": len(spec["walk_blocks"]),
        "portal_block_count": len(spec["portal_blocks"]),
        "assets": spec["assets"],
        "blockout_params": asdict(spec["blockout_params"]),
        "twin_params": asdict(tp),
        "headroom_summary": {
            "standing_walkable_area_m2": hr_dict["standing_walkable_area_m2"],
            "crouch_only_area_m2": hr_dict["crouch_only_area_m2"],
            "under_furniture_clearance_area_m2": hr_dict["under_furniture_clearance_area_m2"],
            "toy_soldier_under_furniture_area_m2": hr_dict["toy_soldier_under_furniture_area_m2"],
            "min_corridor_width_m": hr_dict["min_corridor_width_m"],
            "ceiling_height_m": hr_dict["ceiling_height_m"],
            "quality_score": hr_dict["quality_score"],
            "overhang_count": len(hr_dict["overhang_blocks"]),
        },
        "toy_soldier_metrics": {
            "height_m": tp.toy_soldier_height_m,
            "radius_m": tp.toy_soldier_radius_m,
            "passable_assets": [a["id"] for a in spec["assets"] if a["toy_soldier_passable"]],
            "under_furniture_area_m2": hr_dict["toy_soldier_under_furniture_area_m2"],
        },
    }


def export_async_multiplayer_twin(
    scan_data: dict[str, Any] | NormalizedScan,
    blockout_params: BlockoutParams | dict[str, Any] | None = None,
    twin_params: DigitalTwinParams | dict[str, Any] | None = None,
    output_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export a privacy-safe simplified digital twin JSON for async multiplayer (zero imagery)."""
    norm = scan_data if isinstance(scan_data, NormalizedScan) else normalize_scan(scan_data)
    base_bp = _coerce_blockout_params(blockout_params)
    tp = _coerce_twin_params(twin_params or DigitalTwinParams(lod_level=2, target_max_tris=3500))
    layout = _build_twin_layout_spec(norm, base_bp, tp, auto_enforce_budget=True)
    spec = layout["spec"]
    headroom: HeadroomAnalysis = layout["headroom"]
    solved: SolvedHeightmap = spec["solved"]

    # 1. Privacy-safe simplified walls (geometric coordinates only)
    walls: list[dict[str, Any]] = []
    for idx, b in enumerate(spec["wall_blocks"]):
        walls.append(
            {
                "id": f"wall_{idx + 1:03d}",
                "min_x": round(b.min_x, 3),
                "min_y": round(b.min_y, 3),
                "max_x": round(b.max_x, 3),
                "max_y": round(b.max_y, 3),
                "z_min": round(b.z_min, 3),
                "z_max": round(b.z_max, 3),
                "height_m": round(b.height, 3),
            }
        )

    # 2. Compound colliders from decomposed stations + detected furniture clearances
    compound_colliders: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for a in spec["assets"]:
        seen_ids.add(a["cluster_id"])
        compound_colliders.append(
            {
                "cluster_id": a["cluster_id"],
                "label": a["label"],
                "archetype": a["archetype"],
                "bounds": a["bounds"],
                "clearance_below_m": a["clearance_below_m"],
                "toy_soldier_passable": a["toy_soldier_passable"],
                "parts": [
                    {
                        "tag": p["tag"],
                        "cx": p["cx"],
                        "cy": p["cy"],
                        "cz": p["cz"],
                        "sx": p["sx"],
                        "sy": p["sy"],
                        "sz": p["sz"],
                        "z_min": p["z_min"],
                        "z_max": p["z_max"],
                    }
                    for p in a["collider_parts"]
                ],
                "tri_count": a["collider_tris"],
            }
        )

    for fc in headroom.furniture_clearances:
        cid = str(fc.get("cluster_id", fc.get("id", "")))
        if not cid or cid in seen_ids:
            continue
        seen_ids.add(cid)
        lbl = str(fc.get("label", "furniture"))
        under_c = float(fc.get("under_clearance_m", 0.0))
        arch = (
            "slab_with_legs"
            if any(k in lbl for k in ("desk", "table", "chair"))
            else ("under_clearance_cut" if under_c >= tp.toy_soldier_height_m else "box_solid")
        )
        fb = fc.get("bounds") or {}
        c_spec = build_compound_collider_archetype(
            None,
            archetype=arch,
            cluster_id=cid,
            bounds=fb,
            clearance_z_m=max(0.14, under_c) if arch == "under_clearance_cut" else 0.0,
            carve_under=arch in ("slab_with_legs", "under_clearance_cut"),
            toy_soldier_height_m=tp.toy_soldier_height_m,
            lod_level=2,
            label=lbl,
        )
        compound_colliders.append(
            {
                "cluster_id": cid,
                "label": lbl,
                "archetype": c_spec["archetype"],
                "bounds": c_spec["bounds"],
                "clearance_below_m": c_spec["clearance_below_m"],
                "toy_soldier_passable": c_spec["toy_soldier_passable"],
                "parts": c_spec["parts"],
                "tri_count": c_spec["tri_count"],
            }
        )

    # 3. Doorframe origin anchor (aligns multiplayer sessions without leaking room photos)
    door_asset = next((a for a in spec["assets"] if "door" in a["label"].lower()), None)
    if door_asset is not None:
        doorframe_origin = {
            "x": round(float(door_asset["bounds"]["x"]), 3),
            "y": round(float(door_asset["bounds"]["y"]), 3),
            "z": 0.0,
            "yaw_rad": round(float(door_asset["bounds"]["yaw_rad"]), 4),
            "source": "doorway_station",
        }
    elif solved.path_points:
        doorframe_origin = {
            "x": round(float(solved.path_points[0][0]), 3),
            "y": round(float(solved.path_points[0][1]), 3),
            "z": 0.0,
            "yaw_rad": 0.0,
            "source": "walkable_start",
        }
    else:
        doorframe_origin = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw_rad": 0.0, "source": "world_origin"}

    # 4. Fog-of-War unknown zones (pure coordinates + ratio, zero imagery)
    fog_zones: list[dict[str, Any]] = []
    for nbv in headroom.nbv_prompts:
        fog_zones.append(
            {
                "cluster_id": str(nbv.get("cluster_id", "")),
                "label": str(nbv.get("label", "unknown_zone")),
                "target_xy": list(nbv.get("target_xy", [0.0, 0.0])),
                "unknown_under_ratio": float(nbv.get("unknown_under_ratio", 0.0)),
                "priority": float(nbv.get("priority", 0.5)),
            }
        )

    # 5. Toy-soldier (10-12cm) tactical spawn points on open floor & under-furniture cover
    spawn_points: list[dict[str, Any]] = []
    for a in spec["assets"]:
        if a["toy_soldier_passable"]:
            spawn_points.append(
                {
                    "x": round(float(a["bounds"]["x"]), 3),
                    "y": round(float(a["bounds"]["y"]), 3),
                    "z": 0.0,
                    "kind": "under_furniture_cover",
                    "cluster_id": a["cluster_id"],
                    "clearance_m": a["clearance_below_m"],
                }
            )
    for wb in sorted(spec["walk_blocks"], key=lambda b: b.area, reverse=True)[:6]:
        spawn_points.append(
            {
                "x": round(wb.center_x, 3),
                "y": round(wb.center_y, 3),
                "z": 0.0,
                "kind": "open_floor",
                "clearance_m": round(headroom.ceiling_height_m, 3),
            }
        )

    tri_count = max(
        int(spec["total_tris"]),
        sum(int(c["tri_count"]) for c in compound_colliders) + len(walls) * 10,
    )

    payload: dict[str, Any] = {
        "schema_version": "multiplayer_twin_1.0",
        "scan_id": norm.scan_id,
        "privacy_guaranteed": True,
        "contains_camera_frames": False,
        "doorframe_origin": doorframe_origin,
        "bounds_m": solved.stats()["bounds_m"],
        "walls": walls,
        "compound_colliders": compound_colliders,
        "fog_of_war_unknown_zones": fog_zones,
        "toy_soldier_spawn_points": spawn_points,
        "tri_count": int(tri_count),
    }

    if output_json_path is not None:
        out_p = Path(output_json_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


# ---------------------------------------------------------------------------
# Blender 5.2 LTS / 4.x Material, Collection & Mesh Helpers
# ---------------------------------------------------------------------------

def _get_or_create_material(bpy: Any, name: str, spec: dict[str, Any]) -> Any:
    """Create or update a Blender 5.2 LTS & 4.x compatible material (never writes use_nodes if node_tree exists)."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)

    rgba = tuple(spec["rgba"])
    mat.diffuse_color = rgba

    # Strict Blender 5.x compliance: NEVER set mat.use_nodes when node_tree already exists
    if getattr(mat, "node_tree", None) is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True

    nt = getattr(mat, "node_tree", None)
    if nt is not None:
        bsdf = next((n for n in nt.nodes if getattr(n, "type", "") == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
        inputs = bsdf.inputs
        if "Base Color" in inputs:
            inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
        if "Roughness" in inputs:
            inputs["Roughness"].default_value = float(spec.get("roughness", 0.55))
        if "Metallic" in inputs:
            inputs["Metallic"].default_value = float(spec.get("metallic", 0.0))
        if "Alpha" in inputs:
            inputs["Alpha"].default_value = float(rgba[3])
        em = float(spec.get("emission", 0.0))
        if em > 0.0:
            if "Emission Color" in inputs:
                inputs["Emission Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
            if "Emission Strength" in inputs:
                inputs["Emission Strength"].default_value = em

    return mat


def _ensure_clean_collection(bpy: Any, collection_name: str) -> tuple[Any, int]:
    removed = 0
    col = bpy.data.collections.get(collection_name)
    if col is not None:
        objs = list(col.objects)
        meshes_to_check = []
        for obj in objs:
            data = getattr(obj, "data", None)
            if data is not None and getattr(obj, "type", "") == "MESH":
                meshes_to_check.append(data)
            bpy.data.objects.remove(obj, do_unlink=True)
            removed += 1
        for mesh in meshes_to_check:
            if getattr(mesh, "users", 0) == 0:
                bpy.data.meshes.remove(mesh)
    else:
        col = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(col)

    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    return col, removed


def clear_digital_twin_collection(collection_name: str = "DOOM_DIGITAL_TWIN") -> int:
    """Remove only the digital twin collection without disturbing Blender or :9876."""
    import bpy

    _, removed = _ensure_clean_collection(bpy, collection_name)
    col = bpy.data.collections.get(collection_name)
    if col is not None and len(col.objects) == 0:
        if col.name in bpy.context.scene.collection.children:
            bpy.context.scene.collection.children.unlink(col)
        bpy.data.collections.remove(col)
    return removed


def _create_mesh_object(
    bpy: Any,
    collection: Any,
    name: str,
    bm: Any,
    *,
    materials: list[Any] | None = None,
    custom_props: dict[str, Any] | None = None,
    display_type: str | None = None,
) -> Any:
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    for m in materials or []:
        obj.data.materials.append(m)
    if display_type and hasattr(obj, "display_type"):
        obj.display_type = display_type
    for k, v in (custom_props or {}).items():
        obj[k] = v
    return obj


def _ensure_collection_exists(bpy: Any, collection_name: str) -> Any:
    col = bpy.data.collections.get(collection_name)
    if col is None:
        col = bpy.data.collections.new(collection_name)
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    return col


def replace_single_cluster(
    cluster_id: str,
    archetype: str,
    bounds: dict[str, Any],
    *,
    seat_height_m: float | None = None,
    leg_radius_m: float = 0.025,
    clearance_z_m: float = 0.14,
    carve_under: bool = True,
    cull_bottom_faces: bool = True,
    uv_box_project: bool = True,
    generate_collider: bool = True,
    collection_name: str = "DOOM_DIGITAL_TWIN",
    doom_palette: str = "twin_clean",
    label: str | None = None,
    lod_level: int = 1,
) -> dict[str, Any]:
    """Hot-replace a single cluster's visual mesh & collider in Blender without touching unchanged clusters."""
    import bmesh
    import bpy

    col = _ensure_collection_exists(bpy, collection_name)
    palette = TWIN_PALETTES.get(doom_palette, TWIN_PALETTES["twin_clean"])

    replaced_names: list[str] = []
    preserved_label: str | None = label
    meshes_to_check = []
    for obj in list(bpy.data.objects):
        if _get_custom_prop(obj, "cluster_id") == cluster_id:
            replaced_names.append(obj.name)
            if preserved_label is None:
                lbl_prop = _get_custom_prop(obj, "asset_label")
                if isinstance(lbl_prop, str) and lbl_prop:
                    preserved_label = lbl_prop
            data = getattr(obj, "data", None)
            if data is not None and getattr(obj, "type", "") == "MESH":
                meshes_to_check.append(data)
            bpy.data.objects.remove(obj, do_unlink=True)

    for m in meshes_to_check:
        if getattr(m, "users", 0) == 0:
            bpy.data.meshes.remove(m)

    resolved_label = preserved_label or archetype
    ts = time.time()

    # Build visual mesh using the requested parametric compound archetype
    bm_vis = bmesh.new()
    spec = build_compound_collider_archetype(
        bm_vis,
        archetype=archetype,
        cluster_id=cluster_id,
        bounds=bounds,
        seat_height_m=seat_height_m,
        leg_radius_m=leg_radius_m,
        clearance_z_m=clearance_z_m,
        carve_under=carve_under,
        cull_bottom_faces=cull_bottom_faces,
        lod_level=lod_level,
        label=resolved_label,
        defer_bottom_cull=True,
    )
    opt_stats = optimize_bmesh_game_ready(
        bm_vis,
        bmesh_mod=bmesh,
        cull_bottom_faces=cull_bottom_faces,
        weld_distance_m=0.002,
        decimate_planar_deg=3.0,
        uv_box_project=uv_box_project,
    )

    mat_vis = _get_or_create_material(bpy, f"TWIN_{doom_palette}_AssetWood", palette["asset_wood"])
    vis_name = f"TWIN_Asset_{resolved_label}_{cluster_id}"
    vis_obj = _create_mesh_object(
        bpy,
        col,
        vis_name,
        bm_vis,
        materials=[mat_vis],
        custom_props={
            "twin_role": "asset",
            "cluster_id": cluster_id,
            "asset_label": resolved_label,
            "archetype": spec["archetype"],
            "clearance_below_m": spec["clearance_below_m"],
            "has_under_clearance": spec["has_under_clearance"],
            "toy_soldier_passable": spec["toy_soldier_passable"],
            "updated_at": ts,
        },
    )

    created_names = [vis_obj.name]

    if generate_collider:
        bm_col = bmesh.new()
        _emit_parts_to_bmesh(bm_col, spec["parts"], defer_bottom_cull=False)
        mat_col = _get_or_create_material(bpy, f"TWIN_{doom_palette}_Collider", palette["collider"])
        col_name = f"UCX_{vis_name}"
        col_obj = _create_mesh_object(
            bpy,
            col,
            col_name,
            bm_col,
            materials=[mat_col],
            display_type="WIRE",
            custom_props={
                "twin_role": "collider",
                "cluster_id": cluster_id,
                "asset_label": resolved_label,
                "archetype": spec["archetype"],
                "clearance_below_m": spec["clearance_below_m"],
                "updated_at": ts,
            },
        )
        created_names.append(col_obj.name)

    return {
        "ok": True,
        "cluster_id": cluster_id,
        "archetype": spec["archetype"],
        "replaced_objects": replaced_names,
        "created_objects": created_names,
        "clearance_below_m": spec["clearance_below_m"],
        "toy_soldier_passable": spec["toy_soldier_passable"],
        "tri_count": opt_stats["final_tris"],
        "bottom_faces_culled": opt_stats["bottom_faces_culled"],
        "updated_at": ts,
    }


def build_digital_twin(
    scan_path: str | Path | None = None,
    scan_data: dict[str, Any] | NormalizedScan | None = None,
    blockout_params: BlockoutParams | dict[str, Any] | None = None,
    twin_params: DigitalTwinParams | dict[str, Any] | None = None,
    export_glb_path: str | Path | None = None,
    save_blend_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a game-ready, headroom-preserving, poly-budgeted Digital Twin inside Blender 5.2 / 4.x."""
    import bmesh
    import bpy

    t0 = time.perf_counter()

    if isinstance(scan_data, NormalizedScan):
        norm_scan = scan_data
    elif scan_data is not None:
        norm_scan = normalize_scan(scan_data)
    elif scan_path is not None:
        norm_scan = load_scan_file(scan_path)
    else:
        default_p = Path(_REPO_ROOT) / "data" / "apartment_scan.json"
        if not default_p.exists():
            default_p = Path(_REPO_ROOT) / "data" / "sample_apartment_scan.json"
        norm_scan = load_scan_file(default_p)

    # Allow flat kwargs to configure either BlockoutParams or DigitalTwinParams
    bp_fields = {f.name for f in fields(BlockoutParams)}
    tp_fields = {f.name for f in fields(DigitalTwinParams)}

    bp_merged = asdict(_coerce_blockout_params(blockout_params))
    tp_merged = asdict(_coerce_twin_params(twin_params))
    for k, v in kwargs.items():
        if k in tp_fields:
            tp_merged[k] = v
        elif k in bp_fields:
            bp_merged[k] = v

    base_bp = _coerce_blockout_params(bp_merged)
    tp = _coerce_twin_params(tp_merged)

    layout = _build_twin_layout_spec(norm_scan, base_bp, tp, auto_enforce_budget=True)
    spec = layout["spec"]
    headroom: HeadroomAnalysis = layout["headroom"]
    solved: SolvedHeightmap = spec["solved"]
    effective_lod = int(spec["lod_level"])

    palette = TWIN_PALETTES.get(tp.doom_palette, TWIN_PALETTES["twin_clean"])
    col, removed_prev = _ensure_clean_collection(bpy, tp.collection_name)

    if tp.hide_default_cube:
        default_cube = bpy.data.objects.get("Cube")
        if default_cube is not None and default_cube.name not in col.objects:
            if hasattr(default_cube, "hide_set"):
                default_cube.hide_set(True)
            if hasattr(default_cube, "hide_viewport"):
                default_cube.hide_viewport = True

    mats = {
        role: _get_or_create_material(bpy, f"TWIN_{tp.doom_palette}_{role}", mspec)
        for role, mspec in palette.items()
    }

    created_objects: list[Any] = []
    collider_objects: list[Any] = []
    ts = time.time()

    total_initial_tris = 0
    total_final_tris = 0
    total_bottom_culled = 0
    total_verts_welded = 0
    uv_projected_objects = 0

    # 1. Walkable Floor (bottom-culled floor slabs)
    walk_blocks: list[HeightBlock] = spec["walk_blocks"]
    if walk_blocks:
        bm_floor = bmesh.new()
        fl_t = base_bp.floor_thickness
        for wb in walk_blocks:
            _add_box_to_bmesh(
                bm_floor,
                wb.center_x,
                wb.center_y,
                -0.5 * fl_t,
                wb.width,
                wb.depth,
                fl_t,
                omit_bottom=False,
            )
        f_stats = optimize_bmesh_game_ready(
            bm_floor,
            bmesh_mod=bmesh,
            cull_bottom_faces=tp.cull_bottom_faces,
            weld_distance_m=tp.weld_distance_m,
            decimate_planar_deg=tp.decimate_planar_deg,
            uv_box_project=tp.uv_box_project,
            uv_scale=tp.uv_scale,
        )
        total_initial_tris += f_stats["initial_tris"]
        total_final_tris += f_stats["final_tris"]
        total_bottom_culled += f_stats["bottom_faces_culled"]
        total_verts_welded += f_stats["verts_welded"]
        if f_stats["uv_projected"]:
            uv_projected_objects += 1

        created_objects.append(
            _create_mesh_object(
                bpy,
                col,
                "TWIN_Walkable_Floor",
                bm_floor,
                materials=[mats["floor"]],
                custom_props={
                    "twin_role": "floor",
                    "lod_level": effective_lod,
                    "capture_stage": tp.capture_stage,
                    "walkable_area_m2": solved.stats()["walkable_area_m2"],
                    "updated_at": ts,
                },
            )
        )

    # 2. Flat Top-Only NavMesh at exact z = 0.004
    if tp.generate_navmesh and walk_blocks and tp.capture_stage != "L0":
        bm_nav = bmesh.new()
        nav_z = 0.004
        for wb in walk_blocks:
            v0 = bm_nav.verts.new((wb.min_x, wb.min_y, nav_z))
            v1 = bm_nav.verts.new((wb.max_x, wb.min_y, nav_z))
            v2 = bm_nav.verts.new((wb.max_x, wb.max_y, nav_z))
            v3 = bm_nav.verts.new((wb.min_x, wb.max_y, nav_z))
            bm_nav.faces.new((v0, v1, v2, v3))
        nav_tris = _bmesh_tri_count(bm_nav)
        total_initial_tris += len(walk_blocks) * 12  # vs raw 6-sided nav prisms
        total_final_tris += nav_tris

        created_objects.append(
            _create_mesh_object(
                bpy,
                col,
                "TWIN_NavMesh_Walkable",
                bm_nav,
                materials=[mats["navmesh"]],
                custom_props={
                    "twin_role": "navmesh",
                    "navmesh_z_m": nav_z,
                    "walkable_area_m2": solved.stats()["walkable_area_m2"],
                    "updated_at": ts,
                },
            )
        )

    # 3. Architecture Walls (+ LOD0 trim) & Architecture Wire Collider
    wall_blocks: list[HeightBlock] = spec["wall_blocks"]
    trim_blocks: list[HeightBlock] = spec["trim_blocks"]
    if wall_blocks:
        bm_walls = bmesh.new()
        for b in wall_blocks:
            _add_box_to_bmesh(
                bm_walls,
                b.center_x,
                b.center_y,
                0.5 * (b.z_min + b.z_max),
                b.width,
                b.depth,
                b.height,
                omit_bottom=False,
            )
        for tb in trim_blocks:
            _add_box_to_bmesh(
                bm_walls,
                tb.center_x,
                tb.center_y,
                0.06,
                tb.width + 0.015,
                tb.depth + 0.015,
                0.12,
                omit_bottom=False,
            )
        w_stats = optimize_bmesh_game_ready(
            bm_walls,
            bmesh_mod=bmesh,
            cull_bottom_faces=tp.cull_bottom_faces,
            weld_distance_m=tp.weld_distance_m,
            decimate_planar_deg=tp.decimate_planar_deg,
            uv_box_project=tp.uv_box_project,
            uv_scale=tp.uv_scale,
        )
        total_initial_tris += w_stats["initial_tris"]
        total_final_tris += w_stats["final_tris"]
        total_bottom_culled += w_stats["bottom_faces_culled"]
        total_verts_welded += w_stats["verts_welded"]
        if w_stats["uv_projected"]:
            uv_projected_objects += 1

        created_objects.append(
            _create_mesh_object(
                bpy,
                col,
                "TWIN_Architecture_Walls",
                bm_walls,
                materials=[mats["walls"]],
                custom_props={
                    "twin_role": "architecture",
                    "cluster_id": "architecture_walls",
                    "archetype": "wall_plane",
                    "lod_level": effective_lod,
                    "wall_block_count": len(wall_blocks),
                    "updated_at": ts,
                },
            )
        )

        if tp.generate_colliders:
            bm_wcol = bmesh.new()
            for b in wall_blocks:
                _add_box_to_bmesh(
                    bm_wcol,
                    b.center_x,
                    b.center_y,
                    0.5 * (b.z_min + b.z_max),
                    b.width,
                    b.depth,
                    b.height,
                    omit_bottom=tp.cull_bottom_faces,
                )
            wcol_obj = _create_mesh_object(
                bpy,
                col,
                "UCX_TWIN_Architecture_Walls",
                bm_wcol,
                materials=[mats["collider"]],
                display_type="WIRE",
                custom_props={
                    "twin_role": "collider",
                    "cluster_id": "architecture_walls",
                    "archetype": "wall_plane",
                    "updated_at": ts,
                },
            )
            created_objects.append(wcol_obj)
            collider_objects.append(wcol_obj)

    # 4. Headroom Overhang Portals (doorway lintels & overhead clearance spans with z_min > 0)
    portal_blocks: list[VerticalSpanBlock] = spec["portal_blocks"]
    if tp.preserve_headroom and tp.capture_stage != "L0":
        bm_portals = bmesh.new()
        if portal_blocks:
            for pb in portal_blocks:
                _add_box_to_bmesh(
                    bm_portals,
                    pb.center_x,
                    pb.center_y,
                    0.5 * (pb.z_min + pb.z_max),
                    pb.width,
                    pb.depth,
                    pb.height,
                    omit_bottom=False,
                )
        else:
            # Emit a minimal ceiling-height reference portal above walkable start
            px, py = solved.path_points[0] if solved.path_points else (0.0, 0.0)
            _add_box_to_bmesh(bm_portals, px, py, tp.ceiling_height_m - 0.10, 0.90, 0.20, 0.20)

        p_stats = optimize_bmesh_game_ready(
            bm_portals,
            bmesh_mod=bmesh,
            cull_bottom_faces=tp.cull_bottom_faces,
            weld_distance_m=tp.weld_distance_m,
            decimate_planar_deg=tp.decimate_planar_deg,
            uv_box_project=tp.uv_box_project,
            uv_scale=tp.uv_scale,
        )
        total_initial_tris += p_stats["initial_tris"]
        total_final_tris += p_stats["final_tris"]
        total_bottom_culled += p_stats["bottom_faces_culled"]
        total_verts_welded += p_stats["verts_welded"]
        if p_stats["uv_projected"]:
            uv_projected_objects += 1

        created_objects.append(
            _create_mesh_object(
                bpy,
                col,
                "TWIN_Headroom_Portals",
                bm_portals,
                materials=[mats["portal"]],
                custom_props={
                    "twin_role": "headroom_portal",
                    "overhang_count": len(portal_blocks),
                    "updated_at": ts,
                },
            )
        )

    # 5. Parametric Station Assets & UCX_TWIN_* Compound Colliders
    for asset in spec["assets"]:
        bm_asset = bmesh.new()
        _emit_parts_to_bmesh(bm_asset, asset["parts"], defer_bottom_cull=True)
        a_stats = optimize_bmesh_game_ready(
            bm_asset,
            bmesh_mod=bmesh,
            cull_bottom_faces=tp.cull_bottom_faces,
            weld_distance_m=tp.weld_distance_m,
            decimate_planar_deg=tp.decimate_planar_deg,
            uv_box_project=tp.uv_box_project,
            uv_scale=tp.uv_scale,
        )
        total_initial_tris += a_stats["initial_tris"]
        total_final_tris += a_stats["final_tris"]
        total_bottom_culled += a_stats["bottom_faces_culled"]
        total_verts_welded += a_stats["verts_welded"]
        if a_stats["uv_projected"]:
            uv_projected_objects += 1

        mat_a = mats.get(asset["material_role"], mats["asset_wood"])
        a_obj = _create_mesh_object(
            bpy,
            col,
            asset["object_name"],
            bm_asset,
            materials=[mat_a],
            custom_props={
                "twin_role": "asset",
                "cluster_id": asset["cluster_id"],
                "asset_label": asset["label"],
                "archetype": asset["archetype"],
                "clearance_below_m": asset["clearance_below_m"],
                "has_under_clearance": asset["has_under_clearance"],
                "toy_soldier_passable": asset["toy_soldier_passable"],
                "lod_level": effective_lod,
                "updated_at": ts,
            },
        )
        created_objects.append(a_obj)

        if tp.generate_colliders:
            bm_acol = bmesh.new()
            _emit_parts_to_bmesh(bm_acol, asset["collider_parts"], defer_bottom_cull=False)
            acol_obj = _create_mesh_object(
                bpy,
                col,
                asset["collider_name"],
                bm_acol,
                materials=[mats["collider"]],
                display_type="WIRE",
                custom_props={
                    "twin_role": "collider",
                    "cluster_id": asset["cluster_id"],
                    "asset_label": asset["label"],
                    "archetype": asset["archetype"],
                    "clearance_below_m": asset["clearance_below_m"],
                    "updated_at": ts,
                },
            )
            created_objects.append(acol_obj)
            collider_objects.append(acol_obj)

    # 6. L0 "You Are Here" Origin Beacon
    if tp.capture_stage == "L0":
        ox, oy = solved.path_points[0] if solved.path_points else (0.0, 0.0)
        bm_orig = bmesh.new()
        _add_box_to_bmesh(bm_orig, ox, oy, 0.25, 0.24, 0.24, 0.50, omit_bottom=False)
        o_stats = optimize_bmesh_game_ready(
            bm_orig,
            bmesh_mod=bmesh,
            cull_bottom_faces=tp.cull_bottom_faces,
            weld_distance_m=tp.weld_distance_m,
            decimate_planar_deg=tp.decimate_planar_deg,
            uv_box_project=tp.uv_box_project,
            uv_scale=tp.uv_scale,
        )
        total_initial_tris += o_stats["initial_tris"]
        total_final_tris += o_stats["final_tris"]
        total_bottom_culled += o_stats["bottom_faces_culled"]
        if o_stats["uv_projected"]:
            uv_projected_objects += 1

        created_objects.append(
            _create_mesh_object(
                bpy,
                col,
                "TWIN_Origin_YouAreHere",
                bm_orig,
                materials=[mats["origin"]],
                custom_props={"twin_role": "origin_beacon", "capture_stage": "L0", "updated_at": ts},
            )
        )

    # 7. Optional Ceiling Plane
    if tp.include_ceiling_plane and walk_blocks:
        min_x = min(b.min_x for b in walk_blocks)
        min_y = min(b.min_y for b in walk_blocks)
        max_x = max(b.max_x for b in walk_blocks)
        max_y = max(b.max_y for b in walk_blocks)
        bm_ceil = bmesh.new()
        cz = max(tp.ceiling_height_m, headroom.ceiling_height_m)
        v0 = bm_ceil.verts.new((min_x, min_y, cz))
        v1 = bm_ceil.verts.new((min_x, max_y, cz))
        v2 = bm_ceil.verts.new((max_x, max_y, cz))
        v3 = bm_ceil.verts.new((max_x, min_y, cz))
        bm_ceil.faces.new((v0, v1, v2, v3))
        if tp.uv_box_project:
            apply_cubic_uv_projection(bm_ceil, uv_scale=tp.uv_scale)
            uv_projected_objects += 1
        total_initial_tris += 12
        total_final_tris += 2
        created_objects.append(
            _create_mesh_object(
                bpy,
                col,
                "TWIN_Ceiling_Plane",
                bm_ceil,
                materials=[mats["ceiling"]],
                custom_props={"twin_role": "ceiling", "ceiling_height_m": cz, "updated_at": ts},
            )
        )

    # Incorporate raw baseline vs optimized comparison when budget escalation simplified geometry
    reported_initial_tris = max(total_initial_tris, int(layout["unbudgeted_tris"]))
    tri_reduction_pct = round(
        max(0.0, (reported_initial_tris - total_final_tris) / max(1, reported_initial_tris) * 100.0),
        2,
    )
    within_budget = bool(total_final_tris <= tp.target_max_tris)

    # Export GLB & save .blend if requested
    exported_glb: str | None = None
    if export_glb_path:
        glb_p = Path(export_glb_path).resolve()
        glb_p.parent.mkdir(parents=True, exist_ok=True)
        for o in bpy.data.objects:
            o.select_set(False)
        for o in created_objects:
            o.select_set(True)
        bpy.ops.export_scene.gltf(filepath=str(glb_p), export_format="GLB", use_selection=True)
        exported_glb = str(glb_p)

    saved_blend: str | None = None
    if save_blend_path:
        blend_p = Path(save_blend_path).resolve()
        blend_p.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_p))
        saved_blend = str(blend_p)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "blender_version": getattr(bpy.app, "version_string", "unknown"),
        "collection": tp.collection_name,
        "removed_previous_objects": removed_prev,
        "objects_created": len(created_objects),
        "object_names": [o.name for o in created_objects],
        "collider_object_names": [o.name for o in collider_objects],
        "collider_count": len(collider_objects),
        "lod_level": tp.lod_level,
        "effective_lod_level": effective_lod,
        "capture_stage": tp.capture_stage,
        "target_max_tris": tp.target_max_tris,
        "raw_box_tris": int(layout["raw_box_tris"]),
        "initial_tris": int(reported_initial_tris),
        "final_tris": int(total_final_tris),
        "tri_reduction_pct": tri_reduction_pct,
        "within_budget": within_budget,
        "budget_enforced": bool(layout["budget_enforced"]),
        "bottom_faces_culled": int(total_bottom_culled),
        "verts_welded": int(total_verts_welded),
        "uv_projected_objects": int(uv_projected_objects),
        "headroom_summary": {
            "standing_walkable_area_m2": headroom.standing_walkable_area_m2,
            "crouch_only_area_m2": headroom.crouch_only_area_m2,
            "under_furniture_clearance_area_m2": headroom.under_furniture_clearance_area_m2,
            "toy_soldier_under_furniture_area_m2": headroom.toy_soldier_under_furniture_area_m2,
            "min_corridor_width_m": headroom.min_corridor_width_m,
            "ceiling_height_m": headroom.ceiling_height_m,
            "quality_score": headroom.quality_score,
        },
        "elapsed_ms": elapsed_ms,
        "twin_params": asdict(tp),
        "blockout_params": asdict(spec["blockout_params"]),
        "exported_glb": exported_glb,
        "saved_blend": saved_blend,
    }


def _parse_cli_after_double_dash(argv: list[str]) -> argparse.Namespace:
    cli_args = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    p = argparse.ArgumentParser(description="Headless Blender DOOM_SCAN Digital Twin LOD generator")
    p.add_argument("--scan", required=True)
    p.add_argument("--blockout-params-json", default="{}")
    p.add_argument("--twin-params-json", default="{}")
    p.add_argument("--lod", type=int, default=None)
    p.add_argument("--target-max-tris", type=int, default=None)
    p.add_argument("--stage", default=None)
    p.add_argument("--save-blend", default=None)
    p.add_argument("--export-glb", default=None)
    p.add_argument("--export-multiplayer-json", default=None)
    return p.parse_args(cli_args)


if __name__ == "__main__":
    args = _parse_cli_after_double_dash(sys.argv)
    bp_dict = json.loads(args.blockout_params_json)
    tp_dict = json.loads(args.twin_params_json)
    if args.lod is not None:
        tp_dict["lod_level"] = args.lod
    if args.target_max_tris is not None:
        tp_dict["target_max_tris"] = args.target_max_tris
    if args.stage is not None:
        tp_dict["capture_stage"] = args.stage

    res = build_digital_twin(
        scan_path=args.scan,
        blockout_params=bp_dict,
        twin_params=tp_dict,
        export_glb_path=args.export_glb,
        save_blend_path=args.save_blend,
    )
    if args.export_multiplayer_json:
        mp = export_async_multiplayer_twin(
            load_scan_file(args.scan),
            blockout_params=bp_dict,
            twin_params=tp_dict,
            output_json_path=args.export_multiplayer_json,
        )
        res["exported_multiplayer_json"] = str(Path(args.export_multiplayer_json).resolve())
        res["multiplayer_tri_count"] = mp["tri_count"]
    print(RESULT_MARKER + json.dumps(res))
