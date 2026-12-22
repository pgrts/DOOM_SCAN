"""Parameterized Blender 5.2 LTS / 4.x DOOM procedural blockout generator.

Designed to run:
  1. Live inside Blender via ahujasid/mcp-for-blender (:9876 execute_code)
  2. Via DOOM_SCAN's dedicated MCP server (doom_mcp_server.py)
  3. Headless via: blender --background --python blender_scripts/doom_blockout.py -- --scan ...

Compatibility notes (Blender 5.2 LTS & 4.x):
  - Pure bpy + bmesh + mathutils + stdlib (zero compiled deps).
  - Never calls read_factory_settings() so the :9876 MCP socket stays alive.
  - Avoids removed 5.0 APIs (scene.node_tree, bgl, Mesh.use_auto_smooth, BLENDER_EEVEE_NEXT).
  - Configures both Principled BSDF nodes AND Material.diffuse_color for Solid & Material views.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

# Ensure repo root is importable when executed directly by Blender
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from doom_core import (  # noqa: E402
    BlockoutParams,
    BoxFeature,
    Rect2D,
    SolvedBlockout,
    WallSegment2D,
    load_scan_file,
    normalize_scan,
    solve_blockout,
)

RESULT_MARKER = "__DOOM_SCAN_RESULT__:"

PALETTES: dict[str, dict[str, dict[str, Any]]] = {
    "iceblock": {
        "walkable": {"rgba": (0.10, 0.34, 0.22, 1.0), "roughness": 0.72, "metallic": 0.05},
        "oob": {"rgba": (0.16, 0.56, 0.76, 0.78), "roughness": 0.18, "metallic": 0.10},
        "curb": {"rgba": (0.28, 0.88, 1.00, 1.0), "roughness": 0.30, "metallic": 0.35, "emission": 0.6},
        "pillar": {"rgba": (0.10, 0.22, 0.32, 1.0), "roughness": 0.40, "metallic": 0.55},
        "station": {"rgba": (0.95, 0.62, 0.18, 1.0), "roughness": 0.55, "metallic": 0.05},
        "ceiling": {"rgba": (0.12, 0.16, 0.22, 0.45), "roughness": 0.85, "metallic": 0.10},
        "light": {"rgba": (0.75, 0.96, 1.00, 1.0), "roughness": 0.20, "metallic": 0.0, "emission": 3.5},
        "path": {"rgba": (0.95, 0.98, 1.00, 1.0), "roughness": 0.50, "metallic": 0.0},
    },
    "doom_classic": {
        "walkable": {"rgba": (0.26, 0.25, 0.22, 1.0), "roughness": 0.85, "metallic": 0.08},
        "oob": {"rgba": (0.34, 0.37, 0.32, 1.0), "roughness": 0.75, "metallic": 0.22},
        "curb": {"rgba": (0.68, 0.22, 0.14, 1.0), "roughness": 0.45, "metallic": 0.30, "emission": 0.25},
        "pillar": {"rgba": (0.22, 0.23, 0.24, 1.0), "roughness": 0.55, "metallic": 0.60},
        "station": {"rgba": (0.62, 0.42, 0.22, 1.0), "roughness": 0.68, "metallic": 0.05},
        "ceiling": {"rgba": (0.20, 0.20, 0.22, 1.0), "roughness": 0.88, "metallic": 0.15},
        "light": {"rgba": (1.00, 0.88, 0.62, 1.0), "roughness": 0.20, "metallic": 0.0, "emission": 4.0},
        "path": {"rgba": (0.25, 0.95, 0.45, 1.0), "roughness": 0.40, "metallic": 0.0},
    },
    "cyber_grid": {
        "walkable": {"rgba": (0.06, 0.10, 0.14, 1.0), "roughness": 0.45, "metallic": 0.25},
        "oob": {"rgba": (0.08, 0.12, 0.18, 0.92), "roughness": 0.32, "metallic": 0.45},
        "curb": {"rgba": (0.14, 1.00, 0.54, 1.0), "roughness": 0.20, "metallic": 0.10, "emission": 1.6},
        "pillar": {"rgba": (0.16, 0.20, 0.28, 1.0), "roughness": 0.30, "metallic": 0.70},
        "station": {"rgba": (1.00, 0.38, 0.66, 1.0), "roughness": 0.40, "metallic": 0.15},
        "ceiling": {"rgba": (0.05, 0.07, 0.10, 0.65), "roughness": 0.70, "metallic": 0.20},
        "light": {"rgba": (0.20, 0.95, 1.00, 1.0), "roughness": 0.15, "metallic": 0.0, "emission": 5.0},
        "path": {"rgba": (1.00, 0.88, 0.20, 1.0), "roughness": 0.30, "metallic": 0.0},
    },
}


def _add_box_to_bmesh(
    bm: Any,
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
    yaw_rad: float = 0.0,
) -> None:
    """Append an axis-aligned or Z-rotated closed box directly into a BMesh."""
    hx = 0.5 * sx
    hy = 0.5 * sy
    hz = 0.5 * sz
    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)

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

    verts = []
    for lx, ly, lz in local_corners:
        wx = cx + (lx * cos_y - ly * sin_y)
        wy = cy + (lx * sin_y + ly * cos_y)
        wz = cz + lz
        verts.append(bm.verts.new((wx, wy, wz)))

    face_indices = (
        (0, 3, 2, 1),  # bottom (-Z)
        (4, 5, 6, 7),  # top (+Z)
        (0, 1, 5, 4),  # front (-Y)
        (2, 3, 7, 6),  # back (+Y)
        (0, 4, 7, 3),  # left (-X)
        (1, 2, 6, 5),  # right (+X)
    )
    for fi in face_indices:
        bm.faces.new((verts[fi[0]], verts[fi[1]], verts[fi[2]], verts[fi[3]]))


def _get_or_create_material(bpy: Any, name: str, spec: dict[str, Any]) -> Any:
    """Create or update a Blender 5.2 & 4.x compatible material (Solid + Node shader)."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)

    rgba = tuple(spec["rgba"])
    mat.diffuse_color = rgba

    # Blender 5.0+ enables material nodes by default and deprecated material.use_nodes;
    # only toggle use_nodes when node_tree is missing (4.x fallback).
    if getattr(mat, "node_tree", None) is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True

    nt = getattr(mat, "node_tree", None)
    if nt is not None:
        bsdf = None
        for node in nt.nodes:
            if getattr(node, "type", "") == "BSDF_PRINCIPLED":
                bsdf = node
                break
        if bsdf is None:
            bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
        inputs = bsdf.inputs
        if "Base Color" in inputs:
            inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
        if "Roughness" in inputs:
            inputs["Roughness"].default_value = float(spec.get("roughness", 0.5))
        if "Metallic" in inputs:
            inputs["Metallic"].default_value = float(spec.get("metallic", 0.0))
        if "Alpha" in inputs:
            inputs["Alpha"].default_value = float(rgba[3])
        em_strength = float(spec.get("emission", 0.0))
        if em_strength > 0.0:
            if "Emission Color" in inputs:
                inputs["Emission Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
            if "Emission Strength" in inputs:
                inputs["Emission Strength"].default_value = em_strength

    return mat


def _ensure_clean_collection(bpy: Any, collection_name: str) -> tuple[Any, int]:
    """Ensure collection exists in active scene and purge only its previous objects."""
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

    # Ensure collection is linked to current scene
    scene_children = bpy.context.scene.collection.children
    if col.name not in scene_children:
        scene_children.link(col)
    return col, removed


def clear_blockout_collection(collection_name: str = "DOOM_SCAN") -> int:
    """Remove all objects inside collection_name without disturbing the rest of Blender."""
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
    bmesh: Any,
    collection: Any,
    name: str,
    bm: Any,
    material: Any | None = None,
    custom_props: dict[str, Any] | None = None,
) -> Any:
    """Finalize a BMesh into a bpy Object linked into collection."""
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if material is not None:
        obj.data.materials.append(material)
    if custom_props:
        for k, v in custom_props.items():
            obj[k] = v
    return obj


def _build_station_bmesh(bmesh: Any, station: BoxFeature, lod: int) -> Any:
    """Generate procedural DOOM furniture silhouette (or simple box at LOD 0)."""
    bm = bmesh.new()
    sx, sy, sz = station.size_x, station.size_y, station.size_z
    z0 = station.z

    if lod == 0:
        _add_box_to_bmesh(bm, 0.0, 0.0, z0 + sz * 0.5, sx, sy, sz, yaw_rad=0.0)
        return bm

    kind = station.kind.lower()
    if kind == "chair":
        seat_h = sz * 0.50
        seat_t = max(0.06, sz * 0.10)
        back_t = max(0.07, sy * 0.14)
        leg_w = max(0.05, min(sx, sy) * 0.10)
        # Seat slab
        _add_box_to_bmesh(bm, 0.0, 0.0, z0 + seat_h, sx, sy, seat_t)
        # Backrest (+Y back)
        back_h = sz - seat_h
        _add_box_to_bmesh(bm, 0.0, sy * 0.5 - back_t * 0.5, z0 + seat_h + back_h * 0.5, sx, back_t, back_h)
        # 4 legs
        lx = sx * 0.5 - leg_w * 0.6
        ly = sy * 0.5 - leg_w * 0.6
        for dx in (-lx, lx):
            for dy in (-ly, ly):
                _add_box_to_bmesh(bm, dx, dy, z0 + seat_h * 0.5, leg_w, leg_w, seat_h)
    elif kind == "couch":
        seat_h = sz * 0.48
        arm_w = max(0.12, sx * 0.10)
        back_t = max(0.14, sy * 0.20)
        # Main seat base
        _add_box_to_bmesh(bm, 0.0, -back_t * 0.15, z0 + seat_h * 0.5, sx - arm_w * 1.4, sy - back_t * 0.3, seat_h)
        # Backrest
        _add_box_to_bmesh(bm, 0.0, sy * 0.5 - back_t * 0.5, z0 + sz * 0.5, sx, back_t, sz)
        # Left & right armrests
        arm_h = sz * 0.72
        for side in (-1.0, 1.0):
            _add_box_to_bmesh(bm, side * (sx * 0.5 - arm_w * 0.5), 0.0, z0 + arm_h * 0.5, arm_w, sy, arm_h)
    elif kind == "bed":
        frame_h = sz * 0.35
        mattress_h = sz * 0.45
        head_t = max(0.10, sy * 0.07)
        head_h = sz * 1.35
        # Base frame + mattress
        _add_box_to_bmesh(bm, 0.0, 0.0, z0 + frame_h * 0.5, sx, sy, frame_h)
        _add_box_to_bmesh(bm, 0.0, -head_t * 0.25, z0 + frame_h + mattress_h * 0.5, sx * 0.96, sy - head_t, mattress_h)
        # Headboard
        _add_box_to_bmesh(bm, 0.0, sy * 0.5 - head_t * 0.5, z0 + head_h * 0.5, sx, head_t, head_h)
    elif kind == "desk":
        top_t = max(0.05, sz * 0.08)
        leg_w = max(0.06, min(sx, sy) * 0.10)
        _add_box_to_bmesh(bm, 0.0, 0.0, z0 + sz - top_t * 0.5, sx, sy, top_t)
        lx = sx * 0.5 - leg_w * 0.6
        ly = sy * 0.5 - leg_w * 0.6
        for dx in (-lx, lx):
            for dy in (-ly, ly):
                _add_box_to_bmesh(bm, dx, dy, z0 + (sz - top_t) * 0.5, leg_w, leg_w, sz - top_t)
    else:
        _add_box_to_bmesh(bm, 0.0, 0.0, z0 + sz * 0.5, sx, sy, sz)

    return bm


def _build_curb_and_trim_bmesh(
    bmesh: Any,
    walls: list[WallSegment2D],
    curb_height: float,
    oob_height: float,
    lod: int,
) -> Any:
    """Build 4-inch OOB curb molding and upper DOOM trim strips along walkable/OOB borders."""
    bm = bmesh.new()
    curb_depth = 0.045
    crown_h = 0.08
    crown_depth = 0.04

    for seg in walls:
        length = seg.length
        if length <= 1e-4:
            continue
        mx = 0.5 * (seg.x0 + seg.x1)
        my = 0.5 * (seg.y0 + seg.y1)
        # Offset slightly into the walkable side so trim is cleanly visible without z-fighting
        cx = mx + seg.nx * (curb_depth * 0.5)
        cy = my + seg.ny * (curb_depth * 0.5)
        if abs(seg.nx) > 0.5:
            # Vertical wall along Y
            sx, sy = curb_depth, length
            csx, csy = crown_depth, length
        else:
            # Horizontal wall along X
            sx, sy = length, curb_depth
            csx, csy = length, crown_depth

        # 4-inch OOB height reference curb
        _add_box_to_bmesh(bm, cx, cy, curb_height * 0.5, sx, sy, curb_height)

        # Upper DOOM tech-base trim band at LOD >= 1
        if lod >= 1 and oob_height > 0.6:
            ux = mx + seg.nx * (crown_depth * 0.5)
            uy = my + seg.ny * (crown_depth * 0.5)
            _add_box_to_bmesh(bm, ux, uy, oob_height - crown_h * 0.5, csx, csy, crown_h)

    return bm


def _build_lod2_pillars_and_lights(
    bpy: Any,
    bmesh: Any,
    collection: Any,
    solved: SolvedBlockout,
    pillar_mat: Any,
    light_mat: Any,
) -> list[Any]:
    """LOD 2 digital twin detail: DOOM corner ribs/pillars and overhead corridor light strips."""
    created: list[Any] = []
    params = solved.params

    # 1. Corner pillars at unique boundary wall vertices
    endpoint_counts: dict[tuple[float, float], int] = {}
    for seg in solved.boundary_walls:
        p0 = (round(seg.x0, 3), round(seg.y0, 3))
        p1 = (round(seg.x1, 3), round(seg.y1, 3))
        endpoint_counts[p0] = endpoint_counts.get(p0, 0) + 1
        endpoint_counts[p1] = endpoint_counts.get(p1, 0) + 1

    bm_pillars = bmesh.new()
    pillar_w = min(0.14, params.cell_size * 0.48)
    for (px, py), count in endpoint_counts.items():
        if count >= 2:
            _add_box_to_bmesh(
                bm_pillars,
                px,
                py,
                params.oob_height * 0.5,
                pillar_w,
                pillar_w,
                params.oob_height + 0.02,
            )
    if len(bm_pillars.verts) > 0:
        created.append(
            _create_mesh_object(
                bpy,
                bmesh,
                collection,
                "DOOM_LOD2_Corner_Pillars",
                bm_pillars,
                material=pillar_mat,
                custom_props={"doom_label": "detail_pillar", "doom_lod": 2},
            )
        )
    else:
        bm_pillars.free()

    # 2. Overhead light strips centered over major walkable sector slabs
    bm_lights = bmesh.new()
    light_z = params.ceiling_height - 0.04
    for rect in solved.walkable_rects:
        if rect.area < 0.75:
            continue
        lw = max(0.18, min(rect.width * 0.45, 0.90))
        ld = max(0.18, min(rect.depth * 0.45, 0.90))
        _add_box_to_bmesh(bm_lights, rect.center_x, rect.center_y, light_z, lw, ld, 0.05)

    if len(bm_lights.verts) > 0:
        created.append(
            _create_mesh_object(
                bpy,
                bmesh,
                collection,
                "DOOM_LOD2_Sector_Lights",
                bm_lights,
                material=light_mat,
                custom_props={"doom_label": "detail_light", "doom_lod": 2},
            )
        )
    else:
        bm_lights.free()

    return created


def _build_path_mesh(
    bpy: Any,
    bmesh: Any,
    collection: Any,
    path_points: list[tuple[float, float]],
    material: Any,
) -> Any | None:
    """Create a lightweight edge polyline showing the Pixel 8a 6DoF breadcrumb trail."""
    if len(path_points) < 2:
        return None
    bm = bmesh.new()
    prev_v = bm.verts.new((path_points[0][0], path_points[0][1], 0.04))
    for x, y in path_points[1:]:
        curr_v = bm.verts.new((x, y, 0.04))
        try:
            bm.edges.new((prev_v, curr_v))
        except ValueError:
            pass
        prev_v = curr_v
    return _create_mesh_object(
        bpy,
        bmesh,
        collection,
        "DOOM_Phone_6DoF_Path",
        bm,
        material=material,
        custom_props={"doom_label": "walkable_path"},
    )


def build_doom_blockout_from_solved(
    solved: SolvedBlockout,
    export_glb_path: str | Path | None = None,
    save_blend_path: str | Path | None = None,
) -> dict[str, Any]:
    """Instantiate a SolvedBlockout inside Blender 5.2 / 4.x using fast BMesh geometry."""
    import bmesh
    import bpy

    t0 = time.perf_counter()
    p = solved.params
    palette = PALETTES.get(p.doom_palette, PALETTES["iceblock"])
    col, removed_prev = _ensure_clean_collection(bpy, p.collection_name)

    # Create / reuse palette materials
    mat_walk = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Walkable", palette["walkable"])
    mat_oob = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_OOB_Iceblock", palette["oob"])
    mat_curb = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Curb_4in", palette["curb"])
    mat_pillar = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Pillar", palette["pillar"])
    mat_station = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Station", palette["station"])
    mat_ceiling = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Ceiling", palette["ceiling"])
    mat_light = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Light", palette["light"])
    mat_path = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Path", palette["path"])

    created_objects: list[Any] = []
    stats = solved.stats()

    # 1. Walkable Floor (single merged BMesh of greedy floor slabs)
    if solved.walkable_rects:
        bm_walk = bmesh.new()
        for r in solved.walkable_rects:
            _add_box_to_bmesh(
                bm_walk,
                r.center_x,
                r.center_y,
                -p.floor_thickness * 0.5,
                r.width,
                r.depth,
                p.floor_thickness,
            )
        created_objects.append(
            _create_mesh_object(
                bpy,
                bmesh,
                col,
                "DOOM_Walkable_Floor",
                bm_walk,
                material=mat_walk,
                custom_props={
                    "doom_label": "walkable",
                    "doom_lod": p.lod,
                    "doom_area_m2": stats["walkable_area_m2"],
                },
            )
        )

    # 2. OOB Iceblocks (single merged BMesh of greedy-merged monolithic iceblocks)
    if solved.oob_rects:
        bm_oob = bmesh.new()
        for r in solved.oob_rects:
            _add_box_to_bmesh(
                bm_oob,
                r.center_x,
                r.center_y,
                p.oob_height * 0.5,
                r.width,
                r.depth,
                p.oob_height,
            )
        oob_obj = _create_mesh_object(
            bpy,
            bmesh,
            col,
            "DOOM_OOB_Iceblocks",
            bm_oob,
            material=mat_oob,
            custom_props={
                "doom_label": "oob",
                "doom_oob_mode": p.oob_mode,
                "doom_iceblock_count": len(solved.oob_rects),
                "doom_lod": p.lod,
            },
        )
        created_objects.append(oob_obj)

    # 3. LOD >= 1: 4-inch OOB threshold curb & upper DOOM trim along walkable/OOB boundary
    if p.lod >= 1 and solved.boundary_walls:
        bm_curb = _build_curb_and_trim_bmesh(
            bmesh, solved.boundary_walls, p.curb_height, p.oob_height, p.lod
        )
        created_objects.append(
            _create_mesh_object(
                bpy,
                bmesh,
                col,
                "DOOM_OOB_Curb_4in",
                bm_curb,
                material=mat_curb,
                custom_props={"doom_label": "oob_curb", "doom_threshold_m": p.curb_height},
            )
        )

    # 4. Stations (separate procedural blockouts when station_mode == "separate")
    for st in solved.stations:
        bm_st = _build_station_bmesh(bmesh, st, p.lod)
        obj = _create_mesh_object(
            bpy,
            bmesh,
            col,
            f"DOOM_Station_{st.kind}_{st.id}",
            bm_st,
            material=mat_station,
            custom_props={
                "doom_label": "station",
                "doom_kind": st.kind,
                "doom_station_id": st.id,
                "doom_lod": p.lod,
            },
        )
        obj.location = (st.x, st.y, 0.0)
        obj.rotation_euler = (0.0, 0.0, st.yaw_rad)
        created_objects.append(obj)

    # 5. Optional Ceiling Slab
    if p.include_ceiling and solved.walkable_rects:
        b = stats["bounds_m"]
        bm_ceil = bmesh.new()
        _add_box_to_bmesh(
            bm_ceil,
            0.5 * (b["min_x"] + b["max_x"]),
            0.5 * (b["min_y"] + b["max_y"]),
            p.ceiling_height + 0.06,
            b["width"],
            b["depth"],
            0.12,
        )
        created_objects.append(
            _create_mesh_object(
                bpy,
                bmesh,
                col,
                "DOOM_Ceiling_Slab",
                bm_ceil,
                material=mat_ceiling,
                custom_props={"doom_label": "ceiling", "doom_lod": p.lod},
            )
        )

    # 6. LOD >= 2: Digital Twin Enhanced architectural pillars + sector lights
    if p.lod >= 2:
        created_objects.extend(
            _build_lod2_pillars_and_lights(bpy, bmesh, col, solved, mat_pillar, mat_light)
        )

    # 7. Phone 6DoF Breadcrumb Path Reference
    path_obj = _build_path_mesh(bpy, bmesh, col, solved.path_points, mat_path)
    if path_obj is not None:
        created_objects.append(path_obj)

    # Optional exports
    exported_glb: str | None = None
    if export_glb_path:
        glb_p = Path(export_glb_path).resolve()
        glb_p.parent.mkdir(parents=True, exist_ok=True)
        for o in bpy.data.objects:
            o.select_set(False)
        for o in created_objects:
            o.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb_p),
            export_format="GLB",
            use_selection=True,
        )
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
        "collection": p.collection_name,
        "removed_previous_objects": removed_prev,
        "objects_created": len(created_objects),
        "object_names": [o.name for o in created_objects],
        "elapsed_ms": elapsed_ms,
        "params": asdict(p),
        "stats": stats,
        "exported_glb": exported_glb,
        "saved_blend": saved_blend,
    }


def build_doom_blockout(
    scan_path: str | Path | None = None,
    scan_data: dict[str, Any] | None = None,
    params: BlockoutParams | dict[str, Any] | None = None,
    export_glb_path: str | Path | None = None,
    save_blend_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """High-level entry point callable directly from mcp-for-blender execute_code or CLI.

    Examples (inside Blender or via mcp-for-blender):
        build_doom_blockout("data/apartment_scan.json", lod=1, cell_size=0.25)
        build_doom_blockout("data/apartment_scan.json", lod=0, station_mode="merge_into_oob")
    """
    if scan_data is not None:
        scan = normalize_scan(scan_data)
    elif scan_path is not None:
        scan = load_scan_file(scan_path)
    else:
        default_p = Path(_REPO_ROOT) / "data" / "apartment_scan.json"
        if not default_p.exists():
            default_p = Path(_REPO_ROOT) / "data" / "sample_apartment_scan.json"
        scan = load_scan_file(default_p)

    if isinstance(params, BlockoutParams):
        merged = asdict(params)
    elif isinstance(params, dict):
        merged = dict(params)
    else:
        merged = {}
    merged.update(kwargs)
    allowed = set(BlockoutParams.__dataclass_fields__.keys())
    clean_params = BlockoutParams(**{k: v for k, v in merged.items() if k in allowed}).clamped()

    solved = solve_blockout(scan, clean_params)
    return build_doom_blockout_from_solved(
        solved,
        export_glb_path=export_glb_path,
        save_blend_path=save_blend_path,
    )


def _parse_cli_after_double_dash(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        cli_args = argv[argv.index("--") + 1 :]
    else:
        cli_args = []
    p = argparse.ArgumentParser(description="Headless Blender DOOM_SCAN generator")
    p.add_argument("--scan", required=True, help="Path to apartment_scan.json")
    p.add_argument("--params-json", default="{}", help="JSON dict of BlockoutParams")
    p.add_argument("--lod", type=int, default=None)
    p.add_argument("--cell-size", type=float, default=None)
    p.add_argument("--save-blend", default=None)
    p.add_argument("--export-glb", default=None)
    return p.parse_args(cli_args)


if __name__ == "__main__":
    args = _parse_cli_after_double_dash(sys.argv)
    p_dict = json.loads(args.params_json)
    if args.lod is not None:
        p_dict["lod"] = args.lod
    if args.cell_size is not None:
        p_dict["cell_size"] = args.cell_size
    result = build_doom_blockout(
        scan_path=args.scan,
        params=p_dict,
        export_glb_path=args.export_glb,
        save_blend_path=args.save_blend,
    )
    print(RESULT_MARKER + json.dumps(result))
