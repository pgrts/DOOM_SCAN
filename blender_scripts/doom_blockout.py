"""Parameterized Blender 5.2 LTS / 4.x DOOM procedural blockout & compound collider generator.

Designed to run:
  1. Live inside Blender via ahujasid/mcp-for-blender (:9876 execute_code)
  2. Via DOOM_SCAN's dedicated MCP server (doom_mcp_server.py)
  3. Headless via: blender --background --python blender_scripts/doom_blockout.py -- --scan ...

Compatibility notes (Blender 5.2 LTS & 4.x):
  - Pure bpy + bmesh + mathutils + stdlib (zero compiled deps).
  - Never calls read_factory_settings() so the :9876 MCP socket stays alive.
  - Avoids removed 5.0 APIs (scene.node_tree, bgl, Mesh.use_auto_smooth, BLENDER_EEVEE_NEXT).
  - Builds compound furniture & DOOM 2.5D height sectors from the exact same ColliderBox
    decomposition used by the Three.js Ferret/Grapple physics engine.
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

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from doom_core import (  # noqa: E402
    BlockoutParams,
    BoxFeature,
    ColliderBox,
    HeightSector,
    SolvedBlockout,
    WallSegment2D,
    decompose_box_feature,
    decompose_height_sector,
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
        "sector": {"rgba": (0.62, 0.36, 0.92, 0.85), "roughness": 0.42, "metallic": 0.20},
        "collider": {"rgba": (0.20, 1.00, 0.60, 0.35), "roughness": 0.30, "metallic": 0.0},
        "hide_zone": {"rgba": (0.85, 0.35, 1.00, 0.22), "roughness": 0.50, "metallic": 0.0, "emission": 0.35},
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
        "sector": {"rgba": (0.42, 0.34, 0.30, 1.0), "roughness": 0.72, "metallic": 0.25},
        "collider": {"rgba": (0.25, 0.95, 0.45, 0.35), "roughness": 0.40, "metallic": 0.0},
        "hide_zone": {"rgba": (0.95, 0.55, 0.20, 0.22), "roughness": 0.50, "metallic": 0.0, "emission": 0.3},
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
        "sector": {"rgba": (0.52, 0.24, 1.00, 0.90), "roughness": 0.30, "metallic": 0.35, "emission": 0.35},
        "collider": {"rgba": (0.14, 1.00, 0.54, 0.35), "roughness": 0.25, "metallic": 0.0},
        "hide_zone": {"rgba": (0.30, 0.85, 1.00, 0.22), "roughness": 0.40, "metallic": 0.0, "emission": 0.45},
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
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (0, 4, 7, 3),
        (1, 2, 6, 5),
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


def _purge_collection_objects(bpy: Any, col: Any) -> int:
    removed = 0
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
    return removed


def _ensure_clean_collection(bpy: Any, collection_name: str) -> tuple[Any, int]:
    """Ensure collection exists in active scene and purge only its previous objects."""
    removed = 0
    col = bpy.data.collections.get(collection_name)
    if col is not None:
        removed += _purge_collection_objects(bpy, col)
    else:
        col = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(col)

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
    display_type: str | None = None,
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
    if display_type and hasattr(obj, "display_type"):
        obj.display_type = display_type
    if custom_props:
        for k, v in custom_props.items():
            obj[k] = v
    return obj


def _build_local_boxes_bmesh(
    bmesh: Any,
    origin_x: float,
    origin_y: float,
    yaw_rad: float,
    boxes: list[ColliderBox],
) -> Any:
    """Build a single local-space BMesh from world-space ColliderBoxes sharing an item's frame."""
    bm = bmesh.new()
    c = math.cos(-yaw_rad)
    s = math.sin(-yaw_rad)
    for b in boxes:
        dx = b.x - origin_x
        dy = b.y - origin_y
        lx = dx * c - dy * s
        ly = dx * s + dy * c
        _add_box_to_bmesh(bm, lx, ly, b.z, b.size_x, b.size_y, b.size_z, yaw_rad=b.yaw_rad - yaw_rad)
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
        cx = mx + seg.nx * (curb_depth * 0.5)
        cy = my + seg.ny * (curb_depth * 0.5)
        if abs(seg.nx) > 0.5:
            sx, sy = curb_depth, length
            csx, csy = crown_depth, length
        else:
            sx, sy = length, curb_depth
            csx, csy = length, crown_depth

        _add_box_to_bmesh(bm, cx, cy, curb_height * 0.5, sx, sy, curb_height)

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
    export_colliders_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Instantiate a SolvedBlockout inside Blender 5.2 / 4.x using fast BMesh geometry."""
    import bmesh
    import bpy

    t0 = time.perf_counter()
    p = solved.params
    palette = PALETTES.get(p.doom_palette, PALETTES["iceblock"])
    col, removed_prev = _ensure_clean_collection(bpy, p.collection_name)

    mat_walk = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Walkable", palette["walkable"])
    mat_oob = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_OOB_Iceblock", palette["oob"])
    mat_curb = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Curb_4in", palette["curb"])
    mat_pillar = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Pillar", palette["pillar"])
    mat_station = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Station", palette["station"])
    mat_sector = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Sector", palette["sector"])
    mat_collider = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Collider", palette["collider"])
    mat_hide = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_HideZone", palette["hide_zone"])
    mat_ceiling = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Ceiling", palette["ceiling"])
    mat_light = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Light", palette["light"])
    mat_path = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Path", palette["path"])

    created_objects: list[Any] = []
    stats = solved.stats()

    # 1. Walkable Floor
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

    # 2. OOB Iceblocks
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
        created_objects.append(
            _create_mesh_object(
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
        )

    # 3. LOD >= 1: 4-inch OOB curb & upper DOOM trim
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

    # 4. Compound Furniture / Stations (exact match with physics sub-boxes!)
    for st in solved.stations:
        sub_boxes, _ = decompose_box_feature(st, lod=p.lod)
        bm_st = _build_local_boxes_bmesh(bmesh, st.x, st.y, st.yaw_rad, sub_boxes)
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
                "doom_clearance_bottom": st.clearance_bottom,
                "doom_collider_parts": len(sub_boxes),
                "doom_lod": p.lod,
            },
        )
        obj.location = (st.x, st.y, 0.0)
        obj.rotation_euler = (0.0, 0.0, st.yaw_rad)
        created_objects.append(obj)

    # 5. DOOM 2.5D Height Sectors (closets, doorway lintels, rods & shelves)
    for sec in solved.sectors:
        sub_boxes, _ = decompose_height_sector(sec, p.oob_height)
        if not sub_boxes:
            continue
        bm_sec = _build_local_boxes_bmesh(bmesh, sec.x, sec.y, sec.yaw_rad, sub_boxes)
        obj = _create_mesh_object(
            bpy,
            bmesh,
            col,
            f"DOOM_Sector_{sec.kind}_{sec.id}",
            bm_sec,
            material=mat_sector,
            custom_props={
                "doom_label": "height_sector",
                "doom_kind": sec.kind,
                "doom_ceiling_z": sec.ceiling_z,
                "doom_floor_z": sec.floor_z,
            },
        )
        obj.location = (sec.x, sec.y, 0.0)
        obj.rotation_euler = (0.0, 0.0, sec.yaw_rad)
        created_objects.append(obj)

    # 6. Compound Physics Collider Wireframe Mesh (for ferret/grapple verification)
    if p.include_colliders:
        furn_and_sec_boxes = [c for c in solved.colliders if c.label in ("station", "sector")]
        if furn_and_sec_boxes:
            bm_col = bmesh.new()
            for cb in furn_and_sec_boxes:
                _add_box_to_bmesh(
                    bm_col, cb.x, cb.y, cb.z, cb.size_x, cb.size_y, cb.size_z, yaw_rad=cb.yaw_rad
                )
            created_objects.append(
                _create_mesh_object(
                    bpy,
                    bmesh,
                    col,
                    "DOOM_Compound_Colliders",
                    bm_col,
                    material=mat_collider,
                    custom_props={
                        "doom_label": "physics_colliders",
                        "doom_collider_count": len(furn_and_sec_boxes),
                    },
                    display_type="WIRE",
                )
            )

    # 7. Optional Negative-Space Hide Zones (under-bed, under-desk, closet pockets)
    if p.include_hide_zones and solved.hide_pockets:
        bm_hide = bmesh.new()
        for hp in solved.hide_pockets:
            hz = max(0.05, hp.z_max - hp.z_min)
            _add_box_to_bmesh(
                bm_hide,
                hp.x,
                hp.y,
                hp.z_min + hz * 0.5,
                hp.size_x,
                hp.size_y,
                hz,
                yaw_rad=hp.yaw_rad,
            )
        created_objects.append(
            _create_mesh_object(
                bpy,
                bmesh,
                col,
                "DOOM_Hide_Zones",
                bm_hide,
                material=mat_hide,
                custom_props={
                    "doom_label": "hide_pockets",
                    "doom_hide_count": len(solved.hide_pockets),
                },
            )
        )

    # 8. Optional Ceiling Slab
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

    # 9. LOD >= 2: Digital Twin Enhanced architectural pillars + sector lights
    if p.lod >= 2:
        created_objects.extend(
            _build_lod2_pillars_and_lights(bpy, bmesh, col, solved, mat_pillar, mat_light)
        )

    # 10. Phone 6DoF Breadcrumb Path Reference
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
            if o.name != "DOOM_Compound_Colliders":
                o.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=str(glb_p),
            export_format="GLB",
            use_selection=True,
        )
        exported_glb = str(glb_p)

    exported_colliders_json: str | None = None
    if export_colliders_json_path:
        cj_p = Path(export_colliders_json_path).resolve()
        cj_p.parent.mkdir(parents=True, exist_ok=True)
        prev = solved.to_preview_dict()
        cj_p.write_text(
            json.dumps(
                {
                    "schema": "doom_scan_colliders_v1",
                    "stats": prev["stats"],
                    "colliders": prev["colliders"],
                    "hide_pockets": prev["hide_pockets"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        exported_colliders_json = str(cj_p)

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
        "exported_colliders_json": exported_colliders_json,
        "saved_blend": saved_blend,
    }


def build_doom_blockout(
    scan_path: str | Path | None = None,
    scan_data: dict[str, Any] | None = None,
    params: BlockoutParams | dict[str, Any] | None = None,
    export_glb_path: str | Path | None = None,
    save_blend_path: str | Path | None = None,
    export_colliders_json_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """High-level entry point callable directly from mcp-for-blender execute_code or CLI."""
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
        export_colliders_json_path=export_colliders_json_path,
    )


def _parse_cli_after_double_dash(argv: list[str]) -> argparse.Namespace:
    cli_args = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Headless Blender DOOM_SCAN generator")
    p.add_argument("--scan", required=True, help="Path to apartment_scan.json")
    p.add_argument("--params-json", default="{}", help="JSON dict of BlockoutParams")
    p.add_argument("--lod", type=int, default=None)
    p.add_argument("--cell-size", type=float, default=None)
    p.add_argument("--save-blend", default=None)
    p.add_argument("--export-glb", default=None)
    p.add_argument("--export-colliders-json", default=None)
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
        export_colliders_json_path=args.export_colliders_json,
    )
    print(RESULT_MARKER + json.dumps(result))
