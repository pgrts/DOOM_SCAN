"""Clean 1:1 Blender 5.2 LTS / 4.x 2.5D WALKABLE + OOB_HEIGHT blockout generator.

No fake procedural furniture props or guesswork hide zones — just fast, crisp
greedy-merged 2.5D prisms extruded directly to each cell's measured OOB height.

Compatibility (Blender 5.2 LTS & 4.x):
  - Pure bpy + bmesh + stdlib (zero compiled deps).
  - Never calls read_factory_settings() so the :9876 MCP socket stays alive.
  - Avoids removed 5.0 APIs (scene.node_tree, bgl, Mesh.use_auto_smooth, BLENDER_EEVEE_NEXT).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
    SolvedHeightmap,
    WallSegment2D,
    load_scan_file,
    normalize_scan,
    solve_heightmap,
)

RESULT_MARKER = "__DOOM_SCAN_RESULT__:"

PALETTES: dict[str, dict[str, dict[str, Any]]] = {
    "heightmap": {
        "walkable": {"rgba": (0.11, 0.36, 0.22, 1.0), "roughness": 0.78, "metallic": 0.04},
        "oob_low": {"rgba": (0.94, 0.76, 0.22, 1.0), "roughness": 0.55, "metallic": 0.05},
        "oob_mid": {"rgba": (0.94, 0.48, 0.20, 1.0), "roughness": 0.50, "metallic": 0.08},
        "oob_high": {"rgba": (0.18, 0.62, 0.84, 0.88), "roughness": 0.28, "metallic": 0.12},
        "oob_border": {"rgba": (0.10, 0.28, 0.40, 0.45), "roughness": 0.35, "metallic": 0.10},
        "curb": {"rgba": (0.28, 0.92, 1.00, 1.0), "roughness": 0.30, "metallic": 0.30, "emission": 0.5},
        "station": {"rgba": (0.98, 0.35, 0.65, 0.45), "roughness": 0.45, "metallic": 0.05},
        "path": {"rgba": (0.96, 0.98, 1.00, 1.0), "roughness": 0.50, "metallic": 0.0},
    },
    "iceblock": {
        "walkable": {"rgba": (0.10, 0.34, 0.22, 1.0), "roughness": 0.72, "metallic": 0.05},
        "oob_low": {"rgba": (0.26, 0.72, 0.88, 0.86), "roughness": 0.22, "metallic": 0.10},
        "oob_mid": {"rgba": (0.18, 0.60, 0.80, 0.86), "roughness": 0.20, "metallic": 0.10},
        "oob_high": {"rgba": (0.13, 0.46, 0.68, 0.86), "roughness": 0.18, "metallic": 0.10},
        "oob_border": {"rgba": (0.09, 0.26, 0.38, 0.45), "roughness": 0.25, "metallic": 0.10},
        "curb": {"rgba": (0.28, 0.88, 1.00, 1.0), "roughness": 0.30, "metallic": 0.35, "emission": 0.6},
        "station": {"rgba": (0.95, 0.62, 0.18, 0.55), "roughness": 0.50, "metallic": 0.05},
        "path": {"rgba": (0.96, 0.98, 1.00, 1.0), "roughness": 0.50, "metallic": 0.0},
    },
    "doom_classic": {
        "walkable": {"rgba": (0.25, 0.24, 0.22, 1.0), "roughness": 0.85, "metallic": 0.08},
        "oob_low": {"rgba": (0.48, 0.38, 0.26, 1.0), "roughness": 0.72, "metallic": 0.12},
        "oob_mid": {"rgba": (0.42, 0.36, 0.30, 1.0), "roughness": 0.75, "metallic": 0.18},
        "oob_high": {"rgba": (0.32, 0.35, 0.31, 1.0), "roughness": 0.78, "metallic": 0.22},
        "oob_border": {"rgba": (0.20, 0.22, 0.21, 0.60), "roughness": 0.82, "metallic": 0.20},
        "curb": {"rgba": (0.68, 0.22, 0.14, 1.0), "roughness": 0.45, "metallic": 0.30, "emission": 0.25},
        "station": {"rgba": (0.78, 0.48, 0.18, 0.55), "roughness": 0.65, "metallic": 0.05},
        "path": {"rgba": (0.25, 0.95, 0.45, 1.0), "roughness": 0.40, "metallic": 0.0},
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
    material_index: int = 0,
) -> None:
    """Append an axis-aligned or Z-rotated closed box into a BMesh with material_index."""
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

    for fi in (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (0, 4, 7, 3),
        (1, 2, 6, 5),
    ):
        face = bm.faces.new((verts[fi[0]], verts[fi[1]], verts[fi[2]], verts[fi[3]]))
        if hasattr(face, "material_index"):
            face.material_index = material_index


def _get_or_create_material(bpy: Any, name: str, spec: dict[str, Any]) -> Any:
    """Create or update a Blender 5.2 & 4.x compatible material."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)

    rgba = tuple(spec["rgba"])
    mat.diffuse_color = rgba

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
            inputs["Roughness"].default_value = float(spec.get("roughness", 0.5))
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


def clear_blockout_collection(collection_name: str = "DOOM_SCAN") -> int:
    """Remove only collection_name without disturbing the rest of Blender or :9876."""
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


def _build_curb_bmesh(bmesh: Any, walls: list[WallSegment2D], curb_h: float) -> Any:
    bm = bmesh.new()
    curb_d = 0.03
    for seg in walls:
        if seg.length <= 1e-4:
            continue
        mx = 0.5 * (seg.x0 + seg.x1) + seg.nx * (curb_d * 0.5)
        my = 0.5 * (seg.y0 + seg.y1) + seg.ny * (curb_d * 0.5)
        sx, sy = (curb_d, seg.length) if abs(seg.nx) > 0.5 else (seg.length, curb_d)
        _add_box_to_bmesh(bm, mx, my, curb_h * 0.5, sx, sy, curb_h)
    return bm


def _build_path_mesh(
    bpy: Any,
    bmesh: Any,
    collection: Any,
    path_points: list[tuple[float, float]],
    material: Any,
) -> Any | None:
    if len(path_points) < 2:
        return None
    bm = bmesh.new()
    prev_v = bm.verts.new((path_points[0][0], path_points[0][1], 0.03))
    for x, y in path_points[1:]:
        curr_v = bm.verts.new((x, y, 0.03))
        try:
            bm.edges.new((prev_v, curr_v))
        except ValueError:
            pass
        prev_v = curr_v
    return _create_mesh_object(
        bpy,
        collection,
        "DOOM_Phone_6DoF_Path",
        bm,
        materials=[material],
        custom_props={"doom_label": "walkable_path"},
    )


def _height_band_slot(z_max: float) -> int:
    if z_max <= 0.55:
        return 0  # Low clutter / coffee table
    if z_max <= 1.35:
        return 1  # Couch / bed / desk / chair
    return 2      # Shelves / tall walls


def build_doom_blockout_from_solved(
    solved: SolvedHeightmap,
    export_glb_path: str | Path | None = None,
    save_blend_path: str | Path | None = None,
    overhang_blocks: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Instantiate a 1:1 2.5D SolvedHeightmap inside Blender 5.2 / 4.x."""
    import bmesh
    import bpy

    t0 = time.perf_counter()
    p = solved.params
    palette = PALETTES.get(p.doom_palette, PALETTES["heightmap"])
    col, removed_prev = _ensure_clean_collection(bpy, p.collection_name)

    # Hide Blender's default startup Cube at (0,0,0) so it doesn't sit in the middle of the scan
    if p.hide_default_cube:
        default_cube = bpy.data.objects.get("Cube")
        if default_cube is not None and default_cube.name not in col.objects:
            if hasattr(default_cube, "hide_set"):
                default_cube.hide_set(True)
            if hasattr(default_cube, "hide_viewport"):
                default_cube.hide_viewport = True

    mat_walk = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Walkable", palette["walkable"])
    mat_low = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_OOB_Low", palette["oob_low"])
    mat_mid = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_OOB_Mid", palette["oob_mid"])
    mat_high = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_OOB_High", palette["oob_high"])
    mat_border = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_OOB_Border", palette["oob_border"])
    mat_curb = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Curb", palette["curb"])
    mat_station = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Station", palette["station"])
    mat_path = _get_or_create_material(bpy, f"DOOM_{p.doom_palette}_Path", palette["path"])

    created_objects: list[Any] = []
    stats = solved.stats()

    # 1. WALKABLE floor (z = 0)
    if solved.walkable_blocks:
        bm_walk = bmesh.new()
        for b in solved.walkable_blocks:
            _add_box_to_bmesh(
                bm_walk,
                b.center_x,
                b.center_y,
                -p.floor_thickness * 0.5,
                b.width,
                b.depth,
                p.floor_thickness,
            )
        created_objects.append(
            _create_mesh_object(
                bpy,
                col,
                "DOOM_Walkable_Floor",
                bm_walk,
                materials=[mat_walk],
                custom_props={
                    "doom_label": "walkable",
                    "doom_area_m2": stats["walkable_area_m2"],
                    "doom_cell_size": p.cell_size,
                },
            )
        )

    # 2. Real depth-measured OOB_HEIGHT prisms (color-banded by real Z height)
    measured_blocks = [b for b in solved.oob_blocks if b.measured]
    if measured_blocks:
        bm_oob = bmesh.new()
        for b in measured_blocks:
            _add_box_to_bmesh(
                bm_oob,
                b.center_x,
                b.center_y,
                0.5 * (b.z_min + b.z_max),
                b.width,
                b.depth,
                b.height,
                material_index=_height_band_slot(b.z_max),
            )
        created_objects.append(
            _create_mesh_object(
                bpy,
                col,
                "DOOM_OOB_Heightmap",
                bm_oob,
                materials=[mat_low, mat_mid, mat_high],
                custom_props={
                    "doom_label": "oob_height",
                    "doom_block_count": len(measured_blocks),
                    "doom_distinct_z_levels": stats["distinct_height_levels"],
                    "doom_max_z": stats["max_measured_height_m"],
                },
            )
        )

    # 3. Unmeasured outer OOB border (separate object so you can hide/show it in 1 click)
    border_blocks = [b for b in solved.oob_blocks if not b.measured]
    if border_blocks:
        bm_border = bmesh.new()
        for b in border_blocks:
            _add_box_to_bmesh(
                bm_border,
                b.center_x,
                b.center_y,
                0.5 * (b.z_min + b.z_max),
                b.width,
                b.depth,
                b.height,
            )
        created_objects.append(
            _create_mesh_object(
                bpy,
                col,
                "DOOM_OOB_Border",
                bm_border,
                materials=[mat_border],
                custom_props={
                    "doom_label": "oob_unmeasured_border",
                    "doom_block_count": len(border_blocks),
                },
            )
        )

    # 4. Optional 4" boundary curb
    if p.include_4in_curb and solved.boundary_walls:
        bm_curb = _build_curb_bmesh(bmesh, solved.boundary_walls, p.min_oob_height)
        created_objects.append(
            _create_mesh_object(
                bpy,
                col,
                "DOOM_OOB_Curb_4in",
                bm_curb,
                materials=[mat_curb],
                custom_props={"doom_label": "oob_curb"},
            )
        )

    # 5. Optional simple post-pass station bounding boxes (zero fake prop geometry)
    for st in solved.stations:
        bm_st = bmesh.new()
        h = max(0.05, st.z_max - st.z_min)
        _add_box_to_bmesh(bm_st, 0.0, 0.0, st.z_min + h * 0.5, st.size_x, st.size_y, h)
        obj = _create_mesh_object(
            bpy,
            col,
            f"DOOM_Station_{st.label}_{st.id}",
            bm_st,
            materials=[mat_station],
            custom_props={"doom_label": "station", "doom_station_label": st.label},
            display_type="WIRE",
        )
        obj.location = (st.x, st.y, 0.0)
        obj.rotation_euler = (0.0, 0.0, st.yaw_rad)
        created_objects.append(obj)

    # 5b. Optional 3D overhang / doorway headroom blocks (z_min > 0 preserved)
    if overhang_blocks:
        valid_overhangs: list[tuple[float, float, float, float, float, float]] = []
        for ov in overhang_blocks:
            if isinstance(ov, dict):
                min_x = float(ov.get("min_x", 0.0))
                max_x = float(ov.get("max_x", 0.0))
                min_y = float(ov.get("min_y", 0.0))
                max_y = float(ov.get("max_y", 0.0))
                z_min = float(ov.get("z_min", 0.0))
                z_max = float(ov.get("z_max", 0.0))
            else:
                min_x = float(getattr(ov, "min_x", 0.0))
                max_x = float(getattr(ov, "max_x", 0.0))
                min_y = float(getattr(ov, "min_y", 0.0))
                max_y = float(getattr(ov, "max_y", 0.0))
                z_min = float(getattr(ov, "z_min", 0.0))
                z_max = float(getattr(ov, "z_max", 0.0))
            if max_x - min_x > 1e-4 and max_y - min_y > 1e-4 and z_max - z_min > 1e-4:
                valid_overhangs.append((min_x, max_x, min_y, max_y, z_min, z_max))

        if valid_overhangs:
            mat_overhang = _get_or_create_material(
                bpy, f"DOOM_{p.doom_palette}_Overhang", palette["oob_high"]
            )
            bm_ov = bmesh.new()
            for min_x, max_x, min_y, max_y, z_min, z_max in valid_overhangs:
                _add_box_to_bmesh(
                    bm_ov,
                    0.5 * (min_x + max_x),
                    0.5 * (min_y + max_y),
                    0.5 * (z_min + z_max),
                    max_x - min_x,
                    max_y - min_y,
                    z_max - z_min,
                )
            created_objects.append(
                _create_mesh_object(
                    bpy,
                    col,
                    "DOOM_Overhang_Headroom",
                    bm_ov,
                    materials=[mat_overhang],
                    custom_props={
                        "doom_label": "overhang_headroom",
                        "doom_overhang_count": len(valid_overhangs),
                    },
                )
            )

    # 6. Phone 6DoF breadcrumb trail
    path_obj = _build_path_mesh(bpy, bmesh, col, solved.path_points, mat_path)
    if path_obj is not None:
        created_objects.append(path_obj)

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
    overhang_blocks: Sequence[Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Entry point callable directly from mcp-for-blender execute_code or CLI."""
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

    solved = solve_heightmap(scan, clean_params)
    return build_doom_blockout_from_solved(
        solved,
        export_glb_path=export_glb_path,
        save_blend_path=save_blend_path,
        overhang_blocks=overhang_blocks,
    )


def _parse_cli_after_double_dash(argv: list[str]) -> argparse.Namespace:
    cli_args = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Headless Blender DOOM_SCAN 2.5D generator")
    p.add_argument("--scan", required=True)
    p.add_argument("--params-json", default="{}")
    p.add_argument("--cell-size", type=float, default=None)
    p.add_argument("--save-blend", default=None)
    p.add_argument("--export-glb", default=None)
    return p.parse_args(cli_args)


if __name__ == "__main__":
    args = _parse_cli_after_double_dash(sys.argv)
    p_dict = json.loads(args.params_json)
    if args.cell_size is not None:
        p_dict["cell_size"] = args.cell_size
    result = build_doom_blockout(
        scan_path=args.scan,
        params=p_dict,
        export_glb_path=args.export_glb,
        save_blend_path=args.save_blend,
    )
    print(RESULT_MARKER + json.dumps(result))
