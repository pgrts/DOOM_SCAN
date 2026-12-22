"""Lean Blender 5.2 LTS / 4.x Compound-Collider Twin Builder & Multiplayer Exporter.

Supports 4 clean LLM-friendly compound-collider archetypes:
  - wall_plane          : Manhattan-snapped vertical slab for clean wall-bounce physics
  - box_solid           : Floor-resting solid box with unseen bottom-face culling
  - slab_with_legs      : Seat/tabletop slab + 4 corner legs leaving real open space underneath
  - under_clearance_cut : Couch/bed/recliner body with explicit >=0.14m gremlin crawlspace underneath

Strict Blender 5.2 safety:
  - Never calls read_factory_settings() (keeps :9876 MCP socket alive)
  - Never touches Mesh.use_auto_smooth, Scene.node_tree, or bgl
  - Never assigns mat.use_nodes = True when mat.node_tree already exists
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ARCHETYPES = ("wall_plane", "box_solid", "slab_with_legs", "under_clearance_cut")
RESULT_MARKER = "__DOOM_V2_RESULT__:"


def _snap_manhattan_yaw(yaw_rad: float) -> float:
    return round(round(yaw_rad / (math.pi * 0.5)) * (math.pi * 0.5), 6)


def compile_archetype_parts(spec: dict[str, Any]) -> dict[str, Any]:
    """Compile a cluster dict into low-poly oriented box primitives with exact under-clearance."""
    arch = str(spec.get("archetype", "box_solid"))
    if arch not in ARCHETYPES:
        arch = "box_solid"

    cx = float(spec.get("x", 0.0))
    cy = float(spec.get("y", 0.0))
    sx = max(0.05, float(spec.get("size_x", 0.6)))
    sy = max(0.05, float(spec.get("size_y", 0.6)))
    z_min = max(0.0, float(spec.get("z_min", 0.0)))
    z_max = max(z_min + 0.05, float(spec.get("z_max", 0.8)))
    yaw = float(spec.get("yaw_rad", 0.0))
    if arch == "wall_plane":
        yaw = _snap_manhattan_yaw(yaw)

    parts: list[dict[str, Any]] = []
    clearance_m = z_min

    if arch in ("wall_plane", "box_solid"):
        parts.append(
            {
                "tag": arch,
                "cx": round(cx, 4),
                "cy": round(cy, 4),
                "sx": round(sx, 4),
                "sy": round(sy, 4),
                "z_min": round(z_min, 4),
                "z_max": round(z_max, 4),
                "yaw_rad": yaw,
                "cull_bottom": z_min <= 0.01,
                "tris": 10 if z_min <= 0.01 else 12,
            }
        )
    elif arch == "slab_with_legs":
        seat_z = float(spec.get("seat_height_m") or max(0.25, min(z_max - 0.05, 0.42 if z_max <= 1.05 else 0.72)))
        slab_t = min(0.08, max(0.03, float(spec.get("slab_thickness_m", 0.05))))
        leg_r = max(0.015, min(0.06, float(spec.get("leg_radius_m", 0.025))))
        leg_w = leg_r * 2.0
        clearance_m = max(0.0, seat_z)

        # Top / seat slab
        parts.append(
            {
                "tag": "top_slab",
                "cx": round(cx, 4),
                "cy": round(cy, 4),
                "sx": round(sx, 4),
                "sy": round(sy, 4),
                "z_min": round(seat_z, 4),
                "z_max": round(seat_z + slab_t, 4),
                "yaw_rad": yaw,
                "cull_bottom": False,
                "tris": 12,
            }
        )
        # Optional backrest if total height exceeds seat top by >= 0.15m
        if z_max > seat_z + slab_t + 0.15:
            back_d = min(0.10, sy * 0.22)
            local_by = (sy - back_d) * 0.5
            bx = cx - math.sin(yaw) * local_by
            by = cy + math.cos(yaw) * local_by
            parts.append(
                {
                    "tag": "backrest",
                    "cx": round(bx, 4),
                    "cy": round(by, 4),
                    "sx": round(sx, 4),
                    "sy": round(back_d, 4),
                    "z_min": round(seat_z + slab_t, 4),
                    "z_max": round(z_max, 4),
                    "yaw_rad": yaw,
                    "cull_bottom": False,
                    "tris": 12,
                }
            )
        # 4 corner legs leaving open physical crawlspace underneath
        inset_x = max(0.0, sx * 0.5 - leg_r - 0.015)
        inset_y = max(0.0, sy * 0.5 - leg_r - 0.015)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        for idx, (lx, ly) in enumerate(
            ((-inset_x, -inset_y), (inset_x, -inset_y), (inset_x, inset_y), (-inset_x, inset_y)), 1
        ):
            wx = cx + cos_y * lx - sin_y * ly
            wy = cy + sin_y * lx + cos_y * ly
            parts.append(
                {
                    "tag": f"leg_{idx}",
                    "cx": round(wx, 4),
                    "cy": round(wy, 4),
                    "sx": round(leg_w, 4),
                    "sy": round(leg_w, 4),
                    "z_min": 0.0,
                    "z_max": round(seat_z, 4),
                    "yaw_rad": yaw,
                    "cull_bottom": True,
                    "tris": 10,
                }
            )
    else:  # under_clearance_cut
        clear_z = max(0.12, min(z_max - 0.08, float(spec.get("clearance_z_m", 0.14))))
        clearance_m = clear_z
        parts.append(
            {
                "tag": "suspended_body",
                "cx": round(cx, 4),
                "cy": round(cy, 4),
                "sx": round(sx, 4),
                "sy": round(sy, 4),
                "z_min": round(clear_z, 4),
                "z_max": round(z_max, 4),
                "yaw_rad": yaw,
                "cull_bottom": False,
                "tris": 12,
            }
        )
        # 4 short corner feet
        foot_w = 0.06
        ix = max(0.0, sx * 0.5 - 0.05)
        iy = max(0.0, sy * 0.5 - 0.05)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        for idx, (lx, ly) in enumerate(((-ix, -iy), (ix, -iy), (ix, iy), (-ix, iy)), 1):
            parts.append(
                {
                    "tag": f"foot_{idx}",
                    "cx": round(cx + cos_y * lx - sin_y * ly, 4),
                    "cy": round(cy + sin_y * lx + cos_y * ly, 4),
                    "sx": foot_w,
                    "sy": foot_w,
                    "z_min": 0.0,
                    "z_max": round(clear_z, 4),
                    "yaw_rad": yaw,
                    "cull_bottom": True,
                    "tris": 10,
                }
            )

    return {
        "cluster_id": str(spec.get("cluster_id") or spec.get("id") or "cluster_01"),
        "label": str(spec.get("label") or arch),
        "archetype": arch,
        "clearance_below_m": round(clearance_m, 4),
        "gremlin_passable": bool(clearance_m >= 0.115),
        "tri_count": sum(int(p["tris"]) for p in parts),
        "parts": parts,
    }


def export_multiplayer_twin(scene_spec: dict[str, Any], out_path: str | Path | None = None) -> dict[str, Any]:
    """Serialize privacy-safe simplified gremlin-fighter twin JSON (strictly zero camera frames)."""
    walls = [compile_archetype_parts({**w, "archetype": "wall_plane"}) for w in (scene_spec.get("walls") or [])]
    clusters = [compile_archetype_parts(c) for c in (scene_spec.get("clusters") or [])]
    anchors = [
        {
            "anchor_id": a.get("anchor_id"),
            "label": a.get("label"),
            "tier": a.get("tier", "gold"),
            "xyz": a.get("xyz_blender") or a.get("xyz") or [0.0, 0.0, 0.0],
        }
        for a in (scene_spec.get("anchors") or [])
        if a.get("tier", "gold") != "reject"
    ]
    total_tris = sum(w["tri_count"] for w in walls) + sum(c["tri_count"] for c in clusters) + 2
    payload = {
        "schema_version": "doom_multiplayer_twin_v2",
        "session_id": str(scene_spec.get("session_id", "apartment")),
        "privacy_safe": True,
        "includes_imagery": False,
        "floor_bounds": scene_spec.get("floor_bounds") or {"min_x": -2.0, "max_x": 2.0, "min_y": -1.0, "max_y": 3.0},
        "walls": walls,
        "compound_colliders": clusters,
        "anchors": anchors,
        "tri_count": total_tris,
    }
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Blender 5.2 LTS / 4.x Geometry Builder
# ---------------------------------------------------------------------------


def _get_or_create_material(bpy: Any, name: str, rgba: tuple[float, float, float, float]) -> Any:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    nt = getattr(mat, "node_tree", None)
    if nt is not None:
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is not None and "Base Color" in bsdf.inputs:
            bsdf.inputs["Base Color"].default_value = rgba
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = 0.72
    mat.diffuse_color = rgba
    return mat


def _add_oriented_box_to_bmesh(bm: Any, part: dict[str, Any]) -> None:
    cx, cy = float(part["cx"]), float(part["cy"])
    hx, hy = float(part["sx"]) * 0.5, float(part["sy"]) * 0.5
    z0, z1 = float(part["z_min"]), float(part["z_max"])
    yaw = float(part.get("yaw_rad", 0.0))
    cull_bottom = bool(part.get("cull_bottom", False))
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    def _rot(lx: float, ly: float, z: float) -> tuple[float, float, float]:
        return (cx + cos_y * lx - sin_y * ly, cy + sin_y * lx + cos_y * ly, z)

    v = [
        bm.verts.new(_rot(-hx, -hy, z0)),
        bm.verts.new(_rot(hx, -hy, z0)),
        bm.verts.new(_rot(hx, hy, z0)),
        bm.verts.new(_rot(-hx, hy, z0)),
        bm.verts.new(_rot(-hx, -hy, z1)),
        bm.verts.new(_rot(hx, -hy, z1)),
        bm.verts.new(_rot(hx, hy, z1)),
        bm.verts.new(_rot(-hx, hy, z1)),
    ]
    faces = [
        (v[4], v[5], v[6], v[7]),  # top
        (v[0], v[1], v[5], v[4]),  # south
        (v[1], v[2], v[6], v[5]),  # east
        (v[2], v[3], v[7], v[6]),  # north
        (v[3], v[0], v[4], v[7]),  # west
    ]
    if not cull_bottom:
        faces.append((v[3], v[2], v[1], v[0]))
    for fverts in faces:
        bm.faces.new(fverts)


def _apply_box_uvs(bm: Any, scale: float = 1.0) -> None:
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * scale, co.y * scale
            elif ax >= ay:
                u, v = co.y * scale, co.z * scale
            else:
                u, v = co.x * scale, co.z * scale
            loop[uv_layer].uv = (u, v)


def _get_or_create_collection(bpy: Any, name: str) -> Any:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def clear_twin_collection(collection_name: str = "DOOM_TWIN") -> int:
    import bpy  # type: ignore

    col = bpy.data.collections.get(collection_name)
    if col is None:
        return 0
    objs = list(col.objects)
    for obj in objs:
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(col)
    return len(objs)


def _create_mesh_obj(bpy: Any, col: Any, name: str, bm: Any, mat: Any, props: dict[str, Any] | None = None) -> Any:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    for k, val in (props or {}).items():
        obj[k] = val
    return obj


def replace_single_cluster_in_blender(
    cluster_spec: dict[str, Any],
    collection_name: str = "DOOM_TWIN",
) -> dict[str, Any]:
    """Hot-replace one cluster mesh inside Blender without rebuilding the rest of the room."""
    import bmesh  # type: ignore
    import bpy  # type: ignore

    col = _get_or_create_collection(bpy, collection_name)
    compiled = compile_archetype_parts(cluster_spec)
    cid = compiled["cluster_id"]
    obj_name = f"TWIN_Cluster_{cid}"
    removed = 0
    for existing in list(col.objects):
        if existing.name == obj_name or existing.get("cluster_id") == cid:
            bpy.data.objects.remove(existing, do_unlink=True)
            removed += 1

    mat = _get_or_create_material(
        bpy,
        f"DOOM_MAT_{compiled['archetype']}",
        (0.18, 0.88, 0.72, 1.0) if compiled["gremlin_passable"] else (0.94, 0.55, 0.22, 1.0),
    )
    bm = bmesh.new()
    for part in compiled["parts"]:
        _add_oriented_box_to_bmesh(bm, part)
    _apply_box_uvs(bm)
    _create_mesh_obj(
        bpy,
        col,
        obj_name,
        bm,
        mat,
        props={
            "cluster_id": cid,
            "archetype": compiled["archetype"],
            "clearance_below_m": compiled["clearance_below_m"],
            "updated_at": int(time.time() * 1000),
        },
    )
    return {"ok": True, "object_name": obj_name, "removed": removed, **compiled}


def build_scene_in_blender(
    *,
    scene_spec_path: str | Path | None = None,
    scene_spec: dict[str, Any] | None = None,
    collection_name: str = "DOOM_TWIN",
    export_glb_path: str | Path | None = None,
    save_blend_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the complete low-poly digital twin (floor, walls, compound colliders, anchors) in Blender 5.2."""
    import bmesh  # type: ignore
    import bpy  # type: ignore

    t0 = time.perf_counter()
    if scene_spec is None:
        if not scene_spec_path:
            raise ValueError("Provide scene_spec or scene_spec_path")
        scene_spec = json.loads(Path(scene_spec_path).read_text(encoding="utf-8"))

    # Hide Blender default startup Cube if present
    default_cube = bpy.data.objects.get("Cube")
    if default_cube is not None:
        default_cube.hide_viewport = True
        default_cube.hide_render = True

    removed = clear_twin_collection(collection_name)
    col = _get_or_create_collection(bpy, collection_name)

    mat_floor = _get_or_create_material(bpy, "DOOM_MAT_Floor", (0.11, 0.36, 0.22, 1.0))
    mat_wall = _get_or_create_material(bpy, "DOOM_MAT_Wall", (0.28, 0.78, 0.94, 1.0))
    mat_passable = _get_or_create_material(bpy, "DOOM_MAT_Passable", (0.18, 0.88, 0.72, 1.0))
    mat_solid = _get_or_create_material(bpy, "DOOM_MAT_Solid", (0.94, 0.55, 0.22, 1.0))
    mat_anchor = _get_or_create_material(bpy, "DOOM_MAT_AnchorGold", (0.98, 0.82, 0.18, 1.0))

    created: list[Any] = []
    total_tris = 0

    # 1. Floor slab
    fb = scene_spec.get("floor_bounds") or {"min_x": -2.0, "max_x": 2.0, "min_y": -1.0, "max_y": 3.0}
    bm_fl = bmesh.new()
    _add_oriented_box_to_bmesh(
        bm_fl,
        {
            "cx": 0.5 * (fb["min_x"] + fb["max_x"]),
            "cy": 0.5 * (fb["min_y"] + fb["max_y"]),
            "sx": max(0.5, fb["max_x"] - fb["min_x"]),
            "sy": max(0.5, fb["max_y"] - fb["min_y"]),
            "z_min": -0.05,
            "z_max": 0.0,
            "yaw_rad": 0.0,
            "cull_bottom": True,
        },
    )
    _apply_box_uvs(bm_fl)
    created.append(_create_mesh_obj(bpy, col, "TWIN_Floor", bm_fl, mat_floor, {"twin_role": "floor"}))
    total_tris += 10

    # 2. Structural walls
    walls_raw = scene_spec.get("walls") or []
    if walls_raw:
        bm_w = bmesh.new()
        for w in walls_raw:
            cw = compile_archetype_parts({**w, "archetype": "wall_plane"})
            for part in cw["parts"]:
                _add_oriented_box_to_bmesh(bm_w, part)
            total_tris += cw["tri_count"]
        _apply_box_uvs(bm_w)
        created.append(_create_mesh_obj(bpy, col, "TWIN_Walls", bm_w, mat_wall, {"twin_role": "walls"}))

    # 3. Compound furniture clusters (one object per cluster for hot-replaceability)
    for cl in scene_spec.get("clusters") or []:
        compiled = compile_archetype_parts(cl)
        bm_c = bmesh.new()
        for part in compiled["parts"]:
            _add_oriented_box_to_bmesh(bm_c, part)
        _apply_box_uvs(bm_c)
        mat = mat_passable if compiled["gremlin_passable"] else mat_solid
        created.append(
            _create_mesh_obj(
                bpy,
                col,
                f"TWIN_Cluster_{compiled['cluster_id']}",
                bm_c,
                mat,
                {
                    "cluster_id": compiled["cluster_id"],
                    "archetype": compiled["archetype"],
                    "clearance_below_m": compiled["clearance_below_m"],
                },
            )
        )
        total_tris += compiled["tri_count"]

    # 4. Gold/Silver static anchor markers
    anchors = [a for a in (scene_spec.get("anchors") or []) if a.get("tier", "gold") != "reject"]
    if anchors:
        bm_a = bmesh.new()
        for anc in anchors:
            ax, ay, az = anc.get("xyz_blender") or anc.get("xyz") or [0.0, 0.0, 0.0]
            _add_oriented_box_to_bmesh(
                bm_a,
                {"cx": ax, "cy": ay, "sx": 0.07, "sy": 0.07, "z_min": az - 0.035, "z_max": az + 0.035, "cull_bottom": False},
            )
            total_tris += 12
        created.append(_create_mesh_obj(bpy, col, "TWIN_Anchors", bm_a, mat_anchor, {"twin_role": "anchors"}))

    exported_glb = None
    if export_glb_path:
        glb_p = Path(export_glb_path).resolve()
        glb_p.parent.mkdir(parents=True, exist_ok=True)
        for o in bpy.data.objects:
            o.select_set(False)
        for o in created:
            o.select_set(True)
        bpy.ops.export_scene.gltf(filepath=str(glb_p), export_format="GLB", use_selection=True)
        exported_glb = str(glb_p)

    saved_blend = None
    if save_blend_path:
        bp = Path(save_blend_path).resolve()
        bp.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(bp))
        saved_blend = str(bp)

    return {
        "ok": True,
        "collection": collection_name,
        "removed_previous": removed,
        "objects_created": len(created),
        "object_names": [o.name for o in created],
        "total_tris": total_tris,
        "exported_glb": exported_glb,
        "saved_blend": saved_blend,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--collection", default="DOOM_TWIN")
    p.add_argument("--export-glb", default=None)
    p.add_argument("--save-blend", default=None)
    a = p.parse_args(argv)
    out = build_scene_in_blender(
        scene_spec_path=a.spec,
        collection_name=a.collection,
        export_glb_path=a.export_glb,
        save_blend_path=a.save_blend,
    )
    print(RESULT_MARKER + json.dumps(out))
