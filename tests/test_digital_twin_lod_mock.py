"""Strict Blender 5.2 LTS mock & pure-Python tests for blender_scripts/digital_twin_lod.py.

Verifies:
  - Pure-Python estimate_twin_plan_pure_python across LOD0 > LOD1 > LOD2
  - Real triangle reduction (final_tris < initial_tris), bottom-face culling,
    flat top-only NavMesh, vertex welding, and strict poly-budget cap enforcement
    (final_tris <= target_max_tris)
  - Under-desk & doorway headroom clearance geometry (z_min > 0 floating tabletop/lintel)
  - 4 parametric compound-collider archetypes (wall_plane, box_solid, slab_with_legs,
    under_clearance_cut) + 10-12cm toy-soldier passability + single-cluster hot replace
  - Staged Capture LoD (L0..L3) & bounds-locked visual shell clamping
  - Privacy-safe async multiplayer twin JSON export (zero camera frames)
  - UCX_* collision hulls, pure-BMesh cubic UV projection, GLB export, and strict
    Blender 5.2 LTS API compliance (no use_auto_smooth, no read_factory_settings,
    no scene.node_tree, no deprecated Material.use_nodes writes)
  - Backward-compatible doom_blockout.py overhang_blocks extension
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest

from doom_core import generate_sample_apartment_scan


class _FakeSocket:
    def __init__(self, name: str) -> None:
        self.name = name
        self.default_value = None


class _FakeNode:
    def __init__(self, node_type: str) -> None:
        self.type = node_type
        self.inputs = {
            "Base Color": _FakeSocket("Base Color"),
            "Roughness": _FakeSocket("Roughness"),
            "Metallic": _FakeSocket("Metallic"),
            "Alpha": _FakeSocket("Alpha"),
            "Emission Color": _FakeSocket("Emission Color"),
            "Emission Strength": _FakeSocket("Emission Strength"),
        }


class _FakeNodeCollection(list):
    def new(self, type: str) -> _FakeNode:
        n = _FakeNode("BSDF_PRINCIPLED" if "Principled" in type else type)
        self.append(n)
        return n


class _FakeNodeTree:
    def __init__(self) -> None:
        self.nodes = _FakeNodeCollection([_FakeNode("BSDF_PRINCIPLED")])


class _FakeMaterial52:
    def __init__(self, name: str) -> None:
        self.name = name
        self.diffuse_color = (0.8, 0.8, 0.8, 1.0)
        self.node_tree = _FakeNodeTree()

    @property
    def use_nodes(self) -> bool:
        return True

    @use_nodes.setter
    def use_nodes(self, _value: bool) -> None:
        raise AssertionError("Do not set Material.use_nodes when node_tree already exists (5.x deprecated)!")


class _FakeModifier:
    def __init__(self, name: str, mod_type: str) -> None:
        self.name = name
        self.type = mod_type
        self.decimate_type = "COLLAPSE"
        self.ratio = 1.0


class _FakeModifierStore(list):
    def new(self, name: str, type: str) -> _FakeModifier:
        m = _FakeModifier(name, type)
        self.append(m)
        return m


class _FakeMesh:
    def __init__(self, name: str) -> None:
        self.name = name
        self.materials: list[_FakeMaterial52] = []
        self.vertices: list[tuple[float, float, float]] = []
        self.edges: list[tuple[int, int]] = []
        self.polygons: list[tuple[int, ...]] = []
        self.face_material_indices: list[int] = []
        self.uv_loops: list[tuple[float, float]] = []
        self.users = 0

    def update(self) -> None:
        pass

    def __setattr__(self, key: str, value: object) -> None:
        if key == "use_auto_smooth":
            raise AttributeError("Mesh.use_auto_smooth removed in Blender 4.1+/5.x")
        super().__setattr__(key, value)


class _FakeObject:
    def __init__(self, name: str, data: _FakeMesh) -> None:
        self.name = name
        self.data = data
        self.type = "MESH"
        self.location = (0.0, 0.0, 0.0)
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.display_type = "TEXTURED"
        self.selected = False
        self.hide_viewport = False
        self.hidden = False
        self.modifiers = _FakeModifierStore()
        self._custom: dict[str, object] = {}
        data.users += 1

    def hide_set(self, val: bool) -> None:
        self.hidden = bool(val)

    def select_set(self, val: bool) -> None:
        self.selected = bool(val)

    def __setitem__(self, k: str, v: object) -> None:
        self._custom[k] = v

    def __getitem__(self, k: str) -> object:
        return self._custom[k]


class _FakeCollectionObjects(list):
    def link(self, obj: _FakeObject) -> None:
        if obj not in self:
            self.append(obj)

    def unlink(self, obj: _FakeObject) -> None:
        if obj in self:
            self.remove(obj)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str):
            return any(o.name == item for o in self)
        return super().__contains__(item)


class _FakeCollectionChildren(list):
    def link(self, col: "_FakeCollection") -> None:
        if col not in self:
            self.append(col)

    def unlink(self, col: "_FakeCollection") -> None:
        if col in self:
            self.remove(col)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str):
            return any(c.name == item for c in self)
        return super().__contains__(item)


class _FakeCollection:
    def __init__(self, name: str) -> None:
        self.name = name
        self.objects = _FakeCollectionObjects()
        self.children = _FakeCollectionChildren()


class _NamedStore(list):
    def __init__(self, factory):
        super().__init__()
        self._factory = factory

    def get(self, name: str):
        for item in self:
            if item.name == name:
                return item
        return None

    def new(self, name: str, *args):
        item = self._factory(name, *args)
        self.append(item)
        return item

    def remove(self, item, do_unlink: bool = False) -> None:
        if item in self:
            super().remove(item)
            if isinstance(item, _FakeObject) and item.data is not None:
                item.data.users = max(0, item.data.users - 1)


class _FakeUVData:
    def __init__(self) -> None:
        self.uv = (0.0, 0.0)


class _FakeBMLoop:
    def __init__(self, vert: "_FakeBMVert") -> None:
        self.vert = vert
        self._layers: dict[object, _FakeUVData] = {}

    def __getitem__(self, layer: object) -> _FakeUVData:
        if layer not in self._layers:
            self._layers[layer] = _FakeUVData()
        return self._layers[layer]


class _FakeBMVert:
    def __init__(self, co: tuple[float, float, float], idx: int) -> None:
        self.co = tuple(float(c) for c in co)
        self.index = idx


class _FakeBMFace:
    def __init__(self, verts: tuple[_FakeBMVert, ...]) -> None:
        self.verts = tuple(verts)
        self.loops = [_FakeBMLoop(v) for v in self.verts]
        self.material_index = 0
        self.normal = self._compute_normal()

    def _compute_normal(self) -> tuple[float, float, float]:
        if len(self.verts) < 3:
            return (0.0, 0.0, 1.0)
        ax, ay, az = self.verts[0].co
        bx, by, bz = self.verts[1].co
        cx, cy, cz = self.verts[2].co
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        mag = math.sqrt(nx * nx + ny * ny + nz * nz)
        if mag <= 1e-9:
            return (0.0, 0.0, 1.0)
        return (nx / mag, ny / mag, nz / mag)


class _FakeBMVertSeq(list):
    def new(self, co: tuple[float, float, float]) -> _FakeBMVert:
        v = _FakeBMVert(co, len(self))
        self.append(v)
        return v


class _FakeBMEdgeSeq(list):
    def new(self, verts: tuple[_FakeBMVert, _FakeBMVert]):
        if verts[0] is verts[1]:
            raise ValueError("Duplicate edge vertex")
        e = (verts[0].index, verts[1].index)
        self.append(e)
        return e


class _FakeBMFaceSeq(list):
    def new(self, verts) -> _FakeBMFace:
        f = _FakeBMFace(tuple(verts))
        self.append(f)
        return f


class _FakeUVLayerSeq:
    def __init__(self) -> None:
        self._active = None

    def verify(self):
        if self._active is None:
            self._active = object()
        return self._active


class _FakeBMesh52:
    """Rich Blender 5.2 BMesh mock supporting face.verts, face.normal, loops.layers.uv, and face removal."""

    def __init__(self) -> None:
        self.verts = _FakeBMVertSeq()
        self.edges = _FakeBMEdgeSeq()
        self.faces = _FakeBMFaceSeq()
        self.loops = types.SimpleNamespace(layers=types.SimpleNamespace(uv=_FakeUVLayerSeq()))
        self.freed = False

    def normal_update(self) -> None:
        assert not self.freed
        for f in self.faces:
            f.normal = f._compute_normal()

    def to_mesh(self, mesh: _FakeMesh) -> None:
        assert not self.freed
        for idx, v in enumerate(self.verts):
            v.index = idx
        mesh.vertices = [v.co for v in self.verts]
        mesh.edges = list(self.edges)
        mesh.polygons = [tuple(v.index for v in f.verts) for f in self.faces]
        mesh.face_material_indices = [f.material_index for f in self.faces]
        uv_layer = self.loops.layers.uv._active
        if uv_layer is not None:
            mesh.uv_loops = [lp[uv_layer].uv for f in self.faces for lp in f.loops]

    def free(self) -> None:
        self.freed = True


def _fake_remove_doubles(bm: _FakeBMesh52, verts=None, dist: float = 0.001) -> None:
    if dist <= 0.0 or len(bm.verts) < 2:
        return
    inv = 1.0 / max(1e-6, dist)
    seen: dict[tuple[int, int, int], _FakeBMVert] = {}
    remap: dict[_FakeBMVert, _FakeBMVert] = {}
    kept: list[_FakeBMVert] = []
    for v in bm.verts:
        key = (int(round(v.co[0] * inv)), int(round(v.co[1] * inv)), int(round(v.co[2] * inv)))
        if key in seen:
            remap[v] = seen[key]
        else:
            seen[key] = v
            kept.append(v)
    if remap:
        bm.verts[:] = kept
        for idx, v in enumerate(bm.verts):
            v.index = idx
        for f in bm.faces:
            f.verts = tuple(remap.get(v, v) for v in f.verts)
            for lp, v in zip(f.loops, f.verts):
                lp.vert = v


def _fake_dissolve_limit(bm: _FakeBMesh52, angle_limit: float = 0.05, verts=None, edges=None) -> dict:
    return {"region": []}


def install_fake_blender_52_rich() -> tuple[types.ModuleType, types.ModuleType, dict[str, object]]:
    ops_log: dict[str, object] = {"exported_glb": [], "saved_blend": []}
    bpy_mod = types.ModuleType("bpy")
    bmesh_mod = types.ModuleType("bmesh")
    bmesh_mod.new = _FakeBMesh52
    bmesh_mod.ops = types.SimpleNamespace(
        remove_doubles=_fake_remove_doubles,
        dissolve_limit=_fake_dissolve_limit,
    )

    scene_root = _FakeCollection("Scene Collection")

    class _FakeScene:
        name = "Scene"
        collection = scene_root

        @property
        def node_tree(self):
            raise AttributeError("Scene.node_tree removed in Blender 5.0+")

    collections = _NamedStore(_FakeCollection)
    meshes = _NamedStore(_FakeMesh)
    materials = _NamedStore(_FakeMaterial52)

    class _ObjectStore(_NamedStore):
        def remove(self, item, do_unlink: bool = False) -> None:
            if do_unlink:
                for col in collections:
                    col.objects.unlink(item)
                scene_root.objects.unlink(item)
            super().remove(item, do_unlink=do_unlink)

    objects = _ObjectStore(_FakeObject)
    cube_mesh = meshes.new("Cube")
    cube_obj = objects.new("Cube", cube_mesh)
    scene_root.objects.link(cube_obj)

    bpy_mod.app = types.SimpleNamespace(version=(5, 2, 3), version_string="5.2.3 LTS")
    bpy_mod.context = types.SimpleNamespace(scene=_FakeScene())
    bpy_mod.data = types.SimpleNamespace(
        collections=collections, objects=objects, meshes=meshes, materials=materials
    )

    def _export_gltf(filepath: str, export_format: str = "GLB", use_selection: bool = False):
        ops_log["exported_glb"].append(
            {"filepath": filepath, "selected": [o.name for o in objects if o.selected]}
        )
        Path(filepath).write_bytes(b"glTF-digital-twin-mock")

    def _save_blend(filepath: str):
        ops_log["saved_blend"].append(filepath)
        Path(filepath).write_bytes(b"BLENDER-digital-twin-mock")

    def _forbid_factory_reset(*_a, **_kw):
        raise AssertionError("read_factory_settings kills :9876 socket!")

    bpy_mod.ops = types.SimpleNamespace(
        export_scene=types.SimpleNamespace(gltf=_export_gltf),
        wm=types.SimpleNamespace(save_as_mainfile=_save_blend, read_factory_settings=_forbid_factory_reset),
    )

    sys.modules["bpy"] = bpy_mod
    sys.modules["bmesh"] = bmesh_mod
    return bpy_mod, bmesh_mod, ops_log


def _sample_scan_with_stations() -> dict:
    scan = generate_sample_apartment_scan()
    scan["stations"] = [
        {
            "id": "desk_01",
            "label": "desk",
            "center": [4.85, -1.05],
            "size": [1.30, 0.55, 0.75],
            "z_min": 0.0,
            "z_max": 0.75,
            "yaw_rad": 0.0,
        },
        {
            "id": "door_01",
            "label": "door_frame",
            "center": [3.45, -3.20],
            "size": [0.30, 0.90, 2.50],
            "z_min": 2.03,
            "z_max": 2.50,
            "yaw_rad": 0.0,
        },
        {
            "id": "couch_01",
            "label": "couch",
            "center": [1.50, -4.95],
            "size": [1.90, 0.70, 0.90],
            "z_min": 0.0,
            "z_max": 0.90,
            "yaw_rad": 0.0,
        },
        {
            "id": "shelf_01",
            "label": "bookshelf",
            "center": [2.65, -1.38],
            "size": [1.00, 0.36, 1.80],
            "z_min": 0.0,
            "z_max": 1.80,
            "yaw_rad": 0.0,
        },
    ]
    return scan


class TestPurePythonDigitalTwinPlan(unittest.TestCase):
    def setUp(self) -> None:
        self.scan = _sample_scan_with_stations()

    def test_lod_hierarchy_lod0_gt_lod1_gt_lod2_and_tri_reduction(self) -> None:
        from blender_scripts.digital_twin_lod import DigitalTwinParams, estimate_twin_plan_pure_python

        p0 = estimate_twin_plan_pure_python(self.scan, twin_params=DigitalTwinParams(lod_level=0, target_max_tris=50000))
        p1 = estimate_twin_plan_pure_python(self.scan, twin_params=DigitalTwinParams(lod_level=1, target_max_tris=50000))
        p2 = estimate_twin_plan_pure_python(self.scan, twin_params=DigitalTwinParams(lod_level=2, target_max_tris=50000))

        self.assertTrue(p0["ok"] and p1["ok"] and p2["ok"])
        self.assertGreater(p0["lod_optimized_tris"], p1["lod_optimized_tris"])
        self.assertGreater(p1["lod_optimized_tris"], p2["lod_optimized_tris"])

        for plan in (p0, p1, p2):
            self.assertLess(plan["lod_optimized_tris"], plan["raw_box_tris"])
            self.assertGreater(plan["tri_reduction_pct"], 0.0)
            self.assertTrue(plan["within_budget"])
            self.assertGreater(plan["collider_count"], 0)
            self.assertIn("headroom_summary", plan)

    def test_pure_python_poly_budget_cap_enforced(self) -> None:
        from blender_scripts.digital_twin_lod import DigitalTwinParams, estimate_twin_plan_pure_python

        tight = estimate_twin_plan_pure_python(
            self.scan,
            twin_params=DigitalTwinParams(lod_level=0, target_max_tris=350),
        )
        self.assertTrue(tight["within_budget"])
        self.assertLessEqual(tight["lod_optimized_tris"], 350)
        self.assertTrue(tight["budget_enforced"])
        self.assertGreaterEqual(tight["effective_lod_level"], 1)

    def test_headroom_preservation_desk_and_doorway(self) -> None:
        from blender_scripts.digital_twin_lod import DigitalTwinParams, estimate_twin_plan_pure_python

        plan = estimate_twin_plan_pure_python(self.scan, twin_params=DigitalTwinParams(lod_level=1))
        assets_by_id = {a["id"]: a for a in plan["assets"]}
        self.assertIn("desk_01", assets_by_id)
        self.assertIn("door_01", assets_by_id)

        # Desk tabletop must float above floor (z_min > 0.50m) so under-desk headroom stays open!
        desk_parts = {p["tag"]: p for p in assets_by_id["desk_01"]["parts"]}
        self.assertIn("tabletop", desk_parts)
        self.assertGreater(desk_parts["tabletop"]["z_min"], 0.50)
        self.assertTrue(assets_by_id["desk_01"]["has_under_clearance"])
        self.assertGreater(assets_by_id["desk_01"]["clearance_below_m"], 0.50)

        # Doorway lintel must start at >= 1.95m so walk-through headroom stays open!
        door_parts = {p["tag"]: p for p in assets_by_id["door_01"]["parts"]}
        self.assertIn("lintel", door_parts)
        self.assertGreaterEqual(door_parts["lintel"]["z_min"], 1.95)
        self.assertGreaterEqual(assets_by_id["door_01"]["clearance_below_m"], 1.95)

    def test_four_compound_collider_archetypes_and_toy_soldier_clearance(self) -> None:
        from blender_scripts.digital_twin_lod import (
            COMPOUND_COLLIDER_ARCHETYPES,
            build_compound_collider_archetype,
        )

        self.assertEqual(
            COMPOUND_COLLIDER_ARCHETYPES,
            ("wall_plane", "box_solid", "slab_with_legs", "under_clearance_cut"),
        )

        chair = build_compound_collider_archetype(
            None,
            archetype="slab_with_legs",
            cluster_id="obj_04",
            bounds={"x": 1.0, "y": 2.0, "size_x": 0.58, "size_y": 0.56, "z_min": 0.0, "z_max": 0.84},
            seat_height_m=0.45,
            leg_radius_m=0.025,
            carve_under=True,
        )
        self.assertEqual(chair["archetype"], "slab_with_legs")
        self.assertTrue(chair["toy_soldier_passable"])
        self.assertGreaterEqual(chair["clearance_below_m"], 0.35)
        part_tags = {p["tag"] for p in chair["parts"]}
        self.assertIn("top_slab", part_tags)
        self.assertIn("leg_1", part_tags)
        self.assertIn("backrest", part_tags)

        couch = build_compound_collider_archetype(
            None,
            archetype="under_clearance_cut",
            cluster_id="obj_couch",
            bounds={"x": 2.0, "y": 3.0, "size_x": 1.90, "size_y": 0.75, "z_min": 0.0, "z_max": 0.88},
            clearance_z_m=0.14,
            carve_under=True,
        )
        self.assertTrue(couch["toy_soldier_passable"])
        self.assertAlmostEqual(couch["clearance_below_m"], 0.14, places=3)

        wall = build_compound_collider_archetype(
            None,
            archetype="wall_plane",
            cluster_id="wall_01",
            bounds={"x": 0.0, "y": 0.0, "size_x": 3.0, "size_y": 0.25, "z_min": 0.0, "z_max": 2.50, "yaw_rad": 0.08},
        )
        self.assertAlmostEqual(wall["bounds"]["yaw_rad"], 0.0, places=4)

        solid = build_compound_collider_archetype(
            None,
            archetype="box_solid",
            cluster_id="dresser_01",
            bounds={"x": 0.0, "y": 0.0, "size_x": 0.90, "size_y": 0.45, "z_min": 0.0, "z_max": 0.90},
        )
        self.assertFalse(solid["toy_soldier_passable"])
        self.assertEqual(solid["tri_count"], 10)  # bottom face culled

    def test_clamp_visual_mesh_to_collider_locks_bounds_and_floor(self) -> None:
        from blender_scripts.digital_twin_lod import clamp_visual_mesh_to_collider

        collider = {"min_x": 1.0, "max_x": 1.6, "min_y": 2.0, "max_y": 2.6, "z_min": 0.0, "z_max": 0.85}
        # Oversized, shifted, floating visual mesh vertices (e.g. raw Fire3D output)
        oversized_verts = [
            [-2.0, -2.0, 0.30],
            [2.0, -2.0, 0.30],
            [2.0, 2.0, 2.50],
            [-2.0, 2.0, 2.50],
        ]
        res = clamp_visual_mesh_to_collider(oversized_verts, collider)
        self.assertTrue(res["ok"])
        self.assertTrue(res["strictly_within_collider"])
        self.assertTrue(res["floor_contact_snapped"])
        self.assertAlmostEqual(res["clamped_aabb"]["min_z"], 0.0, places=4)
        self.assertLessEqual(res["clamped_aabb"]["max_z"], 0.8501)
        for vx, vy, vz in res["clamped_verts"]:
            self.assertGreaterEqual(vx, 1.0 - 1e-4)
            self.assertLessEqual(vx, 1.6 + 1e-4)
            self.assertGreaterEqual(vy, 2.0 - 1e-4)
            self.assertLessEqual(vy, 2.6 + 1e-4)
            self.assertGreaterEqual(vz, 0.0 - 1e-4)
            self.assertLessEqual(vz, 0.85 + 1e-4)

    def test_export_async_multiplayer_twin_privacy_safe(self) -> None:
        from blender_scripts.digital_twin_lod import export_async_multiplayer_twin

        payload = export_async_multiplayer_twin(self.scan)
        self.assertEqual(payload["schema_version"], "multiplayer_twin_1.0")
        self.assertTrue(payload["privacy_guaranteed"])
        self.assertFalse(payload["contains_camera_frames"])
        self.assertGreater(len(payload["walls"]), 0)
        self.assertGreater(len(payload["compound_colliders"]), 0)
        self.assertGreater(len(payload["toy_soldier_spawn_points"]), 0)
        self.assertGreater(payload["tri_count"], 0)
        self.assertIn("doorframe_origin", payload)
        self.assertIn("fog_of_war_unknown_zones", payload)

        # Ensure zero raw image/frame keys leak into serialized JSON (excluding the verified boolean flag itself)
        sanitized = {k: v for k, v in payload.items() if k != "contains_camera_frames"}
        serialized = json.dumps(sanitized)
        for forbidden in ("image_base64", "rgb_frame", "camera_frame", "jpeg", "png"):
            self.assertNotIn(forbidden, serialized.lower())


class TestBlenderDigitalTwinMock52(unittest.TestCase):
    def setUp(self) -> None:
        self.bpy, self.bmesh, self.ops_log = install_fake_blender_52_rich()
        self.scan = _sample_scan_with_stations()

    def tearDown(self) -> None:
        sys.modules.pop("bpy", None)
        sys.modules.pop("bmesh", None)

    def test_build_digital_twin_optimization_uvs_colliders_navmesh_and_glb(self) -> None:
        from blender_scripts.digital_twin_lod import DigitalTwinParams, build_digital_twin

        with tempfile.TemporaryDirectory() as tmp:
            glb_out = Path(tmp) / "twin_lod1.glb"
            blend_out = Path(tmp) / "twin_lod1.blend"
            res = build_digital_twin(
                scan_data=self.scan,
                twin_params=DigitalTwinParams(lod_level=1, target_max_tris=6000),
                export_glb_path=glb_out,
                save_blend_path=blend_out,
            )

            self.assertTrue(res["ok"])
            self.assertIn("TWIN_Walkable_Floor", res["object_names"])
            self.assertIn("TWIN_NavMesh_Walkable", res["object_names"])
            self.assertIn("TWIN_Architecture_Walls", res["object_names"])
            self.assertIn("TWIN_Headroom_Portals", res["object_names"])
            self.assertTrue(any(n.startswith("UCX_TWIN_") for n in res["collider_object_names"]))

            # Real triangle reduction & bottom-face culling verified
            self.assertLess(res["final_tris"], res["initial_tris"])
            self.assertGreater(res["tri_reduction_pct"], 10.0)
            self.assertGreater(res["bottom_faces_culled"], 0)
            self.assertTrue(res["within_budget"])

            # Top-only NavMesh: each polygon is a flat quad at z = 0.004
            nav_obj = self.bpy.data.objects.get("TWIN_NavMesh_Walkable")
            self.assertIsNotNone(nav_obj)
            self.assertGreater(len(nav_obj.data.polygons), 0)
            for v in nav_obj.data.vertices:
                self.assertAlmostEqual(v[2], 0.004, places=4)

            # Pure-BMesh cubic UV projection wrote UV coordinates on visual meshes
            self.assertGreater(res["uv_projected_objects"], 0)
            walls_obj = self.bpy.data.objects.get("TWIN_Architecture_Walls")
            self.assertGreater(len(walls_obj.data.uv_loops), 0)

            # Desk asset tabletop floats above floor (under-desk headroom preserved!)
            desk_obj = self.bpy.data.objects.get("TWIN_Asset_desk_desk_01")
            self.assertIsNotNone(desk_obj)
            self.assertGreater(desk_obj["clearance_below_m"], 0.50)

            # Doorway lintel floats >= 1.95m (walk-through headroom preserved!)
            door_obj = self.bpy.data.objects.get("TWIN_Asset_door_frame_door_01")
            self.assertIsNotNone(door_obj)
            self.assertGreaterEqual(door_obj["clearance_below_m"], 1.95)
            # Confirm doorway collider has WIRE display_type & twin_role="collider"
            door_col = self.bpy.data.objects.get("UCX_TWIN_Asset_door_frame_door_01")
            self.assertIsNotNone(door_col)
            self.assertEqual(door_col.display_type, "WIRE")
            self.assertEqual(door_col["twin_role"], "collider")

            # GLB + Blend exported cleanly
            self.assertTrue(glb_out.exists())
            self.assertTrue(blend_out.exists())
            self.assertEqual(res["exported_glb"], str(glb_out.resolve()))
            self.assertEqual(res["saved_blend"], str(blend_out.resolve()))

    def test_build_digital_twin_enforces_tight_poly_budget(self) -> None:
        from blender_scripts.digital_twin_lod import DigitalTwinParams, build_digital_twin

        res = build_digital_twin(
            scan_data=self.scan,
            twin_params=DigitalTwinParams(lod_level=0, target_max_tris=320),
        )
        self.assertTrue(res["ok"])
        self.assertLessEqual(res["final_tris"], 320)
        self.assertTrue(res["within_budget"])
        self.assertTrue(res["budget_enforced"])

    def test_staged_l0_capture_and_single_cluster_hot_replace(self) -> None:
        from blender_scripts.digital_twin_lod import (
            DigitalTwinParams,
            build_digital_twin,
            replace_single_cluster,
        )

        # L0 fast stage builds floor + Manhattan walls + origin beacon
        l0 = build_digital_twin(
            scan_data=self.scan,
            twin_params=DigitalTwinParams(capture_stage="L0", lod_level=2),
        )
        self.assertIn("TWIN_Origin_YouAreHere", l0["object_names"])
        self.assertIn("TWIN_Architecture_Walls", l0["object_names"])

        # Build full L2 scene, then hot-replace only desk_01 without touching couch_01!
        l2 = build_digital_twin(
            scan_data=self.scan,
            twin_params=DigitalTwinParams(capture_stage="L2", lod_level=1),
        )
        couch_before = self.bpy.data.objects.get("TWIN_Asset_couch_couch_01")
        self.assertIsNotNone(couch_before)

        rep = replace_single_cluster(
            cluster_id="desk_01",
            archetype="slab_with_legs",
            bounds={"x": 5.10, "y": 1.10, "size_x": 1.35, "size_y": 0.60, "z_min": 0.0, "z_max": 0.76},
            seat_height_m=0.76,
            leg_radius_m=0.025,
            carve_under=True,
        )
        self.assertTrue(rep["ok"])
        self.assertGreaterEqual(len(rep["replaced_objects"]), 1)
        self.assertEqual(rep["archetype"], "slab_with_legs")
        # Unchanged cluster remains intact in Blender!
        self.assertIs(self.bpy.data.objects.get("TWIN_Asset_couch_couch_01"), couch_before)
        new_obj = self.bpy.data.objects.get(rep["created_objects"][0])
        self.assertIsNotNone(new_obj)
        self.assertEqual(new_obj["cluster_id"], "desk_01")
        self.assertEqual(new_obj["archetype"], "slab_with_legs")
        self.assertGreater(new_obj["updated_at"], 0)
        self.assertGreater(l2["objects_created"], 0)

    def test_doom_blockout_optional_overhang_blocks_backward_compat(self) -> None:
        from blender_scripts.doom_blockout import build_doom_blockout

        # Without overhang_blocks: identical legacy object names
        r_plain = build_doom_blockout(scan_data=self.scan)
        self.assertNotIn("DOOM_Overhang_Headroom", r_plain["object_names"])

        # With explicit overhang_blocks: emits DOOM_Overhang_Headroom with z_min > 0
        r_ov = build_doom_blockout(
            scan_data=self.scan,
            overhang_blocks=[
                {"min_x": 3.3, "max_x": 3.6, "min_y": 2.75, "max_y": 3.65, "z_min": 2.03, "z_max": 2.50}
            ],
        )
        self.assertIn("DOOM_Overhang_Headroom", r_ov["object_names"])
        ov_obj = self.bpy.data.objects.get("DOOM_Overhang_Headroom")
        self.assertIsNotNone(ov_obj)
        min_z = min(v[2] for v in ov_obj.data.vertices)
        self.assertGreaterEqual(min_z, 2.0)


if __name__ == "__main__":
    unittest.main()
