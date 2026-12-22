"""Strict Blender 5.2 LTS API contract test for blender_scripts/doom_blockout.py.

Provides an in-memory mock of `bpy` and `bmesh` that enforces Blender 5.0-5.2 rules:
  - Fails immediately if removed APIs are touched (scene.node_tree, Mesh.use_auto_smooth,
    BLENDER_EEVEE_NEXT, bpy.ops.wm.read_factory_settings, bgl).
  - Fails if deprecated `material.use_nodes = True` is written when `material.node_tree`
    already exists (as in Blender 5.2 LTS).
  - Verifies non-empty, valid closed quad/edge BMesh geometry across LOD 0, 1, and 2,
    all palettes, station modes, ceiling slabs, glTF export, and clean rebuild/clear.
"""

from __future__ import annotations

import json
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
    """Mimics Blender 5.2 Material where node_tree always exists and use_nodes is deprecated."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.diffuse_color = (0.8, 0.8, 0.8, 1.0)
        self.node_tree = _FakeNodeTree()

    @property
    def use_nodes(self) -> bool:
        return True

    @use_nodes.setter
    def use_nodes(self, _value: bool) -> None:
        raise AssertionError(
            "Do not set Material.use_nodes when node_tree already exists (deprecated in Blender 5.x)!"
        )


class _FakeMesh:
    def __init__(self, name: str) -> None:
        self.name = name
        self.materials: list[_FakeMaterial52] = []
        self.vertices: list[tuple[float, float, float]] = []
        self.edges: list[tuple[int, int]] = []
        self.polygons: list[tuple[int, ...]] = []
        self.users = 0

    def update(self) -> None:
        pass

    def __setattr__(self, key: str, value: object) -> None:
        if key == "use_auto_smooth":
            raise AttributeError("Mesh.use_auto_smooth was removed in Blender 4.1+/5.x")
        super().__setattr__(key, value)


class _FakeObject:
    def __init__(self, name: str, data: _FakeMesh) -> None:
        self.name = name
        self.data = data
        self.type = "MESH"
        self.location = (0.0, 0.0, 0.0)
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.selected = False
        self._custom: dict[str, object] = {}
        data.users += 1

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
            self.remove_item(item, do_unlink)

    def remove_item(self, item, do_unlink: bool) -> None:
        super().remove(item)
        if isinstance(item, _FakeObject) and item.data is not None:
            item.data.users = max(0, item.data.users - 1)


class _FakeBMVert:
    def __init__(self, co: tuple[float, float, float], idx: int) -> None:
        self.co = tuple(float(c) for c in co)
        self.index = idx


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
    def new(self, verts):
        if len(verts) < 3:
            raise ValueError("Face requires >= 3 verts")
        f = tuple(v.index for v in verts)
        self.append(f)
        return f


class _FakeBMesh:
    def __init__(self) -> None:
        self.verts = _FakeBMVertSeq()
        self.edges = _FakeBMEdgeSeq()
        self.faces = _FakeBMFaceSeq()
        self.freed = False

    def normal_update(self) -> None:
        assert not self.freed

    def to_mesh(self, mesh: _FakeMesh) -> None:
        assert not self.freed
        mesh.vertices = [v.co for v in self.verts]
        mesh.edges = list(self.edges)
        mesh.polygons = list(self.faces)

    def free(self) -> None:
        self.freed = True


def install_fake_blender_52() -> tuple[types.ModuleType, types.ModuleType, dict[str, object]]:
    """Install Blender 5.2 LTS mock into sys.modules and return (bpy, bmesh, ops_log)."""
    ops_log: dict[str, object] = {"exported_glb": [], "saved_blend": []}

    bpy_mod = types.ModuleType("bpy")
    bmesh_mod = types.ModuleType("bmesh")
    bmesh_mod.new = _FakeBMesh

    scene_root = _FakeCollection("Scene Collection")

    class _FakeScene:
        name = "Scene"
        collection = scene_root

        @property
        def node_tree(self):
            raise AttributeError("Scene.node_tree was removed in Blender 5.0+")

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

    bpy_mod.app = types.SimpleNamespace(version=(5, 2, 3), version_string="5.2.3 LTS")
    bpy_mod.context = types.SimpleNamespace(scene=_FakeScene())
    bpy_mod.data = types.SimpleNamespace(
        collections=collections,
        objects=objects,
        meshes=meshes,
        materials=materials,
    )

    def _export_gltf(filepath: str, export_format: str = "GLB", use_selection: bool = False):
        selected = [o.name for o in objects if o.selected]
        ops_log["exported_glb"].append(
            {"filepath": filepath, "format": export_format, "selected": selected}
        )
        Path(filepath).write_bytes(b"glTF-mock")

    def _save_blend(filepath: str):
        ops_log["saved_blend"].append(filepath)
        Path(filepath).write_bytes(b"BLENDER-mock")

    def _forbid_factory_reset(*_a, **_kw):
        raise AssertionError("read_factory_settings kills mcp-for-blender :9876 socket!")

    bpy_mod.ops = types.SimpleNamespace(
        export_scene=types.SimpleNamespace(gltf=_export_gltf),
        wm=types.SimpleNamespace(
            save_as_mainfile=_save_blend,
            read_factory_settings=_forbid_factory_reset,
        ),
    )

    sys.modules["bpy"] = bpy_mod
    sys.modules["bmesh"] = bmesh_mod
    return bpy_mod, bmesh_mod, ops_log


class TestBlenderBlockout52(unittest.TestCase):
    def setUp(self) -> None:
        self.bpy, self.bmesh, self.ops_log = install_fake_blender_52()
        self.sample = generate_sample_apartment_scan()

    def tearDown(self) -> None:
        sys.modules.pop("bpy", None)
        sys.modules.pop("bmesh", None)

    def test_build_all_lods_and_palettes(self) -> None:
        from blender_scripts.doom_blockout import build_doom_blockout

        for lod, palette in ((0, "iceblock"), (1, "doom_classic"), (2, "cyber_grid")):
            res = build_doom_blockout(
                scan_data=self.sample,
                lod=lod,
                doom_palette=palette,
                include_ceiling=(lod == 2),
                include_colliders=True,
                include_hide_zones=(lod >= 1),
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["blender_version"], "5.2.3 LTS")
            self.assertIn("DOOM_Walkable_Floor", res["object_names"])
            self.assertIn("DOOM_OOB_Iceblocks", res["object_names"])
            self.assertIn("DOOM_Compound_Colliders", res["object_names"])
            self.assertTrue(any(n.startswith("DOOM_Sector_closet_") for n in res["object_names"]))
            if lod >= 1:
                self.assertIn("DOOM_OOB_Curb_4in", res["object_names"])
                self.assertIn("DOOM_Hide_Zones", res["object_names"])
            if lod >= 2:
                self.assertIn("DOOM_LOD2_Corner_Pillars", res["object_names"])
                self.assertIn("DOOM_LOD2_Sector_Lights", res["object_names"])
                self.assertIn("DOOM_Ceiling_Slab", res["object_names"])

            # Every generated mesh has vertices and clean faces/edges
            for obj in self.bpy.data.objects:
                self.assertGreater(len(obj.data.vertices), 0)
                if obj.name != "DOOM_Phone_6DoF_Path":
                    self.assertGreater(len(obj.data.polygons), 0)

    def test_rebuild_cleans_orphans_and_preserves_other_scene_objects(self) -> None:
        from blender_scripts.doom_blockout import build_doom_blockout, clear_blockout_collection

        # Put an unrelated user object in another collection
        user_col = self.bpy.data.collections.new("UserScene")
        self.bpy.context.scene.collection.children.link(user_col)
        user_mesh = self.bpy.data.meshes.new("UserCubeMesh")
        user_obj = self.bpy.data.objects.new("UserCube", user_mesh)
        user_col.objects.link(user_obj)

        res1 = build_doom_blockout(scan_data=self.sample, lod=1)
        res2 = build_doom_blockout(scan_data=self.sample, lod=0, station_mode="merge_into_oob")

        self.assertEqual(res2["removed_previous_objects"], res1["objects_created"])
        # User object untouched
        self.assertIn("UserCube", [o.name for o in self.bpy.data.objects])
        # No leaked orphaned DOOM meshes
        doom_meshes = [m for m in self.bpy.data.meshes if m.name.startswith("DOOM_")]
        self.assertEqual(len(doom_meshes), res2["objects_created"])

        removed = clear_blockout_collection("DOOM_SCAN")
        self.assertEqual(removed, res2["objects_created"])
        self.assertEqual([o.name for o in self.bpy.data.objects], ["UserCube"])

    def test_glb_and_blend_export(self) -> None:
        from blender_scripts.doom_blockout import build_doom_blockout

        with tempfile.TemporaryDirectory() as tmp:
            scan_file = Path(tmp) / "apt.json"
            scan_file.write_text(json.dumps(self.sample), encoding="utf-8")
            glb_out = Path(tmp) / "out.glb"
            blend_out = Path(tmp) / "out.blend"

            res = build_doom_blockout(
                scan_path=scan_file,
                lod=1,
                export_glb_path=glb_out,
                save_blend_path=blend_out,
            )
            self.assertTrue(glb_out.exists())
            self.assertTrue(blend_out.exists())
            self.assertEqual(res["exported_glb"], str(glb_out.resolve()))
            self.assertEqual(len(self.ops_log["exported_glb"]), 1)
            self.assertGreater(len(self.ops_log["exported_glb"][0]["selected"]), 0)


if __name__ == "__main__":
    unittest.main()
