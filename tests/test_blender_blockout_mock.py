"""Strict Blender 5.2 LTS API contract test for clean 2.5D doom_blockout.py.

Enforces Blender 5.0-5.2 rules (forbids scene.node_tree, Mesh.use_auto_smooth,
read_factory_settings, deprecated Material.use_nodes writes) and verifies multi-height
OOB_HEIGHT meshes, default Cube hiding, border separation, and GLB export.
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


class _FakeMesh:
    def __init__(self, name: str) -> None:
        self.name = name
        self.materials: list[_FakeMaterial52] = []
        self.vertices: list[tuple[float, float, float]] = []
        self.edges: list[tuple[int, int]] = []
        self.polygons: list[tuple[int, ...]] = []
        self.face_material_indices: list[int] = []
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
        self.selected = False
        self.hide_viewport = False
        self.hidden = False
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


class _FakeBMVert:
    def __init__(self, co: tuple[float, float, float], idx: int) -> None:
        self.co = tuple(float(c) for c in co)
        self.index = idx


class _FakeBMFace:
    def __init__(self, indices: tuple[int, ...]) -> None:
        self.indices = indices
        self.material_index = 0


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
        f = _FakeBMFace(tuple(v.index for v in verts))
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
        mesh.polygons = [f.indices for f in self.faces]
        mesh.face_material_indices = [f.material_index for f in self.faces]

    def free(self) -> None:
        self.freed = True


def install_fake_blender_52() -> tuple[types.ModuleType, types.ModuleType, dict[str, object]]:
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

    # Seed Blender's default startup Cube so we verify hide_default_cube works!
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
        Path(filepath).write_bytes(b"glTF-mock")

    def _save_blend(filepath: str):
        ops_log["saved_blend"].append(filepath)
        Path(filepath).write_bytes(b"BLENDER-mock")

    def _forbid_factory_reset(*_a, **_kw):
        raise AssertionError("read_factory_settings kills :9876 socket!")

    bpy_mod.ops = types.SimpleNamespace(
        export_scene=types.SimpleNamespace(gltf=_export_gltf),
        wm=types.SimpleNamespace(save_as_mainfile=_save_blend, read_factory_settings=_forbid_factory_reset),
    )

    sys.modules["bpy"] = bpy_mod
    sys.modules["bmesh"] = bmesh_mod
    return bpy_mod, bmesh_mod, ops_log


class TestBlenderHeightmap52(unittest.TestCase):
    def setUp(self) -> None:
        self.bpy, self.bmesh, self.ops_log = install_fake_blender_52()
        self.sample = generate_sample_apartment_scan()

    def tearDown(self) -> None:
        sys.modules.pop("bpy", None)
        sys.modules.pop("bmesh", None)

    def test_build_25d_heightmap_uses_all_three_height_material_bands_and_hides_default_cube(self) -> None:
        from blender_scripts.doom_blockout import build_doom_blockout

        res = build_doom_blockout(scan_data=self.sample, cell_size=0.10, doom_palette="heightmap")
        self.assertTrue(res["ok"])
        self.assertIn("DOOM_Walkable_Floor", res["object_names"])
        self.assertIn("DOOM_OOB_Heightmap", res["object_names"])
        self.assertIn("DOOM_OOB_Border", res["object_names"])

        # Default startup Cube must be hidden cleanly
        cube = self.bpy.data.objects.get("Cube")
        self.assertTrue(cube.hidden)
        self.assertTrue(cube.hide_viewport)

        # Heightmap mesh must have faces across low (0), mid (1), and tall (2) Z bands!
        hm = self.bpy.data.objects.get("DOOM_OOB_Heightmap")
        self.assertEqual(len(hm.data.materials), 3)
        used_slots = set(hm.data.face_material_indices)
        self.assertEqual(used_slots, {0, 1, 2})

        # Verify actual Z diversity in generated vertices (not flat 2.60m!)
        zs = {round(v[2], 2) for v in hm.data.vertices if v[2] > 0.05}
        self.assertGreaterEqual(len(zs), 5)

    def test_measured_only_mode_omits_unmeasured_border(self) -> None:
        from blender_scripts.doom_blockout import build_doom_blockout

        res = build_doom_blockout(scan_data=self.sample, unmeasured_oob_mode="none")
        self.assertIn("DOOM_OOB_Heightmap", res["object_names"])
        self.assertNotIn("DOOM_OOB_Border", res["object_names"])

    def test_rebuild_and_clear_preserve_user_objects(self) -> None:
        from blender_scripts.doom_blockout import build_doom_blockout, clear_blockout_collection

        res1 = build_doom_blockout(scan_data=self.sample)
        res2 = build_doom_blockout(scan_data=self.sample, unmeasured_oob_mode="none")
        self.assertEqual(res2["removed_previous_objects"], res1["objects_created"])

        removed = clear_blockout_collection("DOOM_SCAN")
        self.assertEqual(removed, res2["objects_created"])
        self.assertEqual([o.name for o in self.bpy.data.objects], ["Cube"])

    def test_glb_export(self) -> None:
        from blender_scripts.doom_blockout import build_doom_blockout

        with tempfile.TemporaryDirectory() as tmp:
            scan_file = Path(tmp) / "apt.json"
            scan_file.write_text(json.dumps(self.sample), encoding="utf-8")
            glb_out = Path(tmp) / "room.glb"
            res = build_doom_blockout(scan_path=scan_file, export_glb_path=glb_out)
            self.assertTrue(glb_out.exists())
            self.assertEqual(res["exported_glb"], str(glb_out.resolve()))


if __name__ == "__main__":
    unittest.main()
