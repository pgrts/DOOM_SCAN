"""End-to-end test suite for DOOM_SCAN v2:
- Native capture bundle I/O, 16-bit depth unprojection & PLY export
- 3D ray-carved SOLID/EMPTY/UNKNOWN voxel occupancy & 11-12cm under-chair gremlin clearances
- Spatial-temporal generate_anchors(), accidental-ruler MAP scale, & 4-DoF Kabsch relocalization
- Blender 5.2 mock builder, single-cluster hot-replace, privacy-safe multiplayer export
- Stdio MCP server + Teacher trajectory logging
- PC receiver HTTP bundle upload, session inspect, keyframe serving & Blender push
"""

from __future__ import annotations

import contextlib
from http.server import ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from twin_mcp.bridge import ping_blender, push_scene, replace_cluster
from twin_mcp.mcp_server import DoomMcpV2Server
from twin_mcp.twin_builder import compile_archetype_parts, export_multiplayer_twin
from reconstruct.anchors import generate_anchors, relocalize_session_4dof, solve_map_scale
from reconstruct.bundle import create_synthetic_chair_bundle, load_capture_bundle, unproject_bundle_depth_points
from reconstruct.pipeline import run_reconstruction
from reconstruct.voxels import OCC_EMPTY, OCC_SOLID, build_voxel_occupancy
from viewer.server import ReceiverState, make_handler

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Lightweight Blender 5.2 Strict Mock (forbids removed 5.0 APIs)
# ---------------------------------------------------------------------------


class _Vec:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)


class _Vert:
    def __init__(self, co):
        self.co = _Vec(*co)


class _Loop:
    def __init__(self, vert):
        self.vert = vert
        self._uvs = {}

    def __getitem__(self, layer):
        if layer not in self._uvs:
            self._uvs[layer] = types.SimpleNamespace(uv=(0.0, 0.0))
        return self._uvs[layer]


class _Face:
    def __init__(self, verts):
        self.verts = list(verts)
        self.loops = [_Loop(v) for v in self.verts]
        self.normal = _Vec(0.0, 0.0, 1.0)


class _BMesh:
    def __init__(self):
        self._verts = []
        self._faces = []
        self.verts = types.SimpleNamespace(new=lambda co: self._add_v(co))
        self.faces = self._faces
        self.loops = types.SimpleNamespace(layers=types.SimpleNamespace(uv=types.SimpleNamespace(verify=lambda: "UVMap")))

    def _add_v(self, co):
        v = _Vert(co)
        self._verts.append(v)
        return v

    def to_mesh(self, mesh):
        mesh.vert_count = len(self._verts)
        mesh.face_count = len(self._faces)

    def free(self):
        return None


class _FaceList(list):
    def new(self, verts):
        f = _Face(verts)
        self.append(f)
        return f


def _make_bmesh():
    bm = _BMesh()
    bm.faces = _FaceList()
    bm._faces = bm.faces
    return bm


class _Obj(dict):
    def __init__(self, name, data):
        super().__init__()
        self.name = name
        self.data = data
        self.hide_viewport = False
        self.hide_render = False
        self.selected = False

    def select_set(self, val):
        self.selected = bool(val)


class _Col:
    def __init__(self, name):
        self.name = name
        self._objs = []
        self.objects = types.SimpleNamespace(
            link=lambda o: self._objs.append(o) if o not in self._objs else None,
            __iter__=lambda: iter(self._objs),
        )

    def __iter__(self):
        return iter(self._objs)


class _ObjStore(list):
    def get(self, name):
        return next((o for o in self if o.name == name), None)

    def new(self, name, data):
        o = _Obj(name, data)
        self.append(o)
        return o

    def remove(self, obj, do_unlink=True):
        if obj in self:
            super().remove(obj)


class _ColStore(list):
    def get(self, name):
        return next((c for c in self if c.name == name), None)

    def new(self, name):
        c = _Col(name)
        self.append(c)
        return c

    def remove(self, col):
        if col in self:
            super().remove(col)


class _MatStore(list):
    def get(self, name):
        return next((m for m in self if m.name == name), None)

    def new(self, name):
        bsdf = types.SimpleNamespace(
            inputs={
                "Base Color": types.SimpleNamespace(default_value=(1, 1, 1, 1)),
                "Roughness": types.SimpleNamespace(default_value=0.5),
            }
        )
        m = types.SimpleNamespace(
            name=name,
            node_tree=types.SimpleNamespace(nodes={"Principled BSDF": bsdf}),
            diffuse_color=(1, 1, 1, 1),
        )
        self.append(m)
        return m


class _MeshStore(list):
    def new(self, name):
        m = types.SimpleNamespace(name=name, materials=[], vert_count=0, face_count=0)
        self.append(m)
        return m


def install_fake_blender_52():
    root_children = []
    scene_col = types.SimpleNamespace(children=types.SimpleNamespace(link=lambda c: root_children.append(c)))
    objs = _ObjStore()
    objs.new("Cube", types.SimpleNamespace(name="Cube"))
    cols = _ColStore()
    mats = _MatStore()
    meshes = _MeshStore()

    # Patch _Col.objects to be iterable directly
    class _LinkedList(list):
        def link(self, o):
            if o not in self:
                self.append(o)

    def _new_col(name):
        c = types.SimpleNamespace(name=name, objects=_LinkedList())
        cols.append(c)
        return c

    cols.new = _new_col

    def _export_gltf(filepath, export_format="GLB", use_selection=True):
        Path(filepath).write_bytes(b"glTF\x02\x00\x00\x00")

    def _save_blend(filepath):
        Path(filepath).write_bytes(b"BLENDER-v502")

    bpy = types.SimpleNamespace(
        app=types.SimpleNamespace(version=(5, 2, 0), version_string="5.2.0 LTS"),
        context=types.SimpleNamespace(scene=types.SimpleNamespace(name="Scene", collection=scene_col)),
        data=types.SimpleNamespace(objects=objs, collections=cols, materials=mats, meshes=meshes),
        ops=types.SimpleNamespace(
            export_scene=types.SimpleNamespace(gltf=_export_gltf),
            wm=types.SimpleNamespace(save_as_mainfile=_save_blend),
        ),
    )
    bmesh = types.SimpleNamespace(new=_make_bmesh)
    sys.modules["bpy"] = bpy
    sys.modules["bmesh"] = bmesh
    return bpy, bmesh


class _MockBlenderServer:
    def __init__(self, append_nul: bool = False) -> None:
        self.append_nul = append_nul
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.listen(8)
        self._stop = threading.Event()
        self.bpy, self.bmesh = install_fake_blender_52()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        self.sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                data = conn.recv(65536)
                if not data:
                    continue
                req = json.loads(data.decode("utf-8"))
                buf = io.StringIO()
                try:
                    with patch("importlib.reload", side_effect=lambda m: m), contextlib.redirect_stdout(buf):
                        exec(req["params"]["code"], {"bpy": self.bpy, "bmesh": self.bmesh})  # noqa: S102
                    resp = {"status": "success", "result": {"result": buf.getvalue()}}
                except Exception as exc:
                    resp = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
                raw = json.dumps(resp).encode("utf-8") + (b"\x00" if self.append_nul else b"")
                conn.sendall(raw)

    def close(self) -> None:
        self._stop.set()
        self.sock.close()
        self._thread.join(timeout=2.0)
        sys.modules.pop("bpy", None)
        sys.modules.pop("bmesh", None)


class TestReconstructAndAnchorsV2(unittest.TestCase):
    def test_synthetic_chair_bundle_3d_voxel_crawlspace_and_gold_anchors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle_p = create_synthetic_chair_bundle(Path(tmp) / "chair.zip", num_keyframes=10)
            res = run_reconstruction(bundle_p, Path(tmp) / "out", voxel_size_m=0.04)
            brief = res["teacher_brief"]

            self.assertEqual(brief["bundle"]["keyframe_count"], 10)
            self.assertGreater(brief["point_count"], 500)
            self.assertTrue(Path(res["ply_path"]).exists())
            self.assertTrue(Path(res["package_zip"]).exists())

            # True 3D ray-carved clearance detects the open 0.42m space UNDER the chair seat!
            gc = brief["gremlin_clearances"]
            self.assertGreater(gc["gremlin_under_furniture_passable_m2"], 0.05)
            self.assertGreaterEqual(gc["max_measured_under_clearance_m"], 0.36)

            # Spatial-temporal generate_anchors() promotes static wall/doorframe anchors to gold
            # and passes the < 2cm downstream 4-DoF relocalization gate!
            anc = brief["anchors"]
            self.assertGreaterEqual(anc["gold_count"], 2)
            self.assertTrue(anc["downstream_relocalization_check"]["passed_2cm_gate"])
            self.assertLess(anc["downstream_relocalization_check"]["rmse_m"], 0.02)
            # Auto doorframe accidental ruler detects 0.813m doorframe pair
            self.assertEqual(anc["accidental_ruler_scale"]["rulers_used"], 1)
            self.assertAlmostEqual(anc["accidental_ruler_scale"]["scale"], 1.0, delta=0.02)

    def test_accidental_ruler_map_scale_and_outlier_rejection(self) -> None:
        res = solve_map_scale(
            [
                {"semantic_class": "outlet_switch_plate", "observed_raw": 0.120},  # true 0.114 -> 0.95x
                {"semantic_class": "soda_can", "observed_raw": 0.1284},            # true 0.122 -> 0.95x
                {"semantic_class": "interior_doorframe_width", "observed_raw": 0.856},  # 0.95x
                {"semantic_class": "chair_seat", "observed_raw": 1.80},            # wild outlier!
            ]
        )
        self.assertAlmostEqual(res["scale"], 0.95, delta=0.015)
        self.assertFalse(res["needs_ruler_nbv"])

    def test_relocalize_session_4dof_exact_recovery(self) -> None:
        map_pts = [(-0.8, 2.5, 1.2), (0.013, 2.5, 1.2), (0.95, 2.5, 0.45)]
        yaw = math.radians(52.0)
        c, s = math.cos(-yaw), math.sin(-yaw)
        tx, ty, tz = 1.4, -0.9, 0.15
        live_pts = [(c * (x - tx) - s * (y - ty), s * (x - tx) + c * (y - ty), z - tz) for x, y, z in map_pts]
        sol = relocalize_session_4dof(live_pts, map_pts)
        self.assertTrue(sol["locked_within_2cm"])
        self.assertAlmostEqual(sol["yaw_deg"], 52.0, places=2)
        self.assertAlmostEqual(sol["dx"], tx, places=3)
        self.assertAlmostEqual(sol["dy"], ty, places=3)
        self.assertAlmostEqual(sol["dz"], tz, places=3)

    def test_phone_3d_free_space_carving_preserves_furniture_below(self) -> None:
        # Tabletop surface at z=0.75m, phone peers directly over it at z=1.10m.
        # Strict 3D phone free-space carving must mark z=1.10m EMPTY without
        # erasing the SOLID tabletop underneath at z=0.75m.
        cam = (0.0, 0.2, 1.3)
        table_pts = [
            (x, y, 0.75)
            for x in (-0.08, -0.04, 0.0, 0.04, 0.08)
            for y in (0.92, 0.96, 1.00, 1.04, 1.08)
        ]
        # Also drop a noisy ghost hit right at the phone's 3D pose (0, 1.0, 1.10) to prove phone carving clears it!
        rays = [(cam, p) for p in (table_pts * 2)] + [(cam, (0.0, 1.0, 1.10))] * 2
        grid = build_voxel_occupancy(
            rays,
            voxel_size_m=0.04,
            min_solid_hits=2,
            phone_free_positions=[(0.0, 1.0, 1.10)],
            phone_clear_radius_m=0.12,
        )
        key_phone = grid.world_to_key(0.0, 1.0, 1.10)
        key_table = grid.world_to_key(0.0, 1.0, 0.75)
        self.assertEqual(grid.voxels.get(key_phone), OCC_EMPTY)
        self.assertEqual(grid.voxels.get(key_table), OCC_SOLID)

    def test_zero_tap_auto_anchoring_and_spatial_sculpt(self) -> None:
        from twin_mcp.spatial_agent import run_spatial_sculpt

        with tempfile.TemporaryDirectory() as tmp:
            bundle_p = create_synthetic_chair_bundle(Path(tmp) / "chair.zip", num_keyframes=8)
            bundle = load_capture_bundle(bundle_p)
            # Strip ALL manual anchors to prove zero-tap auto-anchoring still produces >=2 gold anchors
            bundle.anchors_raw["anchors"] = []
            for kf in bundle.keyframes:
                kf.active_anchors = []
            pts, _ = unproject_bundle_depth_points(bundle, stride=2)
            auto_anc = generate_anchors(bundle, points_3d=pts)
            self.assertGreaterEqual(auto_anc["gold_count"], 2)
            self.assertTrue(auto_anc["downstream_relocalization_check"]["passed_2cm_gate"])
            self.assertTrue(all(a["source"].startswith("auto_") for a in auto_anc["anchors"]))

            # Run Pass-1 spatial + accidental-ruler auto-sculptor on the synthetic open-leg chair bundle
            sculpted = run_spatial_sculpt(bundle_p, workspace_dir=Path(tmp) / "ws", push_blender=False)
            self.assertTrue(sculpted["ok"])
            self.assertGreaterEqual(sculpted["walls_count"], 1)
            self.assertGreaterEqual(sculpted["clusters_count"], 1)
            # Chair should be detected as passable slab_with_legs with open clearance underneath!
            archetypes = [c["archetype"] for c in sculpted["scene_spec"]["clusters"]]
            self.assertIn("slab_with_legs", archetypes)
            self.assertGreaterEqual(sculpted["accidental_ruler_scale"]["rulers_used"], 1)

    def test_spatiallm_bridge_hybrid_clearances_doors_and_rulers(self) -> None:
        from twin_mcp.spatiallm_bridge import import_spatiallm_layout

        sample_layout = "\n".join(
            [
                "wall_0=Wall(-1.80, 2.60, 0.0, 1.80, 2.60, 0.0, 2.45, 0.10)",
                "door_0=Door(wall_0, -0.40, 2.60, 1.02, 0.82, 2.04)",
                "window_0=Window(wall_0, 0.90, 2.60, 1.35, 1.10, 1.20)",
                "bbox_0=Bbox(chair, 0.0, 1.20, 0.46, 0.0, 0.56, 0.56, 0.92)",
                "bbox_1=Bbox(desk, -1.0, 1.80, 0.37, 0.0, 1.20, 0.60, 0.74)",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            bundle_p = create_synthetic_chair_bundle(Path(tmp) / "chair.zip", num_keyframes=8)
            res = import_spatiallm_layout(
                sample_layout,
                workspace_dir=Path(tmp) / "ws",
                bundle_path=bundle_p,
                push_blender=False,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["walls_count"], 1)
            self.assertEqual(res["doors_count"], 1)
            self.assertEqual(res["windows_count"], 1)
            # 2 doorframe gold anchors + 1 window gold anchor
            self.assertGreaterEqual(res["gold_anchors"], 3)
            # Door width + height + desk height registered as accidental rulers
            self.assertGreaterEqual(res["accidental_ruler_scale"]["rulers_used"], 2)
            # Chair Bbox fused with 3D ray-carved bundle voxels -> upgraded to slab_with_legs!
            chair = next(c for c in res["scene_spec"]["clusters"] if c["label"] == "chair")
            self.assertEqual(chair["archetype"], "slab_with_legs")
            self.assertGreaterEqual(chair["seat_height_m"], 0.32)

    def test_visual_anchor_blank_wall_rejection_and_two_session_matching(self) -> None:
        import zipfile
        from PIL import Image, ImageDraw
        from reconstruct.anchors import match_sessions_by_anchors

        with tempfile.TemporaryDirectory() as tmp:
            base_zip = create_synthetic_chair_bundle(Path(tmp) / "base.zip", num_keyframes=8)
            bundle = load_capture_bundle(base_zip)
            # Repackage with real 320x240 RGB images: high-contrast sharp visual features at
            # anchor_01 & anchor_02 (doorframe corners), and a flat smooth blank wall at anchor_03!
            rich_zip = Path(tmp) / "rich.zip"
            with zipfile.ZipFile(base_zip, "r") as zin, zipfile.ZipFile(rich_zip, "w") as zout:
                for item in zin.infolist():
                    if item.filename.startswith("frames/"):
                        continue
                    zout.writestr(item, zin.read(item.filename))

                anc_pts = {
                    a["anchor_id"]: (float(a["tx"]), float(a["ty"]), float(a["tz"]))
                    for a in bundle.anchors_raw["anchors"]
                }
                for kf in bundle.keyframes:
                    w, h = 320, 240
                    im = Image.new("RGB", (w, h), (225, 222, 215))  # smooth beige drywall
                    draw = ImageDraw.Draw(im)
                    iw = float(kf.intrinsics["width"])
                    ih = float(kf.intrinsics["height"])
                    # Draw distinct high-contrast 2D patterns around anchor_01 & anchor_02 ONLY
                    for aid, pattern in (("anchor_01", "checker"), ("anchor_02", "frame")):
                        pr = kf.project_arcore_point(anc_pts[aid])
                        if pr is None:
                            continue
                        px = int(round(pr[0] * (w / iw)))
                        py = int(round(pr[1] * (h / ih)))
                        if pattern == "checker":
                            for dy in range(-28, 28, 14):
                                for dx in range(-28, 28, 14):
                                    col = (20, 20, 25) if ((dx // 14 + dy // 14) % 2 == 0) else (245, 245, 245)
                                    draw.rectangle((px + dx, py + dy, px + dx + 13, py + dy + 13), fill=col)
                        else:
                            draw.rectangle((px - 30, py - 30, px + 30, py + 30), fill=(30, 60, 140), outline=(255, 230, 50), width=5)
                            draw.line((px - 30, py - 30, px + 30, py + 30), fill=(255, 255, 255), width=4)
                            draw.line((px - 30, py + 30, px + 30, py - 30), fill=(255, 255, 255), width=4)
                    # Leave anchor_03 on the pure blank beige wall!
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=92)
                    zout.writestr(kf.rgb_file, buf.getvalue())

            out_dir = Path(tmp) / "out_rich"
            res = run_reconstruction(rich_zip, out_dir, voxel_size_m=0.04)
            anc_doc = json.loads((out_dir / "anchors.json").read_text(encoding="utf-8"))
            by_id = {a["anchor_id"]: a for a in anc_doc["anchors"]}

            # Sharp landmarks -> GOLD + saved 96x96 crop + 32-dim fingerprint
            self.assertEqual(by_id["anchor_01"]["tier"], "gold")
            self.assertEqual(by_id["anchor_02"]["tier"], "gold")
            self.assertTrue(by_id["anchor_01"]["metrics"]["visual_evaluated"])
            self.assertFalse(by_id["anchor_01"]["metrics"]["is_blank_wall"])
            self.assertTrue((out_dir / by_id["anchor_01"]["crop_file"]).exists())
            self.assertEqual(len(by_id["anchor_01"]["visual_fingerprint"]), 32)

            # Blank beige wall -> REJECTED!
            self.assertTrue(by_id["anchor_03"]["metrics"]["is_blank_wall"])
            self.assertEqual(by_id["anchor_03"]["tier"], "reject")

            # Simulate Walk B rotated by +41 deg & shifted by (1.5, -0.7, 0.12) and match visually!
            yaw = math.radians(41.0)
            c, s = math.cos(-yaw), math.sin(-yaw)
            tx, ty, tz = 1.5, -0.7, 0.12
            live_doc = {"anchors": []}
            for idx, a in enumerate([by_id["anchor_02"], by_id["anchor_01"]]):  # swapped order!
                x, y, z = a["xyz_blender"]
                lx = c * (x - tx) - s * (y - ty)
                ly = s * (x - tx) + c * (y - ty)
                lz = z - tz
                live_doc["anchors"].append(
                    {
                        "anchor_id": f"walkB_{idx + 1}",
                        "tier": "gold",
                        "xyz_blender": [lx, ly, lz],
                        "visual_fingerprint": list(a["visual_fingerprint"]),
                    }
                )
            matched = match_sessions_by_anchors(anc_doc, live_doc)
            self.assertTrue(matched["ok"])
            self.assertEqual(matched["inlier_count"], 2)
            self.assertTrue(matched["relocalization"]["locked_within_2cm"])
            self.assertAlmostEqual(matched["relocalization"]["yaw_deg"], 41.0, delta=0.5)
            self.assertAlmostEqual(matched["relocalization"]["dx"], tx, delta=0.02)


class TestBlenderMcpAndViewerV2(unittest.TestCase):
    def test_mcp_workflow_blender_push_hot_replace_and_privacy_export(self) -> None:
        mock_bl = _MockBlenderServer(append_nul=True)
        # Simulate Blender 5.2's single-file `blender_mcp.py` addon already loaded in sys.modules
        fake_addon = types.ModuleType("blender_mcp")
        prev_mod = sys.modules.get("blender_mcp")
        sys.modules["blender_mcp"] = fake_addon
        with tempfile.TemporaryDirectory() as tmp:
            bundle_p = create_synthetic_chair_bundle(Path(tmp) / "chair.zip", num_keyframes=6)
            mcp = DoomMcpV2Server(workspace_dir=Path(tmp) / "ws", blender_port=mock_bl.port)
            try:
                info = mcp.call_tool("ping_blender", {})
                self.assertEqual(info["blender_version"], "5.2.0 LTS")

                insp = mcp.call_tool("inspect_bundle", {"bundle_path": str(bundle_p)})
                self.assertTrue(insp["ok"])
                self.assertGreaterEqual(insp["teacher_brief"]["anchors"]["gold_count"], 2)

                mcp.call_tool("upsert_wall", {"cluster_id": "wall_back", "x": 0.0, "y": 2.6, "size_x": 3.6, "size_y": 0.1})
                cl = mcp.call_tool(
                    "upsert_cluster",
                    {
                        "cluster_id": "chair_01",
                        "archetype": "slab_with_legs",
                        "x": 0.0,
                        "y": 1.2,
                        "size_x": 0.56,
                        "size_y": 0.56,
                        "z_max": 0.92,
                        "seat_height_m": 0.42,
                        "confidence": 0.93,
                    },
                )
                self.assertTrue(cl["gremlin_passable"])
                self.assertAlmostEqual(cl["clearance_below_m"], 0.42, places=3)

                glb_out = Path(tmp) / "twin.glb"
                built = mcp.call_tool("build_in_blender", {"export_glb_path": str(glb_out)})
                self.assertTrue(built["ok"])
                self.assertIn("TWIN_Floor", built["object_names"])
                self.assertIn("TWIN_Walls", built["object_names"])
                self.assertIn("TWIN_Cluster_chair_01", built["object_names"])
                self.assertIn("TWIN_Anchors", built["object_names"])
                self.assertTrue(glb_out.exists())

                # Hot-replace single cluster via carve_under
                carved = mcp.call_tool(
                    "carve_under", {"cluster_id": "chair_01", "clearance_z_m": 0.16, "push_to_blender": True}
                )
                self.assertEqual(carved["archetype"], "under_clearance_cut")
                self.assertTrue(carved["blender"]["ok"])

                # Privacy-safe multiplayer export (zero camera frames)
                mp = mcp.call_tool("export_multiplayer_twin", {})
                self.assertTrue(mp["privacy_safe"])
                self.assertFalse(mp["includes_imagery"])
                raw_mp = json.dumps(mp).lower()
                for forbidden in ("jpeg", "image_base64", "rgb_frame", "camera_frame"):
                    self.assertNotIn(forbidden, raw_mp)

                # Verify teacher trajectories logged
                traj_lines = mcp.trajectory_path.read_text(encoding="utf-8").splitlines()
                self.assertGreaterEqual(len(traj_lines), 3)
            finally:
                if prev_mod is None:
                    sys.modules.pop("blender_mcp", None)
                else:
                    sys.modules["blender_mcp"] = prev_mod
                mock_bl.close()

    def test_viewer_http_bundle_upload_side_by_side_and_blender_push(self) -> None:
        mock_bl = _MockBlenderServer(append_nul=False)
        with tempfile.TemporaryDirectory() as tmp:
            bundle_p = create_synthetic_chair_bundle(Path(tmp) / "phone_scan.zip", num_keyframes=6)
            state = ReceiverState(captures_dir=Path(tmp) / "captures", blender_port=mock_bl.port)
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                with urlopen(f"{base}/", timeout=5) as r:
                    html = r.read().decode("utf-8")
                    self.assertIn("SIDE-BY-SIDE CAPTURE", html)

                # Simulate Android CaptureBundleWriter.uploadZip() POST
                req = Request(
                    f"{base}/api/bundle/upload?session_id=pixel8a_test",
                    data=bundle_p.read_bytes(),
                    headers={"Content-Type": "application/zip"},
                    method="POST",
                )
                with urlopen(req, timeout=15) as r:
                    up = json.loads(r.read().decode("utf-8"))
                self.assertTrue(up["ok"])
                self.assertEqual(up["session_id"], "pixel8a_test")

                # Fetch session payload + keyframe JPEG
                with urlopen(f"{base}/api/session/pixel8a_test", timeout=10) as r:
                    sess = json.loads(r.read().decode("utf-8"))
                self.assertGreater(len(sess["points"]), 100)
                self.assertEqual(len(sess["keyframes"]), 6)

                with urlopen(f"{base}{sess['keyframes'][0]['rgb_url']}", timeout=5) as r:
                    jpg = r.read()
                    self.assertTrue(jpg.startswith(b"\xff\xd8"))

                # Demo endpoint + Blender push
                with urlopen(Request(f"{base}/api/demo", data=b"{}", method="POST"), timeout=15) as r:
                    demo = json.loads(r.read().decode("utf-8"))
                self.assertTrue(demo["ok"])

                # Inject one low-confidence noisy iceblock into active spec and verify /api/twin/live filters it out
                spec_data = state.mcp.load_spec()
                spec_data["clusters"].append(
                    {
                        "cluster_id": "noisy_blob_01",
                        "label": "noise",
                        "archetype": "box_solid",
                        "x": 1.0,
                        "y": 1.0,
                        "size_x": 0.4,
                        "size_y": 0.4,
                        "z_min": 0.0,
                        "z_max": 0.5,
                        "confidence": 0.42,
                    }
                )
                state.mcp.save_spec(spec_data)

                with urlopen(f"{base}/api/twin/live?min_confidence=0.80", timeout=5) as r:
                    live = json.loads(r.read().decode("utf-8"))
                self.assertTrue(live["ok"])
                live_ids = {b["cluster_id"] for b in live["boxes"]}
                self.assertIn("chair_01", live_ids)
                self.assertIn("wall_back", live_ids)
                self.assertNotIn("noisy_blob_01", live_ids)
                self.assertGreaterEqual(len(live["gold_anchors"]), 2)

                with urlopen(Request(f"{base}/api/blender/push", data=b"{}", method="POST"), timeout=15) as r:
                    pushed = json.loads(r.read().decode("utf-8"))
                self.assertTrue(pushed["ok"])
                self.assertIn("TWIN_Cluster_chair_01", pushed["result"]["object_names"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                mock_bl.close()

    def test_mcp_stdio_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.Popen(
                [sys.executable, "-m", "twin_mcp.mcp_server", "--workspace", tmp],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(REPO_ROOT),
            )
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}) + "\n")
                proc.stdin.flush()
                reply = json.loads(proc.stdout.readline())
                names = {t["name"] for t in reply["result"]["tools"]}
                self.assertIn("inspect_bundle", names)
                self.assertIn("generate_anchors", names)
                self.assertIn("upsert_cluster", names)
                self.assertIn("build_in_blender", names)
            finally:
                proc.stdin.close()
                proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
                proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
