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

from blender_mcp.bridge import ping_blender, push_scene, replace_cluster
from blender_mcp.mcp_server import DoomMcpV2Server
from blender_mcp.twin_builder import compile_archetype_parts, export_multiplayer_twin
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


class TestBlenderMcpAndViewerV2(unittest.TestCase):
    def test_mcp_workflow_blender_push_hot_replace_and_privacy_export(self) -> None:
        mock_bl = _MockBlenderServer(append_nul=True)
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
                [sys.executable, "-m", "blender_mcp.mcp_server", "--workspace", tmp],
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
