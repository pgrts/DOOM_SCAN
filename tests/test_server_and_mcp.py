"""End-to-end integration tests for server.py, blender_bridge.py, and doom_mcp_server.py.

Starts:
  1. A real local TCP mock of ahujasid/mcp-for-blender (:port) that executes Python
     against the strict Blender 5.2 mock and tests both plain-JSON and NUL-terminated framing.
  2. A real ThreadingHTTPServer from server.py testing WebXR /api/scan, legacy /scan,
     /api/preview, /api/load-sample, and /api/push-blender.
  3. A real subprocess running doom_mcp_server.py over stdio JSON-RPC 2.0.
"""

from __future__ import annotations

import contextlib
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

from blender_bridge import ping_blender, push_doom_blockout
from doom_core import BlockoutParams
from server import ScanServerState, make_handler
from tests.test_blender_blockout_mock import install_fake_blender_52

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MockBlenderAddonServer:
    """Real TCP server mimicking ahujasid/mcp-for-blender addon inside Blender 5.2."""

    def __init__(self, append_nul: bool = False) -> None:
        self.append_nul = append_nul
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.listen(8)
        self._stop = threading.Event()
        self.bpy, _, _ = install_fake_blender_52()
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
                resp = self._dispatch(req)
                raw = json.dumps(resp).encode("utf-8")
                if self.append_nul:
                    raw += b"\x00"
                conn.sendall(raw)

    def _dispatch(self, req: dict) -> dict:
        cmd = req.get("type")
        params = req.get("params") or {}
        if cmd == "execute_code":
            buf = io.StringIO()
            try:
                ns = {"bpy": self.bpy}
                with contextlib.redirect_stdout(buf):
                    exec(params["code"], ns)  # noqa: S102 (test mock)
                return {"status": "success", "result": {"executed": True, "result": buf.getvalue()}}
            except Exception as exc:
                return {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        return {"status": "error", "message": f"Unknown command: {cmd}"}

    def close(self) -> None:
        self._stop.set()
        self.sock.close()
        self._thread.join(timeout=2.0)


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    with urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class TestServerBridgeAndMcp(unittest.TestCase):
    def test_bridge_handles_plain_and_nul_terminated_responses(self) -> None:
        for append_nul in (False, True):
            mock_blender = _MockBlenderAddonServer(append_nul=append_nul)
            try:
                info = ping_blender("127.0.0.1", mock_blender.port)
                self.assertEqual(info["blender_version"], "5.2.3 LTS")
                self.assertEqual(info["scene"], "Scene")
            finally:
                mock_blender.close()

    def test_http_server_and_live_blender_push(self) -> None:
        mock_blender = _MockBlenderAddonServer(append_nul=False)
        with tempfile.TemporaryDirectory() as tmp:
            scan_path = Path(tmp) / "apartment_scan.json"
            state = ScanServerState(
                scan_path=scan_path,
                lan_url="http://127.0.0.1:8000",
                live_blender=False,
                blender_host="127.0.0.1",
                blender_port=mock_blender.port,
            )
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. Serve scanner HTML & preview HTML
                with urlopen(f"{base}/", timeout=5) as r:
                    html = r.read().decode("utf-8")
                    self.assertEqual(r.status, 200)
                    self.assertIn("DOOM_SCAN", html)
                    self.assertIn("beforexrselect", html)

                with urlopen(f"{base}/preview", timeout=5) as r:
                    html = r.read().decode("utf-8")
                    self.assertEqual(r.status, 200)
                    self.assertIn("DOOM_SCAN // STUDIO", html)
                    self.assertIn("Grapple", html)

                # 2. Delta upload /api/scan/delta returns compact AR wireframe feedback
                status, delta_body = _http_json(
                    f"{base}/api/scan/delta",
                    method="POST",
                    payload={
                        "reset": True,
                        "floor_y": -1.2,
                        "walkable_append": [
                            {"x": 0.0, "z": 0.0, "r": 0.34, "source": "phone"},
                            {"x": 0.0, "z": -0.6, "r": 0.34, "source": "phone"},
                        ],
                    },
                )
                self.assertEqual(status, 200)
                self.assertTrue(delta_body["ok"])
                self.assertGreater(len(delta_body["ar"]["walls"]), 0)

                # 2b. Legacy /scan POST still works identically
                status, body = _http_json(
                    f"{base}/scan",
                    method="POST",
                    payload={
                        "floor_y": -1.2,
                        "walkable": [[0.0, 0.0], [0.0, -0.5], [0.5, -0.5]],
                        "stations": [{"id": "s1", "class": "chair", "center": [0.9, -0.5]}],
                    },
                )
                self.assertEqual(status, 200)
                self.assertTrue(body["ok"])
                self.assertTrue(scan_path.exists())

                # 3. Load sample apartment + fetch solved preview + /api/colliders
                status, _ = _http_json(f"{base}/api/load-sample", method="POST", payload={})
                self.assertEqual(status, 200)

                status, prev = _http_json(f"{base}/api/preview?cell_size=0.25&lod=1")
                self.assertEqual(status, 200)
                self.assertGreater(prev["preview"]["stats"]["oob_iceblocks"], 0)
                self.assertGreater(prev["preview"]["stats"]["compound_colliders"], 20)

                status, col_resp = _http_json(f"{base}/api/colliders?lod=1")
                self.assertEqual(status, 200)
                self.assertTrue(col_resp["ok"])
                self.assertGreater(len(col_resp["hide_pockets"]), 0)

                # 4. Push parameterized blockout to Blender via /api/push-blender
                status, push = _http_json(
                    f"{base}/api/push-blender",
                    method="POST",
                    payload={"lod": 2, "cell_size": 0.25, "doom_palette": "iceblock", "include_hide_zones": True},
                )
                self.assertEqual(status, 200)
                self.assertTrue(push["ok"])
                self.assertEqual(push["result"]["blender_version"], "5.2.3 LTS")
                self.assertIn("DOOM_OOB_Iceblocks", push["result"]["object_names"])
                self.assertIn("DOOM_Compound_Colliders", push["result"]["object_names"])
                self.assertIn("DOOM_Hide_Zones", push["result"]["object_names"])
                self.assertIn("DOOM_LOD2_Corner_Pillars", push["result"]["object_names"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                mock_blender.close()

    def test_mcp_stdio_server_end_to_end(self) -> None:
        mock_blender = _MockBlenderAddonServer(append_nul=True)
        with tempfile.TemporaryDirectory() as tmp:
            scan_path = Path(tmp) / "apartment_scan.json"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(REPO_ROOT / "doom_mcp_server.py"),
                    "--blender-host",
                    "127.0.0.1",
                    "--blender-port",
                    str(mock_blender.port),
                    "--scan-file",
                    str(scan_path),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(REPO_ROOT),
            )
            assert proc.stdin is not None and proc.stdout is not None

            def rpc(msg: dict) -> dict | None:
                proc.stdin.write(json.dumps(msg) + "\n")
                proc.stdin.flush()
                if "id" not in msg:
                    return None
                line = proc.stdout.readline()
                return json.loads(line)

            try:
                init = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
                self.assertEqual(init["result"]["serverInfo"]["name"], "doom-scan-blender-mcp")

                rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})

                tools_resp = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
                self.assertIn("build_doom_blockout", tool_names)
                self.assertIn("add_furniture_item", tool_names)
                self.assertIn("add_height_sector", tool_names)
                self.assertIn("get_physics_colliders", tool_names)

                ping_resp = rpc({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "ping_blender", "arguments": {}},
                })
                self.assertFalse(ping_resp["result"]["isError"])
                ping_data = json.loads(ping_resp["result"]["content"][0]["text"])
                self.assertEqual(ping_data["blender_version"], "5.2.3 LTS")

                load_resp = rpc({
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "load_sample_apartment", "arguments": {"push_to_blender": True, "lod": 1}},
                })
                self.assertFalse(load_resp["result"]["isError"])
                load_data = json.loads(load_resp["result"]["content"][0]["text"])
                self.assertTrue(load_data["blender"]["ok"])
                self.assertIn("DOOM_Compound_Colliders", load_data["blender"]["object_names"])

                # Add a custom table + closet sector via MCP
                add_furn = rpc({
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "add_furniture_item",
                        "arguments": {"kind": "table", "x": 1.2, "y": 2.4, "clearance_bottom": 0.68},
                    },
                })
                self.assertFalse(add_furn["result"]["isError"])

                add_sec = rpc({
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "add_height_sector", "arguments": {"kind": "closet", "x": 0.0, "y": 1.0, "ceiling_z": 2.0}},
                })
                self.assertFalse(add_sec["result"]["isError"])

                # Query physics colliders with a live grapple raycast
                phys = rpc({
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "get_physics_colliders",
                        "arguments": {"ray_origin": [1.0, 2.2, 1.0], "ray_dir": [0.0, 1.0, 0.0]},
                    },
                })
                self.assertFalse(phys["result"]["isError"])
                phys_data = json.loads(phys["result"]["content"][0]["text"])
                self.assertIsNotNone(phys_data["raycast_hit"])

                build_resp = rpc({
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {
                        "name": "build_doom_blockout",
                        "arguments": {"lod": 0, "station_mode": "merge_into_oob", "oob_height": 2.4},
                    },
                })
                self.assertFalse(build_resp["result"]["isError"])
                build_data = json.loads(build_resp["result"]["content"][0]["text"])
                self.assertEqual(build_data["params"]["lod"], 0)
                self.assertEqual(build_data["params"]["station_mode"], "merge_into_oob")
                self.assertEqual(build_data["stats"]["stations"], 0)

                clear_resp = rpc({
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tools/call",
                    "params": {"name": "clear_doom_blockout", "arguments": {}},
                })
                self.assertFalse(clear_resp["result"]["isError"])
                clear_data = json.loads(clear_resp["result"]["content"][0]["text"])
                self.assertTrue(clear_data["cleared"])
            finally:
                proc.stdin.close()
                proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
                proc.wait(timeout=5)
                mock_blender.close()


if __name__ == "__main__":
    unittest.main()
