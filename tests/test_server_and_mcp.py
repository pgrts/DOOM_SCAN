"""End-to-end integration tests for 2.5D server.py, blender_bridge.py, and doom_mcp_server.py."""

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

from blender_bridge import ping_blender
from server import ScanServerState, make_handler
from tests.test_blender_blockout_mock import install_fake_blender_52

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MockBlenderAddonServer:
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
        if req.get("type") == "execute_code":
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    exec(req["params"]["code"], {"bpy": self.bpy})  # noqa: S102
                return {"status": "success", "result": {"executed": True, "result": buf.getvalue()}}
            except Exception as exc:
                return {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        return {"status": "error", "message": "Unknown command"}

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


class TestServerBridgeAndMcp25D(unittest.TestCase):
    def test_bridge_handles_plain_and_nul_terminated_responses(self) -> None:
        for append_nul in (False, True):
            mock_blender = _MockBlenderAddonServer(append_nul=append_nul)
            try:
                info = ping_blender("127.0.0.1", mock_blender.port)
                self.assertEqual(info["blender_version"], "5.2.3 LTS")
            finally:
                mock_blender.close()

    def test_http_depth_delta_pointcloud_and_blender_push(self) -> None:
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
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                with urlopen(f"{base}/", timeout=5) as r:
                    html = r.read().decode("utf-8")
                    self.assertIn("depth-sensing", html)
                    self.assertIn("getDepthInformation", html)

                with urlopen(f"{base}/preview", timeout=5) as r:
                    html = r.read().decode("utf-8")
                    self.assertIn("2.5D HEIGHTMAP", html)

                # Delta upload with walkable + depth samples
                status, delta = _http_json(
                    f"{base}/api/scan/delta",
                    method="POST",
                    payload={
                        "reset": True,
                        "floor_y": -1.2,
                        "walkable_append": [{"x": 0.0, "z": 0.0, "r": 0.28}],
                        "depth_append": [[0.8, -0.5, 0.85], [1.2, -0.5, 2.40]],
                    },
                )
                self.assertEqual(status, 200)
                self.assertTrue(delta["ok"])
                self.assertGreaterEqual(delta["stats"]["distinct_height_levels"], 2)
                self.assertGreater(len(delta["ar"]["walls"]), 0)

                # Offline point-cloud ingest endpoint
                status, pc = _http_json(
                    f"{base}/api/pointcloud",
                    method="POST",
                    payload={"points": [[1.5, 1.5, 0.45], [2.0, 2.0, 2.50]], "coord_system": "blender_z_up"},
                )
                self.assertEqual(status, 200)
                self.assertEqual(pc["ingested"], 2)

                # Load 2.5D sample + push to Blender 5.2
                status, _ = _http_json(f"{base}/api/load-sample", method="POST", payload={})
                self.assertEqual(status, 200)

                status, prev = _http_json(f"{base}/api/preview?cell_size=0.10&unmeasured_oob_mode=perimeter")
                self.assertEqual(status, 200)
                self.assertGreaterEqual(prev["preview"]["stats"]["distinct_height_levels"], 5)

                status, push = _http_json(
                    f"{base}/api/push-blender",
                    method="POST",
                    payload={"cell_size": 0.10, "doom_palette": "heightmap"},
                )
                self.assertEqual(status, 200)
                self.assertTrue(push["ok"])
                self.assertIn("DOOM_OOB_Heightmap", push["result"]["object_names"])
                self.assertIn("DOOM_Walkable_Floor", push["result"]["object_names"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                mock_blender.close()

    def test_mcp_stdio_25d_workflow(self) -> None:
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
                return json.loads(proc.stdout.readline())

            try:
                init = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
                self.assertEqual(init["result"]["serverInfo"]["version"], "2.0.0")
                rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})

                tools = [t["name"] for t in rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]]
                self.assertIn("solve_heightmap", tools)
                self.assertIn("ingest_point_cloud", tools)
                self.assertIn("build_doom_blockout", tools)

                load_r = rpc({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "load_sample_apartment", "arguments": {"push_to_blender": True}},
                })
                self.assertFalse(load_r["result"]["isError"])
                load_data = json.loads(load_r["result"]["content"][0]["text"])
                self.assertIn("DOOM_OOB_Heightmap", load_data["blender"]["object_names"])

                pc_r = rpc({
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "ingest_point_cloud",
                        "arguments": {
                            "points": [[1.2, 2.0, 0.75], [2.2, 2.0, 2.50]],
                            "replace": False,
                            "push_to_blender": True,
                        },
                    },
                })
                self.assertFalse(pc_r["result"]["isError"])

                clear_r = rpc({
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "clear_doom_blockout", "arguments": {}},
                })
                self.assertFalse(clear_r["result"]["isError"])
            finally:
                proc.stdin.close()
                proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
                proc.wait(timeout=5)
                mock_blender.close()


if __name__ == "__main__":
    unittest.main()
