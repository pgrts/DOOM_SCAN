"""Unit & integration tests for local Qwen -> Blender MCP agent, Kalman pose filter, and Side-by-Side AR debug."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

from doom_mcp_server import DoomMcpServer
from open_models.flywheel_logger import load_trajectory_records
from qwen_mcp_agent import (
    TemporalPoseFilter,
    build_pass_observation,
    check_local_setup,
    parse_and_validate_qwen_plan,
    run_mcp_agent_pass,
)
from server import ScanServerState, make_handler
from tests.test_agent_twin_mcp import _RichMockBlenderAddonServer

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MockOllamaServer:
    """Tiny local mock of Ollama (/api/tags and /api/chat) for deterministic tests."""

    def __init__(self, reply_content: str) -> None:
        self.reply_content = reply_content
        self.chat_requests: list[dict] = []

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/api/tags":
                    body = json.dumps(
                        {"models": [{"name": "qwen2.5:0.5b"}, {"name": "qwen2.5:3b"}]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length else b"{}"
                outer.chat_requests.append(json.loads(raw.decode("utf-8")))
                body = json.dumps(
                    {
                        "model": "qwen2.5:0.5b",
                        "message": {"role": "assistant", "content": outer.reply_content},
                        "done": True,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    with urlopen(req, timeout=15) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class TestTemporalPoseFilter(unittest.TestCase):
    def test_kalman_smoothing_yaw_wrap_and_drift_spike(self) -> None:
        kf = TemporalPoseFilter()
        s1 = kf.update({"x": 1.0, "y": 2.0, "z": 1.25, "yaw_deg": 178.0, "pitch_deg": -5.0})
        self.assertFalse(s1["drift_spike"])
        s2 = kf.update({"x": 1.02, "y": 2.01, "z": 1.25, "yaw_deg": -179.0, "pitch_deg": -5.0})
        self.assertFalse(s2["drift_spike"])
        # Wrapped cleanly across +/-180 deg instead of jumping through 0
        self.assertGreater(abs(s2["yaw_deg"]), 170.0)
        s3 = kf.update({"x": 1.03, "y": 2.02, "z": 1.25, "yaw_deg": -178.0, "pitch_deg": -5.0})
        self.assertFalse(s3["drift_spike"])
        # Sudden 1.5m ARCore tracking jump triggers drift_spike flag
        s4 = kf.update({"x": 2.55, "y": 2.02, "z": 1.25, "yaw_deg": -178.0, "pitch_deg": -5.0})
        self.assertTrue(s4["drift_spike"])
        self.assertGreaterEqual(s4["drift_spike_count"], 1)


class TestQwenMcpAgent(unittest.TestCase):
    def test_parse_fenced_and_invalid_json(self) -> None:
        obs = {
            "pass_index": 1,
            "room_metrics": {"walkable_area_m2": 12.0, "ray_error_before": 0.16},
            "anchoring": {"doorframe_origin_locked": False, "needs_ruler_nbv": True},
            "clusters": [{"cluster_id": "chair_01", "label": "chair", "size_x": 0.6, "size_y": 0.6, "z_max": 0.8}],
            "ruler_candidates": [],
            "fog_of_war_nbv": [],
        }
        fenced = (
            "Here you go:\n```json\n"
            '{"room_type":"living_room","room_confidence":0.9,"reasoning":"Chair found",'
            '"tool_calls":[{"name":"fit_compound_collider","args":{"cluster_id":"chair_01","archetype":"slab_with_legs"}},'
            '{"name":"banned_tool","args":{}}],"next_pass_cues":["Scan under chair"]}\n```'
        )
        plan, used_fb, warnings = parse_and_validate_qwen_plan(fenced, obs)
        self.assertFalse(used_fb)
        self.assertEqual(plan["room_type"], "living_room")
        self.assertEqual(len(plan["tool_calls"]), 1)
        self.assertEqual(plan["tool_calls"][0]["args"]["archetype"], "slab_with_legs")
        self.assertTrue(any("banned_tool" in w for w in warnings))

        bad_plan, used_fb2, warnings2 = parse_and_validate_qwen_plan("not valid json at all", obs)
        self.assertTrue(used_fb2)
        self.assertGreater(len(bad_plan["tool_calls"]), 0)
        self.assertGreater(len(warnings2), 0)

    def test_ollama_qwen_to_blender_mcp_and_flywheel_logging(self) -> None:
        mock_blender = _RichMockBlenderAddonServer(append_nul=True)
        qwen_json = json.dumps(
            {
                "room_type": "studio_apartment",
                "room_confidence": 0.88,
                "reasoning": "Deduced studio apartment with bed and table needing 11cm crawlspaces.",
                "tool_calls": [
                    {
                        "name": "fit_compound_collider",
                        "args": {"cluster_id": "obj_04", "archetype": "slab_with_legs", "seat_height_m": 0.42},
                    },
                    {
                        "name": "carve_under",
                        "args": {"cluster_id": "couch_01", "clearance_z_m": 0.14, "use_legs": False},
                    },
                ],
                "next_pass_cues": ["Duck down under couch_01 to clear Fog of War"],
            }
        )
        mock_ollama = _MockOllamaServer(qwen_json)
        with tempfile.TemporaryDirectory() as tmp:
            scan_path = Path(tmp) / "apartment_scan.json"
            fw_path = Path(tmp) / "flywheel_trajectories.jsonl"
            try:
                status = check_local_setup(
                    ollama_url=mock_ollama.base_url,
                    blender_host="127.0.0.1",
                    blender_port=mock_blender.port,
                )
                self.assertTrue(status["ollama"]["reachable"])
                self.assertIn("qwen2.5:0.5b", status["ollama"]["qwen_models"])
                self.assertTrue(status["blender"]["reachable"])

                mcp = DoomMcpServer(
                    blender_host="127.0.0.1",
                    blender_port=mock_blender.port,
                    default_scan_path=scan_path,
                    flywheel_path=fw_path,
                )
                mcp.call_tool("load_sample_apartment", {})
                obs = build_pass_observation(mcp, scan_path=scan_path)
                self.assertGreater(len(obs["clusters"]), 0)

                res = run_mcp_agent_pass(
                    mcp,
                    backend="ollama",
                    model="qwen2.5:0.5b",
                    base_url=mock_ollama.base_url,
                    scan_path=scan_path,
                    push_to_blender=True,
                )
                self.assertTrue(res["ok"])
                self.assertFalse(res["fallback_used"])
                self.assertEqual(res["deduction"]["room_type"], "studio_apartment")
                self.assertEqual(res["steps_succeeded"], 2)
                self.assertFalse(res["twin_summary"]["dry_run"])
                self.assertLessEqual(res["twin_summary"]["final_tris"], 4500)
                self.assertEqual(len(mock_ollama.chat_requests), 1)

                records = load_trajectory_records(fw_path)
                logged_names = {r["tool_call"]["name"] for r in records}
                self.assertIn("fit_compound_collider", logged_names)
                self.assertIn("carve_under", logged_names)
                self.assertIn("build_digital_twin", logged_names)
            finally:
                mock_ollama.close()
                mock_blender.close()


class TestDebugFrameAndAgentHttpRoutes(unittest.TestCase):
    def test_debug_frame_and_agent_pass_http_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scan_path = Path(tmp) / "apartment_scan.json"
            fw_path = Path(tmp) / "flywheel_trajectories.jsonl"
            state = ScanServerState(
                scan_path=scan_path,
                lan_url="http://127.0.0.1:8000",
                live_blender=False,
                flywheel_path=fw_path,
            )
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                _http_json(f"{base}/api/load-sample", method="POST", payload={})

                # POST /api/debug/frame with tiny fake JPEG keyframe + depth grid
                tiny_jpg = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")
                st_code, dbg_post = _http_json(
                    f"{base}/api/debug/frame",
                    method="POST",
                    payload={
                        "pose": {"x": 1.2, "y": 2.4, "z": 1.30, "yaw_deg": 15.0, "pitch_deg": -10.0},
                        "floor_y": -1.25,
                        "center_depth_m": 1.85,
                        "depth_grid": {"w": 4, "h": 3, "values": [1.5] * 12},
                        "doorframe_locked": True,
                        "scale_factor": 1.01,
                        "scale_confidence": 0.92,
                        "depth_mode": "CPU 160x120",
                        "image_data_url": tiny_jpg,
                        "save_keyframe": True,
                    },
                )
                self.assertEqual(st_code, 200)
                self.assertTrue(dbg_post["ok"])
                self.assertIsNotNone(dbg_post["keyframe_path"])
                self.assertTrue(Path(dbg_post["keyframe_path"]).exists())

                st_code, dbg_get = _http_json(f"{base}/api/debug/frame")
                self.assertEqual(st_code, 200)
                self.assertTrue(dbg_get["has_frame"])
                self.assertAlmostEqual(dbg_get["frame"]["center_depth_m"], 1.85, places=2)

                # GET /api/agent/status & POST /api/agent/run-pass (heuristic_local)
                st_code, ag_st = _http_json(f"{base}/api/agent/status")
                self.assertEqual(st_code, 200)
                self.assertTrue(ag_st["ok"])

                st_code, ag_run = _http_json(
                    f"{base}/api/agent/run-pass",
                    method="POST",
                    payload={"backend": "heuristic_local", "model": "qwen2.5:0.5b", "push_to_blender": False},
                )
                self.assertEqual(st_code, 200)
                self.assertTrue(ag_run["ok"])
                self.assertGreater(ag_run["steps_succeeded"], 0)
                self.assertIn("room_type", ag_run["deduction"])
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_ui_files_contain_side_by_side_and_qwen_pass_controls(self) -> None:
        idx = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
        prev = (REPO_ROOT / "web" / "preview.html").read_text(encoding="utf-8")
        for tok in ("SIDE-BY-SIDE", "xr-sbs-panel", "PASS 1 QWEN", "/api/debug/frame", "/api/agent/run-pass"):
            self.assertIn(tok, idx)
        for tok in (
            "Side-by-Side AR Debug",
            "Lock 3D Camera to Phone POV",
            "/api/debug/frame",
            "/api/agent/status",
            "/api/agent/run-pass",
            "qwen2.5:0.5b",
        ):
            self.assertIn(tok, prev)


if __name__ == "__main__":
    unittest.main()
