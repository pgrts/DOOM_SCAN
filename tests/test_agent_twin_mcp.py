"""Integration tests for Guided RoomPlan Flywheel MCP tools, Blender bridge, and REST routes."""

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
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from blender_bridge import (
    RESULT_MARKER,
    push_digital_twin,
    push_single_cluster_replace,
    run_headless_digital_twin,
)
from doom_core import generate_sample_apartment_scan
from doom_mcp_server import DoomMcpServer
from open_models.flywheel_logger import load_trajectory_records
from server import ScanServerState, make_handler
from tests.test_digital_twin_lod_mock import install_fake_blender_52_rich

REPO_ROOT = Path(__file__).resolve().parent.parent


class _RichMockBlenderAddonServer:
    """In-process TCP mock of mcp-for-blender (:9876) backed by rich Blender 5.2 mock."""

    def __init__(self, append_nul: bool = False) -> None:
        self.append_nul = append_nul
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.listen(8)
        self._stop = threading.Event()
        self.bpy, self.bmesh, self.ops_log = install_fake_blender_52_rich()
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
                data = conn.recv(131072)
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
                with patch("importlib.reload", side_effect=lambda mod: mod), contextlib.redirect_stdout(buf):
                    exec(req["params"]["code"], {"bpy": self.bpy, "bmesh": self.bmesh})  # noqa: S102
                return {"status": "success", "result": {"executed": True, "result": buf.getvalue()}}
            except Exception as exc:
                return {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        return {"status": "error", "message": "Unknown command"}

    def close(self) -> None:
        self._stop.set()
        self.sock.close()
        self._thread.join(timeout=2.0)
        sys.modules.pop("bpy", None)
        sys.modules.pop("bmesh", None)


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestDigitalTwinBridge(unittest.TestCase):
    def test_push_digital_twin_and_single_cluster_replace(self) -> None:
        mock_blender = _RichMockBlenderAddonServer(append_nul=True)
        with tempfile.TemporaryDirectory() as tmp:
            scan_path = Path(tmp) / "scan.json"
            sample = generate_sample_apartment_scan()
            sample["stations"] = [
                {
                    "id": "desk_01",
                    "label": "desk",
                    "x": 4.85,
                    "y": 1.05,
                    "size_x": 1.30,
                    "size_y": 0.55,
                    "z_min": 0.0,
                    "z_max": 0.75,
                    "yaw_rad": 0.0,
                }
            ]
            scan_path.write_text(json.dumps(sample), encoding="utf-8")
            glb_path = Path(tmp) / "twin.glb"
            blend_path = Path(tmp) / "twin.blend"
            try:
                res = push_digital_twin(
                    scan_path=scan_path,
                    blockout_params={"cell_size": 0.10},
                    twin_params={"lod_level": 1, "target_max_tris": 6000},
                    repo_root=REPO_ROOT,
                    host="127.0.0.1",
                    port=mock_blender.port,
                    export_glb_path=glb_path,
                    save_blend_path=blend_path,
                )
                self.assertTrue(res["ok"])
                self.assertIn("TWIN_Walkable_Floor", res["object_names"])
                self.assertIn("TWIN_NavMesh_Walkable", res["object_names"])
                self.assertLessEqual(res["final_tris"], 6000)
                self.assertTrue(glb_path.exists())
                self.assertTrue(blend_path.exists())

                rep = push_single_cluster_replace(
                    cluster_id="desk_01",
                    archetype="slab_with_legs",
                    bounds={"x": 4.85, "y": 1.05, "size_x": 1.30, "size_y": 0.55, "z_min": 0.0, "z_max": 0.75},
                    seat_height_m=0.70,
                    repo_root=REPO_ROOT,
                    host="127.0.0.1",
                    port=mock_blender.port,
                )
                self.assertTrue(rep["ok"])
                self.assertEqual(rep["cluster_id"], "desk_01")
                self.assertEqual(rep["archetype"], "slab_with_legs")
                self.assertTrue(rep["toy_soldier_passable"])
            finally:
                mock_blender.close()

    def test_run_headless_digital_twin_command_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scan_path = Path(tmp) / "scan.json"
            scan_path.write_text(json.dumps(generate_sample_apartment_scan()), encoding="utf-8")
            captured: dict = {}

            def _fake_run(cmd, **kwargs):
                captured["cmd"] = cmd
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout=RESULT_MARKER + json.dumps({"ok": True, "final_tris": 1234}) + "\n",
                    stderr="",
                )

            with patch("blender_bridge.subprocess.run", side_effect=_fake_run):
                res = run_headless_digital_twin(
                    blender_exe="blender",
                    scan_path=scan_path,
                    blockout_params={"cell_size": 0.12},
                    twin_params={"lod_level": 2, "target_max_tris": 3000},
                    save_blend_path=Path(tmp) / "out.blend",
                    export_glb_path=Path(tmp) / "out.glb",
                    export_multiplayer_json_path=Path(tmp) / "mp.json",
                    repo_root=REPO_ROOT,
                )
            self.assertTrue(res["ok"])
            self.assertEqual(res["final_tris"], 1234)
            cmd = captured["cmd"]
            self.assertIn("--background", cmd)
            self.assertIn("--blockout-params-json", cmd)
            self.assertIn("--twin-params-json", cmd)
            self.assertIn("--export-glb", cmd)
            self.assertIn("--save-blend", cmd)
            self.assertIn("--export-multiplayer-json", cmd)


class TestAgentTwinMcpTools(unittest.TestCase):
    def test_all_new_mcp_tools_and_auto_flywheel_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scan_path = Path(tmp) / "apartment_scan.json"
            flywheel_path = Path(tmp) / "flywheel_trajectories.jsonl"
            export_dir = Path(tmp) / "qlora_export"
            distill_dir = Path(tmp) / "distill"

            srv = DoomMcpServer(default_scan_path=scan_path, flywheel_path=flywheel_path)
            srv.call_tool("load_sample_apartment", {})

            # 1. Identify metric anchors
            anchors_res = srv.call_tool("identify_metric_anchors", {})
            self.assertTrue(anchors_res["ok"])
            self.assertIn("outlet_switch_plate", anchors_res["indoor_ruler_priors"])
            self.assertGreater(anchors_res["anchor_count"], 0)

            # 2. Register accidental ruler (auto-logged via @log_trajectory)
            ruler_res = srv.call_tool(
                "register_accidental_ruler",
                {
                    "cluster_id": "wall_outlet_01",
                    "ruler_class": "outlet_switch_plate",
                    "axis": "height",
                    "observed_raw_m": 0.120,
                },
            )
            self.assertTrue(ruler_res["ok"])
            self.assertAlmostEqual(ruler_res["scale_factor"], 0.114 / 0.120, delta=0.02)

            # 3. Align 2-point doorframe origin (auto-logged)
            df_res = srv.call_tool(
                "align_doorframe_origin",
                {"corner_a_xy": [1.0, 2.0], "corner_b_xy": [1.82, 2.0], "expected_width_m": 0.813},
            )
            self.assertTrue(df_res["ok"])
            self.assertAlmostEqual(df_res["observed_width_m"], 0.82, places=3)

            # 4. Calibrate open-model depth with RANSAC/IRLS (auto-logged)
            cal_res = srv.call_tool(
                "calibrate_open_model_depth",
                {
                    "observations": [
                        {"semantic_class": "chair_seat", "observed_raw_value": 0.90, "metric_target_m": 0.45},
                        {"semantic_class": "desk_top", "observed_raw_value": 1.48, "metric_target_m": 0.74},
                        {"semantic_class": "door_standard", "observed_raw_value": 4.06, "metric_target_m": 2.03},
                    ],
                    "mode": "scale_only",
                    "points": [[2.0, 2.0, 1.50], [2.4, 2.0, 4.80]],
                    "apply_to_scan": True,
                },
            )
            self.assertTrue(cal_res["ok"])
            self.assertAlmostEqual(cal_res["scale_factor"], 0.50, delta=0.05)
            self.assertEqual(cal_res["calibrated_point_count"], 2)

            # 5. Inspect open models + verify non-commercial live guard
            insp = srv.call_tool(
                "inspect_open_models",
                {"models": ["map_anything", "mage_ruler_teacher", "qwen_qlora_director"]},
            )
            self.assertTrue(insp["ok"])
            self.assertIn("diagnostics", insp)
            guard_reply = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {
                        "name": "inspect_open_models",
                        "arguments": {
                            "models": ["spatiallm_qwen"],
                            "backend_config": {"live_serving": True},
                        },
                    },
                }
            )
            assert guard_reply is not None
            self.assertTrue(guard_reply["result"]["isError"])

            # 6. Analyze walkable & 11cm toy-soldier headroom
            hr = srv.call_tool("analyze_walkable_and_headroom", {"toy_soldier_height_m": 0.11})
            self.assertTrue(hr["ok"])
            self.assertIn("occupancy_summary", hr["headroom"])
            self.assertIn("toy_soldier_under_furniture_area_m2", hr["headroom"])

            # 7. Fit compound collider + carve_under + snap_wall (auto-logged)
            fit_res = srv.call_tool(
                "fit_compound_collider",
                {"cluster_id": "chair_01", "archetype": "slab_with_legs", "seat_height_m": 0.45},
            )
            self.assertTrue(fit_res["ok"])
            self.assertTrue(fit_res["toy_soldier_passable"])

            carve_res = srv.call_tool("carve_under", {"cluster_id": "couch_01", "clearance_z_m": 0.14})
            self.assertTrue(carve_res["ok"])
            self.assertEqual(carve_res["archetype"], "under_clearance_cut")
            self.assertGreaterEqual(carve_res["clearance_below_m"], 0.139)

            wall_res = srv.call_tool(
                "snap_wall",
                {"cluster_id": "wall_north", "bounds": {"x": 2.0, "y": 4.0, "size_x": 3.0, "size_y": 0.15, "z_max": 2.4, "yaw_rad": 0.08}},
            )
            self.assertTrue(wall_res["ok"])
            self.assertEqual(wall_res["archetype"], "wall_plane")
            self.assertAlmostEqual(wall_res["bounds"]["yaw_rad"], 0.0, places=5)

            # 8. Evaluate calibration gate (auto-logged)
            gate_res = srv.call_tool(
                "evaluate_calibration_gate",
                {
                    "prev_pose": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0},
                    "curr_pose": {"x": 0.35, "y": 0.0, "yaw_deg": 20.0},
                },
            )
            self.assertTrue(gate_res["ok"])
            self.assertTrue(gate_res["triggered"])
            self.assertIn("scale_status", gate_res)
            self.assertIn("nbv_prompts", gate_res)

            # 9. Clamp visual shell strictly inside collider AABB (auto-logged)
            clamp_res = srv.call_tool(
                "clamp_visual_shell",
                {
                    "cluster_id": "chair_01",
                    "collider_aabb": {"min_x": 1.0, "max_x": 1.6, "min_y": 2.0, "max_y": 2.6, "z_min": 0.0, "z_max": 0.85},
                    "visual_bounds": {"min_x": 0.5, "max_x": 2.2, "min_y": 1.5, "max_y": 3.2, "z_min": 0.25, "z_max": 1.50},
                },
            )
            self.assertTrue(clamp_res["ok"])
            self.assertTrue(clamp_res["strictly_within_collider"])
            self.assertTrue(clamp_res["floor_contact_snapped"])
            self.assertFalse(clamp_res["physics_modified"])

            # 10. Build digital twin dry_run plan (auto-logged)
            twin_plan = srv.call_tool(
                "build_digital_twin",
                {"dry_run": True, "lod_level": 1, "target_max_tris": 4500},
            )
            self.assertTrue(twin_plan["ok"])
            self.assertTrue(twin_plan["dry_run"])
            self.assertLessEqual(twin_plan["final_tris"], 4500)

            # 11. Record flywheel feedback & export QLoRA SFT/DPO JSONL
            fb_res = srv.call_tool(
                "record_flywheel_feedback",
                {
                    "cluster_id": "chair_01",
                    "user_feedback": "approved",
                    "override_archetype": "slab_with_legs",
                    "export_output_dir": str(export_dir),
                },
            )
            self.assertTrue(fb_res["ok"])
            self.assertTrue(fb_res["updated"])
            self.assertTrue((export_dir / "qlora_sft.jsonl").exists())
            self.assertTrue((export_dir / "qlora_dpo.jsonl").exists())

            # Verify atomic calls were auto-logged to flywheel JSONL
            records = load_trajectory_records(flywheel_path)
            logged_tools = {r["tool_call"]["name"] for r in records}
            for expected_tool in (
                "register_accidental_ruler",
                "align_doorframe_origin",
                "calibrate_open_model_depth",
                "fit_compound_collider",
                "carve_under",
                "snap_wall",
                "evaluate_calibration_gate",
                "clamp_visual_shell",
                "build_digital_twin",
            ):
                self.assertIn(expected_tool, logged_tools)

            # 12. Export privacy-safe multiplayer twin
            mp_res = srv.call_tool("export_multiplayer_twin", {})
            self.assertTrue(mp_res["privacy_guaranteed"])
            self.assertFalse(mp_res["contains_camera_frames"])
            self.assertGreater(len(mp_res["compound_colliders"]), 0)

            # 13. Get agent prompts
            prompts_list = srv.call_tool("get_agent_prompts", {})
            self.assertIn("qwen_qlora_director", prompts_list["templates"])
            rendered = srv.call_tool("get_agent_prompts", {"template_name": "qwen_qlora_director"})
            self.assertGreater(len(rendered["prompt"]), 80)

            # 14. Generate distillation dataset
            dist_res = srv.call_tool(
                "generate_distillation_dataset",
                {"mode": "dataset", "num_augmented_variants": 2, "output_dir": str(distill_dir)},
            )
            self.assertTrue(dist_res["ok"])
            self.assertTrue((distill_dir / "sft_trajectories.jsonl").exists())
            self.assertTrue((distill_dir / "dpo_preferences.jsonl").exists())

    def test_mcp_stdio_lists_all_flywheel_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scan_path = Path(tmp) / "scan.json"
            fw_path = Path(tmp) / "flywheel.jsonl"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(REPO_ROOT / "doom_mcp_server.py"),
                    "--scan-file",
                    str(scan_path),
                    "--flywheel-file",
                    str(fw_path),
                ],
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
                for required in (
                    "ping_blender",
                    "solve_heightmap",
                    "build_doom_blockout",
                    "identify_metric_anchors",
                    "register_accidental_ruler",
                    "align_doorframe_origin",
                    "calibrate_open_model_depth",
                    "inspect_open_models",
                    "analyze_walkable_and_headroom",
                    "fit_compound_collider",
                    "carve_under",
                    "snap_wall",
                    "evaluate_calibration_gate",
                    "clamp_visual_shell",
                    "build_digital_twin",
                    "record_flywheel_feedback",
                    "export_multiplayer_twin",
                    "get_agent_prompts",
                    "generate_distillation_dataset",
                ):
                    self.assertIn(required, names)
            finally:
                proc.stdin.close()
                proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
                proc.wait(timeout=5)


class TestAgentTwinHttpRoutes(unittest.TestCase):
    def test_all_new_rest_routes_end_to_end(self) -> None:
        mock_blender = _RichMockBlenderAddonServer(append_nul=False)
        with tempfile.TemporaryDirectory() as tmp:
            scan_path = Path(tmp) / "apartment_scan.json"
            fw_path = Path(tmp) / "flywheel_trajectories.jsonl"
            state = ScanServerState(
                scan_path=scan_path,
                lan_url="http://127.0.0.1:8000",
                live_blender=False,
                blender_host="127.0.0.1",
                blender_port=mock_blender.port,
                flywheel_path=fw_path,
            )
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{port}"
            try:
                status, _ = _http_json(f"{base}/api/load-sample", method="POST", payload={})
                self.assertEqual(status, 200)

                # GET & POST /api/headroom
                status, hr_get = _http_json(f"{base}/api/headroom?toy_soldier_height_m=0.11")
                self.assertEqual(status, 200)
                self.assertTrue(hr_get["ok"])
                self.assertIn("standing_walkable_area_m2", hr_get["headroom"])

                status, hr_post = _http_json(
                    f"{base}/api/headroom", method="POST", payload={"toy_soldier_height_m": 0.11}
                )
                self.assertEqual(status, 200)
                self.assertTrue(hr_post["ok"])

                # GET /api/prompts
                status, pr = _http_json(f"{base}/api/prompts")
                self.assertEqual(status, 200)
                self.assertIn("qwen_qlora_director", pr["templates"])
                self.assertGreater(len(pr["tool_schemas"]), 5)

                status, pr_one = _http_json(f"{base}/api/prompts?template=qwen_qlora_director")
                self.assertEqual(status, 200)
                self.assertIn("prompt", pr_one)

                # POST /api/doorframe-align
                status, df = _http_json(
                    f"{base}/api/doorframe-align",
                    method="POST",
                    payload={"corner_a": [0.0, 0.0], "corner_b": [0.815, 0.0], "expected_width_m": 0.813},
                )
                self.assertEqual(status, 200)
                self.assertTrue(df["ok"])
                self.assertIn("scale_factor", df)
                self.assertIn("scale_confidence", df)

                # POST /api/accidental-ruler
                status, rl = _http_json(
                    f"{base}/api/accidental-ruler",
                    method="POST",
                    payload={
                        "cluster_id": "soda_01",
                        "semantic_class": "soda_can",
                        "axis": "height",
                        "observed_raw": 0.125,
                    },
                )
                self.assertEqual(status, 200)
                self.assertTrue(rl["ok"])
                self.assertIn("scale_factor", rl)

                # POST /api/anchors/calibrate
                status, ac = _http_json(
                    f"{base}/api/anchors/calibrate",
                    method="POST",
                    payload={"mode": "affine", "apply_to_scan": True},
                )
                self.assertEqual(status, 200)
                self.assertTrue(ac["ok"])

                # POST /api/models/inspect (normal + non-commercial guard -> 403)
                status, mi = _http_json(
                    f"{base}/api/models/inspect",
                    method="POST",
                    payload={"models": ["map_anything", "qwen_qlora_director"]},
                )
                self.assertEqual(status, 200)
                self.assertTrue(mi["ok"])

                status, mi_block = _http_json(
                    f"{base}/api/models/inspect",
                    method="POST",
                    payload={"models": ["spatiallm_qwen"], "backend_config": {"live_serving": True}},
                )
                self.assertEqual(status, 403)
                self.assertFalse(mi_block["ok"])

                # POST /api/calibration-gate
                status, cg = _http_json(
                    f"{base}/api/calibration-gate",
                    method="POST",
                    payload={
                        "prev_pose": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0},
                        "curr_pose": {"x": 0.30, "y": 0.0, "yaw_deg": 18.0},
                    },
                )
                self.assertEqual(status, 200)
                self.assertTrue(cg["triggered"])
                self.assertIn("ray_error_m", cg)
                self.assertIn("nbv_prompts", cg)
                self.assertIn("fog_of_war_cells", cg)
                self.assertIn("moved_clusters", cg)
                self.assertIn("scale_status", cg)

                # POST /api/compound-collider
                status, cc = _http_json(
                    f"{base}/api/compound-collider",
                    method="POST",
                    payload={"cluster_id": "table_01", "archetype": "slab_with_legs", "seat_height_m": 0.72},
                )
                self.assertEqual(status, 200)
                self.assertTrue(cc["ok"])
                self.assertTrue(cc["toy_soldier_passable"])

                # POST /api/flywheel/feedback + GET /api/flywheel
                status, fb = _http_json(
                    f"{base}/api/flywheel/feedback",
                    method="POST",
                    payload={
                        "cluster_id": "table_01",
                        "user_feedback": "approved",
                        "override_archetype": "slab_with_legs",
                        "action": "approve",
                    },
                )
                self.assertEqual(status, 200)
                self.assertTrue(fb["ok"])

                status, fw_stat = _http_json(f"{base}/api/flywheel")
                self.assertEqual(status, 200)
                self.assertGreater(fw_stat["total_records"], 0)

                # POST /api/digital-twin (dry_run + live mock Blender)
                status, dt_dry = _http_json(
                    f"{base}/api/digital-twin",
                    method="POST",
                    payload={"dry_run": True, "lod_level": 1, "target_max_tris": 4500},
                )
                self.assertEqual(status, 200)
                self.assertTrue(dt_dry["ok"])
                self.assertLessEqual(dt_dry["final_tris"], 4500)

                status, dt_live = _http_json(
                    f"{base}/api/digital-twin",
                    method="POST",
                    payload={"dry_run": False, "lod_level": 1, "target_max_tris": 5000},
                )
                self.assertEqual(status, 200)
                self.assertTrue(dt_live["ok"])
                self.assertIn("TWIN_Walkable_Floor", dt_live["object_names"])

                # POST /api/distill
                status, ds = _http_json(
                    f"{base}/api/distill",
                    method="POST",
                    payload={"mode": "episode", "episode_id": "ep_http_test", "target_max_tris": 4500},
                )
                self.assertEqual(status, 200)
                self.assertTrue(ds["ok"])
                self.assertIn("episode", ds)

                # GET /api/multiplayer-twin
                status, mp = _http_json(f"{base}/api/multiplayer-twin")
                self.assertEqual(status, 200)
                self.assertTrue(mp["privacy_guaranteed"])
                self.assertFalse(mp["contains_camera_frames"])
                self.assertGreater(len(mp["walls"]), 0)
            finally:
                httpd.shutdown()
                httpd.server_close()
                mock_blender.close()


if __name__ == "__main__":
    unittest.main()
