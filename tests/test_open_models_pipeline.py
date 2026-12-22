"""Unit tests for DOOM_SCAN open_models package, QLoRA flywheel logger & distillation CLI."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from doom_core import generate_sample_apartment_scan
from open_models import (
    AGENT_TOOL_SCHEMAS,
    MODEL_REGISTRY,
    PROMPT_TEMPLATES,
    build_distillation_dataset,
    call_open_model,
    execute_with_trajectory_log,
    export_qlora_sft_dpo_from_flywheel,
    inspect_open_model_outputs,
    load_trajectory_records,
    log_trajectory,
    render_prompt,
    run_distillation_episode,
    update_trajectory_feedback,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPromptTemplates(unittest.TestCase):
    def test_required_prompt_templates_and_schemas(self) -> None:
        required = {
            "metric_anchor_detector",
            "open_model_inspector",
            "digital_twin_blender_agent",
            "twin_critic_judge",
            "qwen_qlora_director",
        }
        self.assertTrue(required.issubset(set(PROMPT_TEMPLATES.keys())))

        anchor_prompt = render_prompt("metric_anchor_detector", scene_summary="Living room with desk & door")
        self.assertIn("Living room with desk & door", anchor_prompt)
        self.assertIn("2.032", anchor_prompt)
        self.assertIn("0.35", anchor_prompt)
        self.assertIn("1.20", anchor_prompt)
        self.assertIn("0.114", anchor_prompt)
        self.assertIn("0.122", anchor_prompt)
        self.assertIn("is_potential_outlier", anchor_prompt)

        agent_prompt = render_prompt("digital_twin_blender_agent", target_max_tris=3200, lod_level=2)
        self.assertIn("3200", agent_prompt)
        self.assertIn("Target LOD Level: 2", agent_prompt)
        self.assertIn("build_digital_twin", agent_prompt)

        director_prompt = render_prompt("qwen_qlora_director")
        self.assertIn("sculpt_compound_collider", director_prompt)
        self.assertIn("request_fog_of_war_nbv", director_prompt)
        self.assertIn("trigger_bounds_locked_visual", director_prompt)

        with self.assertRaises(KeyError):
            render_prompt("does_not_exist")

        tool_names = {t["function"]["name"] for t in AGENT_TOOL_SCHEMAS}
        for expected in (
            "inspect_open_models",
            "identify_metric_anchors",
            "register_accidental_ruler",
            "calibrate_open_model_depth",
            "solve_heightmap",
            "analyze_walkable_and_headroom",
            "fit_compound_collider",
            "build_digital_twin",
        ):
            self.assertIn(expected, tool_names)


class TestOpenModelRunners(unittest.TestCase):
    def setUp(self) -> None:
        self.scan = generate_sample_apartment_scan()

    def test_registry_has_all_models_and_license_roles(self) -> None:
        expected_models = {
            "depth_anything_v2",
            "unidepth_v2",
            "moge",
            "mast3r_slam",
            "vggt",
            "qwen2_5_vl",
            "florence2_grounding",
            "sam2_segmenter",
            "sam_segmenter",
            "ollama_vlm",
            "map_anything",
            "spatiallm_qwen",
            "fire3d_prop_gen",
            "mage_ruler_teacher",
            "qwen_qlora_director",
        }
        self.assertTrue(expected_models.issubset(set(MODEL_REGISTRY.keys())))
        for name, spec in MODEL_REGISTRY.items():
            self.assertIn(spec["role"], {"offline_teacher", "live_fallback", "live_director", "on_demand_visual"}, name)
            self.assertIsInstance(spec["commercial_ok"], bool, name)
            self.assertTrue(bool(spec["license"]), name)

        self.assertTrue(MODEL_REGISTRY["map_anything"]["commercial_ok"])
        self.assertFalse(MODEL_REGISTRY["spatiallm_qwen"]["commercial_ok"])
        self.assertEqual(MODEL_REGISTRY["spatiallm_qwen"]["role"], "offline_teacher")
        self.assertEqual(MODEL_REGISTRY["qwen_qlora_director"]["role"], "live_director")

    def test_non_commercial_live_serving_guard(self) -> None:
        with self.assertRaises(PermissionError):
            call_open_model("spatiallm_qwen", {"scan_data": self.scan}, backend_config={"live_serving": True})

        offline_res = call_open_model(
            "spatiallm_qwen",
            {"scan_data": self.scan},
            backend_config={"live_serving": False},
        )
        self.assertTrue(offline_res["ok"])
        self.assertFalse(offline_res["commercial_ok"])
        self.assertGreater(len(offline_res["output"]["oriented_boxes"]), 0)

    def test_heuristic_sim_teachers_director_and_fire3d(self) -> None:
        # MAGE accidental ruler teacher + alias support
        mage = call_open_model(
            "mage_accidental_ruler_teacher",
            {"scan_data": self.scan, "sim_scale": 0.80, "sim_shift": 0.05},
        )
        self.assertEqual(mage["model"], "mage_ruler_teacher")
        self.assertGreaterEqual(len(mage["output"]["rulers"]), 4)
        self.assertAlmostEqual(mage["output"]["map_scale_lock"]["scale"], 0.80, delta=0.05)

        # Fire3D bounds-locked visual shell
        aabb = {"min_x": 1.0, "max_x": 2.2, "min_y": 0.5, "max_y": 1.2, "min_z": 0.0, "max_z": 0.75}
        fire3d = call_open_model("fire3d_prop_gen", {"cluster_id": "obj_desk", "collider_aabb": aabb})
        self.assertFalse(fire3d["output"]["physics_authoritative"])
        self.assertTrue(fire3d["output"]["floor_locked"])
        clamped = fire3d["output"]["clamped_visual_bounds"]
        self.assertEqual(clamped["min_z"], 0.0)
        self.assertLessEqual(clamped["max_x"], aabb["max_x"])
        self.assertGreaterEqual(clamped["min_x"], aabb["min_x"])

        # Qwen QLoRA Director: 3 bounded moves
        move_nbv = call_open_model(
            "qwen_qlora_director",
            {
                "state_summary": {
                    "target_cluster_id": "obj_04",
                    "aabb_m": [0.58, 0.56, 0.84],
                    "unknown_under_ratio": 0.75,
                    "ray_error_before": 0.09,
                }
            },
        )
        self.assertEqual(move_nbv["output"]["bounded_move"], "request_fog_of_war_nbv")
        self.assertFalse(move_nbv["output"]["hallucinated_raw_coords"])

        move_sculpt = call_open_model(
            "qwen_qlora_director",
            {
                "state_summary": {
                    "target_cluster_id": "obj_04",
                    "aabb_m": [0.58, 0.56, 0.84],
                    "unknown_under_ratio": 0.72,
                    "ray_error_before": 0.19,
                }
            },
        )
        self.assertEqual(move_sculpt["output"]["bounded_move"], "sculpt_compound_collider")
        self.assertEqual(move_sculpt["output"]["tool_call"]["name"], "fit_compound_collider")
        self.assertEqual(move_sculpt["output"]["tool_call"]["args"]["archetype"], "slab_with_legs")

        move_vis = call_open_model(
            "qwen_qlora_director",
            {
                "state_summary": {
                    "target_cluster_id": "obj_04",
                    "aabb_m": [0.58, 0.56, 0.84],
                    "unknown_under_ratio": 0.10,
                    "ray_error_before": 0.03,
                }
            },
        )
        self.assertEqual(move_vis["output"]["bounded_move"], "trigger_bounds_locked_visual")

    def test_artifact_json_http_and_cli_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. artifact_json adapter
            art_path = Path(tmp) / "gtx1660_moge.json"
            art_path.write_text(
                json.dumps(
                    {
                        "points": [[0.0, 0.0, 0.25], [1.0, 0.0, 0.75], [2.0, 0.0, 2.45]],
                        "anchors": [
                            {
                                "anchor_id": "a1",
                                "semantic_class": "desk_top",
                                "metric_target_m": 0.74,
                                "observed_raw_value": 0.75,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            res_art = call_open_model(
                "moge",
                {},
                backend_config={"backend": "artifact_json", "artifact_path": str(art_path)},
            )
            self.assertEqual(res_art["backend"], "artifact_json")
            self.assertEqual(res_art["output"]["depth_stats"]["point_count"], 3)

            # 2. cli adapter
            cli_cmd = [
                sys.executable,
                "-c",
                (
                    "import json, sys; from pathlib import Path; "
                    "Path(sys.argv[1]).write_text(json.dumps({'anchors': [{'anchor_id': 'cli_1'}]}), encoding='utf-8')"
                ),
                "{output_json}",
            ]
            res_cli = call_open_model(
                "qwen2_5_vl",
                {"scan_id": "cli_test"},
                backend_config={"backend": "cli", "command": cli_cmd},
            )
            self.assertEqual(res_cli["backend"], "cli")
            self.assertEqual(res_cli["output"]["anchors"][0]["anchor_id"], "cli_1")

        # 3. http adapter against local mock HTTP server
        class _MockHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps({"anchors": [{"anchor_id": "http_1", "semantic_class": "door_standard"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            res_http = call_open_model(
                "ollama_vlm",
                {"scan_id": "http_test"},
                backend_config={"backend": "http", "endpoint": f"http://127.0.0.1:{port}/api/chat"},
            )
            self.assertEqual(res_http["backend"], "http")
            self.assertEqual(res_http["output"]["_http_status"], 200)
            self.assertEqual(res_http["output"]["anchors"][0]["anchor_id"], "http_1")
        finally:
            server.shutdown()
            server.server_close()

    def test_inspect_open_model_outputs_diagnostics_and_arbitration(self) -> None:
        report = inspect_open_model_outputs(
            {"scan_data": self.scan, "include_outliers": True},
            models=["depth_anything_v2", "unidepth_v2", "moge", "map_anything", "qwen2_5_vl", "sam2_segmenter"],
        )
        diag = report["diagnostics"]
        arb = report["arbitration"]
        self.assertGreaterEqual(diag["inter_model_depth_agreement"], 0.70)
        self.assertGreater(diag["anchor_count"], 5)
        self.assertIn("scale_drift_detected", diag["detected_issues"])
        self.assertIn("potential_outlier_anchors_flagged", diag["detected_issues"])
        self.assertIn(arb["recommended_depth_model"], {"depth_anything_v2", "unidepth_v2", "moge", "map_anything"})
        self.assertIn(arb["recommended_calibration_mode"], {"affine", "scale_only"})
        self.assertGreater(len(report["fused_stations"]), 0)
        self.assertGreater(len(report["fused_points"]), 20)


class TestFlywheelLogger(unittest.TestCase):
    def test_log_decorator_feedback_and_qlora_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fw_path = Path(tmp) / "flywheel.jsonl"

            @log_trajectory(flywheel_path=fw_path, actor_default="qwen_mcp")
            def fit_compound_collider(
                cluster_id: str,
                archetype: str,
                seat_height_m: float = 0.45,
                leg_radius_m: float = 0.025,
                carve_under: bool = True,
            ) -> dict[str, object]:
                return {"ok": True, "cluster_id": cluster_id, "archetype": archetype, "ray_error_after": 0.04}

            res = fit_compound_collider(
                cluster_id="obj_04",
                archetype="slab_with_legs",
                seat_height_m=0.45,
                leg_radius_m=0.025,
                carve_under=True,
                _flywheel_episode_id="apt_01_20261222",
                _flywheel_state_summary={
                    "target_cluster_id": "obj_04",
                    "aabb_m": [0.58, 0.56, 0.84],
                    "unknown_under_ratio": 0.72,
                    "ray_error_before": 0.19,
                },
                _flywheel_keyframe_crops=["kf_012_obj04.jpg"],
            )
            self.assertTrue(res["ok"])

            # Second call via execute_with_trajectory_log that gets edited by human designer
            _, rec2 = execute_with_trajectory_log(
                "fit_compound_collider",
                lambda **kw: {"ok": True, "ray_error_after": 0.16},
                {"cluster_id": "obj_09", "archetype": "box_solid", "carve_under": False},
                flywheel_path=fw_path,
                actor="qwen_mcp",
                episode_id="apt_01_20261222",
                state_summary={
                    "target_cluster_id": "obj_09",
                    "aabb_m": [1.8, 0.8, 0.85],
                    "unknown_under_ratio": 0.65,
                    "ray_error_before": 0.21,
                },
                keyframe_crops=["kf_015_obj09.jpg"],
            )
            self.assertEqual(rec2["state_summary"]["target_cluster_id"], "obj_09")

            upd1 = update_trajectory_feedback(fw_path, "obj_04", "approved")
            self.assertTrue(upd1["updated"])
            self.assertEqual(upd1["record"]["outcome"]["user_feedback"], "approved")

            upd2 = update_trajectory_feedback(
                fw_path,
                "obj_09",
                "edited",
                override_tool_call={
                    "name": "fit_compound_collider",
                    "args": {"cluster_id": "obj_09", "archetype": "under_clearance_cut", "carve_under": True},
                },
            )
            self.assertTrue(upd2["updated"])

            records = load_trajectory_records(fw_path)
            self.assertEqual(len(records), 2)
            # Verify exact JSONL record schema
            r0 = records[0]
            self.assertEqual(r0["episode_id"], "apt_01_20261222")
            self.assertEqual(r0["actor"], "qwen_mcp")
            self.assertEqual(r0["state_summary"]["target_cluster_id"], "obj_04")
            self.assertEqual(r0["state_summary"]["aabb_m"], [0.58, 0.56, 0.84])
            self.assertAlmostEqual(r0["state_summary"]["ray_error_before"], 0.19)
            self.assertAlmostEqual(r0["outcome"]["ray_error_after"], 0.04)
            self.assertEqual(r0["keyframe_crops"], ["kf_012_obj04.jpg"])

            # Export QLoRA SFT + DPO
            export_dir = Path(tmp) / "qlora_out"
            manifest = export_qlora_sft_dpo_from_flywheel(fw_path, export_dir)
            self.assertGreaterEqual(manifest["sft_count"], 2)
            self.assertGreaterEqual(manifest["dpo_count"], 2)
            self.assertGreater(manifest["avg_reward_margin"], 0.0)
            self.assertTrue(Path(manifest["output_files"]["qlora_sft"]).exists())
            self.assertTrue(Path(manifest["output_files"]["qlora_dpo"]).exists())


class TestDistillationPipelineAndCli(unittest.TestCase):
    def test_run_distillation_episode_and_self_correction(self) -> None:
        scan = generate_sample_apartment_scan()
        scan["_sim_scale"] = 0.72
        scan["_sim_shift"] = 0.12
        # Tight triangle budget + LOD0 forces genuine self-correction turn
        ep = run_distillation_episode(scan, episode_id="ep_tight", target_max_tris=1200, lod_level=0)

        self.assertEqual(ep["episode_id"], "ep_tight")
        self.assertLessEqual(ep["metric_rmse_m"], 0.08)
        self.assertGreater(ep["tri_reduction_pct"], 15.0)
        self.assertTrue(ep["within_tri_budget"])
        self.assertGreaterEqual(ep["self_corrections"], 1)
        self.assertGreaterEqual(ep["overall_reward"], 0.80)
        self.assertGreater(len(ep["messages"]), 8)
        self.assertGreater(len(ep["sharegpt_conversations"]), 6)
        self.assertTrue(ep["offline_teacher_trace"]["fire3d_floor_locked"])
        self.assertGreater(ep["offline_teacher_trace"]["spatiallm_archetypes_count"], 0)

    def test_build_distillation_dataset_to_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = build_distillation_dataset(
                num_augmented_variants=4,
                output_dir=tmp,
                target_max_tris=4500,
                lod_level=1,
                seed=7,
            )
            manifest = result["manifest"]
            self.assertEqual(manifest["total_episodes"], 4)
            self.assertEqual(manifest["sft_count"], 4)
            self.assertEqual(manifest["dpo_count"], 4)
            self.assertGreaterEqual(manifest["pass_rate"], 0.75)
            self.assertGreater(manifest["min_reward_margin"], 0.0)
            self.assertLessEqual(manifest["anchor_rmse_stats"]["max_m"], 0.08)

            sft_path = Path(tmp) / "sft_trajectories.jsonl"
            dpo_path = Path(tmp) / "dpo_preferences.jsonl"
            man_path = Path(tmp) / "dataset_manifest.json"
            self.assertTrue(sft_path.exists())
            self.assertTrue(dpo_path.exists())
            self.assertTrue(man_path.exists())

            sft_lines = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            dpo_lines = [json.loads(line) for line in dpo_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(sft_lines), 4)
            self.assertEqual(len(dpo_lines), 4)

            for row in sft_lines:
                self.assertEqual(row["messages"][0]["role"], "system")
                self.assertIn("DOOM_SCAN", row["messages"][0]["content"])
                tool_turns = [m for m in row["messages"] if m.get("tool_calls")]
                self.assertGreaterEqual(len(tool_turns), 4)

            for row in dpo_lines:
                self.assertGreater(row["reward_margin"], 0.0)
                self.assertGreater(row["chosen_reward"], row["rejected_reward"])
                self.assertGreater(len(row["rejection_reasons"]), 0)

    def test_cli_script_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_distill_pipeline.py"),
                "--variants",
                "3",
                "--target-max-tris",
                "4500",
                "--lod",
                "1",
                "--output-dir",
                tmp,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["manifest"]["sft_count"], 3)
            self.assertEqual(payload["manifest"]["dpo_count"], 3)
            self.assertGreater(payload["manifest"]["min_reward_margin"], 0.0)
            self.assertTrue((Path(tmp) / "sft_trajectories.jsonl").exists())
            self.assertTrue((Path(tmp) / "dpo_preferences.jsonl").exists())
            self.assertTrue((Path(tmp) / "dataset_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
