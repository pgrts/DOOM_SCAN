"""Unit tests for metric_anchors.py and headroom/Fog-of-War extensions in doom_core.py."""

from __future__ import annotations

import json
import math
import unittest

from doom_core import (
    OCC_EMPTY,
    OCC_SOLID,
    OCC_UNKNOWN,
    BlockoutParams,
    HeadroomAnalysis,
    VerticalSpanBlock,
    analyze_walkable_headroom,
    check_calibration_gate,
    compute_ray_consistency_error,
    detect_moved_clusters,
    generate_sample_apartment_scan,
    normalize_scan,
)
from metric_anchors import (
    ANCHOR_PRIORS,
    INDOOR_RULER_PRIORS,
    DepthCalibrationResult,
    MetricAnchorObservation,
    align_scan_to_doorframe,
    apply_calibration_to_point_cloud,
    calibrate_depth_with_anchors,
    detect_geometric_metric_anchors,
    register_accidental_ruler,
    solve_map_scale,
)


class TestMetricAnchorsCalibration(unittest.TestCase):
    def test_anchor_priors_cover_canonical_and_accidental_rulers(self) -> None:
        required_keys = [
            "door_standard",
            "ceiling_standard",
            "desk_top",
            "dining_table",
            "counter_kitchen",
            "chair_seat",
            "couch_seat",
            "bed_mattress",
            "bookshelf_tall",
            "light_switch",
            "wall_outlet",
            "camera_eye_arcore",
            "outlet_switch_plate",
            "interior_doorframe",
            "soda_can",
            "us_letter_paper",
            "kitchen_counter",
            "doorknob",
        ]
        for key in required_keys:
            self.assertIn(key, ANCHOR_PRIORS)
            entry = ANCHOR_PRIORS[key]
            self.assertIn("sigma_m", entry)
            self.assertGreater(entry["sigma_m"], 0.0)
            self.assertIn("rank", entry)

        self.assertAlmostEqual(ANCHOR_PRIORS["door_standard"]["height"], 2.03, places=2)
        self.assertAlmostEqual(ANCHOR_PRIORS["door_standard"]["width"], 0.81, places=2)
        self.assertAlmostEqual(ANCHOR_PRIORS["outlet_switch_plate"]["height"], 0.114, places=3)
        self.assertAlmostEqual(ANCHOR_PRIORS["outlet_switch_plate"]["width"], 0.070, places=3)
        self.assertAlmostEqual(ANCHOR_PRIORS["soda_can"]["height"], 0.122, places=3)
        self.assertAlmostEqual(ANCHOR_PRIORS["us_letter_paper"]["length"], 0.2794, places=4)
        self.assertAlmostEqual(ANCHOR_PRIORS["light_switch"]["center_z"], 1.20, places=2)
        self.assertAlmostEqual(ANCHOR_PRIORS["wall_outlet"]["center_z"], 0.35, places=2)

    def test_ransac_irls_affine_recovers_scale_shift_and_rejects_outliers(self) -> None:
        true_scale = 1.65
        true_shift = 0.22
        targets = [
            ("a_outlet", "wall_outlet", 0.35),
            ("a_chair", "chair_seat", 0.45),
            ("a_desk", "desk_top", 0.74),
            ("a_switch", "light_switch", 1.20),
            ("a_door", "door_standard", 2.03),
            ("a_ceil", "ceiling_standard", 2.44),
        ]
        obs = [
            MetricAnchorObservation(
                anchor_id=aid,
                semantic_class=cls,
                metric_target_m=t,
                observed_raw_value=(t - true_shift) / true_scale,
                confidence=0.90,
            )
            for aid, cls, t in targets
        ]
        # Inject two gross outliers (oversized novelty chair + misclassified lamp)
        obs.append(
            MetricAnchorObservation(
                anchor_id="outlier_giant_chair",
                semantic_class="chair_seat",
                metric_target_m=0.45,
                observed_raw_value=1.80,
                confidence=0.85,
            )
        )
        obs.append(
            MetricAnchorObservation(
                anchor_id="outlier_tiny_door",
                semantic_class="door_standard",
                metric_target_m=2.03,
                observed_raw_value=0.10,
                confidence=0.85,
            )
        )

        res = calibrate_depth_with_anchors(obs, mode="affine", inlier_threshold_m=0.12)
        self.assertIsInstance(res, DepthCalibrationResult)
        self.assertEqual(res.mode, "affine")
        self.assertAlmostEqual(res.scale, true_scale, delta=0.02)
        self.assertAlmostEqual(res.shift, true_shift, delta=0.02)
        self.assertEqual(res.inlier_count, 6)
        self.assertEqual(res.total_anchors, 8)
        self.assertNotIn("outlier_giant_chair", res.inlier_ids)
        self.assertNotIn("outlier_tiny_door", res.inlier_ids)
        self.assertLess(res.rmse_m, 0.01)
        self.assertGreater(res.confidence_score, 0.70)
        # Round-trip JSON serialization
        as_json = json.dumps(res.to_dict())
        self.assertIn("inlier_ids", as_json)

    def test_scale_only_and_disparity_affine_modes(self) -> None:
        # 1. scale_only with dict inputs & outlier
        scale_true = 1.40
        dict_obs = [
            {"anchor_id": "s1", "semantic_class": "desk_top", "metric_target_m": 0.74, "observed_raw_value": 0.74 / scale_true},
            {"anchor_id": "s2", "semantic_class": "light_switch", "metric_target_m": 1.20, "observed_raw_value": 1.20 / scale_true},
            {"anchor_id": "s3", "semantic_class": "door_standard", "metric_target_m": 2.03, "observed_raw_value": 2.03 / scale_true},
            {"anchor_id": "s_bad", "semantic_class": "chair_seat", "metric_target_m": 0.45, "observed_raw_value": 1.90},
        ]
        res_s = calibrate_depth_with_anchors(dict_obs, mode="scale_only", inlier_threshold_m=0.10)
        self.assertEqual(res_s.mode, "scale_only")
        self.assertAlmostEqual(res_s.shift, 0.0, places=6)
        self.assertAlmostEqual(res_s.scale, scale_true, delta=0.02)
        self.assertNotIn("s_bad", res_s.inlier_ids)

        # 2. disparity_affine: metric = 1 / (a * raw + b)
        a_true, b_true = 0.80, 0.15
        depths = [0.50, 0.75, 1.20, 2.03, 2.44]
        disp_obs = [
            MetricAnchorObservation(
                anchor_id=f"d{i}",
                semantic_class="desk_top",
                metric_target_m=z,
                observed_raw_value=((1.0 / z) - b_true) / a_true,
                confidence=0.90,
            )
            for i, z in enumerate(depths)
        ]
        disp_obs.append(
            MetricAnchorObservation(
                anchor_id="d_bad",
                semantic_class="desk_top",
                metric_target_m=0.74,
                observed_raw_value=0.05,
                confidence=0.80,
            )
        )
        res_d = calibrate_depth_with_anchors(disp_obs, mode="disparity_affine", inlier_threshold_m=0.10)
        self.assertEqual(res_d.mode, "disparity_affine")
        self.assertEqual(res_d.inlier_count, 5)
        self.assertNotIn("d_bad", res_d.inlier_ids)
        self.assertAlmostEqual(res_d.scale, a_true, delta=0.03)
        self.assertAlmostEqual(res_d.shift, b_true, delta=0.03)
        self.assertAlmostEqual(res_d.apply_to_value(((1.0 / 1.50) - b_true) / a_true), 1.50, delta=0.02)

    def test_degenerate_and_single_anchor_fallbacks(self) -> None:
        empty = calibrate_depth_with_anchors([], mode="affine")
        self.assertEqual(empty.mode, "scale_only")
        self.assertEqual(empty.scale, 1.0)
        self.assertEqual(empty.inlier_count, 0)

        single = calibrate_depth_with_anchors(
            [
                MetricAnchorObservation(
                    anchor_id="only_one",
                    semantic_class="door_standard",
                    metric_target_m=2.03,
                    observed_raw_value=1.015,
                )
            ],
            mode="affine",
        )
        self.assertEqual(single.mode, "scale_only")
        self.assertAlmostEqual(single.scale, 2.0, delta=0.01)
        self.assertEqual(single.shift, 0.0)
        self.assertEqual(single.inlier_count, 1)

    def test_apply_calibration_to_point_cloud_all_and_z_only(self) -> None:
        cal = DepthCalibrationResult(
            scale=2.0,
            shift=0.10,
            mode="affine",
            inlier_count=3,
            total_anchors=3,
            inlier_ids=["a", "b", "c"],
            rmse_m=0.01,
            max_abs_error_m=0.02,
            confidence_score=0.92,
            anchors_used=[],
        )
        pts = [[1.0, -2.0, 0.50], [0.5, 0.5, 1.00]]
        pts_all = apply_calibration_to_point_cloud(pts, cal, axis="all")
        self.assertAlmostEqual(pts_all[0][0], 2.0)
        self.assertAlmostEqual(pts_all[0][1], -4.0)
        self.assertAlmostEqual(pts_all[0][2], 1.10)

        pts_z = apply_calibration_to_point_cloud(pts, cal.to_dict(), axis="z_only")
        self.assertAlmostEqual(pts_z[0][0], 1.0)
        self.assertAlmostEqual(pts_z[0][1], -2.0)
        self.assertAlmostEqual(pts_z[0][2], 1.10)

    def test_detect_geometric_metric_anchors_from_sample_scan_and_cloud(self) -> None:
        raw = generate_sample_apartment_scan()
        anchors = detect_geometric_metric_anchors(raw)
        classes = {a.semantic_class for a in anchors}
        self.assertGreaterEqual(len(anchors), 4)
        self.assertIn("ceiling_standard", classes)
        self.assertIn("desk_top", classes)
        self.assertIn("bed_mattress", classes)
        self.assertIn("door_standard", classes)

        # Raw point cloud with non-zero floor_z offset
        cloud = [
            [x * 0.1, y * 0.1, 1.0 + 0.74]
            for x in range(10)
            for y in range(6)
        ] + [
            [2.0 + x * 0.1, y * 0.1, 1.0 + 2.45]
            for x in range(12)
            for y in range(12)
        ]
        cloud_anchors = detect_geometric_metric_anchors(cloud, floor_z=1.0)
        cloud_classes = {a.semantic_class for a in cloud_anchors}
        self.assertIn("desk_top", cloud_classes)
        self.assertIn("ceiling_standard", cloud_classes)

    def test_accidental_rulers_and_map_scale_fusion(self) -> None:
        true_scale = 1.25
        # Tight exact rulers + loose noisy chair + outlier
        r_can = register_accidental_ruler(
            "desk_01", "soda_can", "height", observed_raw=0.122 / true_scale
        )
        r_door = register_accidental_ruler(
            "door_01", "interior_doorframe", "height", observed_raw=2.032 / true_scale
        )
        r_plate = register_accidental_ruler(
            "wall_01", "outlet_switch_plate", "height", observed_raw=0.114 / true_scale
        )
        r_chair_noisy = register_accidental_ruler(
            "chair_01", "chair_seat", "height", observed_raw=0.49 / true_scale
        )
        r_outlier = register_accidental_ruler(
            "bad_01", "desk_top", "height", observed_raw=2.10
        )

        self.assertAlmostEqual(r_can.sigma_m, 0.0015, places=4)
        self.assertAlmostEqual(r_plate.metric_target_m, 0.114, places=3)
        self.assertIs(INDOOR_RULER_PRIORS, ANCHOR_PRIORS)
        self.assertAlmostEqual(INDOOR_RULER_PRIORS["soda_can"]["expected_m"], 0.122, places=3)
        r_alias = register_accidental_ruler(
            cluster_id="paper_01",
            ruler_class="us_letter_paper",
            axis="span_3d",
            observed_raw_m=0.2794 / true_scale,
            endpoints_2d=[[100.0, 200.0], [180.0, 290.0]],
        )
        self.assertEqual(r_alias.measure_kind, "span_size")
        self.assertEqual(r_alias.bbox_2d, (100.0, 200.0, 180.0, 290.0))

        fused = solve_map_scale([r_can, r_door, r_plate, r_chair_noisy, r_outlier])
        self.assertAlmostEqual(fused.scale, true_scale, delta=0.015)
        self.assertLess(fused.scale_uncertainty, 0.025)
        self.assertFalse(fused.needs_ruler_nbv)
        self.assertNotIn(r_outlier.anchor_id, fused.inlier_ids)
        self.assertIn(r_can.anchor_id, fused.inlier_ids)
        self.assertIn(r_door.anchor_id, fused.inlier_ids)

        # Loose-only single ruler still asks for NBV scale lock
        loose_only = solve_map_scale(
            [register_accidental_ruler("c1", "chair_seat", "height", observed_raw=0.45)]
        )
        self.assertTrue(loose_only.needs_ruler_nbv)
        self.assertIn("doorframe", loose_only.nbv_cue.lower())

    def test_align_scan_to_doorframe_persistent_origin(self) -> None:
        # Doorframe rotated 90 deg at x=2.0, y in [1.0, 1.813] -> midpoint (2.0, 1.4065)
        scan = {
            "coord_system": "blender_z_up",
            "walkable": [[2.0, 1.4065], [2.0, 2.4065]],
            "depth_points": [[2.0, 1.0, 2.03], [2.0, 1.813, 2.03]],
            "stations": [
                {
                    "id": "desk_1",
                    "label": "desk",
                    "center": [3.0, 1.4065],
                    "size": [1.0, 0.6, 0.74],
                    "z_min": 0.0,
                    "z_max": 0.74,
                    "yaw_rad": math.pi / 2.0,
                }
            ],
        }
        aligned = align_scan_to_doorframe(
            scan, corner_a_xy=(2.0, 1.0), corner_b_xy=(2.0, 1.813), expected_width_m=0.813
        )
        self.assertAlmostEqual(aligned["observed_width_m"], 0.813, places=3)
        self.assertTrue(aligned["scale_consistent"])
        self.assertAlmostEqual(aligned["scale_ratio"], 1.0, delta=0.005)
        # First walkable point was at doorframe midpoint -> now at (0, 0)
        w0 = aligned["aligned_scan"]["walkable"][0]
        self.assertAlmostEqual(w0["x"], 0.0, delta=1e-3)
        self.assertAlmostEqual(w0["y"], 0.0, delta=1e-3)
        # Depth points at the two jambs now sit at (-0.4065, 0) and (+0.4065, 0)
        dp0, dp1 = aligned["aligned_scan"]["depth_points"]
        self.assertAlmostEqual(dp0[0], -0.4065, delta=1e-3)
        self.assertAlmostEqual(dp0[1], 0.0, delta=1e-3)
        self.assertAlmostEqual(dp1[0], 0.4065, delta=1e-3)
        self.assertAlmostEqual(dp1[1], 0.0, delta=1e-3)
        # Station yaw rotated by -pi/2 -> 0.0
        self.assertAlmostEqual(aligned["aligned_scan"]["stations"][0]["yaw_rad"], 0.0, delta=1e-3)


class TestHeadroomToySoldierAndCalibrationGate(unittest.TestCase):
    def test_sample_apartment_headroom_analysis(self) -> None:
        raw = generate_sample_apartment_scan()
        analysis = analyze_walkable_headroom(raw, BlockoutParams(cell_size=0.10))
        self.assertIsInstance(analysis, HeadroomAnalysis)
        self.assertAlmostEqual(analysis.ceiling_height_m, 2.50, delta=0.15)
        self.assertGreater(analysis.standing_walkable_area_m2, 10.0)
        self.assertEqual(analysis.blocked_headroom_cells, 0)
        self.assertGreater(analysis.min_corridor_width_m, 0.35)
        self.assertGreater(analysis.under_furniture_clearance_area_m2, 0.0)
        self.assertGreater(analysis.toy_soldier_under_furniture_area_m2, 0.0)
        self.assertGreater(len(analysis.furniture_clearances), 0)
        self.assertGreater(analysis.quality_score, 0.5)
        self.assertLessEqual(analysis.quality_score, 1.0)

        # Doorway portal & under-furniture clearance blocks present
        kinds = {b.kind for b in analysis.overhang_blocks}
        self.assertIn("doorway_portal", kinds)
        self.assertIn("under_furniture_clearance", kinds)
        for blk in analysis.overhang_blocks:
            self.assertIsInstance(blk, VerticalSpanBlock)
            if blk.kind in ("doorway_portal", "under_furniture_clearance", "overhang"):
                self.assertGreater(blk.z_min, 0.0)
                self.assertAlmostEqual(blk.headroom_below_m, blk.z_min, delta=0.05)

        # Fog-of-War occupancy & NBV prompts emitted for top-only scanned furniture
        self.assertEqual(OCC_UNKNOWN, -1)
        self.assertEqual(OCC_EMPTY, 0)
        self.assertEqual(OCC_SOLID, 1)
        self.assertGreater(analysis.occupancy_summary["empty_cells"], 0)
        self.assertGreater(analysis.occupancy_summary["unknown_cells"], 0)
        self.assertGreater(len(analysis.nbv_prompts), 0)
        self.assertIn("Fog of War", analysis.nbv_prompts[0]["prompt"])

        # JSON serialization check
        payload = analysis.to_dict()
        serialized = json.dumps(payload)
        self.assertIn("standing_walkable_area_m2", serialized)
        self.assertIn("nbv_prompts", serialized)

    def test_overhangs_crouch_blocked_and_toy_soldier_stations(self) -> None:
        # Build synthetic room with:
        # - Open walking strip along y=0..4, x=0
        # - Doorway lintel at y=1.0 (z_min=2.03 -> standing walkable!)
        # - Low beam at y=2.0 (z_min=1.30 -> crouch_only!)
        # - Very low overhang at y=3.0 (z_min=0.55 -> blocked headroom!)
        # - Raised desk station & raised couch (z_min=0.14m -> toy-soldier crawlspace!)
        walkable = [[0.0, y * 0.2] for y in range(21)]
        depth_points = []
        # High doorway lintel directly over walkable (x=-0.2..0.2, y=1.0)
        for ix in (-0.15, -0.05, 0.05, 0.15):
            depth_points.append([ix, 1.0, 2.05])
            depth_points.append([ix, 1.0, 2.45])
            # Low overhang requiring crouch
            depth_points.append([ix, 2.0, 1.30])
            depth_points.append([ix, 2.0, 1.80])
            # Very low blocker over walkable
            depth_points.append([ix, 3.0, 0.55])
            depth_points.append([ix, 3.0, 0.85])
        # Wall to set ceiling at 2.50m
        for y in range(21):
            depth_points.append([-0.8, y * 0.2, 2.50])
            depth_points.append([1.8, y * 0.2, 2.50])

        raw = {
            "coord_system": "blender_z_up",
            "walkable": walkable,
            "depth_points": depth_points,
            "stations": [
                {
                    "id": "obj_desk",
                    "label": "desk",
                    "center": [1.1, 1.0],
                    "size": [0.8, 0.6, 0.74],
                    "z_min": 0.0,
                    "z_max": 0.74,
                },
                {
                    "id": "obj_couch",
                    "label": "couch",
                    "center": [1.1, 2.6],
                    "size": [0.8, 1.2, 0.70],
                    "z_min": 0.14,
                    "z_max": 0.84,
                },
            ],
        }
        res = analyze_walkable_headroom(
            raw,
            params={"cell_size": 0.10},
            agent_height_m=1.75,
            crouch_height_m=0.90,
            toy_soldier_height_m=0.11,
            toy_soldier_radius_m=0.035,
        )
        self.assertGreater(res.standing_walkable_area_m2, 0.5)
        self.assertGreater(res.crouch_only_area_m2, 0.0)
        self.assertGreater(res.blocked_headroom_cells, 0)
        self.assertGreater(res.under_furniture_clearance_area_m2, 0.0)
        self.assertGreater(res.toy_soldier_under_furniture_area_m2, 0.8)
        self.assertTrue(any("blocked headroom" in w for w in res.warnings))
        self.assertTrue(any("crouching" in w for w in res.warnings))

        fc_by_id = {fc["id"]: fc for fc in res.furniture_clearances}
        self.assertTrue(fc_by_id["obj_couch"]["toy_soldier_passable_under"])
        self.assertTrue(fc_by_id["obj_desk"]["toy_soldier_passable_under"])
        self.assertAlmostEqual(fc_by_id["obj_desk"]["headroom_above_m"], 2.50 - 0.74, delta=0.15)

    def test_fog_of_war_clears_when_low_z_rays_arrive(self) -> None:
        base_scan = {
            "coord_system": "blender_z_up",
            "walkable": [[0.0, 0.0], [0.0, 1.0]],
            "depth_points": [
                [0.8 + dx * 0.1, 0.4 + dy * 0.1, 0.74]
                for dx in range(5)
                for dy in range(5)
            ],
        }
        before = analyze_walkable_headroom(base_scan, BlockoutParams(cell_size=0.10))
        self.assertEqual(len(before.furniture_clearances), 1)
        self.assertAlmostEqual(before.furniture_clearances[0]["unknown_under_ratio"], 1.0, places=2)
        self.assertGreater(len(before.nbv_prompts), 0)

        # Now add low-Z floor/leg rays under the desk footprint
        with_low_z = dict(base_scan)
        with_low_z["depth_points"] = list(base_scan["depth_points"]) + [
            [0.8 + dx * 0.1, 0.4 + dy * 0.1, 0.05]
            for dx in range(5)
            for dy in range(5)
        ]
        after = analyze_walkable_headroom(with_low_z, BlockoutParams(cell_size=0.10))
        self.assertAlmostEqual(after.furniture_clearances[0]["unknown_under_ratio"], 0.0, places=2)
        self.assertEqual(len(after.nbv_prompts), 0)

    def test_ray_consistency_moved_clusters_and_calibration_gate(self) -> None:
        scan = {
            "coord_system": "blender_z_up",
            "walkable": [[0.0, 0.0], [0.0, 1.0]],
            "depth_points": [
                [1.0 + dx * 0.1, 0.5 + dy * 0.1, 0.80]
                for dx in range(5)
                for dy in range(5)
            ],
        }
        # Consistent ray hitting the obstacle at z=0.80
        good_diag = compute_ray_consistency_error(
            scan, [{"origin": [0.0, 0.5, 1.2], "hit": [1.2, 0.7, 0.80]}]
        )
        self.assertLess(good_diag["ray_error_m"], 0.10)
        self.assertEqual(good_diag["punch_through_count"], 0)

        # Punch-through ray passing right through where the chair used to be (now hits wall at x=2.5)
        punch_rays = [
            {"origin": [0.0, 0.6, 0.40], "hit": [2.5, 0.6, 0.40]},
            {"origin": [0.0, 0.7, 0.40], "hit": [2.5, 0.7, 0.40]},
            {"origin": [0.0, 0.8, 0.40], "hit": [2.5, 0.8, 0.40]},
        ]
        bad_diag = compute_ray_consistency_error(scan, punch_rays)
        self.assertGreater(bad_diag["punch_through_count"], 0)
        self.assertGreater(bad_diag["ray_error_m"], 0.10)

        prev_clusters = [
            {
                "cluster_id": "chair_moved",
                "bounds": {"min_x": 1.0, "max_x": 1.5, "min_y": 0.5, "max_y": 1.0, "z_min": 0.0, "z_max": 0.85},
            },
            {
                "cluster_id": "desk_static",
                "bounds": {"min_x": -2.0, "max_x": -1.2, "min_y": 2.0, "max_y": 2.6, "z_min": 0.0, "z_max": 0.74},
            },
        ]
        moved = detect_moved_clusters(prev_clusters, punch_rays, timestamp_ms=1766421045000)
        self.assertEqual(len(moved), 1)
        self.assertEqual(moved[0]["cluster_id"], "chair_moved")
        self.assertEqual(moved[0]["event"], "invalidated_moved")
        self.assertEqual(moved[0]["timestamp_ms"], 1766421045000)
        self.assertGreaterEqual(moved[0]["punch_through_ratio"], 0.5)

        # Calibration gate: below threshold -> not triggered
        gate_skip = check_calibration_gate(
            prev_pose={"x": 0.0, "y": 0.0, "yaw_deg": 10.0},
            curr_pose={"x": 0.08, "y": 0.05, "yaw_deg": 18.0},
            scan=scan,
        )
        self.assertFalse(gate_skip["triggered"])

        # Calibration gate: >= 20cm movement -> triggered with moved_clusters & NBV prompts
        gate_fire = check_calibration_gate(
            prev_pose={"x": 0.0, "y": 0.0, "yaw_deg": 10.0},
            curr_pose={"x": 0.25, "y": 0.0, "yaw_deg": 12.0},
            scan=scan,
            camera_rays_or_samples=punch_rays,
            prev_clusters=prev_clusters,
            timestamp_ms=1766421045000,
        )
        self.assertTrue(gate_fire["triggered"])
        self.assertGreater(gate_fire["ray_error_m"], 0.0)
        self.assertEqual(len(gate_fire["moved_clusters"]), 1)
        self.assertEqual(gate_fire["moved_clusters"][0]["cluster_id"], "chair_moved")

        # Calibration gate: >= 15 deg rotation (wrapping across 360->0 boundary)
        gate_rot = check_calibration_gate(
            prev_pose={"x": 0.0, "y": 0.0, "yaw_deg": 355.0},
            curr_pose={"x": 0.0, "y": 0.0, "yaw_deg": 12.0},
            scan=scan,
        )
        self.assertTrue(gate_rot["triggered"])
        self.assertAlmostEqual(gate_rot["rotation_deg"], 17.0, places=2)


if __name__ == "__main__":
    unittest.main()
