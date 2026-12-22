"""Unit tests for clean 2.5D WALKABLE + OOB_HEIGHT doom_core.py solver."""

from __future__ import annotations

import math
import unittest

from doom_core import (
    CELL_MEASURED_OOB,
    CELL_WALKABLE,
    BlockoutParams,
    apply_scan_delta,
    generate_sample_apartment_scan,
    ingest_point_cloud_to_depth_points,
    normalize_scan,
    solve_heightmap,
    webxr_xz_to_blender_xy,
)


class TestDoomCore25D(unittest.TestCase):
    def test_webxr_to_blender_coord_transform(self) -> None:
        bx, by = webxr_xz_to_blender_xy(1.5, -2.25)
        self.assertAlmostEqual(bx, 1.5)
        self.assertAlmostEqual(by, 2.25)

    def test_sample_apartment_produces_distinct_real_heights(self) -> None:
        raw = generate_sample_apartment_scan()
        solved = solve_heightmap(normalize_scan(raw), BlockoutParams(cell_size=0.10))
        stats = solved.stats()

        self.assertEqual(stats["cell_size_m"], 0.10)
        self.assertGreaterEqual(stats["distinct_height_levels"], 5)
        self.assertAlmostEqual(stats["max_measured_height_m"], 2.50, delta=0.11)
        self.assertGreater(stats["measured_oob_blocks"], 0)
        self.assertGreater(stats["walkable_area_m2"], 10.0)

        # Verify exact heights at known furniture spots (WebXR (x, z) -> Blender (x, -z))
        def height_at(bx: float, by: float) -> float:
            gx = int(math.floor((bx - solved.origin_x) / solved.cell_size))
            gy = int(math.floor((by - solved.origin_y) / solved.cell_size))
            return solved.cell_z_max[gy][gx]

        # Coffee table at WebXR (1.5, -3.5) -> Blender (1.5, 3.5), height ~0.45m
        self.assertAlmostEqual(height_at(1.5, 3.5), 0.45, delta=0.11)
        # Couch at WebXR (1.5, -4.85) -> Blender (1.5, 4.85), height ~0.85m
        self.assertAlmostEqual(height_at(1.5, 4.85), 0.85, delta=0.11)
        # Bed at WebXR (6.1, -3.0) -> Blender (6.1, 3.0), height ~0.60m
        self.assertAlmostEqual(height_at(6.1, 3.0), 0.60, delta=0.11)
        # West wall at WebXR (-0.55, -3.0) -> Blender (-0.55, 3.0), height ~2.50m
        self.assertAlmostEqual(height_at(-0.55, 3.0), 2.50, delta=0.11)

    def test_greedy_height_merge_exact_coverage_no_overlap(self) -> None:
        raw = generate_sample_apartment_scan()
        solved = solve_heightmap(
            normalize_scan(raw),
            BlockoutParams(cell_size=0.10, unmeasured_oob_mode="none"),
        )
        covered = [[0] * solved.nx for _ in range(solved.ny)]
        for blk in solved.oob_blocks:
            self.assertTrue(blk.measured)
            for gy in range(blk.gy, blk.gy + blk.gh):
                for gx in range(blk.gx, blk.gx + blk.gw):
                    self.assertEqual(solved.cell_kind[gy][gx], CELL_MEASURED_OOB)
                    self.assertAlmostEqual(solved.cell_z_max[gy][gx], blk.z_max, places=3)
                    covered[gy][gx] += 1

        for gy in range(solved.ny):
            for gx in range(solved.nx):
                expected = 1 if solved.cell_kind[gy][gx] == CELL_MEASURED_OOB else 0
                self.assertEqual(covered[gy][gx], expected)

    def test_percentile_rejects_single_depth_outlier_spike(self) -> None:
        # 9 real hits at 0.80m (couch) + 1 noisy spike at 2.70m -> 90th percentile ignores spike
        depth_pts = [[1.05, -1.05, 0.80]] * 9 + [[1.05, -1.05, 2.70]]
        raw = {
            "walkable": [[0.0, 0.0]],
            "depth_points": depth_pts,
        }
        solved = solve_heightmap(
            normalize_scan(raw),
            BlockoutParams(cell_size=0.10, height_percentile=0.85, smooth_heights=False),
        )
        gx = int(math.floor((1.05 - solved.origin_x) / solved.cell_size))
        gy = int(math.floor((1.05 - solved.origin_y) / solved.cell_size))
        self.assertAlmostEqual(solved.cell_z_max[gy][gx], 0.80, delta=0.05)

    def test_walkable_always_wins_over_stray_depth_hits(self) -> None:
        raw = {
            "walkable": [[0.0, 0.0], [0.0, -0.5]],
            "depth_points": [[0.0, -0.25, 1.50]],  # stray hand/body depth right on walk path
        }
        solved = solve_heightmap(normalize_scan(raw), BlockoutParams(cell_size=0.10))
        gx = int(math.floor((0.0 - solved.origin_x) / solved.cell_size))
        gy = int(math.floor((0.25 - solved.origin_y) / solved.cell_size))
        self.assertEqual(solved.cell_kind[gy][gx], CELL_WALKABLE)

    def test_delta_merge_and_point_cloud_ingest(self) -> None:
        base = {"floor_y": -1.2, "walkable": [[0.0, 0.0]], "depth_points": []}
        merged = apply_scan_delta(
            base,
            {
                "walkable_append": [{"x": 0.0, "z": -0.4, "r": 0.28}],
                "depth_append": [[0.8, -0.4, 0.75], [0.85, -0.4, 0.75]],
            },
        )
        self.assertEqual(len(merged["walkable"]), 2)
        self.assertEqual(len(merged["depth_points"]), 2)

        # Offline Blender Z-up point cloud ingest
        ingested = ingest_point_cloud_to_depth_points(
            [[1.0, 2.0, 0.02], [1.0, 2.0, 0.85], [1.0, 2.0, 2.40]],
            floor_z=0.0,
            coord_system="blender_z_up",
        )
        self.assertEqual(len(ingested), 2)  # 0.02m below 4" threshold filtered out
        self.assertEqual(ingested[0], [1.0, -2.0, 0.85])

    def test_empty_scan_handled_gracefully(self) -> None:
        solved = solve_heightmap(normalize_scan({}), BlockoutParams())
        self.assertGreaterEqual(solved.nx, 3)
        self.assertGreaterEqual(solved.ny, 3)


if __name__ == "__main__":
    unittest.main()
