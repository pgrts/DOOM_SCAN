"""Unit tests for doom_core.py (schema, transforms, capsules, greedy OOB iceblocks)."""

from __future__ import annotations

import math
import unittest

from doom_core import (
    CELL_OOB,
    CELL_WALKABLE,
    BlockoutParams,
    generate_sample_apartment_scan,
    greedy_merge_rectangles,
    normalize_scan,
    solve_blockout,
    webxr_xz_to_blender_xy,
)


class TestDoomCore(unittest.TestCase):
    def test_webxr_to_blender_coord_transform(self) -> None:
        # WebXR +X -> Blender +X; WebXR -Z (forward) -> Blender +Y (forward)
        bx, by = webxr_xz_to_blender_xy(1.5, -2.25)
        self.assertAlmostEqual(bx, 1.5)
        self.assertAlmostEqual(by, 2.25)

    def test_legacy_starter_schema_compatibility(self) -> None:
        raw = {
            "floor_y": -1.2,
            "walkable": [[0.0, 0.0], [0.0, -0.5], [0.5, -0.5]],
            "stations": [
                {
                    "id": "station_1",
                    "class": "chair",
                    "center": [0.8, -0.5],
                    "size": [0.8, 0.8, 0.85],
                    "yaw_rad": 0.25,
                }
            ],
        }
        scan = normalize_scan(raw)
        self.assertEqual(len(scan.walkable), 3)
        self.assertEqual(len(scan.stations), 1)
        self.assertAlmostEqual(scan.walkable[1].y, 0.5)
        self.assertAlmostEqual(scan.stations[0].x, 0.8)
        self.assertAlmostEqual(scan.stations[0].y, 0.5)

    def test_greedy_merge_exact_coverage_and_no_overlap(self) -> None:
        sample = normalize_scan(generate_sample_apartment_scan())
        solved = solve_blockout(sample, BlockoutParams(cell_size=0.25))

        # Verify every OOB cell is covered by exactly ONE OOB iceblock rect
        covered_oob = [[0] * solved.nx for _ in range(solved.ny)]
        for r in solved.oob_rects:
            for gy in range(r.gy, r.gy + r.gh):
                for gx in range(r.gx, r.gx + r.gw):
                    self.assertEqual(solved.grid[gy][gx], CELL_OOB)
                    covered_oob[gy][gx] += 1

        for gy in range(solved.ny):
            for gx in range(solved.nx):
                expected = 1 if solved.grid[gy][gx] == CELL_OOB else 0
                self.assertEqual(covered_oob[gy][gx], expected)

        # Verify every walkable cell is covered by exactly ONE walkable rect
        covered_walk = [[0] * solved.nx for _ in range(solved.ny)]
        for r in solved.walkable_rects:
            for gy in range(r.gy, r.gy + r.gh):
                for gx in range(r.gx, r.gx + r.gw):
                    self.assertEqual(solved.grid[gy][gx], CELL_WALKABLE)
                    covered_walk[gy][gx] += 1

        for gy in range(solved.ny):
            for gx in range(solved.nx):
                expected = 1 if solved.grid[gy][gx] == CELL_WALKABLE else 0
                self.assertEqual(covered_walk[gy][gx], expected)

        # Compression should dramatically beat raw voxels
        stats = solved.stats()
        self.assertGreater(stats["compression_ratio"], 15.0)
        self.assertGreater(stats["walkable_area_m2"], 8.0)

    def test_capsule_sweep_bridges_fast_walk_steps(self) -> None:
        # Two points 0.9m apart with 0.30m radius would leave a gap without capsule sweeping
        raw = {
            "walkable": [
                {"x": 0.0, "z": 0.0, "r": 0.30, "source": "phone"},
                {"x": 0.9, "z": 0.0, "r": 0.30, "source": "phone"},
            ]
        }
        solved = solve_blockout(
            normalize_scan(raw),
            BlockoutParams(cell_size=0.15, walkable_radius=0.30, capsule_max_step=1.2),
        )
        # Midpoint (x=0.45, y=0.0) must be carved walkable
        mid_gx = int(math.floor((0.45 - solved.origin_x) / solved.cell_size))
        mid_gy = int(math.floor((0.0 - solved.origin_y) / solved.cell_size))
        self.assertEqual(solved.grid[mid_gy][mid_gx], CELL_WALKABLE)

    def test_central_oob_island_preserved(self) -> None:
        # Walking in a loop around an unwalked center preserves the central OOB island
        sample = normalize_scan(generate_sample_apartment_scan())
        solved = solve_blockout(sample, BlockoutParams(cell_size=0.25))
        # Coffee table is at WebXR (1.45, -3.55) -> Blender (1.45, 3.55)
        gx = int(math.floor((1.45 - solved.origin_x) / solved.cell_size))
        gy = int(math.floor((3.55 - solved.origin_y) / solved.cell_size))
        self.assertEqual(solved.grid[gy][gx], CELL_OOB)

    def test_station_modes(self) -> None:
        sample = normalize_scan(generate_sample_apartment_scan())
        sep = solve_blockout(sample, BlockoutParams(station_mode="separate"))
        merged = solve_blockout(sample, BlockoutParams(station_mode="merge_into_oob"))
        ignored = solve_blockout(sample, BlockoutParams(station_mode="ignore"))

        self.assertEqual(len(sep.stations), 3)
        self.assertEqual(len(merged.stations), 0)
        self.assertEqual(len(ignored.stations), 0)
        # Merging stations into OOB should have >= as many OOB cells as separate
        self.assertGreaterEqual(merged.stats()["oob_cells"], sep.stats()["oob_cells"])

    def test_walls_only_mode_reduces_oob_area(self) -> None:
        sample = normalize_scan(generate_sample_apartment_scan())
        ice = solve_blockout(sample, BlockoutParams(oob_mode="iceblock", oob_margin=1.5))
        walls = solve_blockout(sample, BlockoutParams(oob_mode="walls_only", oob_margin=1.5))
        ice_area = sum(r.area for r in ice.oob_rects)
        walls_area = sum(r.area for r in walls.oob_rects)
        self.assertLess(walls_area, ice_area)
        self.assertGreater(len(walls.oob_rects), 0)

    def test_empty_scan_handled_gracefully(self) -> None:
        solved = solve_blockout(normalize_scan({}), BlockoutParams())
        self.assertGreaterEqual(solved.nx, 3)
        self.assertGreaterEqual(solved.ny, 3)
        self.assertGreater(len(solved.oob_rects), 0)


if __name__ == "__main__":
    unittest.main()
