"""Unit tests for doom_core.py (schema, transforms, greedy OOB, compound colliders, OBB raycast)."""

from __future__ import annotations

import math
import unittest

from doom_core import (
    CELL_OOB,
    CELL_WALKABLE,
    BlockoutParams,
    BoxFeature,
    HeightSector,
    apply_scan_delta,
    decompose_box_feature,
    decompose_height_sector,
    generate_sample_apartment_scan,
    normalize_scan,
    raycast_colliders,
    solve_blockout,
    webxr_xz_to_blender_xy,
)


class TestDoomCore(unittest.TestCase):
    def test_webxr_to_blender_coord_transform(self) -> None:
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

        stats = solved.stats()
        self.assertGreater(stats["compression_ratio"], 15.0)
        self.assertGreater(stats["walkable_area_m2"], 8.0)

    def test_capsule_sweep_bridges_fast_walk_steps(self) -> None:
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
        mid_gx = int(math.floor((0.45 - solved.origin_x) / solved.cell_size))
        mid_gy = int(math.floor((0.0 - solved.origin_y) / solved.cell_size))
        self.assertEqual(solved.grid[mid_gy][mid_gx], CELL_WALKABLE)

    def test_central_oob_island_preserved(self) -> None:
        sample = normalize_scan(generate_sample_apartment_scan())
        solved = solve_blockout(sample, BlockoutParams(cell_size=0.25))
        gx = int(math.floor((1.45 - solved.origin_x) / solved.cell_size))
        gy = int(math.floor((3.55 - solved.origin_y) / solved.cell_size))
        self.assertEqual(solved.grid[gy][gx], CELL_OOB)

    def test_station_modes(self) -> None:
        sample = normalize_scan(generate_sample_apartment_scan())
        sep = solve_blockout(sample, BlockoutParams(station_mode="separate"))
        merged = solve_blockout(sample, BlockoutParams(station_mode="merge_into_oob"))
        ignored = solve_blockout(sample, BlockoutParams(station_mode="ignore"))

        self.assertEqual(len(sep.stations), 5)  # 3 stations + 2 furniture in Drop 1 sample
        self.assertEqual(len(merged.stations), 0)
        self.assertEqual(len(ignored.stations), 0)
        self.assertGreater(merged.stats()["oob_cells"], sep.stats()["oob_cells"])

    def test_walls_only_mode_reduces_oob_area(self) -> None:
        sample = normalize_scan(generate_sample_apartment_scan())
        ice = solve_blockout(sample, BlockoutParams(oob_mode="iceblock", oob_margin=1.5))
        walls = solve_blockout(sample, BlockoutParams(oob_mode="walls_only", oob_margin=1.5))
        self.assertLess(sum(r.area for r in walls.oob_rects), sum(r.area for r in ice.oob_rects))

    def test_chair_compound_collider_leaves_air_above_seat_open(self) -> None:
        """Grapple ray passing horizontally above the chair seat must NOT clip front air — it hits the backrest!"""
        chair = BoxFeature(
            id="chair_1",
            label="station",
            kind="chair",
            x=0.0,
            y=0.0,
            z=0.0,
            size_x=0.72,
            size_y=0.72,
            size_z=0.90,
            yaw_rad=0.0,
            clearance_bottom=0.44,
            seat_height=0.46,
        )
        boxes, _ = decompose_box_feature(chair, lod=1)
        # Ray fired along +Y at z = 0.70m (above 0.46m seat, below 0.90m backrest top)
        hit = raycast_colliders(origin=(0.0, -2.0, 0.70), direction=(0.0, 1.0, 0.0), colliders=boxes)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["collider"].part, "backrest")
        # Distance should pass all the way across the open seat (~2.26m) instead of clipping front edge (1.64m)!
        self.assertGreater(hit["distance"], 2.15)

    def test_bed_compound_collider_allows_ferret_tunnel_underneath(self) -> None:
        """A ray at z = 0.12m through the center under a bed with 0.26m clearance must pass cleanly underneath."""
        bed = BoxFeature(
            id="bed_1",
            label="station",
            kind="bed",
            x=0.0,
            y=0.0,
            z=0.0,
            size_x=1.55,
            size_y=2.00,
            size_z=0.65,
            yaw_rad=0.0,
            clearance_bottom=0.26,
        )
        boxes, pockets = decompose_box_feature(bed, lod=1)
        self.assertEqual(len(pockets), 1)
        self.assertEqual(pockets[0].kind, "under_bed")
        # Ray shooting along +X right through center crawlspace at z=0.12m should hit NOTHING!
        hit_under = raycast_colliders(origin=(-2.0, 0.0, 0.12), direction=(1.0, 0.0, 0.0), colliders=boxes)
        self.assertIsNone(hit_under)
        # Ray shooting at z=0.45m MUST hit the mattress!
        hit_mattress = raycast_colliders(origin=(-2.0, 0.0, 0.45), direction=(1.0, 0.0, 0.0), colliders=boxes)
        self.assertIsNotNone(hit_mattress)
        self.assertEqual(hit_mattress["collider"].part, "mattress")

    def test_closet_height_sector_emits_lintel_shelf_and_grapple_rod(self) -> None:
        closet = HeightSector(
            id="closet_1",
            kind="closet",
            x=2.0,
            y=3.0,
            size_x=1.40,
            size_y=0.85,
            floor_z=0.0,
            ceiling_z=2.05,
            shelf_z=1.72,
            rod_z=1.58,
        )
        boxes, pockets = decompose_height_sector(closet, oob_height=2.60)
        parts = {b.part for b in boxes}
        self.assertEqual(parts, {"lintel", "closet_shelf", "grapple_rod"})
        self.assertEqual(len(pockets), 1)
        self.assertEqual(pockets[0].kind, "closet_alcove")

    def test_delta_scan_merge_and_ar_feedback(self) -> None:
        base = {"floor_y": -1.2, "walkable": [{"x": 0.0, "z": 0.0, "r": 0.34, "source": "phone"}]}
        merged = apply_scan_delta(
            base,
            {
                "walkable_append": [
                    {"x": 0.0, "z": -0.5, "r": 0.34, "source": "phone"},
                    {"x": 0.5, "z": -0.5, "r": 0.34, "source": "phone"},
                ],
                "measured_ceiling_z": 2.45,
            },
        )
        self.assertEqual(len(merged["walkable"]), 3)
        self.assertAlmostEqual(merged["measured_ceiling_z"], 2.45)

        solved = solve_blockout(normalize_scan(merged))
        self.assertAlmostEqual(solved.params.oob_height, 2.45)
        ar = solved.to_ar_feedback_dict()
        self.assertGreater(len(ar["walls"]), 0)
        self.assertAlmostEqual(ar["floor_y"], -1.2)

    def test_empty_scan_handled_gracefully(self) -> None:
        solved = solve_blockout(normalize_scan({}), BlockoutParams())
        self.assertGreaterEqual(solved.nx, 3)
        self.assertGreaterEqual(solved.ny, 3)
        self.assertGreater(len(solved.oob_rects), 0)


if __name__ == "__main__":
    unittest.main()
