"""True 3D Ray-Carved Occupancy & Fog-of-War Voxel Grid (SOLID | EMPTY | UNKNOWN).

Replaces 2.5D heightmap guesses with real 3D camera-ray carving so open under-chair
and under-recliner crawlspaces (for 11cm gremlin/toy-soldier gameplay) are explicitly
distinguished from un-scanned UNKNOWN Fog-of-War pockets.

Pure Python stdlib (zero pip dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

OCC_UNKNOWN = -1
OCC_EMPTY = 0
OCC_SOLID = 1


@dataclass
class VoxelOccupancyGrid:
    voxel_size_m: float
    voxels: dict[tuple[int, int, int], int] = field(default_factory=dict)
    hit_counts: dict[tuple[int, int, int], int] = field(default_factory=dict)
    empty_counts: dict[tuple[int, int, int], int] = field(default_factory=dict)

    def world_to_key(self, x: float, y: float, z: float) -> tuple[int, int, int]:
        inv = 1.0 / self.voxel_size_m
        return (int(math.floor(x * inv)), int(math.floor(y * inv)), int(math.floor(z * inv)))

    def key_to_center(self, key: tuple[int, int, int]) -> tuple[float, float, float]:
        s = self.voxel_size_m
        return ((key[0] + 0.5) * s, (key[1] + 0.5) * s, (key[2] + 0.5) * s)

    def get_state(self, key: tuple[int, int, int]) -> int:
        return self.voxels.get(key, OCC_UNKNOWN)

    def analyze_gremlin_clearances(
        self,
        *,
        gremlin_height_m: float = 0.12,
        overhead_min_z_m: float = 0.25,
        overhead_max_z_m: float = 1.40,
    ) -> dict[str, Any]:
        """Find XY columns that have SOLID overhead furniture AND either:
        - confirmed EMPTY crawlspace below (true 11-12cm gremlin passable gap), OR
        - UNKNOWN Fog-of-War below (emits Next-Best-View cue to dip phone low).
        """
        s = self.voxel_size_m
        low_z_max_k = max(1, int(math.ceil(gremlin_height_m / s)))
        ov_min_k = max(low_z_max_k + 1, int(math.floor(overhead_min_z_m / s)))
        ov_max_k = int(math.ceil(overhead_max_z_m / s))

        # Collect all XY columns that have an elevated SOLID voxel (tabletop/seat/couch)
        overhead_cols: dict[tuple[int, int], int] = {}
        for (ix, iy, iz), state in self.voxels.items():
            if state == OCC_SOLID and ov_min_k <= iz <= ov_max_k:
                prev = overhead_cols.get((ix, iy))
                if prev is None or iz < prev:
                    overhead_cols[(ix, iy)] = iz

        passable_cols: list[dict[str, Any]] = []
        fog_cols: list[dict[str, Any]] = []
        solid_blocked_cols = 0

        for (ix, iy), lowest_solid_iz in overhead_cols.items():
            # Inspect voxels from floor (iz=0) up to lowest_solid_iz - 1
            has_solid_low = False
            empty_low = 0
            unknown_low = 0
            for iz in range(0, low_z_max_k):
                st = self.get_state((ix, iy, iz))
                if st == OCC_SOLID:
                    has_solid_low = True
                    break
                elif st == OCC_EMPTY:
                    empty_low += 1
                else:
                    unknown_low += 1

            cx = round((ix + 0.5) * s, 3)
            cy = round((iy + 0.5) * s, 3)
            clearance_m = round(lowest_solid_iz * s, 3)

            if has_solid_low:
                solid_blocked_cols += 1
            elif empty_low == low_z_max_k:
                passable_cols.append({"x": cx, "y": cy, "clearance_m": clearance_m})
            else:
                fog_cols.append(
                    {
                        "x": cx,
                        "y": cy,
                        "overhead_z_m": clearance_m,
                        "unknown_ratio": round(unknown_low / max(1, low_z_max_k), 3),
                    }
                )

        cell_area = s * s
        solid_count = sum(1 for v in self.voxels.values() if v == OCC_SOLID)
        empty_count = sum(1 for v in self.voxels.values() if v == OCC_EMPTY)

        nbv_cues: list[dict[str, Any]] = []
        if fog_cols:
            fx = sum(c["x"] for c in fog_cols) / len(fog_cols)
            fy = sum(c["y"] for c in fog_cols) / len(fog_cols)
            nbv_cues.append(
                {
                    "reason": "fog_of_war_under_furniture",
                    "target_xy": [round(fx, 3), round(fy, 3)],
                    "unknown_area_m2": round(len(fog_cols) * cell_area, 3),
                    "prompt": f"Dip phone to knee height near ({fx:.2f}, {fy:.2f}) to clear under-furniture Fog of War.",
                }
            )

        return {
            "voxel_size_m": s,
            "solid_voxels": solid_count,
            "empty_voxels": empty_count,
            "overhead_columns": len(overhead_cols),
            "gremlin_under_furniture_passable_m2": round(len(passable_cols) * cell_area, 4),
            "gremlin_fog_of_war_under_m2": round(len(fog_cols) * cell_area, 4),
            "solid_blocked_under_m2": round(solid_blocked_cols * cell_area, 4),
            "max_measured_under_clearance_m": round(
                max((c["clearance_m"] for c in passable_cols), default=0.0), 3
            ),
            "passable_samples": passable_cols[:60],
            "fog_samples": fog_cols[:60],
            "nbv_cues": nbv_cues,
        }


def build_voxel_occupancy(
    rays: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]],
    *,
    voxel_size_m: float = 0.04,
    extra_solid_points: Sequence[tuple[float, float, float]] | None = None,
    phone_free_positions: Sequence[tuple[float, float, float]] | None = None,
    phone_clear_radius_m: float = 0.12,
    max_z_m: float = 2.60,
    min_z_m: float = -0.05,
    min_solid_hits: int = 1,
) -> VoxelOccupancyGrid:
    """Carve a sparse 3D occupancy grid from camera rays `(cam_origin, hit_point)` in Blender Z-up.

    `phone_free_positions` carves a tight 3D sphere of guaranteed EMPTY space strictly around the
    physical 3D `(x, y, z)` path the phone moved through — never projecting down to the floor so
    peering over a desk/couch never erases furniture underneath your hand.
    """
    s = max(0.015, float(voxel_size_m))
    grid = VoxelOccupancyGrid(voxel_size_m=s)

    for orig, hit in rays:
        ox, oy, oz = orig
        hx, hy, hz = hit
        if hz < min_z_m or hz > max_z_m:
            continue
        dx, dy, dz = hx - ox, hy - oy, hz - oz
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 0.15 or dist > 6.0:
            continue

        hit_key = grid.world_to_key(hx, hy, hz)
        grid.hit_counts[hit_key] = grid.hit_counts.get(hit_key, 0) + 1

        # March along ray stopping one voxel short of the surface hit to mark free space EMPTY
        steps = max(1, int(dist / (s * 0.85)))
        for i in range(1, steps):
            frac = i / (steps + 1)
            px = ox + dx * frac
            py = oy + dy * frac
            pz = oz + dz * frac
            if pz < 0.0 or pz > max_z_m:
                continue
            k = grid.world_to_key(px, py, pz)
            if k != hit_key:
                grid.empty_counts[k] = grid.empty_counts.get(k, 0) + 1

    if extra_solid_points:
        for px, py, pz in extra_solid_points:
            if min_z_m <= pz <= max_z_m:
                k = grid.world_to_key(px, py, pz)
                grid.hit_counts[k] = grid.hit_counts.get(k, 0) + 1

    # Physical rule: wherever the phone 3D sensor physically went is guaranteed 3D EMPTY space
    phone_empty_keys: set[tuple[int, int, int]] = set()
    if phone_free_positions:
        rad = max(s, float(phone_clear_radius_m))
        r_cells = int(math.ceil(rad / s))
        rad_sq = rad * rad
        for px, py, pz in phone_free_positions:
            if pz < 0.0 or pz > max_z_m:
                continue
            cx, cy, cz = grid.world_to_key(px, py, pz)
            for ox_i in range(-r_cells, r_cells + 1):
                for oy_i in range(-r_cells, r_cells + 1):
                    for oz_i in range(-r_cells, r_cells + 1):
                        if (ox_i * s) ** 2 + (oy_i * s) ** 2 + (oz_i * s) ** 2 <= rad_sq:
                            k = (cx + ox_i, cy + oy_i, cz + oz_i)
                            if k[2] >= 0:
                                phone_empty_keys.add(k)
                                grid.empty_counts[k] = grid.empty_counts.get(k, 0) + 5

    all_keys = set(grid.hit_counts.keys()) | set(grid.empty_counts.keys())
    for k in all_keys:
        if k in phone_empty_keys:
            grid.voxels[k] = OCC_EMPTY
            continue
        h_cnt = grid.hit_counts.get(k, 0)
        e_cnt = grid.empty_counts.get(k, 0)
        # Solid wins if it has >= min_solid_hits and wasn't overwhelmingly punched through by free-space rays
        if h_cnt >= min_solid_hits and (e_cnt < max(4, h_cnt * 3)):
            grid.voxels[k] = OCC_SOLID
        elif e_cnt > 0:
            grid.voxels[k] = OCC_EMPTY

    return grid
