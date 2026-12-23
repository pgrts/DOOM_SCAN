"""Bridge between Manycore's SpatialLM (`SpatialLM-Qwen-0.5B` / `SpatialLM1.1-Qwen-0.5B`)
and DOOM_SCAN's 3D ray-carved clearances, accidental rulers, gold anchors & Blender 5.2 MCP.

SpatialLM emits structured layout text from Z-up colored `.ply` point clouds:
  wall_0=Wall(ax, ay, az, bx, by, bz, height[, thickness])
  door_0=Door(wall_id, position_x, position_y, position_z, width, height)
  window_0=Window(wall_id, position_x, position_y, position_z, width, height)
  bbox_0=Bbox(class_name, position_x, position_y, position_z, angle_z, scale_x, scale_y, scale_z)

This bridge:
  1. Parses SpatialLM layout text (pure stdlib, zero pip deps on Windows).
  2. Converts `Wall` -> oriented Blender `wall_plane`.
  3. Converts `Door` -> 2 Gold Doorframe Anchors + automatic Accidental Rulers (`interior_doorframe_width/height`).
  4. Upgrades `Bbox` furniture (e.g. `chair`, `sofa`, `dining_table`, `coffee_table`, `desk`, `bed`)
     using DOOM_SCAN's 3D ray-carved voxels when a capture bundle is provided—turning solid boxes
     into gremlin-passable `slab_with_legs` or `under_clearance_cut` compound colliders!
  5. Commits everything through `DoomMcpV2Server` (logging `teacher_trajectories.jsonl`) and
     optionally pushes straight into Blender 5.2 (:9876).

CLI Usage:
  python -m twin_mcp.spatiallm_bridge --layout spatiallm_layout.txt --bundle captures/scan_20261222_194742.zip --push-blender
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from reconstruct.anchors import INDOOR_RULER_PRIORS
from reconstruct.bundle import load_capture_bundle, unproject_bundle_depth_points
from reconstruct.voxels import OCC_EMPTY, OCC_SOLID, VoxelOccupancyGrid, build_voxel_occupancy
from twin_mcp.mcp_server import DoomMcpV2Server

# Categories that commonly have open gremlin crawlspace underneath
_LEG_CATEGORIES = {
    "chair",
    "dining_chair",
    "office_chair",
    "stool",
    "dining_table",
    "coffee_table",
    "side_table",
    "desk",
    "table",
    "bench",
}
_LOW_CLEARANCE_CATEGORIES = {
    "sofa",
    "couch",
    "recliner",
    "armchair",
    "bed",
    "tv_cabinet",
    "dresser",
    "nightstand",
}
_RULER_CLASS_MAP = {
    "desk": ("desk_top", "sz"),
    "dining_table": ("desk_top", "sz"),
    "kitchen_counter": ("kitchen_counter", "sz"),
    "counter": ("kitchen_counter", "sz"),
}

_WALL_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*=\s*Wall\(([^)]+)\)\s*$")
_DOOR_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*=\s*Door\(([^)]+)\)\s*$")
_WIN_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*=\s*Window\(([^)]+)\)\s*$")
_BBOX_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*=\s*Bbox\(([^)]+)\)\s*$")


def _parse_floats(parts: list[str]) -> list[float]:
    return [float(p.strip()) for p in parts]


def parse_spatiallm_layout(text: str) -> dict[str, list[dict[str, Any]]]:
    """Parse SpatialLM output text into structured walls, doors, windows, and oriented bboxes."""
    walls: list[dict[str, Any]] = []
    doors: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    bboxes: list[dict[str, Any]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        m = _WALL_RE.match(line)
        if m:
            wid = m.group(1)
            vals = _parse_floats(m.group(2).split(","))
            if len(vals) >= 7:
                ax, ay, az, bx, by, bz, height = vals[:7]
                thickness = vals[7] if len(vals) >= 8 and vals[7] > 0.01 else 0.10
                walls.append(
                    {
                        "id": wid,
                        "ax": ax,
                        "ay": ay,
                        "az": az,
                        "bx": bx,
                        "by": by,
                        "bz": bz,
                        "height": height,
                        "thickness": thickness,
                    }
                )
            continue

        m = _DOOR_RE.match(line)
        if m:
            did = m.group(1)
            parts = [p.strip() for p in m.group(2).split(",")]
            if len(parts) >= 6:
                wall_id = parts[0]
                px, py, pz, width, height = _parse_floats(parts[1:6])
                doors.append(
                    {
                        "id": did,
                        "wall_id": wall_id,
                        "x": px,
                        "y": py,
                        "z": pz,
                        "width": width,
                        "height": height,
                    }
                )
            continue

        m = _WIN_RE.match(line)
        if m:
            win_id = m.group(1)
            parts = [p.strip() for p in m.group(2).split(",")]
            if len(parts) >= 6:
                wall_id = parts[0]
                px, py, pz, width, height = _parse_floats(parts[1:6])
                windows.append(
                    {
                        "id": win_id,
                        "wall_id": wall_id,
                        "x": px,
                        "y": py,
                        "z": pz,
                        "width": width,
                        "height": height,
                    }
                )
            continue

        m = _BBOX_RE.match(line)
        if m:
            bid = m.group(1)
            parts = [p.strip() for p in m.group(2).split(",")]
            if len(parts) >= 8:
                cls_name = parts[0].strip("\"' ").lower().replace(" ", "_")
                px, py, pz, angle_z, sx, sy, sz = _parse_floats(parts[1:8])
                bboxes.append(
                    {
                        "id": bid,
                        "class": cls_name,
                        "x": px,
                        "y": py,
                        "z": pz,
                        "angle_z": angle_z,
                        "sx": abs(sx),
                        "sy": abs(sy),
                        "sz": abs(sz),
                    }
                )

    return {"walls": walls, "doors": doors, "windows": windows, "bboxes": bboxes}


def _measure_under_clearance_from_grid(
    grid: VoxelOccupancyGrid,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    z_min: float,
    z_max: float,
    yaw_rad: float,
) -> tuple[float, float]:
    """Check 3D ray-carved voxels inside an oriented footprint (`z < 0.14m`).

    Returns `(empty_under_ratio, measured_clearance_m)`.
    """
    s = grid.voxel_size_m
    low_k_max = max(1, int(math.ceil(0.14 / s)))
    hi_k_max = max(low_k_max + 1, int(math.ceil(z_max / s)))
    cos_y, sin_y = math.cos(-yaw_rad), math.sin(-yaw_rad)
    hx, hy = sx * 0.48, sy * 0.48
    rad = math.hypot(hx, hy) + s

    ix0, iy0 = int(math.floor((cx - rad) / s)), int(math.floor((cy - rad) / s))
    ix1, iy1 = int(math.ceil((cx + rad) / s)), int(math.ceil((cy + rad) / s))

    total_cols = 0
    empty_cols = 0
    elevated_zs: list[float] = []

    for ix in range(ix0, ix1 + 1):
        wx = (ix + 0.5) * s
        for iy in range(iy0, iy1 + 1):
            wy = (iy + 0.5) * s
            dx, dy = wx - cx, wy - cy
            lx = cos_y * dx - sin_y * dy
            ly = sin_y * dx + cos_y * dy
            if abs(lx) > hx or abs(ly) > hy:
                continue
            total_cols += 1
            low_states = [grid.get_state((ix, iy, iz)) for iz in range(0, low_k_max)]
            if all(st == OCC_EMPTY for st in low_states):
                empty_cols += 1
                # Find lowest SOLID voxel above low_k_max in this column
                for iz in range(low_k_max, hi_k_max + 1):
                    if grid.get_state((ix, iy, iz)) == OCC_SOLID:
                        elevated_zs.append(iz * s)
                        break

    if total_cols == 0:
        return 0.0, 0.0
    ratio = empty_cols / total_cols
    clearance = sorted(elevated_zs)[len(elevated_zs) // 3] if elevated_zs else 0.0
    return ratio, round(clearance, 3)


def import_spatiallm_layout(
    layout_text_or_path: str | Path,
    *,
    mcp: DoomMcpV2Server | None = None,
    workspace_dir: str | Path = "captures",
    bundle_path: str | Path | None = None,
    voxel_size_m: float = 0.04,
    push_blender: bool = False,
    blender_host: str = "127.0.0.1",
    blender_port: int = 9876,
) -> dict[str, Any]:
    """Convert SpatialLM layout text into a ray-carved, ruler-checked DOOM_SCAN twin + Blender 5.2 build."""
    src_str = str(layout_text_or_path)
    p = Path(src_str)
    if "\n" not in src_str and p.exists() and p.is_file():
        layout_text = p.read_text(encoding="utf-8")
        session_id = p.stem
    else:
        layout_text = src_str
        session_id = "spatiallm_import"

    parsed = parse_spatiallm_layout(layout_text)
    ws = Path(workspace_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    server = mcp or DoomMcpV2Server(workspace_dir=ws, blender_host=blender_host, blender_port=blender_port)

    # Optional 3D ray-carved voxel grid from the real Pixel capture bundle!
    grid: VoxelOccupancyGrid | None = None
    if bundle_path and Path(bundle_path).exists():
        bundle = load_capture_bundle(bundle_path)
        session_id = bundle.session_id
        _, rays = unproject_bundle_depth_points(bundle, stride=2)
        grid = build_voxel_occupancy(
            rays,
            voxel_size_m=voxel_size_m,
            phone_free_positions=bundle.walkable_points_blender(),
        )

    # Compute floor bounds from all predicted walls & bboxes
    all_xs: list[float] = []
    all_ys: list[float] = []
    wall_map: dict[str, dict[str, Any]] = {}
    for w in parsed["walls"]:
        wall_map[w["id"]] = w
        all_xs.extend([w["ax"], w["bx"]])
        all_ys.extend([w["ay"], w["by"]])
    for b in parsed["bboxes"]:
        all_xs.extend([b["x"] - b["sx"] * 0.5, b["x"] + b["sx"] * 0.5])
        all_ys.extend([b["y"] - b["sy"] * 0.5, b["y"] + b["sy"] * 0.5])

    floor_bounds = (
        {
            "min_x": round(min(all_xs) - 0.15, 3),
            "max_x": round(max(all_xs) + 0.15, 3),
            "min_y": round(min(all_ys) - 0.15, 3),
            "max_y": round(max(all_ys) + 0.15, 3),
        }
        if all_xs
        else {"min_x": -2.0, "max_x": 2.0, "min_y": -2.0, "max_y": 2.0}
    )

    # Generate Gold Anchors automatically from SpatialLM Doors (left & right doorframe corners!) & Windows
    anchors: list[dict[str, Any]] = []
    for d in parsed["doors"]:
        pw = wall_map.get(d["wall_id"])
        if pw:
            dx = pw["bx"] - pw["ax"]
            dy = pw["by"] - pw["ay"]
            seg = math.hypot(dx, dy) or 1.0
            ux, uy = dx / seg, dy / seg
        else:
            ux, uy = 1.0, 0.0
        half_w = d["width"] * 0.5
        for side, sign in (("left", -1.0), ("right", 1.0)):
            anchors.append(
                {
                    "anchor_id": f"spatiallm_{d['id']}_{side}",
                    "label": f"doorframe_{d['id']}_{side}",
                    "source": "spatiallm_door",
                    "tier": "gold",
                    "score": 0.94,
                    "xyz_blender": [
                        round(d["x"] + sign * half_w * ux, 4),
                        round(d["y"] + sign * half_w * uy, 4),
                        round(max(0.10, d["z"]), 4),
                    ],
                }
            )
    for win in parsed["windows"]:
        anchors.append(
            {
                "anchor_id": f"spatiallm_{win['id']}",
                "label": f"window_{win['id']}",
                "source": "spatiallm_window",
                "tier": "gold",
                "score": 0.88,
                "xyz_blender": [round(win["x"], 4), round(win["y"], 4), round(win["z"], 4)],
            }
        )

    # Preserve any existing gold anchors from the active session if SpatialLM didn't find doors/windows
    prev_spec = server.load_spec()
    if not anchors and prev_spec.get("anchors"):
        anchors = list(prev_spec["anchors"])

    server.save_spec(
        {
            "schema_version": "doom_scene_spec_v2",
            "session_id": session_id,
            "source_model": "SpatialLM-Qwen-0.5B",
            "floor_bounds": floor_bounds,
            "walls": [],
            "clusters": [],
            "anchors": anchors,
            "rulers": [],
        }
    )

    # 1. Upsert SpatialLM walls
    for w in parsed["walls"]:
        dx = w["bx"] - w["ax"]
        dy = w["by"] - w["ay"]
        length = math.hypot(dx, dy)
        if length < 0.15:
            continue
        cx = (w["ax"] + w["bx"]) * 0.5
        cy = (w["ay"] + w["by"]) * 0.5
        yaw = math.atan2(dy, dx)
        z_base = min(w["az"], w["bz"])
        server.call_tool(
            "upsert_wall",
            {
                "cluster_id": w["id"],
                "x": round(cx, 4),
                "y": round(cy, 4),
                "size_x": round(length, 4),
                "size_y": round(max(0.08, w["thickness"]), 4),
                "z_max": round(max(0.5, z_base + w["height"]), 4),
                "yaw_rad": round(yaw, 5),
                "confidence": 0.92,
            },
        )

    # 2. Register Accidental Rulers from SpatialLM Doors!
    scale_res: dict[str, Any] = {"scale": 1.0, "rulers_used": 0}
    for d in parsed["doors"]:
        if 0.55 <= d["width"] <= 1.25:
            scale_res = server.call_tool(
                "register_accidental_ruler",
                {
                    "ruler_id": f"spatiallm_{d['id']}_width",
                    "semantic_class": "interior_doorframe_width",
                    "observed_raw": round(d["width"], 4),
                },
            )
        if 1.75 <= d["height"] <= 2.35:
            scale_res = server.call_tool(
                "register_accidental_ruler",
                {
                    "ruler_id": f"spatiallm_{d['id']}_height",
                    "semantic_class": "interior_doorframe_height",
                    "observed_raw": round(d["height"], 4),
                },
            )

    # 3. Upsert SpatialLM oriented Bboxes, upgraded with 3D ray-carved under-furniture clearances!
    carved_count = 0
    for b in parsed["bboxes"]:
        cls = b["class"]
        z_min = max(0.0, b["z"] - b["sz"] * 0.5)
        z_max = max(z_min + 0.08, b["z"] + b["sz"] * 0.5)
        archetype = "box_solid"
        seat_height_m: float | None = None
        clearance_z_m = 0.0

        # Check 3D ray-carved voxels underneath this SpatialLM box if bundle was provided
        if grid is not None:
            empty_ratio, measured_clear = _measure_under_clearance_from_grid(
                grid, b["x"], b["y"], b["sx"], b["sy"], z_min, z_max, b["angle_z"]
            )
            if empty_ratio >= 0.25 and measured_clear >= 0.14:
                if measured_clear >= 0.28 or cls in _LEG_CATEGORIES:
                    archetype = "slab_with_legs"
                    seat_height_m = round(min(z_max - 0.05, max(0.28, measured_clear)), 3)
                    clearance_z_m = seat_height_m
                else:
                    archetype = "under_clearance_cut"
                    clearance_z_m = round(max(0.12, measured_clear), 3)
                carved_count += 1

        # Semantic prior fallback when no voxel grid was provided (or for known legged furniture)
        if archetype == "box_solid" and grid is None:
            if cls in _LEG_CATEGORIES and z_max >= 0.35:
                archetype = "slab_with_legs"
                seat_height_m = round(min(z_max - 0.06, 0.42 if "chair" in cls or "stool" in cls else z_max - 0.08), 3)
                clearance_z_m = seat_height_m
                carved_count += 1
            elif cls in _LOW_CLEARANCE_CATEGORIES and z_max >= 0.45:
                archetype = "under_clearance_cut"
                clearance_z_m = 0.14
                carved_count += 1

        args: dict[str, Any] = {
            "cluster_id": f"{cls}_{b['id']}",
            "label": cls,
            "archetype": archetype,
            "x": round(b["x"], 4),
            "y": round(b["y"], 4),
            "size_x": round(max(0.12, b["sx"]), 4),
            "size_y": round(max(0.12, b["sy"]), 4),
            "z_min": round(z_min, 4),
            "z_max": round(z_max, 4),
            "yaw_rad": round(b["angle_z"], 5),
            "clearance_z_m": clearance_z_m if clearance_z_m > 0 else 0.14,
            "leg_radius_m": 0.025,
            "confidence": 0.88,
        }
        if seat_height_m is not None:
            args["seat_height_m"] = seat_height_m
        server.call_tool("upsert_cluster", args)

        # Register accidental ruler if this furniture class matches a tight ergonomic prior
        if cls in _RULER_CLASS_MAP:
            ruler_cls, _ = _RULER_CLASS_MAP[cls]
            exp = INDOOR_RULER_PRIORS[ruler_cls]["expected_m"]
            if abs(z_max - exp) <= 0.10:
                scale_res = server.call_tool(
                    "register_accidental_ruler",
                    {
                        "ruler_id": f"spatiallm_{b['id']}_{ruler_cls}",
                        "semantic_class": ruler_cls,
                        "observed_raw": round(z_max, 4),
                    },
                )

    blender_res = server.call_tool("build_in_blender", {}) if push_blender else None
    final_spec = server.load_spec()
    return {
        "ok": True,
        "session_id": session_id,
        "walls_count": len(final_spec.get("walls") or []),
        "doors_count": len(parsed["doors"]),
        "windows_count": len(parsed["windows"]),
        "clusters_count": len(final_spec.get("clusters") or []),
        "under_carved_count": carved_count,
        "gold_anchors": sum(1 for a in anchors if a.get("tier") == "gold"),
        "accidental_ruler_scale": scale_res,
        "blender": blender_res,
        "scene_spec": final_spec,
    }


def run_local_spatiallm_inference(
    spatiallm_dir: str | Path,
    ply_path: str | Path,
    output_txt: str | Path,
    *,
    model_path: str = "manycore-research/SpatialLM-Qwen-0.5B",
    python_exe: str = sys.executable,
) -> Path:
    """Invoke a local SpatialLM checkout (`inference.py`) on a Z-up colored .ply point cloud."""
    repo = Path(spatiallm_dir).resolve()
    inf_script = repo / "inference.py"
    if not inf_script.exists():
        raise FileNotFoundError(f"SpatialLM inference.py not found in {repo}")
    out_p = Path(output_txt).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_exe,
        str(inf_script),
        "--point_cloud",
        str(Path(ply_path).resolve()),
        "--output",
        str(out_p),
        "--model_path",
        model_path,
    ]
    subprocess.run(cmd, cwd=str(repo), check=True)
    return out_p


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="DOOM_SCAN v2 <-> SpatialLM-Qwen-0.5B / SpatialLM1.1 Bridge")
    p.add_argument("--layout", default=None, help="Path to SpatialLM output layout.txt")
    p.add_argument("--ply", default=None, help="Optional Z-up colored .ply to run through local SpatialLM first")
    p.add_argument("--spatiallm-dir", default=None, help="Path to local cloned manycore-research/SpatialLM repo")
    p.add_argument("--model-path", default="manycore-research/SpatialLM-Qwen-0.5B")
    p.add_argument("--bundle", default=None, help="Optional Pixel 8a scan_*.zip for 3D ray-carved under-clearances")
    p.add_argument("--workspace", default="captures/active")
    p.add_argument("--push-blender", action="store_true")
    p.add_argument("--blender-host", default="127.0.0.1")
    p.add_argument("--blender-port", type=int, default=9876)
    a = p.parse_args(argv)

    layout_path = a.layout
    if a.ply and a.spatiallm_dir:
        out_txt = Path(a.workspace) / f"{Path(a.ply).stem}_spatiallm.txt"
        layout_path = str(
            run_local_spatiallm_inference(a.spatiallm_dir, a.ply, out_txt, model_path=a.model_path)
        )

    if not layout_path:
        raise SystemExit("Provide --layout <spatiallm_layout.txt> (or --ply + --spatiallm-dir).")
    if not Path(layout_path).is_file():
        raise SystemExit(
            f"SpatialLM layout file not found: {layout_path}\n"
            "  - To sculpt directly from your Pixel 8a zip (no SpatialLM file needed), run:\n"
            f"      python -m twin_mcp.spatial_agent --bundle {a.bundle or 'captures/scan.zip'} --push-blender\n"
            "  - Or run colab/reconstruct_mapanything.ipynb first to generate spatiallm_layout.txt."
        )

    res = import_spatiallm_layout(
        layout_path,
        workspace_dir=a.workspace,
        bundle_path=a.bundle,
        push_blender=a.push_blender,
        blender_host=a.blender_host,
        blender_port=a.blender_port,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "scene_spec"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
