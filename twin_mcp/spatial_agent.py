"""Spatial + Accidental-Ruler Sculptor & Optional Qwen2.5-VL (Ollama) MCP Runner.

Pass 1 (instant, zero pip deps):
  - Fits Manhattan-snapped structural `wall_plane` slabs from upper-band SOLID voxels.
  - Segments interior furniture/clutter clusters from 3D ray-carved voxels, measuring
    real under-furniture clearances (`slab_with_legs` / `under_clearance_cut` / `box_solid`).
  - Matches standard indoor accidental rulers (`doorframe`, `desk_top`, `kitchen_counter`,
    `chair_seat`, etc.) via Bayesian MAP scale (`solve_map_scale`).
  - Commits confident walls/clusters through `DoomMcpV2Server` (logging trajectories!).

Pass 2 (optional local Qwen2.5-VL / Qwen-Spatial via Ollama REST API):
  - Sends 2-3 spaced RGB keyframe JPEGs + the Pass 1 brief + `INDOOR_RULER_PRIORS` to
    local Ollama (`http://127.0.0.1:11434/api/chat`).
  - Executes Qwen's JSON MCP tool calls (`register_accidental_ruler`, `upsert_cluster`,
    `carve_under`, `upsert_wall`) and logs them to `teacher_trajectories.jsonl`.

CLI Usage:
  python -m twin_mcp.spatial_agent --bundle captures/scan_20261222_194742.zip --push-blender
  python -m twin_mcp.spatial_agent --bundle captures/scan_20261222_194742.zip --ollama-model qwen2.5vl:3b --push-blender
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import json
import math
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from reconstruct.anchors import INDOOR_RULER_PRIORS, generate_anchors, solve_map_scale
from reconstruct.bundle import load_capture_bundle, read_ply_xyz, unproject_bundle_depth_points
from reconstruct.pipeline import run_reconstruction
from reconstruct.voxels import OCC_EMPTY, OCC_SOLID, VoxelOccupancyGrid, build_voxel_occupancy
from twin_mcp.mcp_server import DoomMcpV2Server


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def _estimate_dominant_wall_yaw(upper_pts: list[tuple[float, float, float]], bin_m: float = 0.08) -> float:
    """Estimate dominant Manhattan wall angle in [-pi/4, pi/4) maximizing axis-aligned histogram sharpness.

    When the user starts scanning facing a diagonal angle (not perpendicular to a wall),
    rotating walls & furniture boxes into this dominant wall frame prevents diagonal skew.
    """
    if len(upper_pts) < 24:
        return 0.0
    step = max(1, len(upper_pts) // 800)
    sample = [(p[0], p[1]) for p in upper_pts[::step]]
    best_deg = 0
    best_energy = -1.0
    for deg in range(-45, 45, 2):
        rad = math.radians(deg)
        c, s = math.cos(-rad), math.sin(-rad)
        hx: dict[int, int] = {}
        hy: dict[int, int] = {}
        for x, y in sample:
            rx = c * x - s * y
            ry = s * x + c * y
            bx = int(math.floor(rx / bin_m))
            by = int(math.floor(ry / bin_m))
            hx[bx] = hx.get(bx, 0) + 1
            hy[by] = hy.get(by, 0) + 1
        # Sum of squared bin counts peaks sharply when walls align to X and Y axes
        energy = sum(v * v for v in hx.values()) + sum(v * v for v in hy.values())
        if energy > best_energy:
            best_energy = energy
            best_deg = deg
    # Snap tiny (< 4 deg) angles cleanly to 0 so already-aligned scans stay exact
    return 0.0 if abs(best_deg) <= 4 else math.radians(best_deg)


def _fit_manhattan_walls(
    grid: VoxelOccupancyGrid,
) -> tuple[list[dict[str, Any]], dict[str, float], float]:
    """Detect Manhattan-aligned perimeter wall planes in the room's dominant wall yaw frame."""
    s = grid.voxel_size_m
    upper_pts: list[tuple[float, float, float]] = []
    all_xy: list[tuple[float, float]] = []
    for (ix, iy, iz), state in grid.voxels.items():
        if state != OCC_SOLID:
            continue
        wx = (ix + 0.5) * s
        wy = (iy + 0.5) * s
        wz = (iz + 0.5) * s
        all_xy.append((wx, wy))
        if 0.95 <= wz <= 2.35:
            upper_pts.append((wx, wy, wz))

    if not all_xy:
        return [], {"min_x": -1.5, "max_x": 1.5, "min_y": -0.5, "max_y": 2.5}, 0.0

    xs_all = [p[0] for p in all_xy]
    ys_all = [p[1] for p in all_xy]
    bounds = {
        "min_x": round(_percentile(xs_all, 0.02) - 0.15, 3),
        "max_x": round(_percentile(xs_all, 0.98) + 0.15, 3),
        "min_y": round(_percentile(ys_all, 0.02) - 0.15, 3),
        "max_y": round(_percentile(ys_all, 0.98) + 0.15, 3),
    }

    if len(upper_pts) < 16:
        return [], bounds, 0.0

    wall_yaw = _estimate_dominant_wall_yaw(upper_pts)
    c_in, s_in = math.cos(-wall_yaw), math.sin(-wall_yaw)
    c_out, s_out = math.cos(wall_yaw), math.sin(wall_yaw)

    rot_upper = [(c_in * x - s_in * y, s_in * x + c_in * y, z) for x, y, z in upper_pts]
    ux = [p[0] for p in rot_upper]
    uy = [p[1] for p in rot_upper]
    x_lo, x_hi = _percentile(ux, 0.05), _percentile(ux, 0.95)
    y_lo, y_hi = _percentile(uy, 0.05), _percentile(uy, 0.95)

    band = max(0.14, s * 3.5)
    walls: list[dict[str, Any]] = []

    candidates = [
        ("wall_north", "y", y_hi, [p for p in rot_upper if abs(p[1] - y_hi) <= band]),
        ("wall_south", "y", y_lo, [p for p in rot_upper if abs(p[1] - y_lo) <= band]),
        ("wall_east", "x", x_hi, [p for p in rot_upper if abs(p[0] - x_hi) <= band]),
        ("wall_west", "x", x_lo, [p for p in rot_upper if abs(p[0] - x_lo) <= band]),
    ]

    for wid, axis, coord, pts in candidates:
        if len(pts) < 16:
            continue
        zs = [p[2] for p in pts]
        z_span = max(zs) - min(zs)
        if z_span < 0.45:
            continue
        if axis == "y":
            spans = [p[0] for p in pts]
            lo_s, hi_s = _percentile(spans, 0.03), _percentile(spans, 0.97)
            length = hi_s - lo_s
            if length < 0.70:
                continue
            rcx, rcy = (lo_s + hi_s) * 0.5, coord
            sx, sy = length + 0.12, 0.10
        else:
            spans = [p[1] for p in pts]
            lo_s, hi_s = _percentile(spans, 0.03), _percentile(spans, 0.97)
            length = hi_s - lo_s
            if length < 0.70:
                continue
            rcx, rcy = coord, (lo_s + hi_s) * 0.5
            sx, sy = 0.10, length + 0.12

        # Rotate wall center back into world coordinates
        cx = c_out * rcx - s_out * rcy
        cy = s_out * rcx + c_out * rcy

        density = len(pts) / max(1.0, length * z_span * 40.0)
        conf = round(min(0.96, 0.80 + 0.16 * min(1.0, density)), 3)
        z_top = round(min(2.55, max(2.20, _percentile(zs, 0.98) + 0.15)), 3)
        walls.append(
            {
                "cluster_id": wid,
                "label": wid,
                "archetype": "wall_plane",
                "x": round(cx, 3),
                "y": round(cy, 3),
                "size_x": round(sx, 3),
                "size_y": round(sy, 3),
                "z_min": 0.0,
                "z_max": z_top,
                "yaw_rad": round(wall_yaw, 5),
                "confidence": conf,
            }
        )

    return walls, bounds, wall_yaw


def _near_wall(wx: float, wy: float, walls: list[dict[str, Any]], margin: float = 0.16) -> bool:
    for w in walls:
        yaw = float(w.get("yaw_rad", 0.0))
        c, s = math.cos(-yaw), math.sin(-yaw)
        dx, dy = wx - w["x"], wy - w["y"]
        lx = c * dx - s * dy
        ly = s * dx + c * dy
        hx = w["size_x"] * 0.5 + margin
        hy = w["size_y"] * 0.5 + margin
        if abs(lx) <= hx and abs(ly) <= hy:
            return True
    return False


def _segment_furniture_clusters(
    grid: VoxelOccupancyGrid,
    walls: list[dict[str, Any]],
    *,
    wall_yaw: float = 0.0,
    max_clusters: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Segment interior 3D furniture clusters & detect under-furniture crawlspaces + accidental rulers."""
    s = grid.voxel_size_m
    col_zs: dict[tuple[int, int], list[int]] = {}
    for (ix, iy, iz), state in grid.voxels.items():
        if state != OCC_SOLID:
            continue
        wz = (iz + 0.5) * s
        if not (0.14 <= wz <= 1.75):
            continue
        wx = (ix + 0.5) * s
        wy = (iy + 0.5) * s
        if _near_wall(wx, wy, walls, margin=0.14):
            continue
        col_zs.setdefault((ix, iy), []).append(iz)

    visited: set[tuple[int, int]] = set()
    components: list[list[tuple[int, int]]] = []
    for col in col_zs:
        if col in visited:
            continue
        q: deque[tuple[int, int]] = deque([col])
        visited.add(col)
        comp: list[tuple[int, int]] = []
        while q:
            cx, cy = q.popleft()
            comp.append((cx, cy))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in col_zs and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
        if len(comp) >= 8:
            components.append(comp)

    components.sort(key=len, reverse=True)
    clusters: list[dict[str, Any]] = []
    ruler_candidates: list[dict[str, Any]] = []
    low_k_max = max(1, int(math.ceil(0.14 / s)))
    c_in, s_in = math.cos(-wall_yaw), math.sin(-wall_yaw)
    c_out, s_out = math.cos(wall_yaw), math.sin(wall_yaw)

    for idx, comp in enumerate(components[:max_clusters], start=1):
        # Compute oriented bounding box aligned to the room's dominant wall yaw!
        rxs: list[float] = []
        rys: list[float] = []
        for col_x, col_y in comp:
            wx, wy = (col_x + 0.5) * s, (col_y + 0.5) * s
            rxs.append(c_in * wx - s_in * wy)
            rys.append(s_in * wx + c_in * wy)
        all_zs = [((iz + 0.5) * s) for c in comp for iz in col_zs[c]]
        min_rx, max_rx = min(rxs) - s * 0.5, max(rxs) + s * 0.5
        min_ry, max_ry = min(rys) - s * 0.5, max(rys) + s * 0.5
        sx = max(0.18, max_rx - min_rx)
        sy = max(0.18, max_ry - min_ry)
        area = sx * sy
        if area < 0.05 or area > 9.0:
            continue

        rcx = (min_rx + max_rx) * 0.5
        rcy = (min_ry + max_ry) * 0.5
        cx = c_out * rcx - s_out * rcy
        cy = s_out * rcx + c_out * rcy
        z_top = round(min(1.85, _percentile(all_zs, 0.96)), 3)

        # Inspect ray-carved 3D voxels underneath this cluster (`iz in [0, low_k_max)`)
        empty_under_cols = 0
        solid_under_cols = 0
        elevated_min_zs: list[float] = []
        for c in comp:
            low_states = [grid.get_state((c[0], c[1], iz)) for iz in range(0, low_k_max)]
            if any(st == OCC_SOLID for st in low_states):
                solid_under_cols += 1
            elif all(st == OCC_EMPTY for st in low_states):
                empty_under_cols += 1
                elevated_min_zs.append(min(col_zs[c]) * s)

        under_empty_ratio = empty_under_cols / max(1, len(comp))
        measured_clearance = round(_percentile(elevated_min_zs, 0.35), 3) if elevated_min_zs else 0.0

        # Infer archetype & semantic accidental-ruler hint from dimensions + measured clearance
        archetype = "box_solid"
        label = "furniture"
        seat_height_m: float | None = None
        clearance_z_m = 0.0

        if under_empty_ratio >= 0.25 and measured_clearance >= 0.14:
            if measured_clearance >= 0.28:
                archetype = "slab_with_legs"
                seat_height_m = round(min(z_top - 0.06, max(0.32, measured_clearance)), 3)
                clearance_z_m = seat_height_m
                label = "open_leg_chair" if max(sx, sy) <= 0.85 else "table_or_desk"
            else:
                archetype = "under_clearance_cut"
                clearance_z_m = round(max(0.12, measured_clearance), 3)
                label = "recliner_or_sofa"
        else:
            if 0.68 <= z_top <= 0.80 and area >= 0.30:
                label = "desk_candidate"
            elif 0.86 <= z_top <= 0.97 and max(sx, sy) >= 0.80:
                label = "counter_or_island"
            elif 0.78 <= z_top <= 1.15 and 0.40 <= min(sx, sy) <= 0.95:
                label = "chair_or_seating"

        # Accidental-ruler height prior matching (tight tolerances only)
        if label == "table_or_desk" or label == "desk_candidate":
            if abs(z_top - INDOOR_RULER_PRIORS["desk_top"]["expected_m"]) <= 0.07:
                ruler_candidates.append(
                    {
                        "ruler_id": f"auto_ruler_{idx:02d}_desk",
                        "semantic_class": "desk_top",
                        "observed_raw": z_top,
                    }
                )
        elif label == "counter_or_island":
            if abs(z_top - INDOOR_RULER_PRIORS["kitchen_counter"]["expected_m"]) <= 0.06:
                ruler_candidates.append(
                    {
                        "ruler_id": f"auto_ruler_{idx:02d}_counter",
                        "semantic_class": "kitchen_counter",
                        "observed_raw": z_top,
                    }
                )
        elif label == "open_leg_chair" and seat_height_m is not None:
            if abs(seat_height_m - INDOOR_RULER_PRIORS["chair_seat"]["expected_m"]) <= 0.06:
                ruler_candidates.append(
                    {
                        "ruler_id": f"auto_ruler_{idx:02d}_chair_seat",
                        "semantic_class": "chair_seat",
                        "observed_raw": seat_height_m,
                    }
                )

        vox_cnt = sum(len(col_zs[c]) for c in comp)
        conf = round(min(0.94, 0.76 + 0.12 * min(1.0, vox_cnt / 80.0) + (0.06 if under_empty_ratio >= 0.25 else 0.0)), 3)

        entry: dict[str, Any] = {
            "cluster_id": f"{label}_{idx:02d}",
            "label": label,
            "archetype": archetype,
            "x": round(cx, 3),
            "y": round(cy, 3),
            "size_x": round(sx, 3),
            "size_y": round(sy, 3),
            "z_min": 0.0,
            "z_max": z_top,
            "yaw_rad": round(wall_yaw, 5),
            "clearance_z_m": clearance_z_m if clearance_z_m > 0 else 0.14,
            "leg_radius_m": 0.025,
            "confidence": conf,
        }
        if seat_height_m is not None:
            entry["seat_height_m"] = seat_height_m
        clusters.append(entry)

    return clusters, ruler_candidates


def _query_qwen_vl_ollama(
    *,
    ollama_url: str,
    model: str,
    brief: dict[str, Any],
    proposed_walls: list[dict[str, Any]],
    proposed_clusters: list[dict[str, Any]],
    keyframe_jpegs: list[bytes],
    timeout: float = 90.0,
) -> list[dict[str, Any]]:
    """Ask a local Qwen2.5-VL / Qwen-Spatial model via Ollama to refine clusters & spot accidental rulers."""
    system_prompt = (
        "You are DOOM_SCAN's Spatial Scene-Owner VLM. You inspect RGB keyframes + 3D metric geometry "
        "to produce clean, low-poly Blender 5.2 compound colliders for 11cm gremlin gameplay.\n"
        "You MUST return valid JSON with a single key `tool_calls`, an array of MCP tool calls using ONLY:\n"
        "- register_accidental_ruler: {semantic_class (outlet_switch_plate|interior_doorframe_width|soda_can|us_letter_paper|kitchen_counter|desk_top|chair_seat), observed_raw}\n"
        "- upsert_cluster: {cluster_id, label, archetype (box_solid|slab_with_legs|under_clearance_cut), x, y, size_x, size_y, z_min, z_max, seat_height_m, clearance_z_m, yaw_rad, confidence}\n"
        "- carve_under: {cluster_id, clearance_z_m, use_legs, seat_height_m}\n"
        "- upsert_wall: {cluster_id, x, y, size_x, size_y, z_max, yaw_rad, confidence}\n"
        "Focus on: (1) spotting accidental rulers (outlets, doorframes, cans, counters) to tighten metric scale, "
        "(2) upgrading chairs/tables/recliners with open undersides to `slab_with_legs` or `under_clearance_cut`, "
        "(3) never hallucinating low-confidence clutter (keep confidence >= 0.80 only for real visible objects)."
    )
    user_payload = {
        "known_accidental_rulers": INDOOR_RULER_PRIORS,
        "anchors_summary": brief.get("anchors", {}),
        "gremlin_clearances": brief.get("gremlin_clearances", {}),
        "proposed_walls": proposed_walls,
        "proposed_clusters": proposed_clusters,
    }
    msg: dict[str, Any] = {
        "role": "user",
        "content": (
            "Inspect these room keyframes and the Pass-1 geometric proposals below. "
            "Return JSON `{\"tool_calls\": [{\"name\": \"...\", \"arguments\": {...}}]}` "
            "to register any visible accidental rulers and refine furniture labels/under-clearances:\n"
            + json.dumps(user_payload, indent=2)
        ),
    }
    if keyframe_jpegs:
        msg["images"] = [base64.b64encode(b).decode("ascii") for b in keyframe_jpegs[:3]]

    body = json.dumps(
        {
            "model": model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": system_prompt},
                msg,
            ],
        }
    ).encode("utf-8")

    req = Request(
        ollama_url.rstrip("/") + "/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    content = str(((raw.get("message") or {}).get("content")) or "{}").strip()
    parsed = json.loads(content)
    calls = parsed.get("tool_calls") or []
    return [c for c in calls if isinstance(c, dict) and "name" in c and isinstance(c.get("arguments"), dict)]


def run_spatial_sculpt(
    bundle_path: str | Path,
    *,
    mcp: DoomMcpV2Server | None = None,
    workspace_dir: str | Path = "captures/active",
    output_dir: str | Path | None = None,
    dense_ply_path: str | Path | None = None,
    voxel_size_m: float = 0.04,
    ollama_model: str | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
    push_blender: bool = False,
    blender_host: str = "127.0.0.1",
    blender_port: int = 9876,
) -> dict[str, Any]:
    """Run Pass-1 geometric + accidental-ruler auto-sculpt and optional Pass-2 Qwen2.5-VL refinement."""
    bp = Path(bundle_path).resolve()
    ws = Path(workspace_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    server = mcp or DoomMcpV2Server(workspace_dir=ws, blender_host=blender_host, blender_port=blender_port)

    out_dir = Path(output_dir).resolve() if output_dir else (bp.parent / f"{bp.stem}_out")
    rec = run_reconstruction(bp, out_dir, dense_ply_path=dense_ply_path, voxel_size_m=voxel_size_m)
    bundle = load_capture_bundle(bp)
    arcore_pts, rays = unproject_bundle_depth_points(bundle, stride=2)
    extra_pts = read_ply_xyz(dense_ply_path) if (dense_ply_path and Path(dense_ply_path).exists()) else None
    grid = build_voxel_occupancy(
        rays,
        voxel_size_m=voxel_size_m,
        extra_solid_points=extra_pts,
        phone_free_positions=bundle.walkable_points_blender(),
    )

    walls, floor_bounds, wall_yaw = _fit_manhattan_walls(grid)
    clusters, auto_rulers = _segment_furniture_clusters(grid, walls, wall_yaw=wall_yaw)

    # Reset active spec cleanly for this session while keeping anchors & computed bounds
    spec = {
        "schema_version": "doom_scene_spec_v2",
        "session_id": bundle.session_id,
        "floor_bounds": floor_bounds,
        "walls": [],
        "clusters": [],
        "anchors": rec["teacher_brief"]["anchors"]["top_anchors"],
        "rulers": [],
    }
    server.save_spec(spec)

    # Execute Pass-1 proposals through MCP tools so trajectories & schema validation stay unified
    for w in walls:
        server.call_tool(
            "upsert_wall",
            {
                "cluster_id": w["cluster_id"],
                "x": w["x"],
                "y": w["y"],
                "size_x": w["size_x"],
                "size_y": w["size_y"],
                "z_max": w["z_max"],
                "yaw_rad": w["yaw_rad"],
                "confidence": w["confidence"],
            },
        )
    for cl in clusters:
        args = {
            "cluster_id": cl["cluster_id"],
            "label": cl["label"],
            "archetype": cl["archetype"],
            "x": cl["x"],
            "y": cl["y"],
            "size_x": cl["size_x"],
            "size_y": cl["size_y"],
            "z_min": cl["z_min"],
            "z_max": cl["z_max"],
            "yaw_rad": cl["yaw_rad"],
            "clearance_z_m": cl["clearance_z_m"],
            "leg_radius_m": cl["leg_radius_m"],
            "confidence": cl["confidence"],
        }
        if cl.get("seat_height_m") is not None:
            args["seat_height_m"] = cl["seat_height_m"]
        server.call_tool("upsert_cluster", args)

    scale_result: dict[str, Any] = rec["teacher_brief"]["anchors"]["accidental_ruler_scale"]
    for r in auto_rulers:
        scale_result = server.call_tool("register_accidental_ruler", r)

    # Pass 2: Optional Qwen2.5-VL / Qwen-Spatial via local Ollama
    qwen_report: dict[str, Any] = {"used": False, "model": ollama_model, "applied_calls": 0, "errors": []}
    if ollama_model:
        kfs = bundle.keyframes
        indices = sorted({0, len(kfs) // 2, max(0, len(kfs) - 1)}) if kfs else []
        jpegs: list[bytes] = []
        for i in indices:
            raw_jpg = bundle.read_member_bytes(kfs[i].rgb_file)
            if raw_jpg:
                jpegs.append(raw_jpg)
        try:
            tool_calls = _query_qwen_vl_ollama(
                ollama_url=ollama_url,
                model=ollama_model,
                brief=rec["teacher_brief"],
                proposed_walls=walls,
                proposed_clusters=clusters,
                keyframe_jpegs=jpegs,
            )
            allowed = {"register_accidental_ruler", "upsert_cluster", "carve_under", "upsert_wall"}
            qwen_report["used"] = True
            for tc in tool_calls:
                tname = str(tc.get("name", ""))
                if tname not in allowed:
                    continue
                try:
                    out = server.call_tool(tname, dict(tc["arguments"]))
                    qwen_report["applied_calls"] += 1
                    if tname == "register_accidental_ruler":
                        scale_result = out
                except Exception as exc:
                    qwen_report["errors"].append(f"{tname}: {exc}")
        except (URLError, OSError, json.JSONDecodeError, ValueError) as exc:
            qwen_report["errors"].append(f"Ollama ({ollama_model}) unavailable: {exc}")

    blender_res: dict[str, Any] | None = None
    if push_blender:
        blender_res = server.call_tool("build_in_blender", {})

    final_spec = server.load_spec()
    return {
        "ok": True,
        "session_id": bundle.session_id,
        "wall_yaw_deg": round(math.degrees(wall_yaw), 1),
        "walls_count": len(final_spec.get("walls") or []),
        "clusters_count": len(final_spec.get("clusters") or []),
        "gold_anchors": rec["teacher_brief"]["anchors"]["gold_count"],
        "accidental_ruler_scale": scale_result,
        "qwen_vl": qwen_report,
        "blender": blender_res,
        "scene_spec": final_spec,
        "teacher_brief": rec["teacher_brief"],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="DOOM_SCAN v2 Spatial + Accidental-Ruler & Qwen-VL Sculptor")
    p.add_argument("--bundle", required=True, help="Path to Pixel 8a scan_*.zip capture bundle")
    p.add_argument("--workspace", default="captures/active", help="Workspace dir for scene_spec.json & trajectories")
    p.add_argument("--dense-ply", default=None, help="Optional Colab MapAnything dense .ply")
    p.add_argument("--voxel-size", type=float, default=0.04)
    p.add_argument("--ollama-model", default=None, help="Optional local Ollama VLM (e.g. qwen2.5vl:3b or qwen2.5vl:7b)")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--push-blender", action="store_true", help="Push sculpted twin directly to Blender 5.2 (:9876)")
    p.add_argument("--blender-host", default="127.0.0.1")
    p.add_argument("--blender-port", type=int, default=9876)
    a = p.parse_args(argv)

    res = run_spatial_sculpt(
        a.bundle,
        workspace_dir=a.workspace,
        dense_ply_path=a.dense_ply,
        voxel_size_m=a.voxel_size,
        ollama_model=a.ollama_model,
        ollama_url=a.ollama_url,
        push_blender=a.push_blender,
        blender_host=a.blender_host,
        blender_port=a.blender_port,
    )
    summary = {k: v for k, v in res.items() if k not in ("scene_spec", "teacher_brief")}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
