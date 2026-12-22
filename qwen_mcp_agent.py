"""Local Qwen -> Blender MCP RoomPlan Deduction Agent & Temporal Pose Filter.

Connects a lightweight local LLM (e.g. `qwen2.5:0.5b`, `qwen2.5:3b`, or `qwen2.5vl:3b`
running via Ollama on a 6GB GTX 1660, or any OpenAI-compatible endpoint / cloud teacher)
directly to `DoomMcpServer` (`doom_mcp_server.py`) and Blender 5.2 (`:9876`).

Every executed pass:
1. Inspects the live scan (`get_scan_summary`, `analyze_walkable_and_headroom`,
   `identify_metric_anchors`, and latest phone debug pose/keyframe if available).
2. Prompts the model to deduce the real-world room type ("living_room", "studio_apartment",
   "bedroom", etc.), lock scale via accidental rulers, and emit atomic MCP sculpting calls
   (`register_accidental_ruler`, `snap_wall`, `fit_compound_collider`, `carve_under`).
3. Executes those atomic calls against `DoomMcpServer` — automatically logging every step
   into `data/flywheel_trajectories.jsonl` for Qwen QLoRA SFT/DPO fine-tuning!
4. Optionally pushes the updated LOD digital twin live into Blender 5.2 (:9876) so you
   watch each pass sculpt in real time.

Zero external Python dependencies (stdlib only, Python 3.10-3.14).

Quick Windows GTX 1660 usage:
    python qwen_mcp_agent.py --check-local
    python qwen_mcp_agent.py --model qwen2.5:0.5b --push-blender
    python qwen_mcp_agent.py --model qwen2.5:3b --passes 2 --push-blender
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from blender_bridge import BlenderBridgeError, ping_blender
from blender_scripts.digital_twin_lod import COMPOUND_COLLIDER_ARCHETYPES
from doom_core import compute_ray_consistency_error, normalize_scan
from doom_mcp_server import DEFAULT_SCAN_PATH, DoomMcpServer, _compute_scale_status_from_scan
from open_models.flywheel_logger import (
    append_trajectory_record,
    build_trajectory_record,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OPENAI_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "qwen2.5:0.5b"

ALLOWED_AGENT_TOOLS = (
    "register_accidental_ruler",
    "snap_wall",
    "fit_compound_collider",
    "carve_under",
    "clamp_visual_shell",
    "evaluate_calibration_gate",
)

ROOM_TYPE_PRIORS = (
    "studio_apartment",
    "living_room",
    "bedroom",
    "home_office",
    "kitchen_dining",
    "hallway",
)


# ---------------------------------------------------------------------------
# Lightweight 6DoF Temporal Kalman Smoother (kills ARCore pose jitter & flags drift spikes)
# ---------------------------------------------------------------------------


@dataclass
class _Kalman1D:
    x: float = 0.0
    p: float = 1.0
    q: float = 0.004  # process variance
    r: float = 0.015  # measurement variance
    initialized: bool = False

    def update(self, z: float, *, angle_deg: bool = False) -> tuple[float, float]:
        if not self.initialized:
            self.x = float(z)
            self.p = self.r
            self.initialized = True
            return self.x, 0.0
        # Predict
        p_pred = self.p + self.q
        # Innovation (handle +/-180 deg wrap for yaw)
        innov = float(z) - self.x
        if angle_deg:
            innov = (innov + 180.0) % 360.0 - 180.0
        k = p_pred / (p_pred + self.r)
        self.x = self.x + k * innov
        if angle_deg:
            self.x = ((self.x + 180.0) % 360.0) - 180.0
        self.p = (1.0 - k) * p_pred
        return self.x, abs(innov)


@dataclass
class TemporalPoseFilter:
    """Smooths live Pixel 8a 6DoF poses (x, y, z, yaw_deg) and flags sudden tracking jumps."""

    fx: _Kalman1D = field(default_factory=lambda: _Kalman1D(q=0.005, r=0.012))
    fy: _Kalman1D = field(default_factory=lambda: _Kalman1D(q=0.005, r=0.012))
    fz: _Kalman1D = field(default_factory=lambda: _Kalman1D(q=0.003, r=0.010))
    fyaw: _Kalman1D = field(default_factory=lambda: _Kalman1D(q=0.40, r=1.50))
    fpitch: _Kalman1D = field(default_factory=lambda: _Kalman1D(q=0.40, r=1.50))
    updates: int = 0
    drift_spike_count: int = 0

    def reset(self) -> None:
        self.fx = _Kalman1D(q=0.005, r=0.012)
        self.fy = _Kalman1D(q=0.005, r=0.012)
        self.fz = _Kalman1D(q=0.003, r=0.010)
        self.fyaw = _Kalman1D(q=0.40, r=1.50)
        self.fpitch = _Kalman1D(q=0.40, r=1.50)
        self.updates = 0
        self.drift_spike_count = 0

    def update(self, raw_pose: dict[str, Any]) -> dict[str, Any]:
        rx = float(raw_pose.get("x", 0.0))
        ry = float(raw_pose.get("y", 0.0))
        rz = float(raw_pose.get("z", 1.25))
        ryaw = float(raw_pose.get("yaw_deg", 0.0))
        rpitch = float(raw_pose.get("pitch_deg", 0.0))

        sx, ix = self.fx.update(rx)
        sy, iy = self.fy.update(ry)
        sz, iz = self.fz.update(rz)
        syaw, iyaw = self.fyaw.update(ryaw, angle_deg=True)
        spitch, _ = self.fpitch.update(rpitch, angle_deg=True)

        self.updates += 1
        pos_jump_m = math.sqrt(ix * ix + iy * iy + iz * iz)
        drift_spike = bool(self.updates > 2 and (pos_jump_m > 0.45 or iyaw > 40.0))
        if drift_spike:
            self.drift_spike_count += 1

        return {
            "x": round(sx, 4),
            "y": round(sy, 4),
            "z": round(sz, 4),
            "yaw_deg": round(syaw, 2),
            "pitch_deg": round(spitch, 2),
            "raw_x": round(rx, 4),
            "raw_y": round(ry, 4),
            "raw_z": round(rz, 4),
            "raw_yaw_deg": round(ryaw, 2),
            "innovation_m": round(pos_jump_m, 4),
            "innovation_yaw_deg": round(iyaw, 2),
            "drift_spike": drift_spike,
            "updates": self.updates,
            "drift_spike_count": self.drift_spike_count,
        }


# ---------------------------------------------------------------------------
# Compact Observation Builder (0.5B-friendly context window)
# ---------------------------------------------------------------------------


def build_pass_observation(
    mcp: DoomMcpServer,
    scan_path: str | Path | None = None,
    *,
    pass_index: int = 1,
    debug_frame: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a tight, deterministic spatial observation for Pass-1/Pass-2 Qwen deduction."""
    scan_arg = str(scan_path) if scan_path else None
    summary = mcp.call_tool("get_scan_summary", {"scan_path": scan_arg} if scan_arg else {})
    hr_res = mcp.call_tool(
        "analyze_walkable_and_headroom",
        {"scan_path": scan_arg, "toy_soldier_height_m": 0.11} if scan_arg else {"toy_soldier_height_m": 0.11},
    )
    anchor_res = mcp.call_tool("identify_metric_anchors", {"scan_path": scan_arg} if scan_arg else {})

    _, raw_scan = mcp._read_raw_scan(scan_arg)
    scale_status = _compute_scale_status_from_scan(raw_scan)
    headroom = hr_res.get("headroom") or {}
    solved_stats = summary.get("solved_stats") or {}

    existing_overrides = {
        str(c.get("cluster_id") or c.get("id")): c
        for c in (raw_scan.get("compound_colliders") or [])
        if isinstance(c, dict)
    }

    clusters: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for st in raw_scan.get("stations") or []:
        if not isinstance(st, dict):
            continue
        cid = str(st.get("id") or st.get("cluster_id") or f"station_{len(clusters) + 1}")
        seen_ids.add(cid)
        ov = existing_overrides.get(cid, {})
        clusters.append(
            {
                "cluster_id": cid,
                "label": str(st.get("label") or cid),
                "size_x": round(float(st.get("size_x", 0.9)), 2),
                "size_y": round(float(st.get("size_y", 0.7)), 2),
                "z_max": round(float(st.get("z_max", 0.8)), 2),
                "current_archetype": ov.get("archetype") or st.get("archetype") or "unassigned",
                "unknown_under_ratio": round(float(st.get("unknown_under_ratio", 0.8)), 2),
                "source": "station",
            }
        )

    for cl in headroom.get("furniture_clearances") or headroom.get("furniture_clusters") or []:
        if not isinstance(cl, dict):
            continue
        cid = str(cl.get("cluster_id") or cl.get("id") or f"obj_{len(clusters) + 1:02d}")
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        ov = existing_overrides.get(cid, {})
        b = cl.get("bounds") if isinstance(cl.get("bounds"), dict) else cl
        if "min_x" in b and "max_x" in b:
            sx = abs(float(b["max_x"]) - float(b["min_x"]))
            sy = abs(float(b.get("max_y", 0.6)) - float(b.get("min_y", 0.0)))
        else:
            sx = float(b.get("size_x", b.get("width", 0.8)))
            sy = float(b.get("size_y", b.get("depth", 0.6)))
        z_max = float(b.get("z_max", b.get("max_z", cl.get("surface_height_m", 0.8))))
        clusters.append(
            {
                "cluster_id": cid,
                "label": str(cl.get("label") or cl.get("semantic_class") or "furniture"),
                "size_x": round(sx, 2),
                "size_y": round(sy, 2),
                "z_max": round(z_max, 2),
                "current_archetype": ov.get("archetype") or "unassigned",
                "unknown_under_ratio": round(float(cl.get("unknown_under_ratio", 1.0)), 2),
                "source": "heightmap_cluster",
            }
        )

    # Keep prompt tight so even a 0.5B model stays sharp and fast
    clusters = clusters[:12]
    ruler_candidates = [
        {
            "semantic_class": o.get("semantic_class"),
            "observed_raw": round(float(o.get("observed_raw_value", 0.0)), 3),
            "expected_m": round(float(o.get("metric_target_m", 0.0)), 3),
        }
        for o in (anchor_res.get("observations") or [])[:6]
    ]
    nbv_top = [
        {
            "cluster_id": p.get("cluster_id"),
            "label": p.get("label"),
            "unknown_under_ratio": p.get("unknown_under_ratio"),
            "prompt": p.get("prompt"),
        }
        for p in (headroom.get("nbv_prompts") or [])[:5]
        if isinstance(p, dict)
    ]

    ray_before = 0.16
    try:
        ray_info = compute_ray_consistency_error(normalize_scan(raw_scan))
        val = float(ray_info.get("ray_error_m", 0.16))
        ray_before = round(val if val > 0.0 else 0.16, 4)
    except Exception:
        pass

    obs: dict[str, Any] = {
        "pass_index": int(pass_index),
        "scan_id": summary.get("scan_id", "unknown"),
        "room_metrics": {
            "walkable_area_m2": solved_stats.get("walkable_area_m2", 0.0),
            "distinct_height_levels": solved_stats.get("distinct_height_levels", 0),
            "max_measured_height_m": solved_stats.get("max_measured_height_m", 0.0),
            "standing_walkable_area_m2": headroom.get("standing_walkable_area_m2", 0.0),
            "toy_soldier_under_furniture_area_m2": headroom.get("toy_soldier_under_furniture_area_m2", 0.0),
            "min_corridor_width_m": headroom.get("min_corridor_width_m", 0.0),
            "ceiling_height_m": headroom.get("ceiling_height_m", 2.5),
            "ray_error_before": ray_before,
        },
        "anchoring": {
            "doorframe_origin_locked": bool(raw_scan.get("doorframe_origin")),
            "scale_factor": scale_status["scale_factor"],
            "scale_confidence": scale_status["scale_confidence"],
            "needs_ruler_nbv": scale_status["needs_ruler_nbv"],
        },
        "clusters": clusters,
        "ruler_candidates": ruler_candidates,
        "fog_of_war_nbv": nbv_top,
    }
    if debug_frame:
        obs["latest_phone_pose"] = debug_frame.get("smoothed_pose") or debug_frame.get("pose")
        if debug_frame.get("keyframe_path"):
            obs["keyframe_path"] = debug_frame["keyframe_path"]
    return obs


# ---------------------------------------------------------------------------
# Prompt Builder & Local Model Backends (Ollama / OpenAI-Compatible / Heuristic)
# ---------------------------------------------------------------------------


def build_qwen_pass_messages(observation: dict[str, Any]) -> list[dict[str, str]]:
    """Build ultra-compact system + user messages tuned for Qwen 0.5B / 3B JSON tool calling."""
    system_prompt = (
        "You are DOOM_SCAN's Blender MCP Spatial Director (Pass 1/2 RoomPlan deduction). "
        "You NEVER invent raw 3D vertex coordinates. You inspect real apartment geometry, deduce "
        "what real room this is (studio_apartment, living_room, bedroom, home_office, kitchen_dining, hallway), "
        "and emit valid atomic MCP tool calls so Blender sculpts low-poly 11cm toy-soldier compound colliders.\n\n"
        "Allowed tools and exact args:\n"
        "1. fit_compound_collider: {\"cluster_id\": str, \"archetype\": \"wall_plane\"|\"box_solid\"|\"slab_with_legs\"|\"under_clearance_cut\", \"seat_height_m\": float(optional), \"clearance_z_m\": float(optional)}\n"
        "   - Use slab_with_legs for chairs, desks, tables, coffee tables (open underneath for 11cm toy soldiers).\n"
        "   - Use under_clearance_cut for couches, sofas, beds, recliners (0.14m crawlspace underneath).\n"
        "   - Use box_solid for solid floor clutter, dressers, bookshelves.\n"
        "   - Use wall_plane for walls or partitions.\n"
        "2. carve_under: {\"cluster_id\": str, \"clearance_z_m\": 0.14, \"use_legs\": bool}\n"
        "3. snap_wall: {\"cluster_id\": str}\n"
        "4. register_accidental_ruler: {\"cluster_id\": str, \"semantic_class\": str, \"axis\": \"height\"|\"width\", \"observed_raw\": float}\n\n"
        "Respond with STRICT JSON ONLY (no markdown, no extra text):\n"
        "{\n"
        "  \"room_type\": \"living_room\",\n"
        "  \"room_confidence\": 0.85,\n"
        "  \"reasoning\": \"Short deduction of apartment layout and under-furniture gaps.\",\n"
        "  \"tool_calls\": [\n"
        "    {\"name\": \"fit_compound_collider\", \"args\": {\"cluster_id\": \"obj_04\", \"archetype\": \"slab_with_legs\"}}\n"
        "  ],\n"
        "  \"next_pass_cues\": [\"Aim low under couch to clear Fog of War\"]\n"
        "}"
    )
    user_prompt = (
        f"Pass {observation.get('pass_index', 1)} apartment scan state:\n"
        + json.dumps(observation, indent=2)
        + "\nReturn STRICT JSON with room_type, reasoning, tool_calls (1-6 calls for the highest-impact clusters/rulers), and next_pass_cues."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def check_local_setup(
    *,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    blender_host: str = "127.0.0.1",
    blender_port: int = 9876,
    timeout: float = 2.5,
) -> dict[str, Any]:
    """Check whether local Ollama (GTX 1660) and Blender 5.2 (:9876) are reachable."""
    ollama_ok = False
    ollama_models: list[str] = []
    ollama_err: str | None = None
    try:
        req = Request(f"{ollama_url.rstrip('/')}/api/tags", method="GET")
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            ollama_models = [str(m.get("name")) for m in (data.get("models") or []) if m.get("name")]
            ollama_ok = True
    except (URLError, HTTPError, OSError, json.JSONDecodeError) as exc:
        ollama_err = str(exc)

    blender_ok = False
    blender_info: dict[str, Any] = {}
    blender_err: str | None = None
    try:
        blender_info = ping_blender(host=blender_host, port=blender_port)
        blender_ok = True
    except BlenderBridgeError as exc:
        blender_err = str(exc)

    qwen_installed = [m for m in ollama_models if "qwen" in m.lower()]
    return {
        "ok": True,
        "ollama": {
            "reachable": ollama_ok,
            "url": ollama_url,
            "models": ollama_models,
            "qwen_models": qwen_installed,
            "error": ollama_err,
            "recommended_gtx1660_commands": [
                "ollama pull qwen2.5:0.5b   # ~400MB VRAM — ultra-fast JSON tool-calling test",
                "ollama pull qwen2.5:3b     # ~2.2GB VRAM — much sharper apartment reasoning on GTX 1660",
                "ollama pull qwen2.5vl:3b   # ~2.6GB VRAM — multimodal vision+depth keyframe reasoning",
            ],
        },
        "blender": {
            "reachable": blender_ok,
            "target": f"{blender_host}:{blender_port}",
            "info": blender_info,
            "error": blender_err,
        },
    }


def _call_ollama_chat(
    model: str,
    messages: list[dict[str, Any]],
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    image_path: str | Path | None = None,
    temperature: float = 0.15,
    timeout: float = 60.0,
) -> str:
    payload_msgs = [dict(m) for m in messages]
    if image_path and Path(image_path).exists():
        img_b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        if payload_msgs:
            payload_msgs[-1]["images"] = [img_b64]

    body = {
        "model": model,
        "messages": payload_msgs,
        "stream": False,
        "format": "json",
        "options": {"temperature": float(temperature), "num_predict": 700},
    }
    req = Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data.get("message") or {}
    return str(msg.get("content") or "")


def _call_openai_chat(
    model: str,
    messages: list[dict[str, Any]],
    *,
    base_url: str = DEFAULT_OPENAI_URL,
    api_key: str | None = None,
    temperature: float = 0.15,
    timeout: float = 60.0,
) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": 700,
    }
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    req = Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices") or []
    if not choices:
        return ""
    return str((choices[0].get("message") or {}).get("content") or "")


def _extract_first_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    # Strip markdown fences if model ignored strict JSON instruction
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _heuristic_room_deduction(observation: dict[str, Any]) -> dict[str, Any]:
    """Deterministic zero-GPU RoomPlan Pass-1/2 deduction fallback."""
    clusters = observation.get("clusters") or []
    labels = " ".join(str(c.get("label", "")).lower() for c in clusters)
    has_bed = "bed" in labels
    has_couch = "couch" in labels or "sofa" in labels or "recliner" in labels
    has_desk = "desk" in labels

    if has_bed and has_couch:
        room_type = "studio_apartment"
    elif has_couch:
        room_type = "living_room"
    elif has_bed:
        room_type = "bedroom"
    elif has_desk:
        room_type = "home_office"
    else:
        room_type = "studio_apartment"

    calls: list[dict[str, Any]] = []
    # Lock scale first if an accidental ruler candidate is available and scale is unlocked
    anch = observation.get("anchoring") or {}
    if anch.get("needs_ruler_nbv") and observation.get("ruler_candidates"):
        top_r = observation["ruler_candidates"][0]
        if top_r.get("semantic_class") and float(top_r.get("observed_raw", 0.0)) > 0.03:
            calls.append(
                {
                    "name": "register_accidental_ruler",
                    "args": {
                        "cluster_id": f"ruler_{top_r['semantic_class']}",
                        "semantic_class": str(top_r["semantic_class"]),
                        "axis": "height",
                        "observed_raw": float(top_r["observed_raw"]),
                    },
                }
            )

    for cl in clusters[:6]:
        cid = str(cl["cluster_id"])
        lbl = str(cl.get("label", "")).lower()
        z_max = float(cl.get("z_max", 0.8))
        sx = float(cl.get("size_x", 0.8))
        sy = float(cl.get("size_y", 0.6))
        if any(k in lbl for k in ("door", "wall", "partition")):
            calls.append({"name": "snap_wall", "args": {"cluster_id": cid}})
        elif any(k in lbl for k in ("chair", "table", "desk", "stool", "recliner")):
            seat_h = round(max(0.32, min(z_max - 0.05, 0.45 if "chair" in lbl else 0.72)), 2)
            calls.append(
                {
                    "name": "fit_compound_collider",
                    "args": {
                        "cluster_id": cid,
                        "archetype": "slab_with_legs",
                        "seat_height_m": seat_h,
                        "carve_under": True,
                    },
                }
            )
        elif any(k in lbl for k in ("couch", "sofa", "bed")):
            calls.append(
                {
                    "name": "carve_under",
                    "args": {"cluster_id": cid, "clearance_z_m": 0.14, "use_legs": False},
                }
            )
        elif 0.35 <= z_max <= 0.85 and max(sx, sy) >= 0.45:
            calls.append(
                {
                    "name": "fit_compound_collider",
                    "args": {"cluster_id": cid, "archetype": "slab_with_legs", "carve_under": True},
                }
            )
        else:
            calls.append(
                {
                    "name": "fit_compound_collider",
                    "args": {"cluster_id": cid, "archetype": "box_solid", "carve_under": False},
                }
            )

    nbv_cues = [
        str(p.get("prompt")) for p in (observation.get("fog_of_war_nbv") or [])[:3] if p.get("prompt")
    ]
    if not anch.get("doorframe_origin_locked"):
        nbv_cues.insert(0, "Tap 2-PT DOORFRAME to lock persistent Manhattan room origin across sessions.")

    return {
        "room_type": room_type,
        "room_confidence": 0.82 if clusters else 0.45,
        "reasoning": (
            f"Deduced {room_type} ({observation['room_metrics']['walkable_area_m2']}m² walkable, "
            f"{len(clusters)} clusters); fitting toy-soldier under-furniture clearances and scale rulers."
        ),
        "tool_calls": calls,
        "next_pass_cues": nbv_cues,
    }


def parse_and_validate_qwen_plan(
    raw_text: str,
    observation: dict[str, Any],
) -> tuple[dict[str, Any], bool, list[str]]:
    """Parse strict JSON plan from small Qwen models; validate/normalize every tool call."""
    warnings: list[str] = []
    parsed = _extract_first_json_object(raw_text)
    if not parsed:
        warnings.append("Model did not return parseable JSON; used deterministic Pass-1 fallback.")
        return _heuristic_room_deduction(observation), True, warnings

    valid_cluster_ids = {str(c["cluster_id"]) for c in (observation.get("clusters") or [])}
    raw_calls = parsed.get("tool_calls") or parsed.get("actions") or []
    cleaned_calls: list[dict[str, Any]] = []

    if isinstance(raw_calls, list):
        for item in raw_calls[:8]:
            if not isinstance(item, dict):
                continue
            tname = str(item.get("name") or item.get("tool") or "").strip()
            targs = item.get("args") or item.get("arguments") or {}
            if not isinstance(targs, dict):
                continue
            if tname not in ALLOWED_AGENT_TOOLS:
                warnings.append(f"Dropped unsupported tool '{tname}'.")
                continue

            norm_args = dict(targs)
            if tname in ("fit_compound_collider", "carve_under", "snap_wall", "clamp_visual_shell"):
                cid = str(norm_args.get("cluster_id") or "")
                if not cid and valid_cluster_ids:
                    cid = next(iter(valid_cluster_ids))
                if not cid:
                    continue
                norm_args["cluster_id"] = cid
                if tname == "fit_compound_collider":
                    arch = str(norm_args.get("archetype") or "box_solid")
                    if arch not in COMPOUND_COLLIDER_ARCHETYPES:
                        warnings.append(f"Clamped invalid archetype '{arch}' -> 'box_solid'.")
                        arch = "box_solid"
                    norm_args["archetype"] = arch
            elif tname == "register_accidental_ruler":
                norm_args.setdefault("cluster_id", "ruler_qwen_01")
                if not (norm_args.get("observed_raw") or norm_args.get("observed_raw_m")):
                    continue

            cleaned_calls.append({"name": tname, "args": norm_args})

    if not cleaned_calls:
        warnings.append("Model returned zero valid tool_calls; supplemented with deterministic Pass-1 plan.")
        fallback = _heuristic_room_deduction(observation)
        fallback["room_type"] = str(parsed.get("room_type") or fallback["room_type"])
        if parsed.get("reasoning"):
            fallback["reasoning"] = f"{parsed['reasoning']} [fallback tool calls applied]"
        return fallback, True, warnings

    room_type = str(parsed.get("room_type") or "studio_apartment")
    try:
        conf = max(0.0, min(1.0, float(parsed.get("room_confidence", 0.75))))
    except (TypeError, ValueError):
        conf = 0.75

    return (
        {
            "room_type": room_type,
            "room_confidence": round(conf, 3),
            "reasoning": str(parsed.get("reasoning") or "Spatial deduction pass completed."),
            "tool_calls": cleaned_calls,
            "next_pass_cues": [str(c) for c in (parsed.get("next_pass_cues") or [])][:5],
        },
        False,
        warnings,
    )


# ---------------------------------------------------------------------------
# Main Pass Execution Loop (Qwen -> DoomMcpServer -> Blender + Flywheel JSONL)
# ---------------------------------------------------------------------------


def run_mcp_agent_pass(
    mcp: DoomMcpServer,
    *,
    backend: str = "ollama",
    model: str = DEFAULT_MODEL,
    base_url: str | None = None,
    api_key: str | None = None,
    scan_path: str | Path | None = None,
    pass_index: int = 1,
    push_to_blender: bool = False,
    lod_level: int = 1,
    target_max_tris: int = 4500,
    actor: str = "qwen_mcp",
    debug_frame: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Execute one full Pass (Inspect -> Qwen Deduction -> Atomic MCP Tools -> Blender + Flywheel)."""
    t0 = time.perf_counter()
    obs = build_pass_observation(mcp, scan_path=scan_path, pass_index=pass_index, debug_frame=debug_frame)
    messages = build_qwen_pass_messages(obs)

    raw_response = ""
    backend_used = backend
    fallback_used = False
    warnings: list[str] = []
    backend_error: str | None = None

    if backend == "heuristic_local":
        plan = _heuristic_room_deduction(obs)
        raw_response = json.dumps(plan)
    elif backend == "ollama":
        url = base_url or DEFAULT_OLLAMA_URL
        try:
            img_p = (debug_frame or {}).get("keyframe_path")
            raw_response = _call_ollama_chat(
                model,
                messages,
                base_url=url,
                image_path=img_p if ("vl" in model.lower() or "vision" in model.lower()) else None,
                timeout=timeout,
            )
            plan, fallback_used, warnings = parse_and_validate_qwen_plan(raw_response, obs)
        except (URLError, HTTPError, OSError, TimeoutError) as exc:
            backend_error = f"Ollama unreachable at {url} ({exc}); ran heuristic_local fallback."
            warnings.append(backend_error)
            backend_used = "heuristic_local_fallback"
            fallback_used = True
            plan = _heuristic_room_deduction(obs)
    elif backend == "openai":
        url = base_url or DEFAULT_OPENAI_URL
        try:
            raw_response = _call_openai_chat(model, messages, base_url=url, api_key=api_key, timeout=timeout)
            plan, fallback_used, warnings = parse_and_validate_qwen_plan(raw_response, obs)
        except (URLError, HTTPError, OSError, TimeoutError) as exc:
            backend_error = f"OpenAI-compatible endpoint unreachable at {url} ({exc}); ran heuristic_local fallback."
            warnings.append(backend_error)
            backend_used = "heuristic_local_fallback"
            fallback_used = True
            plan = _heuristic_room_deduction(obs)
    else:
        raise ValueError(f"Unsupported backend '{backend}'. Expected 'ollama', 'openai', or 'heuristic_local'.")

    # If a real LLM returned bad/fallback JSON, log a rejected raw attempt to flywheel for DPO learning
    if fallback_used and raw_response.strip():
        bad_rec = build_trajectory_record(
            episode_id=f"ep_pass{pass_index}_{int(time.time())}",
            actor=actor,
            tool_name="qwen_raw_invalid_json",
            tool_args={"model": model, "raw_snippet": raw_response[:300]},
            state_summary={
                "target_cluster_id": "room_pass_deduction",
                "aabb_m": [4.0, 4.0, 2.5],
                "unknown_under_ratio": 0.5,
                "ray_error_before": obs["room_metrics"]["ray_error_before"],
            },
            ray_error_after=obs["room_metrics"]["ray_error_before"],
            user_feedback="rejected",
            extra_outcome={"warnings": warnings},
        )
        append_trajectory_record(bad_rec, flywheel_path=mcp.flywheel_path)

    executed_steps: list[dict[str, Any]] = []
    scan_arg = str(scan_path) if scan_path else None

    for call in plan.get("tool_calls") or []:
        tname = call["name"]
        targs = dict(call.get("args") or {})
        targs.setdefault("actor", actor)
        if scan_arg and "scan_path" not in targs:
            targs["scan_path"] = scan_arg
        if tname in ("fit_compound_collider", "carve_under", "snap_wall"):
            targs.setdefault("push_to_blender", False)
        try:
            res = mcp.call_tool(tname, targs)
            executed_steps.append(
                {
                    "tool": tname,
                    "args": targs,
                    "ok": bool(res.get("ok", True)),
                    "summary": {
                        k: res[k]
                        for k in (
                            "cluster_id",
                            "archetype",
                            "clearance_below_m",
                            "toy_soldier_passable",
                            "scale_factor",
                            "flywheel_episode_id",
                        )
                        if k in res
                    },
                }
            )
        except Exception as exc:
            executed_steps.append({"tool": tname, "args": targs, "ok": False, "error": str(exc)})

    # Build/plan updated digital twin at the end of the pass (pushes live to Blender if requested)
    twin_args: dict[str, Any] = {
        "dry_run": not push_to_blender,
        "lod_level": int(lod_level),
        "capture_stage": "L2",
        "target_max_tris": int(target_max_tris),
        "actor": actor,
    }
    if scan_arg:
        twin_args["scan_path"] = scan_arg

    twin_result: dict[str, Any]
    try:
        twin_result = mcp.call_tool("build_digital_twin", twin_args)
    except BlenderBridgeError as exc:
        warnings.append(f"Live Blender push skipped ({exc}); ran dry-run twin plan instead.")
        twin_args["dry_run"] = True
        twin_result = mcp.call_tool("build_digital_twin", twin_args)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "pass_index": int(pass_index),
        "backend": backend_used,
        "model": model,
        "fallback_used": fallback_used,
        "backend_error": backend_error,
        "warnings": warnings,
        "deduction": {
            "room_type": plan.get("room_type"),
            "room_confidence": plan.get("room_confidence"),
            "reasoning": plan.get("reasoning"),
            "next_pass_cues": plan.get("next_pass_cues") or [],
        },
        "executed_steps": executed_steps,
        "steps_succeeded": sum(1 for s in executed_steps if s.get("ok")),
        "twin_summary": {
            "dry_run": twin_result.get("dry_run", True),
            "final_tris": twin_result.get("final_tris", twin_result.get("lod_optimized_tris")),
            "tri_reduction_pct": twin_result.get("tri_reduction_pct"),
            "within_budget": twin_result.get("within_budget"),
            "objects_created": twin_result.get("objects_created"),
        },
        "flywheel_path": str(mcp.flywheel_path),
        "elapsed_ms": elapsed_ms,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run local Qwen -> DOOM_SCAN Blender MCP sculpting pass")
    p.add_argument("--check-local", action="store_true", help="Check local Ollama models & Blender :9876 connection")
    p.add_argument("--backend", choices=["ollama", "openai", "heuristic_local"], default="ollama")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Local model name (e.g. qwen2.5:0.5b, qwen2.5:3b, qwen2.5vl:3b)")
    p.add_argument("--base-url", default=None, help="Override Ollama or OpenAI-compatible base URL")
    p.add_argument("--api-key", default=None, help="Optional Bearer token for OpenAI-compatible endpoints")
    p.add_argument("--scan-file", default=str(DEFAULT_SCAN_PATH), help="Path to apartment_scan.json")
    p.add_argument("--flywheel-file", default=None, help="Optional path to flywheel_trajectories.jsonl")
    p.add_argument("--passes", type=int, default=1, help="Number of sequential sculpting passes (default: 1)")
    p.add_argument("--push-blender", action="store_true", help="Push each pass live into Blender 5.2 (:9876)")
    p.add_argument("--blender-host", default="127.0.0.1")
    p.add_argument("--blender-port", type=int, default=9876)
    p.add_argument("--lod", type=int, choices=[0, 1, 2], default=1)
    p.add_argument("--target-max-tris", type=int, default=4500)
    p.add_argument("--actor", choices=["qwen_mcp", "teacher_offline", "human_designer"], default="qwen_mcp")
    args = p.parse_args(argv)

    if args.check_local:
        status = check_local_setup(
            ollama_url=args.base_url or DEFAULT_OLLAMA_URL,
            blender_host=args.blender_host,
            blender_port=args.blender_port,
        )
        print(json.dumps(status, indent=2))
        return 0

    mcp = DoomMcpServer(
        blender_host=args.blender_host,
        blender_port=args.blender_port,
        default_scan_path=Path(args.scan_file),
        flywheel_path=Path(args.flywheel_file) if args.flywheel_file else None,
    )

    results = []
    for idx in range(1, max(1, args.passes) + 1):
        res = run_mcp_agent_pass(
            mcp,
            backend=args.backend,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            scan_path=args.scan_file,
            pass_index=idx,
            push_to_blender=args.push_blender,
            lod_level=args.lod,
            target_max_tris=args.target_max_tris,
            actor=args.actor,
        )
        results.append(res)
    print(json.dumps(results[0] if len(results) == 1 else {"ok": True, "passes": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
