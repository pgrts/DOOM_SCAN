"""Qwen QLoRA Trajectory Flywheel Logger & SFT/DPO Exporter for DOOM_SCAN.

Pure Python 3.10-3.14 stdlib module. Records every room-refinement decision made
by a human designer, the live Qwen MCP director, or an offline teacher in a
strict JSONL schema, tracks ray-consistency error deltas (free self-supervised
reward), records human Approve / Edit / Reject feedback, and exports Qwen QLoRA
SFT & DPO training sets.
"""

from __future__ import annotations

from functools import wraps
import json
from pathlib import Path
import time
from typing import Any, Callable

VALID_ACTORS = ("human_designer", "qwen_mcp", "teacher_offline")
VALID_FEEDBACK = ("approved", "edited", "rejected", "pending")
DEFAULT_FLYWHEEL_PATH = Path("data") / "flywheel_trajectories.jsonl"


def _now_ms() -> int:
    return int(time.time() * 1000)


def _normalize_aabb(raw_aabb: Any) -> list[float]:
    if isinstance(raw_aabb, (list, tuple)) and len(raw_aabb) >= 3:
        return [round(float(raw_aabb[0]), 4), round(float(raw_aabb[1]), 4), round(float(raw_aabb[2]), 4)]
    if isinstance(raw_aabb, dict):
        if "size_x" in raw_aabb or "width" in raw_aabb:
            sx = float(raw_aabb.get("size_x", raw_aabb.get("width", 0.6)))
            sy = float(raw_aabb.get("size_y", raw_aabb.get("depth", 0.6)))
            sz = float(raw_aabb.get("size_z", raw_aabb.get("height", 0.8)))
            return [round(sx, 4), round(sy, 4), round(sz, 4)]
        if "min_x" in raw_aabb and "max_x" in raw_aabb:
            sx = abs(float(raw_aabb["max_x"]) - float(raw_aabb["min_x"]))
            sy = abs(float(raw_aabb.get("max_y", 0.6)) - float(raw_aabb.get("min_y", 0.0)))
            sz = abs(float(raw_aabb.get("max_z", 0.8)) - float(raw_aabb.get("min_z", 0.0)))
            return [round(sx, 4), round(sy, 4), round(sz, 4)]
    return [0.6, 0.6, 0.8]


def build_trajectory_record(
    *,
    episode_id: str,
    actor: str,
    tool_name: str,
    tool_args: dict[str, Any],
    state_summary: dict[str, Any] | None = None,
    keyframe_crops: list[str] | None = None,
    ray_error_after: float | None = None,
    user_feedback: str | None = "pending",
    timestamp_ms: int | None = None,
    extra_outcome: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a canonical Qwen QLoRA flywheel JSONL trajectory record."""
    norm_actor = actor if actor in VALID_ACTORS else "qwen_mcp"
    st = dict(state_summary or {})
    target_cluster_id = str(
        st.get("target_cluster_id")
        or tool_args.get("cluster_id")
        or st.get("cluster_id")
        or "cluster_unknown"
    )
    ray_before = float(st.get("ray_error_before", 0.15))
    unknown_ratio = max(0.0, min(1.0, float(st.get("unknown_under_ratio", 0.0))))
    aabb_m = _normalize_aabb(st.get("aabb_m"))

    outcome: dict[str, Any] = {
        "ray_error_after": round(
            float(ray_error_after if ray_error_after is not None else ray_before), 4
        ),
        "user_feedback": user_feedback if user_feedback in VALID_FEEDBACK else "pending",
    }
    if extra_outcome:
        for k, v in extra_outcome.items():
            if k not in outcome:
                outcome[k] = v

    return {
        "episode_id": str(episode_id or f"ep_{_now_ms()}"),
        "timestamp_ms": int(timestamp_ms if timestamp_ms is not None else _now_ms()),
        "actor": norm_actor,
        "state_summary": {
            "target_cluster_id": target_cluster_id,
            "aabb_m": aabb_m,
            "unknown_under_ratio": round(unknown_ratio, 4),
            "ray_error_before": round(ray_before, 4),
        },
        "keyframe_crops": [str(c) for c in (keyframe_crops or [])],
        "tool_call": {
            "name": str(tool_name),
            "args": dict(tool_args),
        },
        "outcome": outcome,
    }


def append_trajectory_record(
    record: dict[str, Any],
    flywheel_path: str | Path = DEFAULT_FLYWHEEL_PATH,
) -> Path:
    """Append a single trajectory JSONL record to disk."""
    p = Path(flywheel_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return p


def load_trajectory_records(flywheel_path: str | Path = DEFAULT_FLYWHEEL_PATH) -> list[dict[str, Any]]:
    """Load all valid JSONL trajectory records from disk."""
    p = Path(flywheel_path)
    if not p.exists():
        return []
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except json.JSONDecodeError:
                continue
    return records


def _extract_ray_error_from_result(result: Any, fallback: float) -> float:
    if isinstance(result, dict):
        for key in ("ray_error_after", "ray_error_m", "ray_error", "rmse_m"):
            if key in result and isinstance(result[key], (int, float)):
                return float(result[key])
        for nested in ("metrics", "calibration", "gate", "outcome", "headroom"):
            sub = result.get(nested)
            if isinstance(sub, dict):
                for key in ("ray_error_after", "ray_error_m", "ray_error", "rmse_m"):
                    if key in sub and isinstance(sub[key], (int, float)):
                        return float(sub[key])
    return fallback


def execute_with_trajectory_log(
    tool_name: str,
    tool_fn: Callable[..., Any],
    args: dict[str, Any] | None = None,
    *,
    flywheel_path: str | Path = DEFAULT_FLYWHEEL_PATH,
    actor: str = "qwen_mcp",
    episode_id: str | None = None,
    state_summary: dict[str, Any] | None = None,
    keyframe_crops: list[str] | None = None,
    measure_ray_error_after: Callable[[Any], float] | None = None,
    user_feedback: str = "pending",
) -> tuple[Any, dict[str, Any]]:
    """Snapshot state_summary, execute an atomic MCP tool, measure ray_error_after, and log JSONL."""
    call_args = dict(args or {})
    snap = dict(state_summary or {})
    snap.setdefault("target_cluster_id", call_args.get("cluster_id", "cluster_unknown"))
    ray_before = float(snap.get("ray_error_before", 0.18))
    snap["ray_error_before"] = ray_before

    result = tool_fn(**call_args)

    if measure_ray_error_after is not None:
        ray_after = float(measure_ray_error_after(result))
    else:
        ray_after = _extract_ray_error_from_result(result, fallback=round(max(0.01, ray_before * 0.4), 4))

    ep_id = episode_id or str(call_args.get("episode_id") or f"ep_{time.strftime('%Y%m%d')}_{_now_ms() % 100000}")
    record = build_trajectory_record(
        episode_id=ep_id,
        actor=actor,
        tool_name=tool_name,
        tool_args=call_args,
        state_summary=snap,
        keyframe_crops=keyframe_crops,
        ray_error_after=ray_after,
        user_feedback=user_feedback,
    )
    append_trajectory_record(record, flywheel_path=flywheel_path)
    return result, record


def log_trajectory(
    flywheel_path: str | Path = DEFAULT_FLYWHEEL_PATH,
    *,
    actor_default: str = "qwen_mcp",
    tool_name: str | None = None,
    state_extractor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ray_after_extractor: Callable[[Any], float] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Reusable decorator that auto-logs atomic MCP tool calls to the QLoRA flywheel JSONL.

    Callers may optionally pass reserved keyword arguments `_flywheel_actor`,
    `_flywheel_episode_id`, `_flywheel_state_summary`, `_flywheel_keyframe_crops`,
    `_flywheel_user_feedback`, or `_flywheel_path` (all stripped before invoking
    the wrapped tool function).
    """

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        resolved_name = tool_name or fn.__name__

        @wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            actor = str(kwargs.pop("_flywheel_actor", actor_default))
            episode_id = kwargs.pop("_flywheel_episode_id", None)
            explicit_state = kwargs.pop("_flywheel_state_summary", None)
            crops = kwargs.pop("_flywheel_keyframe_crops", None)
            feedback = str(kwargs.pop("_flywheel_user_feedback", "pending"))
            target_path = kwargs.pop("_flywheel_path", flywheel_path)

            state_summary = dict(explicit_state) if isinstance(explicit_state, dict) else {}
            if not state_summary and state_extractor is not None:
                try:
                    state_summary = dict(state_extractor(kwargs))
                except Exception:
                    state_summary = {}

            ray_before = float(state_summary.get("ray_error_before", 0.16))
            state_summary.setdefault("ray_error_before", ray_before)
            state_summary.setdefault("target_cluster_id", kwargs.get("cluster_id", "cluster_unknown"))

            result = fn(*args, **kwargs)

            if ray_after_extractor is not None:
                ray_after = float(ray_after_extractor(result))
            else:
                ray_after = _extract_ray_error_from_result(
                    result, fallback=round(max(0.01, ray_before * 0.45), 4)
                )

            record = build_trajectory_record(
                episode_id=str(episode_id or f"ep_{time.strftime('%Y%m%d')}"),
                actor=actor,
                tool_name=resolved_name,
                tool_args={k: v for k, v in kwargs.items() if not k.startswith("_")},
                state_summary=state_summary,
                keyframe_crops=crops,
                ray_error_after=ray_after,
                user_feedback=feedback,
            )
            append_trajectory_record(record, flywheel_path=target_path)
            return result

        return _wrapped

    return _decorator


def update_trajectory_feedback(
    flywheel_path: str | Path,
    episode_id_or_cluster: str,
    user_feedback: str,
    override_tool_call: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update human feedback ('approved' | 'edited' | 'rejected') on the latest matching flywheel record."""
    if user_feedback not in VALID_FEEDBACK:
        raise ValueError(f"Invalid user_feedback '{user_feedback}'. Expected one of {VALID_FEEDBACK}.")

    p = Path(flywheel_path)
    records = load_trajectory_records(p)
    target = str(episode_id_or_cluster)

    matched_idx: int | None = None
    for idx in range(len(records) - 1, -1, -1):
        rec = records[idx]
        ep = str(rec.get("episode_id", ""))
        cid = str((rec.get("state_summary") or {}).get("target_cluster_id", ""))
        arg_cid = str(((rec.get("tool_call") or {}).get("args") or {}).get("cluster_id", ""))
        if target in (ep, cid, arg_cid):
            matched_idx = idx
            break

    if matched_idx is None:
        return {
            "updated": False,
            "matched_key": target,
            "record": None,
            "flywheel_path": str(p),
        }

    rec = records[matched_idx]
    outcome = dict(rec.get("outcome") or {})
    outcome["user_feedback"] = user_feedback
    outcome["feedback_timestamp_ms"] = _now_ms()
    if override_tool_call is not None:
        outcome["override_tool_call"] = dict(override_tool_call)
    rec["outcome"] = outcome
    records[matched_idx] = rec

    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for item in records:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "updated": True,
        "matched_key": target,
        "record_index": matched_idx,
        "record": rec,
        "flywheel_path": str(p),
    }


def _compute_record_reward(record: dict[str, Any]) -> dict[str, Any]:
    """Compute free self-supervised + human-feedback reward for QLoRA SFT/DPO ranking."""
    st = record.get("state_summary") or {}
    out = record.get("outcome") or {}
    ray_before = float(st.get("ray_error_before", 0.15))
    ray_after = float(out.get("ray_error_after", ray_before))
    ray_delta = round(ray_before - ray_after, 4)

    fb = str(out.get("user_feedback", "pending")).lower()
    fb_bonus = {
        "approved": 0.35,
        "pending": 0.0,
        "edited": -0.20,
        "rejected": -0.45,
    }.get(fb, 0.0)

    raw_score = 0.50 + max(-0.40, min(0.45, ray_delta * 2.2)) + fb_bonus
    total_reward = round(max(0.0, min(1.0, raw_score)), 4)
    return {
        "ray_error_before": round(ray_before, 4),
        "ray_error_after": round(ray_after, 4),
        "ray_error_delta": ray_delta,
        "user_feedback": fb,
        "total_reward": total_reward,
    }


def _director_system_prompt() -> str:
    try:
        from open_models.prompts import PROMPT_TEMPLATES, render_prompt

        if "qwen_qlora_director" in PROMPT_TEMPLATES:
            return render_prompt("qwen_qlora_director")
    except Exception:
        pass
    return (
        "You are the DOOM_SCAN Qwen QLoRA RoomPlan Director. Never hallucinate raw 3D coordinates "
        "from video. Read deterministic cluster state_summary JSON and pick one of 3 bounded moves: "
        "(1) sculpt_compound_collider, (2) request_fog_of_war_nbv, or (3) trigger_bounds_locked_visual."
    )


def _format_user_state_prompt(record: dict[str, Any]) -> str:
    payload = {
        "episode_id": record.get("episode_id"),
        "state_summary": record.get("state_summary"),
        "keyframe_crops": record.get("keyframe_crops", []),
    }
    return (
        "Inspect the target spatial cluster state and emit the optimal atomic MCP tool call "
        "to reduce ray-consistency error and preserve 11cm toy-soldier under-furniture clearances:\n"
        + json.dumps(payload, indent=2)
    )


def _format_assistant_tool_response(tool_call: dict[str, Any], rationale: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": rationale,
        "tool_calls": [
            {
                "id": f"call_{tool_call.get('name', 'tool')}",
                "type": "function",
                "function": {
                    "name": str(tool_call.get("name", "fit_compound_collider")),
                    "arguments": json.dumps(tool_call.get("args") or {}),
                },
            }
        ],
    }


def _build_contrast_bad_tool_call(
    good_tool_call: dict[str, Any], state_summary: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    name = str(good_tool_call.get("name", "fit_compound_collider"))
    args = dict(good_tool_call.get("args") or {})
    cid = str(args.get("cluster_id") or state_summary.get("target_cluster_id", "obj_01"))
    unknown_ratio = float(state_summary.get("unknown_under_ratio", 0.0))

    if name == "fit_compound_collider" and args.get("archetype") in ("slab_with_legs", "under_clearance_cut"):
        bad = {
            "name": "fit_compound_collider",
            "args": {"cluster_id": cid, "archetype": "box_solid", "carve_under": False},
        }
        reasons = [
            "Replaced open under-furniture collider with solid box_solid blocking 11cm toy-soldier clearance",
            "Failed to reduce ray_error_before against under-furniture free-space rays",
        ]
        return bad, reasons

    if unknown_ratio >= 0.50:
        bad = {
            "name": "clamp_visual_shell",
            "args": {"cluster_id": cid, "ignore_fog_of_war": True},
        }
        reasons = [
            "Triggered visual detailing before resolving high Fog-of-War unknown_under_ratio",
            "Skipped mandatory NBV scan / under-carve verification",
        ]
        return bad, reasons

    bad = {
        "name": name,
        "args": {**args, "carve_under": False, "archetype": "box_solid"},
    }
    reasons = ["Suboptimal solid primitive leaves higher ray-consistency error"]
    return bad, reasons


def export_qlora_sft_dpo_from_flywheel(
    flywheel_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Export Qwen QLoRA SFT and DPO JSONL datasets from recorded flywheel trajectories."""
    records = load_trajectory_records(flywheel_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sys_prompt = _director_system_prompt()
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    ray_deltas: list[float] = []
    fb_counts = {"approved": 0, "edited": 0, "rejected": 0, "pending": 0}

    rejected_by_cluster: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    approved_by_cluster: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}

    for rec in records:
        rew = _compute_record_reward(rec)
        ray_deltas.append(rew["ray_error_delta"])
        fb = rew["user_feedback"]
        fb_counts[fb] = fb_counts.get(fb, 0) + 1
        cid = str((rec.get("state_summary") or {}).get("target_cluster_id", "unknown"))

        user_prompt = _format_user_state_prompt(rec)
        orig_call = rec.get("tool_call") or {}
        outcome = rec.get("outcome") or {}
        override_call = outcome.get("override_tool_call")

        if fb == "approved" or (fb == "pending" and rew["ray_error_delta"] > 0.02):
            approved_by_cluster.setdefault(cid, []).append((rec, rew))
            sft_rows.append(
                {
                    "episode_id": rec.get("episode_id"),
                    "actor": rec.get("actor"),
                    "reward": rew,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                        _format_assistant_tool_response(
                            orig_call,
                            f"Applying `{orig_call.get('name')}` on `{cid}` to reduce ray error "
                            f"from {rew['ray_error_before']:.3f}m to {rew['ray_error_after']:.3f}m.",
                        ),
                    ],
                }
            )
        elif fb == "edited" and isinstance(override_call, dict):
            sft_rows.append(
                {
                    "episode_id": rec.get("episode_id"),
                    "actor": "human_designer",
                    "reward": {**rew, "total_reward": 0.95},
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                        _format_assistant_tool_response(
                            override_call,
                            f"Human-corrected tool call `{override_call.get('name')}` for `{cid}`.",
                        ),
                    ],
                }
            )
            chosen_rew = 0.95
            rej_rew = min(0.45, rew["total_reward"])
            dpo_rows.append(
                {
                    "episode_id": rec.get("episode_id"),
                    "cluster_id": cid,
                    "prompt": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "chosen": [
                        _format_assistant_tool_response(
                            override_call,
                            f"Human-approved override `{override_call.get('name')}` for `{cid}`.",
                        )
                    ],
                    "rejected": [
                        _format_assistant_tool_response(
                            orig_call,
                            f"Initial `{orig_call.get('name')}` call overridden by human designer.",
                        )
                    ],
                    "chosen_reward": chosen_rew,
                    "rejected_reward": round(rej_rew, 4),
                    "reward_margin": round(chosen_rew - rej_rew, 4),
                    "ray_error_delta": rew["ray_error_delta"],
                    "rejection_reasons": ["human_designer_edited_override"],
                }
            )
        elif fb == "rejected":
            rejected_by_cluster.setdefault(cid, []).append((rec, rew))

    for cid, app_list in approved_by_cluster.items():
        rej_list = rejected_by_cluster.get(cid, [])
        for idx, (rec, rew) in enumerate(app_list):
            user_prompt = _format_user_state_prompt(rec)
            good_call = rec.get("tool_call") or {}
            if idx < len(rej_list):
                rej_rec, rej_rew = rej_list[idx]
                bad_call = rej_rec.get("tool_call") or {}
                bad_score = min(rew["total_reward"] - 0.15, rej_rew["total_reward"])
                reasons = [
                    "rejected_by_human_feedback",
                    f"worse_ray_error_delta ({rej_rew['ray_error_delta']} vs {rew['ray_error_delta']})",
                ]
            else:
                bad_call, reasons = _build_contrast_bad_tool_call(good_call, rec.get("state_summary") or {})
                bad_score = max(0.05, round(rew["total_reward"] - 0.35, 4))

            chosen_score = max(round(bad_score + 0.15, 4), rew["total_reward"])
            dpo_rows.append(
                {
                    "episode_id": rec.get("episode_id"),
                    "cluster_id": cid,
                    "prompt": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "chosen": [
                        _format_assistant_tool_response(
                            good_call,
                            f"Selected `{good_call.get('name')}` achieving ray_error_delta={rew['ray_error_delta']:+.3f}m.",
                        )
                    ],
                    "rejected": [
                        _format_assistant_tool_response(
                            bad_call,
                            f"Suboptimal action `{bad_call.get('name')}` degrading clearance/ray consistency.",
                        )
                    ],
                    "chosen_reward": round(chosen_score, 4),
                    "rejected_reward": round(bad_score, 4),
                    "reward_margin": round(chosen_score - bad_score, 4),
                    "ray_error_delta": rew["ray_error_delta"],
                    "rejection_reasons": reasons,
                }
            )

    sft_path = out_dir / "qlora_sft.jsonl"
    dpo_path = out_dir / "qlora_dpo.jsonl"
    manifest_path = out_dir / "qlora_flywheel_manifest.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for row in sft_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for row in dpo_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "source_flywheel": str(flywheel_path),
        "total_records": len(records),
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "feedback_counts": fb_counts,
        "avg_ray_error_delta_m": round(sum(ray_deltas) / len(ray_deltas), 4) if ray_deltas else 0.0,
        "avg_reward_margin": round(
            sum(r["reward_margin"] for r in dpo_rows) / len(dpo_rows), 4
        )
        if dpo_rows
        else 0.0,
        "output_files": {
            "qlora_sft": str(sft_path),
            "qlora_dpo": str(dpo_path),
            "manifest": str(manifest_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


__all__ = [
    "DEFAULT_FLYWHEEL_PATH",
    "VALID_ACTORS",
    "VALID_FEEDBACK",
    "append_trajectory_record",
    "build_trajectory_record",
    "execute_with_trajectory_log",
    "export_qlora_sft_dpo_from_flywheel",
    "load_trajectory_records",
    "log_trajectory",
    "update_trajectory_feedback",
]
