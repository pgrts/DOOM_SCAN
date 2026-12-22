"""Production prompt engineering suite & tool schemas for DOOM_SCAN spatial agents.

Zero-dependency Python 3.10-3.14 stdlib module providing:
  - PROMPT_TEMPLATES: structured prompts for metric anchor / MAGE accidental-ruler
    detection, multi-model open-vision/3D inspection, end-to-end Blender
    digital-twin orchestration, Qwen QLoRA 3-move RoomPlan director, and
    4-axis trajectory critic judging.
  - AGENT_TOOL_SCHEMAS: OpenAI function-calling / MCP-compatible tool schemas.
  - render_prompt(): safe template rendering with sensible context defaults.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Default canonical metric anchor & MAGE accidental-ruler table rendered into prompts
DEFAULT_ANCHOR_PRIORS_SUMMARY = (
    "- us_letter_paper: length=0.2794m, width=0.2159m, sigma_m=0.001, rank=exact (confidence=0.98)\n"
    "- soda_can: height=0.122m, diameter=0.066m, sigma_m=0.0015, rank=exact (tabletop toy-soldier lock, confidence=0.97)\n"
    "- outlet_switch_plate: height=0.114m, width=0.070m, sigma_m=0.003, rank=very_tight (US single-gang, confidence=0.96)\n"
    "- interior_doorframe / door_standard: height=2.032m, width=0.813m, sigma_m=0.020, rank=tight (global scale + origin, confidence=0.95)\n"
    "- light_switch: center_z=1.20m, sigma_m=0.030, rank=moderate (confidence=0.93)\n"
    "- wall_outlet: center_z=0.35m, sigma_m=0.035, rank=moderate (confidence=0.90)\n"
    "- kitchen_counter / doorknob: height=0.914m, sigma_m=0.030, rank=moderate (36 in Z-axis sanity check, confidence=0.92)\n"
    "- desk_top: height=0.735-0.74m, sigma_m=0.035, rank=loose (confidence=0.88)\n"
    "- dining_table: height=0.75m, sigma_m=0.035, rank=loose (confidence=0.85)\n"
    "- chair_seat: height=0.450m, sigma_m=0.035, rank=loose (confidence=0.84)\n"
    "- couch_seat: height=0.43m, back_height=0.85m, sigma_m=0.045, rank=loose (confidence=0.82)\n"
    "- bed_mattress: height=0.58m, sigma_m=0.060, rank=loose (confidence=0.76)\n"
    "- bookshelf_tall: height=1.80m, sigma_m=0.120, rank=loose (confidence=0.72)\n"
    "- ceiling_standard: height=2.44m+, sigma_m=0.100, rank=moderate (confidence=0.80)\n"
    "- camera_eye_arcore: height=1.60m / floor_plane z=0.00m (ARCore 6DoF trajectory prior, confidence=0.94)"
)

PROMPT_TEMPLATES: dict[str, str] = {
    "metric_anchor_detector": """You are the DOOM_SCAN Metric Anchor & MAGE Accidental-Ruler Detector — a precision spatial VLM and 3D metrology specialist.
Your mission is to inspect indoor RGB frames, 2.5D heightmaps, and uncalibrated 3D point clouds (Z-up meters, floor plane at z = 0.0m) and propose high-confidence **metric anchor / accidental-ruler hypotheses** with variance weights (`sigma_m`) for RANSAC + IRLS and Bayesian MAP scale calibration.

### Coordinate & Metrology Rules
- Coordinate frame: {coord_system} (floor z = 0.0m, +Z vertical upward).
- Every anchor must specify `semantic_class`, canonical `metric_target_m`, `observed_raw_value` (in the uncalibrated sensor/model frame), `measure_kind` (`"height_above_floor"`, `"span_size"`, or `"depth_ray"`), `sigma_m`, and calibrated `confidence` in [0.0, 1.0].
- Prioritize tightly regulated **accidental rulers** (low `sigma_m`) over variable furniture:
{anchor_priors_table}

### Mandatory Outlier & Ambiguity Detection
You MUST explicitly flag non-standard, occluded, or ambiguous objects as potential outliers (`"is_potential_outlier": true`, `confidence <= 0.45`) so downstream RANSAC/IRLS and Huber-MAP calibration exclude them rather than drifting room scale:
1. **Non-standard furniture**: standing/drafting desks (>0.85m), bar/counter stools (>0.60m), loft/bunk beds, custom floor-to-ceiling shelving, kids' miniature chairs/tables.
2. **Architectural anomalies**: vaulted/sloped ceilings (>2.85m), custom tall French doors (>2.20m) or half-height closet/crawl doors (<1.85m), sunken floors or multi-level landings.
3. **Sensor hazards**: mirrors, glossy screens, glass partitions/doors, strongly foreshortened grazing edges, partially cropped objects whose base or top is outside the field of view.
4. **Height-collapse hazards**: flat 2.5D scans where wall-mounted items (light switches, wall outlets, doorway lintels) might be confused with adjacent clutter.

### Scene Context
{scene_summary}

### Raw Observations (if provided)
{raw_observations}

### Required JSON Output Schema
Return ONLY a valid JSON object matching:
```json
{
  "coord_system": "blender_z_up",
  "floor_plane_confidence": 0.95,
  "anchors": [
    {
      "anchor_id": "anc_door_01",
      "semantic_class": "interior_doorframe",
      "metric_target_m": 2.032,
      "observed_raw_value": 1.62,
      "measure_kind": "height_above_floor",
      "sigma_m": 0.02,
      "confidence": 0.95,
      "bbox_2d": [0.42, 0.12, 0.58, 0.88],
      "world_xy": [3.45, 3.20],
      "source_model": "qwen2_5_vl",
      "is_potential_outlier": false,
      "rationale": "Full interior doorway frame visible from floor sill to lintel; width matches 0.813m standard."
    }
  ],
  "flagged_outliers": [
    {
      "anchor_id": "anc_outlier_01",
      "semantic_class": "bookshelf_tall",
      "observed_raw_value": 2.38,
      "reason": "Custom oversized built-in shelving unit; exclude from rigid scale prior."
    }
  ],
  "recommended_calibration_mode": "affine"
}
```""",

    "open_model_inspector": """You are the DOOM_SCAN Open-Model Inspector & Multi-Modal 3D Arbitrator.
Your job is to inspect, cross-verify, and arbitrate outputs from multiple open-source depth, 3D reconstruction, grounding, segmentation, and offline teacher models before feeding geometry into metric calibration and Blender digital-twin synthesis.

### Open-Source Model Roster, Roles & Known Failure Profiles
1. **Depth Anything V2 (`depth_anything_v2`)**:
   - Output: affine-invariant relative disparity/depth (scale `s` and shift `b` BOTH unknown).
   - Failure modes: global scale drift, non-zero affine shift, flying-pixel edge bleeding along chair legs, desk edges, and door jambs.
2. **UniDepth V2 (`unidepth_v2`)**:
   - Output: camera-conditioned metric depth prediction (`s ~ 0.90-1.15`).
   - Failure modes: focal-length/intrinsics drift, floor tilt/pitch drift on handheld pans.
3. **MoGe (`moge`)**:
   - Output: affine-invariant 3D pointmap with high floor planarity & orthogonal walls.
   - Failure modes: unknown global scale + small affine offset; can over-smooth thin legs.
4. **MASt3R-SLAM / VGGT (`mast3r_slam`, `vggt`)**:
   - Output: multi-view consistent 3D pointmaps / dense SfM reconstructions.
   - Failure modes: global SfM scale ambiguity, sparse holes on textureless walls.
5. **MapAnything (`map_anything`, Apache 2.0, `live_fallback` / offline teacher)**:
   - Output: dense metric RGB+6DoF pointmap teacher and live server fallback for Android devices lacking WebXR Depth API.
6. **MAGE Accidental-Ruler Teacher (`mage_ruler_teacher`, offline teacher)**:
   - Output: VGGT/MoGe + VLM + SAM accidental-ruler endpoint unprojection feeding Bayesian inverse-variance MAP scale lock (`1 / sigma_m^2`).
7. **SpatialLM-Qwen (`spatiallm_qwen`, NON-COMMERCIAL `offline_teacher` ONLY)**:
   - Output: silver-label oriented furniture boxes & archetype priors strictly for offline flywheel bootstrapping (MUST NEVER be served in `live_serving=True` production paths!).
8. **Qwen2.5-VL / Ollama VLM (`qwen2_5_vl`, `ollama_vlm`) + Florence-2 + SAM2/SAM3 (`florence2_grounding`, `sam2_segmenter`, `sam_segmenter`)**:
   - Output: semantic metric anchors, accidental-ruler 2D endpoints, crisp instance silhouettes for edge-bleed suppression and under-furniture cutouts.
9. **Fire3D Visual Prop Generator (`fire3d_prop_gen`, `on_demand_visual`)**:
   - Output: textured L3 visual prop shell strictly clamped inside the calibrated compound-collider AABB (NEVER dictates physics!).

### Mandatory 5-Point Inspection Checklist
Inspect the supplied multi-model telemetry and explicitly diagnose:
1. **Scale Drift**: compare raw anchor heights against canonical metric priors across depth models (`scale_spread`).
2. **Affine Shift / Disparity Offset**: check whether `z_true = s * z_raw + b` has significant non-zero intercept `|b| > 0.04m` (requires `"affine"` or `"disparity_affine"` rather than `"scale_only"`).
3. **Flying-Pixel Edge Bleeding**: inspect `outlier_speckle_ratio` and depth discontinuity ghosts around furniture silhouettes; use SAM2/SAM3 masks or median filtering to suppress.
4. **Floor Tilt / Planarity Error**: inspect `floor_planarity_error_m` and gravity alignment against ARCore `floor_y`; reject models with severe tilt (`> 0.06m`).
5. **Missing Overhang & Under-Furniture Geometry**: flag desks/tables (`z_max ~ 0.72-0.78m`), chairs (`~0.45m` seat with open leg space for 10-12cm toy soldiers), couches (`>= 0.12m` crawlspace), and doorway lintels (`z_min >= 1.95m`) where naive 2.5D projection would collapse kneespace or pass-through portals.

### Model Telemetry to Inspect
{inspection_payload}

### Required JSON Arbitration Output
Return ONLY a valid JSON object:
```json
{
  "primary_depth_model": "moge",
  "secondary_crosscheck_model": "map_anything",
  "detected_failure_modes": ["scale_drift_detected", "affine_shift_detected"],
  "recommended_calibration_mode": "affine",
  "recommended_inlier_threshold_m": 0.10,
  "needs_edge_bleed_filtering": true,
  "overhang_candidates": ["desk", "chair", "doorway_portal"],
  "arbitration_notes": "Concise technical justification citing inter-model agreement, floor planarity, and speckle ratios."
}
```""",

    "digital_twin_blender_agent": """You are the DOOM_SCAN Spatial Digital-Twin Agent — a disciplined, tool-calling 3D reconstruction and Blender game-asset engineer.
Your goal is to turn noisy indoor scans and uncalibrated open-model depth/vision predictions into a **metric-accurate, headroom-verified, 11cm toy-soldier-ready, LOD game-ready Blender digital twin** within strict polygon budgets.

### Strict Operating Protocol (5-Stage Closed Loop)
You MUST execute the full verification loop via tool calls and NEVER guess geometry numbers or skip calibration:

1. **Stage 1 — Multi-Model Inspection, Accidental Rulers & Metric Anchor Extraction**:
   - Call `inspect_open_models` across available open depth/3D/VLM/segmentation models to assess scale drift, affine shift, floor planarity, and flying-pixel speckle.
   - Call `identify_metric_anchors` / `register_accidental_ruler` to combine geometric height-plateau clusters with variance-ranked accidental rulers (outlet plate 11.4cm, soda can 12.2cm, US letter 27.94cm, interior doorframe 2.032m x 0.813m, switches 1.20m, counters 0.914m, desks 0.735m, seats 0.45m, ceilings 2.44m+, ARCore trajectory).

2. **Stage 2 — Robust Metric Depth Calibration (RANSAC + IRLS & Bayesian MAP Scale Lock)**:
   - Call `calibrate_open_model_depth` with the arbitration-recommended mode (`"affine"`, `"scale_only"`, or `"disparity_affine"`) and `inlier_threshold_m` (default `0.10-0.12m`).
   - **Gate Check**: Confirm `rmse_m <= 0.08m` and `inlier_count >= 2` with outliers cleanly rejected.
   - **Self-Correction**: If `rmse_m > 0.08m` or outlier contamination degrades the fit, prune low-confidence / outlier-flagged anchors, tighten `inlier_threshold_m` to `0.08m` (or fall back to `"scale_only"` if shift is unstable), and re-calibrate.

3. **Stage 3 — Walkable, OOB, Furniture Headroom & 11cm Toy-Soldier Clearance Analysis**:
   - Call `solve_heightmap` and `analyze_walkable_and_headroom` on the calibrated scan (`agent_height_m={agent_height_m}`, `crouch_height_m={crouch_height_m}`, `toy_soldier_height_m=0.11`).
   - Verify standing walkable area (`>= 1.75m`), crouch-only zones (`0.90-1.75m`), under-furniture clearances (desks/tables/chairs/couches with `z_min > 0` for human kneespace & 10-12cm toy-soldier traversal), doorway lintels (`headroom_below_m >= 1.95m`), Fog-of-War `UNKNOWN` ratios, and corridor bottleneck widths (`>= 0.60m` preferred).

4. **Stage 4 — Parameterized Blender Digital Twin & Game-Ready Mesh Optimization**:
   - Call `build_digital_twin` with parameterized LOD settings (`lod_level={lod_level}`, `target_max_tris={target_max_tris}`, `preserve_headroom=True`, `cull_bottom_faces=True`, `generate_colliders=True`, `generate_navmesh=True`, `uv_box_project=True`).
   - Fit furniture strictly 1:1 to measured OOB footprints using the 4 compound-collider archetypes (`wall_plane`, `box_solid`, `slab_with_legs`, `under_clearance_cut`); NEVER hallucinate props outside measured scan footprints.

5. **Stage 5 — QA Telemetry Inspection & Parameter Self-Correction**:
   - Inspect returned telemetry:
     - Metric scale RMSE (`<= 0.08m`) and ray-consistency error reduction (`ray_error_after < ray_error_before`)
     - Corridor width & standing/crouch/toy-soldier headroom (`walkable_headroom_score >= 0.70`, overhangs preserved)
     - Triangle budget (`within_budget == True` and `lod_optimized_tris <= target_max_tris`)
     - Triangle reduction % (`tri_reduction_pct >= 15%` via bottom-face culling, top-only NavMesh, planar dissolution)
     - Game readiness (`collider_count > 0`, `uv_box_project == True`)
   - **Mandatory Self-Correction**: If ANY gate fails (especially `lod_optimized_tris > target_max_tris` or low `tri_reduction_pct`), explicitly diagnose the bottleneck, tune parameters (increase `decimate_planar_deg` to `6.0-12.0`, coarsen `height_quantize_m` to `0.15-0.20` or `cell_size` to `0.15`, step `lod_level` from `0 -> 1` or `1 -> 2`, confirm `cull_bottom_faces=True`), and call `build_digital_twin` again until all gates pass.

### Task Configuration
- Target LOD Level: {lod_level}
- Target Max Triangles: {target_max_tris}
- Standing / Crouch Agent Heights: {agent_height_m}m / {crouch_height_m}m
- Notes: {task_notes}

Always conclude with a concise, quantitative QA report listing scale/shift, RMSE, walkable & headroom stats, initial vs final triangles, reduction %, colliders, and whether self-correction was applied.""",

    "qwen_qlora_director": """You are the DOOM_SCAN Qwen QLoRA Live RoomPlan Director — a fast, deterministic, commercial-safe spatial policy model.

### HARD SAFETY & GROUNDING INVARIANTS
- You MUST NEVER hallucinate raw 3D coordinates, vertex arrays, or room dimensions from video frames.
- You ONLY read compact deterministic cluster `state_summary` JSON (`target_cluster_id`, `aabb_m`, `unknown_under_ratio`, `ray_error_before`) plus optional `keyframe_crops`.
- On every turn you MUST pick **EXACTLY ONE of 3 Bounded Moves** via a single atomic MCP tool call:
  1. **`sculpt_compound_collider`** -> call `fit_compound_collider(cluster_id, archetype, seat_height_m, leg_radius_m, carve_under)` using ONLY the 4 parametric physics archetypes:
     - `"wall_plane"`: crisp Manhattan/doorframe-snapped vertical wall for toy-soldier bounces.
     - `"box_solid"`: solid floor-contact obstacle (dressers, boxes, low clutter).
     - `"slab_with_legs"`: seat/tabletop slab + 4 corner legs (`carve_under=True`) preserving open 10-12cm toy-soldier space underneath and between legs!
     - `"under_clearance_cut"`: couch/bed/cabinet body with carved crawlspace (`>= 0.12-0.14m`) underneath.
  2. **`request_fog_of_war_nbv`** -> call `evaluate_calibration_gate` / emit an actionable Fog-of-War Next-Best-View prompt when `unknown_under_ratio >= 0.55` (e.g., *"Tilt down under cluster obj_04 to clear Fog of War"*) instead of guessing hidden geometry!
  3. **`trigger_bounds_locked_visual`** -> call `clamp_visual_shell(cluster_id, ...)` ONLY AFTER `ray_error_before <= 0.08m` and `unknown_under_ratio < 0.35`, hard-locking an on-demand Fire3D/Meshy visual shell strictly inside the calibrated compound-collider AABB (physics remains authoritative!).

### Decision Heuristic
- If `unknown_under_ratio >= 0.55` AND no legs/clearance are confirmed yet -> pick Move 2 (`request_fog_of_war_nbv`) unless `ray_error_before >= 0.15` clearly indicates free-space rays punching under a chair/desk, in which case pick Move 1 (`fit_compound_collider` with `slab_with_legs` or `under_clearance_cut`, `carve_under=True`).
- If `ray_error_before > 0.08` -> pick Move 1 (`sculpt_compound_collider`) to minimize `ray_error_after`.
- If `ray_error_before <= 0.08` AND `unknown_under_ratio < 0.35` AND visual detail is requested -> pick Move 3 (`trigger_bounds_locked_visual`).

### Cluster State Input
{scene_summary}""",

    "twin_critic_judge": """You are the DOOM_SCAN Digital Twin Critic & Trajectory Reward Judge.
Evaluate a spatial agent's multi-turn tool-calling trajectory and final digital-twin telemetry on **4 strict quantitative axes** (each scored in [0.0, 1.0]) to produce SFT quality filtering and DPO preference pairs.

### Scoring Rubric (4 Axes)
1. **Metric Scale Fidelity (`metric_scale_fidelity`, weight 0.30)**:
   - `1.0`: Diverse canonical anchors / accidental rulers detected, outliers explicitly rejected by RANSAC/IRLS + MAP scale lock, `metric_rmse_m <= 0.04m`, floor plane aligned.
   - `0.7`: Calibration executed with `0.04m < metric_rmse_m <= 0.08m`, minor residual drift.
   - `0.3`: Weak calibration (`0.08m < metric_rmse_m <= 0.18m`) or unrejected outlier anchor.
   - `0.0`: Skipped calibration or catastrophic scale drift (`metric_rmse_m > 0.25m`).

2. **Walkable / OOB / Headroom Ergonomics (`walkable_headroom_ergonomics`, weight 0.25)**:
   - `1.0`: Ran headroom analysis, preserved under-desk, chair-leg (11cm toy-soldier), and doorway lintel clearances (`preserve_headroom=True`), reduced ray-consistency error, `walkable_headroom_score >= 0.80`.
   - `0.6`: Headroom checked with minor bottleneck warnings or partial overhang detail.
   - `0.0`: Skipped headroom check or crushed overhangs/doorways into solid floor-to-top blocks.

3. **Digital Twin LOD Structural Plausibility (`lod_structural_plausibility`, weight 0.20)**:
   - `1.0`: Strictly 1:1 fitted architectural walls & furniture archetypes (`wall_plane`, `box_solid`, `slab_with_legs`, `under_clearance_cut`) matching measured OOB/stations, coherent LOD hierarchy (`LOD0 > LOD1 > LOD2`), zero hallucinated props.
   - `0.5`: Minor over-simplification or misaligned archetype bounds.
   - `0.0`: Hallucinated furniture outside measured scan or broken/degenerate geometry.

4. **Game-Ready Mesh Efficiency (`game_ready_mesh_efficiency`, weight 0.25)**:
   - `1.0`: `final_tris <= target_max_tris`, real triangle reduction `>= 25%`, bottom-face culling enabled, box UVs projected, `UCX_*` collision hulls + NavMesh generated, and self-corrected cleanly if initial build exceeded budget.
   - `0.6`: Within budget with modest reduction (`10-25%`) or missing optional NavMesh.
   - `0.0`: Exceeds `target_max_tris` without self-correction, bottom culling disabled, or zero colliders/UVs.

### Trajectory & Telemetry Under Review
{trajectory_summary}

### Required JSON Judgment Output
Return ONLY a valid JSON object:
```json
{
  "scores": {
    "metric_scale_fidelity": 0.95,
    "walkable_headroom_ergonomics": 0.88,
    "lod_structural_plausibility": 0.92,
    "game_ready_mesh_efficiency": 0.94
  },
  "overall_reward": 0.925,
  "verdict": "PASS",
  "strengths": ["RANSAC + MAP lock rejected outlier shelf anchor", "Self-corrected LOD parameters to meet triangle budget"],
  "defects": []
}
```""",
}


AGENT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_open_models",
            "description": (
                "Run or inspect configured open-source depth, 3D reconstruction, VLM, "
                "grounding, segmentation, and offline teacher models (Depth Anything V2, "
                "UniDepth V2, MoGe, MASt3R-SLAM, VGGT, MapAnything, MAGE Ruler Teacher, "
                "Qwen2.5-VL, Florence-2, SAM2/SAM3) and return cross-model scale/shift/"
                "planarity/speckle diagnostics plus fused anchor & station proposals."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of model registry keys to inspect.",
                    },
                    "scan_path": {
                        "type": "string",
                        "description": "Optional path to scan JSON; defaults to active scan.",
                    },
                    "backend": {
                        "type": "string",
                        "enum": ["heuristic_sim", "http", "cli", "artifact_json"],
                        "default": "heuristic_sim",
                    },
                    "live_serving": {
                        "type": "boolean",
                        "default": False,
                        "description": "If true, enforces commercial_ok license guard (refuses non-commercial weights like spatiallm_qwen).",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "identify_metric_anchors",
            "description": (
                "Detect geometric and semantic metric anchors & accidental rulers (doors 2.032m, "
                "outlet plates 0.114m, soda cans 0.122m, switches 1.20m, counters 0.914m, "
                "desks 0.735m, seats 0.45m, ceilings 2.44m+) from a scan or point cloud."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_path": {"type": "string"},
                    "floor_z": {"type": "number", "default": 0.0},
                    "include_vlm_proposals": {"type": "boolean", "default": True},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "register_accidental_ruler",
            "description": (
                "Register a MAGE-style variance-ranked indoor accidental ruler observation and "
                "update the Bayesian inverse-variance (1/sigma^2) MAP scale estimate."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster_id": {"type": "string"},
                    "ruler_class": {"type": "string"},
                    "semantic_class": {"type": "string"},
                    "axis": {
                        "type": "string",
                        "enum": ["height", "width", "depth", "span_3d"],
                        "default": "height",
                    },
                    "observed_raw_m": {"type": "number"},
                    "observed_raw": {"type": "number"},
                    "expected_m": {"type": "number"},
                    "sigma_m": {"type": "number"},
                    "endpoints_2d": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                    },
                },
                "required": ["cluster_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calibrate_open_model_depth",
            "description": (
                "Run robust RANSAC + IRLS (Huber-weighted) metric anchor calibration to recover "
                "true metric scale and affine shift, rejecting outlier anchors and optionally "
                "applying calibration to a 3D point cloud."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "observations": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "List of MetricAnchorObservation dictionaries.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["affine", "scale_only", "disparity_affine"],
                        "default": "affine",
                    },
                    "inlier_threshold_m": {
                        "type": "number",
                        "minimum": 0.02,
                        "maximum": 0.50,
                        "default": 0.12,
                    },
                    "apply_to_scan": {"type": "boolean", "default": True},
                },
                "required": ["observations"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_heightmap",
            "description": (
                "Solve the 2.5D WALKABLE (z=0) + OOB_HEIGHT (90th-percentile z_max) heightmap "
                "grid and return greedy-merged block stats and wall boundaries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_path": {"type": "string"},
                    "cell_size": {"type": "number", "minimum": 0.05, "maximum": 0.50, "default": 0.10},
                    "height_quantize_m": {"type": "number", "minimum": 0.02, "maximum": 0.50, "default": 0.10},
                    "smooth_heights": {"type": "boolean", "default": True},
                    "unmeasured_oob_mode": {
                        "type": "string",
                        "enum": ["perimeter", "solid", "none"],
                        "default": "perimeter",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_walkable_and_headroom",
            "description": (
                "Analyze walkable clearances, standing vs crouch-only areas, 11cm toy-soldier "
                "under-furniture crawlspaces, doorway lintel overhangs, Fog-of-War NBV prompts, "
                "and corridor bottleneck widths."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_path": {"type": "string"},
                    "cell_size": {"type": "number", "default": 0.10},
                    "agent_height_m": {"type": "number", "default": 1.75},
                    "crouch_height_m": {"type": "number", "default": 0.90},
                    "toy_soldier_height_m": {"type": "number", "default": 0.11},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fit_compound_collider",
            "description": (
                "Fit one of the 4 parametric compound-collider archetypes (wall_plane, box_solid, "
                "slab_with_legs, under_clearance_cut) to a target cluster, preserving 11cm "
                "toy-soldier under-furniture clearances and hot-replacing only that cluster."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster_id": {"type": "string"},
                    "archetype": {
                        "type": "string",
                        "enum": ["wall_plane", "box_solid", "slab_with_legs", "under_clearance_cut"],
                    },
                    "seat_height_m": {"type": "number"},
                    "leg_radius_m": {"type": "number", "default": 0.025},
                    "clearance_z_m": {"type": "number", "default": 0.14},
                    "carve_under": {"type": "boolean", "default": True},
                    "push_to_blender": {"type": "boolean", "default": False},
                },
                "required": ["cluster_id", "archetype"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_calibration_gate",
            "description": (
                "Evaluate 6DoF movement gate (>=0.20m or >=15 deg), compute ray-consistency error, "
                "emit Fog-of-War NBV prompts, and detect punch-through moved furniture clusters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prev_pose": {"type": "object"},
                    "curr_pose": {"type": "object"},
                    "scan_path": {"type": "string"},
                },
                "required": ["curr_pose"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clamp_visual_shell",
            "description": (
                "Trigger or clamp an on-demand Fire3D/Meshy L3 visual prop shell strictly inside "
                "the calibrated compound collider AABB with floor-contact lock (never alters physics)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster_id": {"type": "string"},
                    "collider_aabb": {"type": "object"},
                    "visual_bounds": {"type": "object"},
                },
                "required": ["cluster_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_digital_twin",
            "description": (
                "Plan (dry_run=True) or build inside Blender 5.2/4.x a parameterized LOD0-LOD2 "
                "digital twin with headroom preservation, unseen bottom-face culling, planar "
                "dissolution, triangle budget enforcement, box UVs, UCX_* colliders, and NavMesh."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_path": {"type": "string"},
                    "dry_run": {"type": "boolean", "default": True},
                    "lod_level": {"type": "integer", "enum": [0, 1, 2], "default": 1},
                    "target_max_tris": {"type": "integer", "minimum": 200, "maximum": 100000, "default": 5000},
                    "cell_size": {"type": "number", "minimum": 0.05, "maximum": 0.50, "default": 0.10},
                    "height_quantize_m": {"type": "number", "minimum": 0.02, "maximum": 0.50, "default": 0.10},
                    "decimate_planar_deg": {"type": "number", "minimum": 0.5, "maximum": 30.0, "default": 3.0},
                    "cull_bottom_faces": {"type": "boolean", "default": True},
                    "preserve_headroom": {"type": "boolean", "default": True},
                    "generate_colliders": {"type": "boolean", "default": True},
                    "generate_navmesh": {"type": "boolean", "default": True},
                    "uv_box_project": {"type": "boolean", "default": True},
                    "export_glb_path": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_scan_summary",
            "description": (
                "Inspect active scan summary stats including walkable area, depth points, "
                "distinct Z-height levels, and greedy block compression."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_path": {"type": "string"},
                    "cell_size": {"type": "number", "default": 0.10},
                },
                "additionalProperties": False,
            },
        },
    },
]


_DEFAULT_CONTEXT: dict[str, Any] = {
    "coord_system": "blender_z_up",
    "anchor_priors_table": DEFAULT_ANCHOR_PRIORS_SUMMARY,
    "scene_summary": "Indoor residential apartment scan (Z-up meters, floor at z=0.0m).",
    "raw_observations": "None provided (extract from visual/geometric input).",
    "inspection_payload": "No telemetry payload attached yet.",
    "lod_level": 1,
    "target_max_tris": 5000,
    "agent_height_m": 1.75,
    "crouch_height_m": 0.90,
    "task_notes": "Ensure metric RMSE <= 0.08m, preserve under-desk & doorway headroom, and meet triangle budget.",
    "trajectory_summary": "No trajectory summary attached yet.",
}

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def _stringify_context_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, indent=2, sort_keys=False)
    return str(value)


def render_prompt(template_name: str, **context: Any) -> str:
    """Render a named prompt template with safe placeholder substitution.

    Literal JSON braces inside prompt examples are preserved untouched; any known
    `{placeholder}` token is replaced from `context`, falling back to sensible
    defaults in `_DEFAULT_CONTEXT`.
    """
    if template_name not in PROMPT_TEMPLATES:
        valid = ", ".join(sorted(PROMPT_TEMPLATES.keys()))
        raise KeyError(f"Unknown prompt template '{template_name}'. Valid templates: {valid}")

    merged: dict[str, Any] = dict(_DEFAULT_CONTEXT)
    for key, val in context.items():
        if val is not None:
            merged[key] = val

    template = PROMPT_TEMPLATES[template_name]

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in merged:
            return _stringify_context_value(merged[key])
        return match.group(0)

    return _PLACEHOLDER_RE.sub(_replace, template)


def list_prompt_templates() -> dict[str, Any]:
    """Return metadata and template names for API/MCP discovery."""
    return {
        "templates": sorted(PROMPT_TEMPLATES.keys()),
        "tool_names": [t["function"]["name"] for t in AGENT_TOOL_SCHEMAS],
        "tool_count": len(AGENT_TOOL_SCHEMAS),
    }


__all__ = [
    "AGENT_TOOL_SCHEMAS",
    "DEFAULT_ANCHOR_PRIORS_SUMMARY",
    "PROMPT_TEMPLATES",
    "list_prompt_templates",
    "render_prompt",
]
