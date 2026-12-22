"""Standalone zero-dependency MCP server (stdio JSON-RPC 2.0) for DOOM_SCAN 2.5D.

Bridges clean 2.5D WALKABLE + OOB_HEIGHT heightmap tools, MAGE accidental-ruler
MAP scale calibration, 2-point doorframe persistent origin, tri-state Fog-of-War
headroom & calibration gate, open-model runners/distillation, bounds-locked L0-L3
Blender 5.2 digital twins (`mcp-for-blender` addon on 127.0.0.1:9876), privacy-safe
async multiplayer twin export, and Qwen QLoRA flywheel auto-logging.

Zero pip installs needed on Python 3.10-3.14.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

from blender_bridge import (
    BlenderBridgeError,
    clear_doom_blockout,
    ping_blender,
    push_digital_twin,
    push_doom_blockout,
    push_single_cluster_replace,
    run_headless_digital_twin,
)
from blender_scripts.digital_twin_lod import (
    COMPOUND_COLLIDER_ARCHETYPES,
    DigitalTwinParams,
    build_compound_collider_archetype,
    clamp_visual_mesh_to_collider,
    estimate_twin_plan_pure_python,
    export_async_multiplayer_twin,
)
from doom_core import (
    BlockoutParams,
    analyze_walkable_headroom,
    apply_scan_delta,
    check_calibration_gate,
    compute_ray_consistency_error,
    generate_sample_apartment_scan,
    ingest_point_cloud_to_depth_points,
    load_scan_file,
    normalize_scan,
    solve_heightmap,
)
from metric_anchors import (
    ANCHOR_PRIORS,
    INDOOR_RULER_PRIORS,
    align_scan_to_doorframe,
    apply_calibration_to_point_cloud,
    calibrate_depth_with_anchors,
    detect_geometric_metric_anchors,
    register_accidental_ruler,
    solve_map_scale,
)
from open_models.distill_pipeline import (
    build_distillation_dataset,
    run_distillation_episode,
)
from open_models.flywheel_logger import (
    DEFAULT_FLYWHEEL_PATH,
    VALID_FEEDBACK,
    append_trajectory_record,
    build_trajectory_record,
    execute_with_trajectory_log,
    export_qlora_sft_dpo_from_flywheel,
    load_trajectory_records,
    log_trajectory,
    update_trajectory_feedback,
)
from open_models.prompts import (
    AGENT_TOOL_SCHEMAS,
    PROMPT_TEMPLATES,
    list_prompt_templates,
    render_prompt,
)
from open_models.runners import (
    MODEL_REGISTRY,
    call_open_model,
    inspect_open_model_outputs,
)

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SCAN_PATH = REPO_ROOT / "data" / "apartment_scan.json"
SAMPLE_SCAN_PATH = REPO_ROOT / "data" / "sample_apartment_scan.json"

SERVER_INFO = {
    "name": "doom-scan-blender-mcp",
    "version": "2.0.0",
}

HEIGHTMAP_PARAM_PROPERTIES: dict[str, Any] = {
    "scan_path": {
        "type": "string",
        "description": "Path to apartment_scan.json (defaults to data/apartment_scan.json).",
    },
    "cell_size": {
        "type": "number",
        "minimum": 0.05,
        "maximum": 0.50,
        "default": 0.10,
        "description": "2D grid resolution in meters (default 0.10m for crisp room & furniture edges).",
    },
    "walkable_radius": {"type": "number", "minimum": 0.10, "maximum": 1.00, "default": 0.28},
    "oob_margin": {"type": "number", "minimum": 0.10, "maximum": 2.00, "default": 0.40},
    "height_quantize_m": {
        "type": "number",
        "minimum": 0.02,
        "maximum": 0.50,
        "default": 0.10,
        "description": "Vertical quantization step in meters so flat tops (couches, desks, walls) greedy-merge cleanly.",
    },
    "height_percentile": {
        "type": "number",
        "minimum": 0.50,
        "maximum": 0.99,
        "default": 0.90,
        "description": "Per-cell Z percentile (0.90 rejects depth spikes while preserving true top height).",
    },
    "min_depth_hits": {"type": "integer", "minimum": 1, "maximum": 10, "default": 1},
    "min_oob_height": {"type": "number", "default": 0.1016},
    "max_oob_height": {"type": "number", "default": 2.80},
    "default_wall_height": {"type": "number", "default": 2.40},
    "unmeasured_oob_mode": {
        "type": "string",
        "enum": ["perimeter", "solid", "none"],
        "default": "perimeter",
        "description": "'perimeter' adds outer border walls next to walkable space; 'none' shows only real depth-measured OOB; 'solid' fills entire bounding box.",
    },
    "smooth_heights": {
        "type": "boolean",
        "default": True,
        "description": "Apply 3x3 edge-preserving median filter across measured OOB cells to kill depth speckle.",
    },
    "include_stations": {"type": "boolean", "default": True},
    "include_4in_curb": {"type": "boolean", "default": False},
    "hide_default_cube": {"type": "boolean", "default": True},
    "doom_palette": {
        "type": "string",
        "enum": ["heightmap", "iceblock", "doom_classic"],
        "default": "heightmap",
    },
    "center_origin": {"type": "boolean", "default": False},
    "collection_name": {"type": "string", "default": "DOOM_SCAN"},
    "export_glb_path": {"type": "string"},
}

TOOLS: list[dict[str, Any]] = [
    # --- Original 7 core 2.5D tools (100% backward compatible) ---
    {
        "name": "ping_blender",
        "description": "Verify connection to Blender 5.2 / 4.x mcp-for-blender addon (:9876) and return version & scene info.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_scan_summary",
        "description": "Inspect apartment_scan.json: walkable area, depth point count, distinct measured Z-height levels, and greedy block compression.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {"type": "string"},
                "cell_size": {"type": "number", "default": 0.10},
                "height_quantize_m": {"type": "number", "default": 0.10},
                "unmeasured_oob_mode": {
                    "type": "string",
                    "enum": ["perimeter", "solid", "none"],
                    "default": "perimeter",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "solve_heightmap",
        "description": "Solve the pure-Python 2.5D WALKABLE + OOB_HEIGHT grid without modifying Blender.",
        "inputSchema": {
            "type": "object",
            "properties": {
                k: v
                for k, v in HEIGHTMAP_PARAM_PROPERTIES.items()
                if k not in ("collection_name", "export_glb_path", "hide_default_cube")
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "build_doom_blockout",
        "description": "Build or rebuild the 1:1 2.5D WALKABLE + OOB_HEIGHT heightmap mesh inside Blender 5.2 / 4.x.",
        "inputSchema": {
            "type": "object",
            "properties": HEIGHTMAP_PARAM_PROPERTIES,
            "additionalProperties": False,
        },
    },
    {
        "name": "ingest_point_cloud",
        "description": "Ingest an offline 3D point cloud (e.g. from Depth Anything / MASt3R / VGGT / MapAnything) straight into the (X, Y) -> OOB_HEIGHT grid.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "points": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "description": "List of [x, y, z] points in meters.",
                },
                "coord_system": {"type": "string", "enum": ["blender_z_up", "webxr_y_up"], "default": "blender_z_up"},
                "floor_z": {"type": "number", "default": 0.0},
                "replace": {"type": "boolean", "default": True},
                "push_to_blender": {"type": "boolean", "default": False},
            },
            "required": ["points"],
            "additionalProperties": False,
        },
    },
    {
        "name": "load_sample_apartment",
        "description": "Load the realistic 2.5D sample apartment (walls 2.5m, bookshelf 1.8m, couch 0.85m, desk 0.75m, bed 0.6m, table 0.45m, floor clutter 0.25m) into data/apartment_scan.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "push_to_blender": {"type": "boolean", "default": False},
                "cell_size": {"type": "number", "default": 0.10},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "clear_doom_blockout",
        "description": "Cleanly remove only the DOOM_SCAN collection from Blender without disturbing the :9876 MCP socket.",
        "inputSchema": {
            "type": "object",
            "properties": {"collection_name": {"type": "string", "default": "DOOM_SCAN"}},
            "additionalProperties": False,
        },
    },
    # --- Guided RoomPlan Flywheel, Accidental Rulers, Compound Colliders & Digital Twin tools ---
    {
        "name": "identify_metric_anchors",
        "description": "Detect geometric & semantic metric anchors from the active scan or point cloud and return ANCHOR_PRIORS / INDOOR_RULER_PRIORS plus candidate observations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {"type": "string"},
                "points": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                },
                "floor_z": {"type": "number", "default": 0.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "register_accidental_ruler",
        "description": "Register a MAGE-style indoor accidental ruler (outlet plate, doorframe, soda can, US letter paper, kitchen counter) and run Bayesian MAP inverse-variance scale fusion. Auto-logged to flywheel JSONL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "string", "description": "Target cluster or landmark ID."},
                "semantic_class": {"type": "string", "description": "Ruler class name (e.g. outlet_switch_plate, interior_doorframe, soda_can, us_letter_paper, kitchen_counter)."},
                "ruler_class": {"type": "string", "description": "Alias for semantic_class."},
                "axis": {
                    "type": "string",
                    "enum": ["height", "width", "depth", "span_3d"],
                    "default": "height",
                },
                "observed_raw": {"type": "number", "description": "Observed raw uncalibrated span in meters."},
                "observed_raw_m": {"type": "number", "description": "Alias for observed_raw."},
                "expected_m": {"type": "number", "description": "Optional explicit ground-truth span in meters."},
                "sigma_m": {"type": "number", "description": "Optional standard deviation sigma_m for inverse-variance MAP weighting."},
                "endpoints_2d": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                    "description": "Optional 2D image/screen endpoints [[u1, v1], [u2, v2]].",
                },
                "scan_path": {"type": "string"},
                "prior_scale": {"type": "number", "default": 1.0},
                "prior_sigma": {"type": "number", "default": 0.25},
                "actor": {"type": "string", "enum": ["human_designer", "qwen_mcp", "teacher_offline"], "default": "qwen_mcp"},
            },
            "required": ["cluster_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "align_doorframe_origin",
        "description": "Lock persistent session-to-session Manhattan world origin from 2 doorframe corners (origin at midpoint, doorframe axis aligned to +X) and cross-check 0.813m scale. Auto-logged to flywheel JSONL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "corner_a_xy": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "corner_b_xy": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "corner_a": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "corner_b": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "expected_width_m": {"type": "number", "default": 0.813},
                "scan_path": {"type": "string"},
                "persist": {"type": "boolean", "default": True},
                "actor": {"type": "string", "enum": ["human_designer", "qwen_mcp", "teacher_offline"], "default": "human_designer"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "calibrate_open_model_depth",
        "description": "Run robust RANSAC + Huber-IRLS metric anchor calibration on anchor observations and optionally calibrate & ingest a 3D point cloud into the active scan. Auto-logged to flywheel JSONL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "observations": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "MetricAnchorObservation dicts (if omitted, detected geometrically from active scan).",
                },
                "mode": {
                    "type": "string",
                    "enum": ["affine", "scale_only", "disparity_affine"],
                    "default": "affine",
                },
                "inlier_threshold_m": {"type": "number", "minimum": 0.02, "maximum": 0.50, "default": 0.12},
                "points": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                },
                "axis": {"type": "string", "enum": ["all", "z_only"], "default": "all"},
                "coord_system": {"type": "string", "enum": ["blender_z_up", "webxr_y_up"], "default": "blender_z_up"},
                "floor_z": {"type": "number", "default": 0.0},
                "apply_to_scan": {"type": "boolean", "default": True},
                "replace": {"type": "boolean", "default": False},
                "scan_path": {"type": "string"},
                "actor": {"type": "string", "enum": ["human_designer", "qwen_mcp", "teacher_offline"], "default": "qwen_mcp"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_open_models",
        "description": "Inspect configured open-source depth/VLM/3D models (MapAnything, Depth Anything V2, UniDepth, MoGe, MAGE, SpatialLM-Qwen offline teacher, Fire3D, Qwen QLoRA director) with license guards and scale/quality arbitration.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {"type": "string"},
                "models": {"type": "array", "items": {"type": "string"}},
                "backend_config": {"type": "object"},
                "inputs": {"type": "object"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "analyze_walkable_and_headroom",
        "description": "Analyze standing vs crouch-only walkable areas, 11cm toy-soldier under-furniture crawlspaces, doorway lintel overhangs, tri-state Fog-of-War NBV prompts, and corridor bottlenecks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {"type": "string"},
                "cell_size": {"type": "number", "default": 0.10},
                "height_quantize_m": {"type": "number", "default": 0.10},
                "agent_height_m": {"type": "number", "default": 1.75},
                "crouch_height_m": {"type": "number", "default": 0.90},
                "toy_soldier_height_m": {"type": "number", "default": 0.11},
                "toy_soldier_radius_m": {"type": "number", "default": 0.035},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "fit_compound_collider",
        "description": "Fit one of the 4 parametric compound-collider archetypes (wall_plane, box_solid, slab_with_legs, under_clearance_cut) to a target cluster, preserving 11cm toy-soldier under-furniture clearances and optionally hot-replacing only that cluster in Blender. Auto-logged to flywheel JSONL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "string"},
                "archetype": {
                    "type": "string",
                    "enum": list(COMPOUND_COLLIDER_ARCHETYPES),
                },
                "bounds": {"type": "object"},
                "seat_height_m": {"type": "number"},
                "leg_radius_m": {"type": "number", "default": 0.025},
                "clearance_z_m": {"type": "number", "default": 0.14},
                "carve_under": {"type": "boolean", "default": True},
                "label": {"type": "string"},
                "lod_level": {"type": "integer", "enum": [0, 1, 2], "default": 1},
                "collection_name": {"type": "string", "default": "DOOM_DIGITAL_TWIN"},
                "push_to_blender": {"type": "boolean", "default": False},
                "scan_path": {"type": "string"},
                "actor": {"type": "string", "enum": ["human_designer", "qwen_mcp", "teacher_offline"], "default": "qwen_mcp"},
            },
            "required": ["cluster_id", "archetype"],
            "additionalProperties": False,
        },
    },
    {
        "name": "carve_under",
        "description": "Atomic shortcut to carve an open 11cm toy-soldier crawlspace underneath a furniture cluster (under_clearance_cut or slab_with_legs). Auto-logged to flywheel JSONL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "string"},
                "clearance_z_m": {"type": "number", "default": 0.14},
                "use_legs": {"type": "boolean", "default": False},
                "seat_height_m": {"type": "number"},
                "leg_radius_m": {"type": "number", "default": 0.025},
                "bounds": {"type": "object"},
                "push_to_blender": {"type": "boolean", "default": False},
                "scan_path": {"type": "string"},
                "actor": {"type": "string", "enum": ["human_designer", "qwen_mcp", "teacher_offline"], "default": "qwen_mcp"},
            },
            "required": ["cluster_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "snap_wall",
        "description": "Atomic shortcut to snap a wall/divider cluster to a crisp Manhattan-aligned wall_plane collider for clean wall-bounce physics. Auto-logged to flywheel JSONL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "string"},
                "bounds": {"type": "object"},
                "push_to_blender": {"type": "boolean", "default": False},
                "scan_path": {"type": "string"},
                "actor": {"type": "string", "enum": ["human_designer", "qwen_mcp", "teacher_offline"], "default": "qwen_mcp"},
            },
            "required": ["cluster_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "evaluate_calibration_gate",
        "description": "Evaluate 6DoF movement gate (>=0.20m or >=15 deg), compute ray-consistency error, emit Fog-of-War NBV prompts, detect punch-through moved furniture, and report MAP scale lock status. Auto-logged to flywheel JSONL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prev_pose": {"type": "object"},
                "curr_pose": {"type": "object"},
                "min_translation_m": {"type": "number", "default": 0.20},
                "min_rotation_deg": {"type": "number", "default": 15.0},
                "camera_rays_or_samples": {"type": "array", "items": {"type": "object"}},
                "prev_clusters": {"type": "array", "items": {"type": "object"}},
                "timestamp_ms": {"type": "integer"},
                "scan_path": {"type": "string"},
                "actor": {"type": "string", "enum": ["human_designer", "qwen_mcp", "teacher_offline"], "default": "qwen_mcp"},
            },
            "required": ["curr_pose"],
            "additionalProperties": False,
        },
    },
    {
        "name": "clamp_visual_shell",
        "description": "Bounds-lock an on-demand Fire3D/Meshy L3 visual prop shell strictly inside its calibrated compound collider AABB with floor-contact lock (never alters physics). Auto-logged to flywheel JSONL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "string"},
                "collider_aabb": {"type": "object"},
                "visual_bounds": {"type": "object"},
                "visual_verts": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                },
                "snap_floor_z": {"type": "boolean", "default": True},
                "scan_path": {"type": "string"},
                "actor": {"type": "string", "enum": ["human_designer", "qwen_mcp", "teacher_offline"], "default": "qwen_mcp"},
            },
            "required": ["cluster_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "build_digital_twin",
        "description": "Plan (dry_run=True) or build inside Blender 5.2/4.x (live :9876 or headless --background) a parameterized LOD0-LOD2 / L0-L3 digital twin with headroom preservation, unseen bottom-face culling, planar merge, triangle budget enforcement, box UVs, UCX_* colliders, and NavMesh. Auto-logged to flywheel JSONL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {"type": "string"},
                "dry_run": {"type": "boolean", "default": True},
                "lod_level": {"type": "integer", "enum": [0, 1, 2], "default": 1},
                "capture_stage": {"type": "string", "enum": ["L0", "L1", "L2", "L3"], "default": "L2"},
                "target_max_tris": {"type": "integer", "minimum": 200, "maximum": 100000, "default": 5000},
                "cell_size": {"type": "number", "minimum": 0.05, "maximum": 0.50, "default": 0.10},
                "height_quantize_m": {"type": "number", "minimum": 0.02, "maximum": 0.50, "default": 0.10},
                "decimate_planar_deg": {"type": "number", "minimum": 0.5, "maximum": 30.0, "default": 3.0},
                "cull_bottom_faces": {"type": "boolean", "default": True},
                "preserve_headroom": {"type": "boolean", "default": True},
                "generate_colliders": {"type": "boolean", "default": True},
                "generate_navmesh": {"type": "boolean", "default": True},
                "uv_box_project": {"type": "boolean", "default": True},
                "collection_name": {"type": "string", "default": "DOOM_DIGITAL_TWIN"},
                "export_glb_path": {"type": "string"},
                "save_blend_path": {"type": "string"},
                "blender_exe": {"type": "string"},
                "actor": {"type": "string", "enum": ["human_designer", "qwen_mcp", "teacher_offline"], "default": "qwen_mcp"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "record_flywheel_feedback",
        "description": "Record human level-designer feedback ('approved' | 'edited' | 'rejected') for a cluster or episode in the Qwen QLoRA flywheel JSONL, with optional archetype override and QLoRA SFT/DPO export.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "string"},
                "episode_id": {"type": "string"},
                "user_feedback": {"type": "string", "enum": ["approved", "edited", "rejected"]},
                "override_archetype": {
                    "type": ["string", "null"],
                    "enum": [*COMPOUND_COLLIDER_ARCHETYPES, None],
                },
                "action": {"type": "string", "enum": ["approve", "rescan_under_nbv", "detail_visual"]},
                "override_tool_call": {"type": "object"},
                "export_output_dir": {"type": "string"},
                "scan_path": {"type": "string"},
            },
            "required": ["user_feedback"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_multiplayer_twin",
        "description": "Export a privacy-safe simplified 11cm toy-soldier async multiplayer twin JSON (walls, compound colliders, Fog-of-War zones, spawn points — strictly ZERO camera frames).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {"type": "string"},
                "lod_level": {"type": "integer", "enum": [0, 1, 2], "default": 1},
                "target_max_tris": {"type": "integer", "default": 5000},
                "output_json_path": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_agent_prompts",
        "description": "List or render the DOOM_SCAN distillation & spatial-agent system prompts (metric_anchor_detector, open_model_inspector, digital_twin_blender_agent, qwen_qlora_director, twin_critic_judge) and AGENT_TOOL_SCHEMAS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "template_name": {"type": "string", "enum": sorted(PROMPT_TEMPLATES.keys())},
                "context": {"type": "object"},
                "include_tool_schemas": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_distillation_dataset",
        "description": "Run a single offline teacher distillation episode or generate a multi-variant validated SFT + DPO Qwen QLoRA dataset (MAGE -> MAP scale -> MapAnything -> SpatialLM-Qwen -> ray-consistency -> LOD).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {"type": "string"},
                "mode": {"type": "string", "enum": ["episode", "dataset"], "default": "episode"},
                "episode_id": {"type": "string", "default": "ep_001"},
                "num_augmented_variants": {"type": "integer", "minimum": 1, "maximum": 100, "default": 4},
                "target_max_tris": {"type": "integer", "minimum": 200, "maximum": 100000, "default": 5000},
                "lod_level": {"type": "integer", "enum": [0, 1, 2], "default": 1},
                "output_dir": {"type": "string"},
                "backend_config": {"type": "object"},
                "seed": {"type": "integer", "default": 42},
            },
            "additionalProperties": False,
        },
    },
]


def _bounds_from_aabb_dict(box: dict[str, Any]) -> dict[str, Any]:
    """Normalize a station, cluster, or AABB dict into build_compound_collider_archetype bounds."""
    if "min_x" in box and "max_x" in box:
        min_x = float(box["min_x"])
        max_x = float(box["max_x"])
        min_y = float(box.get("min_y", 0.0))
        max_y = float(box.get("max_y", min_y + 0.6))
        z_min = float(box.get("z_min", box.get("min_z", 0.0)))
        z_max = float(box.get("z_max", box.get("max_z", z_min + 0.8)))
        return {
            "x": round(0.5 * (min_x + max_x), 4),
            "y": round(0.5 * (min_y + max_y), 4),
            "min_x": round(min_x, 4),
            "max_x": round(max_x, 4),
            "min_y": round(min_y, 4),
            "max_y": round(max_y, 4),
            "size_x": round(max(0.08, max_x - min_x), 4),
            "size_y": round(max(0.08, max_y - min_y), 4),
            "z_min": round(z_min, 4),
            "z_max": round(max(z_min + 0.08, z_max), 4),
            "yaw_rad": float(box.get("yaw_rad", 0.0)),
        }
    cx = float(box.get("x", 0.0))
    cy = float(box.get("y", 0.0))
    sx = max(0.08, float(box.get("size_x", box.get("width", 0.8))))
    sy = max(0.08, float(box.get("size_y", box.get("depth", 0.6))))
    z_min = float(box.get("z_min", box.get("min_z", 0.0)))
    z_max = float(box.get("z_max", box.get("max_z", z_min + float(box.get("height", 0.8)))))
    return {
        "x": round(cx, 4),
        "y": round(cy, 4),
        "min_x": round(cx - 0.5 * sx, 4),
        "max_x": round(cx + 0.5 * sx, 4),
        "min_y": round(cy - 0.5 * sy, 4),
        "max_y": round(cy + 0.5 * sy, 4),
        "size_x": round(sx, 4),
        "size_y": round(sy, 4),
        "z_min": round(z_min, 4),
        "z_max": round(max(z_min + 0.08, z_max), 4),
        "yaw_rad": float(box.get("yaw_rad", 0.0)),
    }


def _box_corners_from_bounds(bounds: dict[str, Any]) -> list[list[float]]:
    b = _bounds_from_aabb_dict(bounds)
    xs = (b["min_x"], b["max_x"])
    ys = (b["min_y"], b["max_y"])
    zs = (b["z_min"], b["z_max"])
    return [[x, y, z] for x in xs for y in ys for z in zs]


def _resolve_cluster_context(
    raw_scan: dict[str, Any],
    cluster_id: str,
    explicit_bounds: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str, float]:
    """Resolve (bounds, label, unknown_under_ratio) for a cluster_id from scan data."""
    if isinstance(explicit_bounds, dict) and explicit_bounds:
        return _bounds_from_aabb_dict(explicit_bounds), cluster_id, 0.5

    # 1. Existing persisted compound_colliders overrides
    for entry in raw_scan.get("compound_colliders") or []:
        if isinstance(entry, dict) and str(entry.get("cluster_id") or entry.get("id")) == cluster_id:
            b = entry.get("bounds") or entry
            return (
                _bounds_from_aabb_dict(b),
                str(entry.get("label") or cluster_id),
                float(entry.get("unknown_under_ratio", 0.5)),
            )

    # 2. User-carved or semantic stations
    for st in raw_scan.get("stations") or []:
        if isinstance(st, dict) and str(st.get("id") or st.get("cluster_id")) == cluster_id:
            return (
                _bounds_from_aabb_dict(st),
                str(st.get("label") or cluster_id),
                float(st.get("unknown_under_ratio", 0.5)),
            )

    # 3. Detected furniture clusters from headroom analysis
    try:
        headroom = analyze_walkable_headroom(normalize_scan(raw_scan))
        for cl in headroom.furniture_clearances:
            if str(cl.get("cluster_id") or cl.get("id")) == cluster_id:
                b = cl.get("bounds") if isinstance(cl.get("bounds"), dict) else cl
                return (
                    _bounds_from_aabb_dict(b),
                    str(cl.get("label") or cl.get("semantic_class") or cluster_id),
                    float(cl.get("unknown_under_ratio", 0.5)),
                )
    except Exception:
        pass

    return (
        _bounds_from_aabb_dict(
            {"x": 0.0, "y": 0.0, "size_x": 0.85, "size_y": 0.70, "z_min": 0.0, "z_max": 0.80}
        ),
        cluster_id,
        0.5,
    )


def _compute_scale_status_from_scan(raw_scan: dict[str, Any]) -> dict[str, Any]:
    """Compute current Bayesian MAP scale status from stored accidental_rulers (if any)."""
    rulers = raw_scan.get("accidental_rulers") or []
    if not rulers:
        return {
            "scale_factor": 1.0,
            "scale_confidence": 0.0,
            "scale_uncertainty": 0.25,
            "rulers_count": 0,
            "needs_ruler_nbv": True,
            "nbv_cue": "Sweep past a doorframe or light switch to lock scale",
        }
    calib = solve_map_scale(rulers)
    return {
        "scale_factor": round(calib.scale, 6),
        "scale_confidence": round(calib.confidence_score, 4),
        "scale_uncertainty": round(calib.scale_uncertainty, 6),
        "rulers_count": len(rulers),
        "needs_ruler_nbv": bool(calib.needs_ruler_nbv),
        "nbv_cue": calib.nbv_cue,
        "calibration": calib.to_dict(),
    }


class DoomMcpServer:
    """Pure-stdlib JSON-RPC 2.0 MCP server with auto-logged Qwen QLoRA flywheel tools."""

    def __init__(
        self,
        blender_host: str = "127.0.0.1",
        blender_port: int = 9876,
        default_scan_path: Path = DEFAULT_SCAN_PATH,
        flywheel_path: Path | None = None,
    ) -> None:
        self.blender_host = blender_host
        self.blender_port = int(blender_port)
        self.default_scan_path = Path(default_scan_path).resolve()
        if flywheel_path is not None:
            self.flywheel_path = Path(flywheel_path).resolve()
        elif self.default_scan_path == DEFAULT_SCAN_PATH.resolve():
            self.flywheel_path = (REPO_ROOT / DEFAULT_FLYWHEEL_PATH).resolve()
        else:
            self.flywheel_path = (self.default_scan_path.parent / "flywheel_trajectories.jsonl").resolve()

    def _resolve_scan_path(self, raw_path: str | None) -> Path:
        if raw_path:
            return Path(raw_path).expanduser().resolve()
        if self.default_scan_path.exists():
            return self.default_scan_path
        if SAMPLE_SCAN_PATH.exists():
            return SAMPLE_SCAN_PATH
        self.default_scan_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_scan_path.write_text(json.dumps(generate_sample_apartment_scan()), encoding="utf-8")
        return self.default_scan_path

    def _read_raw_scan(self, raw_path: str | None = None) -> tuple[Path, dict[str, Any]]:
        scan_p = self._resolve_scan_path(raw_path)
        if scan_p.exists():
            return scan_p, json.loads(scan_p.read_text(encoding="utf-8"))
        sample = generate_sample_apartment_scan()
        return scan_p, sample

    def _save_raw_scan(self, scan_path: Path, raw_scan: dict[str, Any]) -> Path:
        target = scan_path
        # Avoid mutating the checked-in sample_apartment_scan.json when no explicit scan_path was given
        if target.resolve() == SAMPLE_SCAN_PATH.resolve() and self.default_scan_path.resolve() != SAMPLE_SCAN_PATH.resolve():
            target = self.default_scan_path
        enriched = dict(raw_scan)
        enriched.setdefault("schema_version", "2.0")
        enriched.setdefault("coord_system", "webxr_y_up")
        enriched["updated_at"] = datetime.now(timezone.utc).isoformat()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(enriched), encoding="utf-8")
        tmp.replace(target)
        return target

    def _extract_params(self, args: dict[str, Any]) -> BlockoutParams:
        allowed = set(BlockoutParams.__dataclass_fields__.keys())
        filtered = {k: v for k, v in args.items() if k in allowed and v is not None}
        return BlockoutParams(**filtered).clamped()

    def _extract_twin_params(self, args: dict[str, Any]) -> DigitalTwinParams:
        allowed = set(DigitalTwinParams.__dataclass_fields__.keys())
        filtered = {k: v for k, v in args.items() if k in allowed and v is not None}
        return DigitalTwinParams(**filtered).clamped()

    def _baseline_ray_error(self, raw_scan: dict[str, Any]) -> float:
        try:
            err = compute_ray_consistency_error(normalize_scan(raw_scan))
            val = float(err.get("ray_error_m", 0.16))
            return round(val if val > 0.0 else 0.16, 4)
        except Exception:
            return 0.16

    def _persist_collider_override(
        self,
        scan_path: Path,
        raw_scan: dict[str, Any],
        cluster_id: str,
        spec: dict[str, Any],
        *,
        label: str | None = None,
        status: str | None = None,
        rescan_under_nbv: bool | None = None,
        detail_visual: bool | None = None,
    ) -> Path:
        updated = dict(raw_scan)
        colliders = [dict(c) for c in (updated.get("compound_colliders") or []) if isinstance(c, dict)]
        bounds = spec.get("bounds") or {}
        record = {
            "cluster_id": cluster_id,
            "id": cluster_id,
            "label": label or spec.get("label") or cluster_id,
            "archetype": spec["archetype"],
            "x": bounds.get("x", 0.0),
            "y": bounds.get("y", 0.0),
            "size_x": bounds.get("size_x", 0.8),
            "size_y": bounds.get("size_y", 0.6),
            "z_min": bounds.get("z_min", 0.0),
            "z_max": bounds.get("z_max", 0.8),
            "yaw_rad": bounds.get("yaw_rad", 0.0),
            "bounds": bounds,
            "clearance_below_m": spec.get("clearance_below_m", 0.0),
            "clearance_m": spec.get("clearance_below_m", 0.0),
            "toy_soldier_passable": bool(spec.get("toy_soldier_passable", False)),
            "parts": spec.get("parts", []),
            "tri_count": int(spec.get("tri_count", 0)),
        }
        replaced = False
        for i, existing in enumerate(colliders):
            if str(existing.get("cluster_id") or existing.get("id")) == cluster_id:
                merged = {**existing, **record}
                if status is not None:
                    merged["flywheel_status"] = status
                if rescan_under_nbv is not None:
                    merged["rescan_under_nbv"] = rescan_under_nbv
                if detail_visual is not None:
                    merged["detail_visual"] = detail_visual
                colliders[i] = merged
                replaced = True
                break
        if not replaced:
            if status is not None:
                record["flywheel_status"] = status
            if rescan_under_nbv is not None:
                record["rescan_under_nbv"] = rescan_under_nbv
            if detail_visual is not None:
                record["detail_visual"] = detail_visual
            colliders.append(record)
        updated["compound_colliders"] = colliders

        # Also annotate matching station entry if present
        stations = [dict(s) for s in (updated.get("stations") or []) if isinstance(s, dict)]
        for st in stations:
            if str(st.get("id") or st.get("cluster_id")) == cluster_id:
                st["archetype"] = spec["archetype"]
                st["clearance_m"] = spec.get("clearance_below_m", 0.0)
                if status is not None:
                    st["flywheel_status"] = status
                if rescan_under_nbv is not None:
                    st["rescan_under_nbv"] = rescan_under_nbv
                if detail_visual is not None:
                    st["detail_visual"] = detail_visual
        updated["stations"] = stations
        return self._save_raw_scan(scan_path, updated)

    # --- Decorated atomic helper demonstrating reusable @log_trajectory integration ---
    @log_trajectory(tool_name="register_accidental_ruler")
    def _atomic_register_accidental_ruler(
        self,
        *,
        cluster_id: str,
        semantic_class: str | None = None,
        ruler_class: str | None = None,
        axis: str = "height",
        observed_raw: float | None = None,
        observed_raw_m: float | None = None,
        expected_m: float | None = None,
        sigma_m: float | None = None,
        endpoints_2d: list[list[float]] | None = None,
        prior_scale: float = 1.0,
        prior_sigma: float = 0.25,
        scan_path: str | None = None,
    ) -> dict[str, Any]:
        obs = register_accidental_ruler(
            cluster_id=cluster_id,
            semantic_class=semantic_class,
            axis=axis,
            observed_raw=observed_raw,
            expected_m=expected_m,
            sigma_m=sigma_m,
            ruler_class=ruler_class,
            observed_raw_m=observed_raw_m,
            endpoints_2d=endpoints_2d,
        )
        scan_p, raw_scan = self._read_raw_scan(scan_path)
        rulers = list(raw_scan.get("accidental_rulers") or [])
        obs_dict = obs.to_dict()
        # Replace same anchor_id if re-measured, else append
        rulers = [r for r in rulers if not (isinstance(r, dict) and r.get("anchor_id") == obs_dict["anchor_id"])]
        rulers.append(obs_dict)
        raw_scan["accidental_rulers"] = rulers
        saved_p = self._save_raw_scan(scan_p, raw_scan)

        calib = solve_map_scale(rulers, prior_scale=prior_scale, prior_sigma=prior_sigma)
        return {
            "ok": True,
            "scan_path": str(saved_p),
            "ruler": obs_dict,
            "rulers_count": len(rulers),
            "scale_factor": round(calib.scale, 6),
            "scale_confidence": round(calib.confidence_score, 4),
            "scale_uncertainty": round(calib.scale_uncertainty, 6),
            "needs_ruler_nbv": bool(calib.needs_ruler_nbv),
            "nbv_cue": calib.nbv_cue,
            "rmse_m": calib.rmse_m,
            "calibration": calib.to_dict(),
        }

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = dict(arguments or {})
        actor = str(args.get("actor", "qwen_mcp"))

        # --- Original 7 tools ---
        if name == "ping_blender":
            return ping_blender(host=self.blender_host, port=self.blender_port)

        if name == "get_scan_summary":
            scan_p = self._resolve_scan_path(args.get("scan_path"))
            scan = load_scan_file(scan_p)
            solved = solve_heightmap(scan, self._extract_params(args))
            return {
                "scan_path": str(scan_p),
                "scan_id": scan.scan_id,
                "updated_at": scan.updated_at,
                "floor_y": scan.floor_y,
                "solved_stats": solved.stats(),
            }

        if name == "solve_heightmap":
            scan_p = self._resolve_scan_path(args.get("scan_path"))
            scan = load_scan_file(scan_p)
            solved = solve_heightmap(scan, self._extract_params(args))
            return {"scan_path": str(scan_p), "preview": solved.to_preview_dict()}

        if name == "build_doom_blockout":
            scan_p = self._resolve_scan_path(args.get("scan_path"))
            return push_doom_blockout(
                scan_path=scan_p,
                params=self._extract_params(args),
                repo_root=REPO_ROOT,
                host=self.blender_host,
                port=self.blender_port,
                export_glb_path=args.get("export_glb_path"),
            )

        if name == "ingest_point_cloud":
            depth_pts = ingest_point_cloud_to_depth_points(
                args["points"],
                floor_z=float(args.get("floor_z", 0.0)),
                coord_system=str(args.get("coord_system", "blender_z_up")),
            )
            existing = (
                json.loads(self.default_scan_path.read_text(encoding="utf-8"))
                if self.default_scan_path.exists()
                else {"schema_version": "2.0", "coord_system": "webxr_y_up", "walkable": [], "depth_points": []}
            )
            delta = {"depth_points": depth_pts} if args.get("replace", True) else {"depth_append": depth_pts}
            merged = apply_scan_delta(existing, delta)
            self.default_scan_path.parent.mkdir(parents=True, exist_ok=True)
            self.default_scan_path.write_text(json.dumps(merged), encoding="utf-8")
            solved = solve_heightmap(normalize_scan(merged))
            out: dict[str, Any] = {"ingested_points": len(depth_pts), "stats": solved.stats()}
            if args.get("push_to_blender"):
                out["blender"] = push_doom_blockout(
                    scan_path=self.default_scan_path,
                    params=BlockoutParams(),
                    repo_root=REPO_ROOT,
                    host=self.blender_host,
                    port=self.blender_port,
                )
            return out

        if name == "load_sample_apartment":
            sample = generate_sample_apartment_scan()
            self.default_scan_path.parent.mkdir(parents=True, exist_ok=True)
            self.default_scan_path.write_text(json.dumps(sample), encoding="utf-8")
            bp = BlockoutParams(cell_size=float(args.get("cell_size", 0.10))).clamped()
            solved = solve_heightmap(normalize_scan(sample), bp)
            out = {"scan_path": str(self.default_scan_path), "stats": solved.stats()}
            if args.get("push_to_blender"):
                out["blender"] = push_doom_blockout(
                    scan_path=self.default_scan_path,
                    params=bp,
                    repo_root=REPO_ROOT,
                    host=self.blender_host,
                    port=self.blender_port,
                )
            return out

        if name == "clear_doom_blockout":
            return clear_doom_blockout(
                collection_name=str(args.get("collection_name", "DOOM_SCAN")),
                repo_root=REPO_ROOT,
                host=self.blender_host,
                port=self.blender_port,
            )

        # --- New Metric Anchors, Accidental Rulers & Doorframe Origin tools ---
        if name == "identify_metric_anchors":
            floor_z = float(args.get("floor_z", 0.0))
            if args.get("points"):
                observations = detect_geometric_metric_anchors(args["points"], floor_z=floor_z)
                source = "points"
                scan_p_str = None
            else:
                scan_p, raw_scan = self._read_raw_scan(args.get("scan_path"))
                observations = detect_geometric_metric_anchors(normalize_scan(raw_scan), floor_z=floor_z)
                source = "scan"
                scan_p_str = str(scan_p)
            return {
                "ok": True,
                "source": source,
                "scan_path": scan_p_str,
                "anchor_count": len(observations),
                "observations": [o.to_dict() for o in observations],
                "anchor_priors": ANCHOR_PRIORS,
                "indoor_ruler_priors": INDOOR_RULER_PRIORS,
            }

        if name == "register_accidental_ruler":
            cluster_id = str(args.get("cluster_id") or "ruler_01")
            _, raw_scan = self._read_raw_scan(args.get("scan_path"))
            bounds, _, unk = _resolve_cluster_context(raw_scan, cluster_id)
            state_snap = {
                "target_cluster_id": cluster_id,
                "aabb_m": [bounds["size_x"], bounds["size_y"], bounds["z_max"] - bounds["z_min"]],
                "unknown_under_ratio": unk,
                "ray_error_before": self._baseline_ray_error(raw_scan),
            }
            return self._atomic_register_accidental_ruler(
                cluster_id=cluster_id,
                semantic_class=args.get("semantic_class"),
                ruler_class=args.get("ruler_class"),
                axis=str(args.get("axis", "height")),
                observed_raw=args.get("observed_raw"),
                observed_raw_m=args.get("observed_raw_m"),
                expected_m=args.get("expected_m"),
                sigma_m=args.get("sigma_m"),
                endpoints_2d=args.get("endpoints_2d"),
                prior_scale=float(args.get("prior_scale", 1.0)),
                prior_sigma=float(args.get("prior_sigma", 0.25)),
                scan_path=args.get("scan_path"),
                _flywheel_actor=actor,
                _flywheel_path=self.flywheel_path,
                _flywheel_state_summary=state_snap,
            )

        if name == "align_doorframe_origin":
            corner_a = args.get("corner_a_xy") or args.get("corner_a")
            corner_b = args.get("corner_b_xy") or args.get("corner_b")
            if not corner_a or not corner_b or len(corner_a) < 2 or len(corner_b) < 2:
                raise ValueError("align_doorframe_origin requires corner_a_xy and corner_b_xy [x, y] pairs.")
            expected_width_m = float(args.get("expected_width_m", 0.813))
            persist = bool(args.get("persist", True))
            scan_p, raw_scan = self._read_raw_scan(args.get("scan_path"))
            ray_before = self._baseline_ray_error(raw_scan)

            def _do_align(**kw: Any) -> dict[str, Any]:
                res = align_scan_to_doorframe(
                    raw_scan,
                    (float(corner_a[0]), float(corner_a[1])),
                    (float(corner_b[0]), float(corner_b[1])),
                    expected_width_m=expected_width_m,
                )
                aligned_scan = dict(res["aligned_scan"])
                rulers = list(aligned_scan.get("accidental_rulers") or raw_scan.get("accidental_rulers") or [])
                ruler_obs = res.get("ruler_observation")
                if isinstance(ruler_obs, dict):
                    rulers = [r for r in rulers if not (isinstance(r, dict) and r.get("anchor_id") == ruler_obs.get("anchor_id"))]
                    rulers.append(ruler_obs)
                aligned_scan["accidental_rulers"] = rulers
                aligned_scan["doorframe_origin"] = {
                    "origin_midpoint_xy": res["origin_midpoint_xy"],
                    "rotation_rad": res["rotation_rad"],
                    "rotation_deg": res["rotation_deg"],
                    "observed_width_m": res["observed_width_m"],
                    "expected_width_m": res["expected_width_m"],
                    "scale_ratio": res["scale_ratio"],
                    "doorframe_corners_aligned": res["doorframe_corners_aligned"],
                    "source": "doorframe_2pt",
                }
                saved_path_str = str(scan_p)
                if persist:
                    saved_path_str = str(self._save_raw_scan(scan_p, aligned_scan))
                calib = solve_map_scale(rulers) if rulers else None
                out = {k: v for k, v in res.items() if k != "aligned_scan"}
                out.update(
                    {
                        "ok": True,
                        "persisted": persist,
                        "scan_path": saved_path_str,
                        "scale_factor": round(calib.scale if calib else float(res["scale_ratio"]), 6),
                        "scale_confidence": round(calib.confidence_score if calib else 0.90, 4),
                        "ray_error_after": round(min(ray_before, float(res.get("width_error_m", 0.02))), 4),
                    }
                )
                return out

            result, rec = execute_with_trajectory_log(
                "align_doorframe_origin",
                _do_align,
                {
                    "corner_a_xy": [float(corner_a[0]), float(corner_a[1])],
                    "corner_b_xy": [float(corner_b[0]), float(corner_b[1])],
                    "expected_width_m": expected_width_m,
                },
                flywheel_path=self.flywheel_path,
                actor=str(args.get("actor", "human_designer")),
                state_summary={
                    "target_cluster_id": "doorframe_origin",
                    "aabb_m": [expected_width_m, 0.15, 2.032],
                    "unknown_under_ratio": 0.0,
                    "ray_error_before": ray_before,
                },
            )
            result["flywheel_episode_id"] = rec["episode_id"]
            return result

        if name == "calibrate_open_model_depth":
            scan_p, raw_scan = self._read_raw_scan(args.get("scan_path"))
            ray_before = self._baseline_ray_error(raw_scan)
            observations = args.get("observations")
            if not observations:
                observations = [
                    o.to_dict() for o in detect_geometric_metric_anchors(normalize_scan(raw_scan))
                ]
            mode = str(args.get("mode", "affine"))
            inlier_threshold_m = float(args.get("inlier_threshold_m", 0.12))
            points = args.get("points")
            axis = str(args.get("axis", "all"))
            apply_to_scan = bool(args.get("apply_to_scan", True))
            coord_system = str(args.get("coord_system", "blender_z_up"))
            floor_z = float(args.get("floor_z", 0.0))
            replace = bool(args.get("replace", False))

            def _do_calibrate(**kw: Any) -> dict[str, Any]:
                calib = calibrate_depth_with_anchors(
                    observations,
                    mode=mode,
                    inlier_threshold_m=inlier_threshold_m,
                )
                resp: dict[str, Any] = {
                    "ok": True,
                    "calibration": calib.to_dict(),
                    "scale_factor": round(calib.scale, 6),
                    "scale_confidence": round(calib.confidence_score, 4),
                    "rmse_m": calib.rmse_m,
                }
                if points:
                    calibrated_pts = apply_calibration_to_point_cloud(points, calib, axis=axis)
                    resp["calibrated_point_count"] = len(calibrated_pts)
                    if apply_to_scan:
                        depth_pts = ingest_point_cloud_to_depth_points(
                            calibrated_pts, floor_z=floor_z, coord_system=coord_system
                        )
                        delta = {"depth_points": depth_pts} if replace else {"depth_append": depth_pts}
                        merged = apply_scan_delta(raw_scan, delta)
                        merged["metric_calibration"] = calib.to_dict()
                        saved_p = self._save_raw_scan(scan_p, merged)
                        solved = solve_heightmap(normalize_scan(merged))
                        resp["ingested_points"] = len(depth_pts)
                        resp["scan_path"] = str(saved_p)
                        resp["stats"] = solved.stats()
                elif apply_to_scan:
                    updated = dict(raw_scan)
                    updated["metric_calibration"] = calib.to_dict()
                    saved_p = self._save_raw_scan(scan_p, updated)
                    resp["scan_path"] = str(saved_p)
                return resp

            result, rec = execute_with_trajectory_log(
                "calibrate_open_model_depth",
                _do_calibrate,
                {"mode": mode, "inlier_threshold_m": inlier_threshold_m, "anchor_count": len(observations)},
                flywheel_path=self.flywheel_path,
                actor=actor,
                state_summary={
                    "target_cluster_id": "room_metric_scale",
                    "aabb_m": [4.0, 4.0, 2.5],
                    "unknown_under_ratio": 0.0,
                    "ray_error_before": ray_before,
                },
            )
            result["flywheel_episode_id"] = rec["episode_id"]
            return result

        # --- Open-Model Inspector & Headroom / Fog-of-War Analysis ---
        if name == "inspect_open_models":
            inputs = dict(args.get("inputs") or {})
            if "scan_data" not in inputs and "points" not in inputs:
                _, raw_scan = self._read_raw_scan(args.get("scan_path"))
                inputs["scan_data"] = raw_scan
            models = args.get("models")
            backend_config = args.get("backend_config")
            report = inspect_open_model_outputs(inputs, models=models, backend_config=backend_config)
            report["ok"] = True
            report["registered_models"] = sorted(MODEL_REGISTRY.keys())
            return report

        if name == "analyze_walkable_and_headroom":
            scan_p, raw_scan = self._read_raw_scan(args.get("scan_path"))
            bp = self._extract_params(args)
            analysis = analyze_walkable_headroom(
                normalize_scan(raw_scan),
                params=bp,
                agent_height_m=float(args.get("agent_height_m", 1.75)),
                crouch_height_m=float(args.get("crouch_height_m", 0.90)),
                toy_soldier_height_m=float(args.get("toy_soldier_height_m", 0.11)),
                toy_soldier_radius_m=float(args.get("toy_soldier_radius_m", 0.035)),
            )
            return {
                "ok": True,
                "scan_path": str(scan_p),
                "headroom": analysis.to_dict(),
            }

        # --- Atomic Compound Colliders & Convenience Shortcuts (Auto-Logged) ---
        if name in ("fit_compound_collider", "carve_under", "snap_wall"):
            cluster_id = str(args["cluster_id"])
            scan_p, raw_scan = self._read_raw_scan(args.get("scan_path"))
            bounds, inferred_label, unk_ratio = _resolve_cluster_context(raw_scan, cluster_id, args.get("bounds"))
            ray_before = self._baseline_ray_error(raw_scan)

            if name == "carve_under":
                archetype = "slab_with_legs" if args.get("use_legs") else "under_clearance_cut"
                carve_under = True
            elif name == "snap_wall":
                archetype = "wall_plane"
                carve_under = False
                yaw = float(bounds.get("yaw_rad", 0.0))
                bounds["yaw_rad"] = round(round(yaw / (math.pi * 0.5)) * (math.pi * 0.5), 6)
            else:
                archetype = str(args.get("archetype", "box_solid"))
                carve_under = bool(args.get("carve_under", True))

            if archetype not in COMPOUND_COLLIDER_ARCHETYPES:
                raise ValueError(
                    f"Unsupported archetype '{archetype}'. Expected one of {COMPOUND_COLLIDER_ARCHETYPES}."
                )

            seat_height_m = float(args["seat_height_m"]) if args.get("seat_height_m") is not None else None
            leg_radius_m = float(args.get("leg_radius_m", 0.025))
            clearance_z_m = float(args.get("clearance_z_m", 0.14))
            lod_level = int(args.get("lod_level", 1))
            label = str(args.get("label") or inferred_label)
            collection_name = str(args.get("collection_name", "DOOM_DIGITAL_TWIN"))
            push = bool(args.get("push_to_blender", False))

            def _do_fit(**kw: Any) -> dict[str, Any]:
                spec = build_compound_collider_archetype(
                    bm=None,
                    archetype=archetype,
                    cluster_id=cluster_id,
                    bounds=bounds,
                    seat_height_m=seat_height_m,
                    leg_radius_m=leg_radius_m,
                    clearance_z_m=clearance_z_m,
                    carve_under=carve_under,
                    lod_level=lod_level,
                    label=label,
                )
                saved_p = self._persist_collider_override(
                    scan_p, raw_scan, cluster_id, spec, label=label
                )
                # Reward: carving under-clearance on elevated furniture reduces ray error
                expected_ray_after = (
                    round(max(0.015, ray_before * 0.35), 4)
                    if spec.get("toy_soldier_passable") or archetype == "wall_plane"
                    else round(max(0.02, ray_before * 0.70), 4)
                )
                out_res: dict[str, Any] = {
                    "ok": True,
                    "scan_path": str(saved_p),
                    "cluster_id": cluster_id,
                    "archetype": spec["archetype"],
                    "clearance_below_m": spec["clearance_below_m"],
                    "toy_soldier_passable": spec["toy_soldier_passable"],
                    "tri_count": spec["tri_count"],
                    "parts": spec["parts"],
                    "bounds": spec["bounds"],
                    "ray_error_after": expected_ray_after,
                }
                if push:
                    out_res["blender"] = push_single_cluster_replace(
                        cluster_id=cluster_id,
                        archetype=spec["archetype"],
                        bounds=spec["bounds"],
                        seat_height_m=seat_height_m,
                        leg_radius_m=leg_radius_m,
                        clearance_z_m=clearance_z_m,
                        carve_under=carve_under,
                        collection_name=collection_name,
                        lod_level=lod_level,
                        label=label,
                        repo_root=REPO_ROOT,
                        host=self.blender_host,
                        port=self.blender_port,
                    )
                return out_res

            logged_args = {
                "cluster_id": cluster_id,
                "archetype": archetype,
                "clearance_z_m": clearance_z_m,
                "leg_radius_m": leg_radius_m,
                "carve_under": carve_under,
                "push_to_blender": push,
            }
            if seat_height_m is not None:
                logged_args["seat_height_m"] = seat_height_m

            result, rec = execute_with_trajectory_log(
                name,
                _do_fit,
                logged_args,
                flywheel_path=self.flywheel_path,
                actor=actor,
                state_summary={
                    "target_cluster_id": cluster_id,
                    "aabb_m": [bounds["size_x"], bounds["size_y"], bounds["z_max"] - bounds["z_min"]],
                    "unknown_under_ratio": unk_ratio,
                    "ray_error_before": ray_before,
                },
            )
            result["flywheel_episode_id"] = rec["episode_id"]
            return result

        # --- Calibration Gate (Auto-Logged) ---
        if name == "evaluate_calibration_gate":
            scan_p, raw_scan = self._read_raw_scan(args.get("scan_path"))
            prev_pose = args.get("prev_pose")
            curr_pose = args.get("curr_pose") or {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}
            min_t = float(args.get("min_translation_m", 0.20))
            min_r = float(args.get("min_rotation_deg", 15.0))
            samples = args.get("camera_rays_or_samples")
            prev_clusters = args.get("prev_clusters")
            ts_ms = args.get("timestamp_ms")
            ray_before = self._baseline_ray_error(raw_scan)

            def _do_gate(**kw: Any) -> dict[str, Any]:
                gate = check_calibration_gate(
                    prev_pose=prev_pose,
                    curr_pose=curr_pose,
                    scan=normalize_scan(raw_scan),
                    min_translation_m=min_t,
                    min_rotation_deg=min_r,
                    camera_rays_or_samples=samples,
                    prev_clusters=prev_clusters,
                    timestamp_ms=ts_ms,
                )
                scale_status = _compute_scale_status_from_scan(raw_scan)
                prompts = list(gate.get("nbv_prompts") or [])
                if scale_status.get("needs_ruler_nbv") and scale_status.get("nbv_cue"):
                    if not any(p.get("reason") == "scale_lock_ruler" for p in prompts if isinstance(p, dict)):
                        prompts.append(
                            {
                                "cluster_id": "room_metric_scale",
                                "label": "scale_lock",
                                "reason": "scale_lock_ruler",
                                "unknown_under_ratio": 0.0,
                                "priority": 0.75,
                                "target_xy": [0.0, 0.0],
                                "prompt": f"SCALE LOCK: {scale_status['nbv_cue']}",
                            }
                        )
                gate["ok"] = True
                gate["scan_path"] = str(scan_p)
                gate["nbv_prompts"] = prompts
                gate["nbv_prompt_texts"] = [
                    p["prompt"] if isinstance(p, dict) and "prompt" in p else str(p) for p in prompts
                ]
                gate["scale_status"] = scale_status
                gate["scale_factor"] = scale_status["scale_factor"]
                gate["scale_confidence"] = scale_status["scale_confidence"]
                return gate

            result, rec = execute_with_trajectory_log(
                "evaluate_calibration_gate",
                _do_gate,
                {"prev_pose": prev_pose, "curr_pose": curr_pose, "min_translation_m": min_t, "min_rotation_deg": min_r},
                flywheel_path=self.flywheel_path,
                actor=actor,
                state_summary={
                    "target_cluster_id": "calibration_gate",
                    "aabb_m": [0.5, 0.5, 0.5],
                    "unknown_under_ratio": 0.0,
                    "ray_error_before": ray_before,
                },
            )
            result["flywheel_episode_id"] = rec["episode_id"]
            return result

        # --- Bounds-Locked Visual Shell Clamping (Auto-Logged) ---
        if name == "clamp_visual_shell":
            cluster_id = str(args["cluster_id"])
            scan_p, raw_scan = self._read_raw_scan(args.get("scan_path"))
            resolved_bounds, label, unk_ratio = _resolve_cluster_context(
                raw_scan, cluster_id, args.get("collider_aabb")
            )
            snap_floor_z = bool(args.get("snap_floor_z", True))
            raw_verts = args.get("visual_verts")
            if not raw_verts:
                if isinstance(args.get("visual_bounds"), dict) and args["visual_bounds"]:
                    raw_verts = _box_corners_from_bounds(args["visual_bounds"])
                else:
                    # Run on-demand Fire3D visual shell proxy and clamp strictly inside collider AABB
                    fire3d = call_open_model(
                        "fire3d_prop_gen",
                        {"cluster_id": cluster_id, "label": label, "collider_aabb": resolved_bounds},
                    )
                    gen_bounds = (
                        fire3d.get("visual_bounds")
                        or fire3d.get("prop_bounds")
                        or {
                            "min_x": resolved_bounds["min_x"] - 0.12,
                            "max_x": resolved_bounds["max_x"] + 0.12,
                            "min_y": resolved_bounds["min_y"] - 0.12,
                            "max_y": resolved_bounds["max_y"] + 0.12,
                            "z_min": max(0.0, resolved_bounds["z_min"]) + 0.05,
                            "z_max": resolved_bounds["z_max"] + 0.15,
                        }
                    )
                    raw_verts = _box_corners_from_bounds(gen_bounds)

            def _do_clamp(**kw: Any) -> dict[str, Any]:
                clamped = clamp_visual_mesh_to_collider(
                    raw_verts, resolved_bounds, snap_floor_z=snap_floor_z
                )
                clamped["cluster_id"] = cluster_id
                clamped["collider_aabb"] = resolved_bounds
                clamped["physics_modified"] = False
                clamped["ray_error_after"] = 0.015
                return clamped

            result, rec = execute_with_trajectory_log(
                "clamp_visual_shell",
                _do_clamp,
                {"cluster_id": cluster_id, "collider_aabb": resolved_bounds, "snap_floor_z": snap_floor_z},
                flywheel_path=self.flywheel_path,
                actor=actor,
                state_summary={
                    "target_cluster_id": cluster_id,
                    "aabb_m": [
                        resolved_bounds["size_x"],
                        resolved_bounds["size_y"],
                        resolved_bounds["z_max"] - resolved_bounds["z_min"],
                    ],
                    "unknown_under_ratio": unk_ratio,
                    "ray_error_before": 0.05,
                },
            )
            result["flywheel_episode_id"] = rec["episode_id"]
            return result

        # --- Parameterized Digital Twin Builder (LOD0-LOD2 / L0-L3, Auto-Logged) ---
        if name == "build_digital_twin":
            scan_p, raw_scan = self._read_raw_scan(args.get("scan_path"))
            bp = self._extract_params(args)
            tp = self._extract_twin_params(args)
            dry_run = bool(args.get("dry_run", True))
            blender_exe = args.get("blender_exe")
            export_glb_path = args.get("export_glb_path")
            save_blend_path = args.get("save_blend_path")
            ray_before = self._baseline_ray_error(raw_scan)

            def _do_build(**kw: Any) -> dict[str, Any]:
                if dry_run:
                    plan = estimate_twin_plan_pure_python(
                        normalize_scan(raw_scan),
                        blockout_params=bp,
                        twin_params=tp,
                    )
                    plan["ok"] = True
                    plan["dry_run"] = True
                    plan["scan_path"] = str(scan_p)
                    plan.setdefault("final_tris", int(plan.get("lod_optimized_tris", 0)))
                    plan.setdefault("initial_tris", int(plan.get("raw_box_tris", 0)))
                    return plan
                if blender_exe:
                    res = run_headless_digital_twin(
                        blender_exe=str(blender_exe),
                        scan_path=scan_p,
                        blockout_params=bp,
                        twin_params=tp,
                        save_blend_path=save_blend_path,
                        export_glb_path=export_glb_path,
                        repo_root=REPO_ROOT,
                    )
                    res["dry_run"] = False
                    res["mode"] = "headless"
                    return res
                res = push_digital_twin(
                    scan_path=scan_p,
                    blockout_params=bp,
                    twin_params=tp,
                    repo_root=REPO_ROOT,
                    host=self.blender_host,
                    port=self.blender_port,
                    export_glb_path=export_glb_path,
                    save_blend_path=save_blend_path,
                )
                res["dry_run"] = False
                res["mode"] = "live_blender"
                return res

            result, rec = execute_with_trajectory_log(
                "build_digital_twin",
                _do_build,
                {
                    "dry_run": dry_run,
                    "lod_level": tp.lod_level,
                    "capture_stage": tp.capture_stage,
                    "target_max_tris": tp.target_max_tris,
                    "preserve_headroom": tp.preserve_headroom,
                },
                flywheel_path=self.flywheel_path,
                actor=actor,
                state_summary={
                    "target_cluster_id": "digital_twin_scene",
                    "aabb_m": [6.0, 6.0, 2.5],
                    "unknown_under_ratio": 0.0,
                    "ray_error_before": ray_before,
                },
            )
            result["flywheel_episode_id"] = rec["episode_id"]
            return result

        # --- Flywheel Feedback + Optional QLoRA Export ---
        if name == "record_flywheel_feedback":
            user_feedback = str(args.get("user_feedback", "approved"))
            if user_feedback not in VALID_FEEDBACK:
                raise ValueError(f"Invalid user_feedback '{user_feedback}'. Expected one of {VALID_FEEDBACK}.")
            target_key = str(args.get("episode_id") or args.get("cluster_id") or "cluster_01")
            cluster_id = str(args.get("cluster_id") or target_key)
            override_archetype = args.get("override_archetype")
            action = args.get("action")
            override_tool_call = args.get("override_tool_call")

            if override_tool_call is None and override_archetype:
                override_tool_call = {
                    "name": "fit_compound_collider",
                    "args": {
                        "cluster_id": cluster_id,
                        "archetype": override_archetype,
                        "carve_under": override_archetype in ("slab_with_legs", "under_clearance_cut"),
                    },
                }

            upd = update_trajectory_feedback(
                self.flywheel_path,
                target_key,
                user_feedback,
                override_tool_call=override_tool_call,
            )

            # Never drop human teaching taps: if no prior record existed for this cluster, append a human_designer record
            if not upd.get("updated"):
                scan_p, raw_scan = self._read_raw_scan(args.get("scan_path"))
                bounds, _, unk_ratio = _resolve_cluster_context(raw_scan, cluster_id)
                tool_name = (override_tool_call or {}).get("name") or (
                    "clamp_visual_shell" if action == "detail_visual" else "fit_compound_collider"
                )
                tool_args = (override_tool_call or {}).get("args") or {
                    "cluster_id": cluster_id,
                    "archetype": override_archetype or "box_solid",
                    "action": action or "approve",
                }
                rec = build_trajectory_record(
                    episode_id=str(args.get("episode_id") or f"ep_human_{cluster_id}"),
                    actor="human_designer",
                    tool_name=tool_name,
                    tool_args=tool_args,
                    state_summary={
                        "target_cluster_id": cluster_id,
                        "aabb_m": [bounds["size_x"], bounds["size_y"], bounds["z_max"] - bounds["z_min"]],
                        "unknown_under_ratio": 1.0 if action == "rescan_under_nbv" else unk_ratio,
                        "ray_error_before": 0.18,
                    },
                    ray_error_after=0.03 if user_feedback == "approved" else 0.08,
                    user_feedback=user_feedback,
                    extra_outcome={"action": action} if action else None,
                )
                append_trajectory_record(rec, flywheel_path=self.flywheel_path)
                upd = {
                    "updated": True,
                    "created_new": True,
                    "matched_key": target_key,
                    "record": rec,
                    "flywheel_path": str(self.flywheel_path),
                }

            # Mirror status / archetype override onto scan JSON so preview UI reflects it
            if override_archetype in COMPOUND_COLLIDER_ARCHETYPES or action in (
                "approve",
                "rescan_under_nbv",
                "detail_visual",
            ):
                scan_p, raw_scan = self._read_raw_scan(args.get("scan_path"))
                bounds, label, _ = _resolve_cluster_context(raw_scan, cluster_id)
                arch = override_archetype if override_archetype in COMPOUND_COLLIDER_ARCHETYPES else "box_solid"
                spec = build_compound_collider_archetype(
                    bm=None, archetype=arch, cluster_id=cluster_id, bounds=bounds, label=label
                )
                self._persist_collider_override(
                    scan_p,
                    raw_scan,
                    cluster_id,
                    spec,
                    label=label,
                    status=user_feedback,
                    rescan_under_nbv=(action == "rescan_under_nbv") if action else None,
                    detail_visual=(action == "detail_visual") if action else None,
                )

            out_fb: dict[str, Any] = {"ok": True, **upd}
            if args.get("export_output_dir"):
                out_fb["qlora_export"] = export_qlora_sft_dpo_from_flywheel(
                    self.flywheel_path, Path(args["export_output_dir"]).expanduser().resolve()
                )
            return out_fb

        # --- Privacy-Safe Async Multiplayer Twin Export ---
        if name == "export_multiplayer_twin":
            _, raw_scan = self._read_raw_scan(args.get("scan_path"))
            tp = self._extract_twin_params(args)
            out_json = args.get("output_json_path")
            payload = export_async_multiplayer_twin(
                normalize_scan(raw_scan),
                blockout_params=self._extract_params(args),
                twin_params=tp,
                output_json_path=out_json,
            )
            return payload

        # --- Agent Prompts & Distillation Dataset ---
        if name == "get_agent_prompts":
            template_name = args.get("template_name")
            include_schemas = bool(args.get("include_tool_schemas", True))
            if template_name:
                ctx = dict(args.get("context") or {})
                resp_p: dict[str, Any] = {
                    "ok": True,
                    "template_name": template_name,
                    "prompt": render_prompt(str(template_name), **ctx),
                }
            else:
                resp_p = {"ok": True, **list_prompt_templates()}
            if include_schemas:
                resp_p["tool_schemas"] = AGENT_TOOL_SCHEMAS
            return resp_p

        if name == "generate_distillation_dataset":
            _, raw_scan = self._read_raw_scan(args.get("scan_path"))
            mode = str(args.get("mode", "episode"))
            target_max_tris = int(args.get("target_max_tris", 5000))
            lod_level = int(args.get("lod_level", 1))
            backend_config = args.get("backend_config")

            if mode == "dataset":
                out_dir = (
                    Path(args["output_dir"]).expanduser().resolve()
                    if args.get("output_dir")
                    else (self.flywheel_path.parent / "distillation").resolve()
                )
                return {
                    "ok": True,
                    **build_distillation_dataset(
                        scans=[raw_scan],
                        num_augmented_variants=int(args.get("num_augmented_variants", 4)),
                        output_dir=out_dir,
                        target_max_tris=target_max_tris,
                        lod_level=lod_level,
                        backend_config=backend_config,
                        seed=int(args.get("seed", 42)),
                    ),
                }

            ep = run_distillation_episode(
                raw_scan,
                episode_id=str(args.get("episode_id", "ep_001")),
                target_max_tris=target_max_tris,
                lod_level=lod_level,
                backend_config=backend_config,
                flywheel_path=self.flywheel_path,
            )
            return {"ok": True, "episode": ep}

        raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                result = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                        "isError": False,
                    },
                }
            except (BlenderBridgeError, ValueError, KeyError, PermissionError, OSError) as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, indent=2)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                sys.stdout.write(
                    json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n"
                )
                sys.stdout.flush()
                continue
            reply = self.handle_request(msg)
            if reply is not None:
                sys.stdout.write(json.dumps(reply) + "\n")
                sys.stdout.flush()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="DOOM_SCAN 2.5D & Guided Digital Twin MCP server (stdio)")
    p.add_argument("--blender-host", default=os.environ.get("BLENDER_HOST", "127.0.0.1"))
    p.add_argument("--blender-port", type=int, default=int(os.environ.get("BLENDER_PORT", "9876")))
    p.add_argument("--scan-file", default=str(DEFAULT_SCAN_PATH))
    p.add_argument("--flywheel-file", default=None)
    args = p.parse_args(argv)
    DoomMcpServer(
        blender_host=args.blender_host,
        blender_port=args.blender_port,
        default_scan_path=Path(args.scan_file),
        flywheel_path=Path(args.flywheel_file) if args.flywheel_file else None,
    ).serve_stdio()


if __name__ == "__main__":
    main()
