"""Pluggable open-source vision, 3D, offline-teacher & live-director model runners.

Pure Python 3.10-3.14 stdlib (zero mandatory pip installs). Supports:
  - Depth & 3D foundation models: depth_anything_v2, unidepth_v2, moge, mast3r_slam, vggt, map_anything
  - VLM / Grounding / Segmentation models: qwen2_5_vl, florence2_grounding, sam2_segmenter,
    sam_segmenter, ollama_vlm
  - Offline teachers, live director & bounds-locked visuals:
      * mage_ruler_teacher (alias: mage_accidental_ruler_teacher)
      * spatiallm_qwen (commercial_ok=False, offline_teacher ONLY — refused when live_serving=True!)
      * fire3d_prop_gen (on_demand_visual, strictly AABB-clamped, never dictates physics)
      * qwen_qlora_director (live_director, commercial_ok=True, 3 bounded moves only)
  - Execution backends:
      * "http"          -> urllib.request POST to Ollama / vLLM / FastAPI inference servers
      * "cli"           -> subprocess invocation of local Python/HuggingFace/CLI scripts
      * "artifact_json" -> ingest precomputed offline GPU (e.g. GTX 1660) JSON dumps
      * "heuristic_sim" -> deterministic, physics-consistent offline simulator
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

from doom_core import generate_sample_apartment_scan, normalize_scan

# Canonical fallback metric priors when metric_anchors is unavailable
_FALLBACK_ANCHOR_PRIORS: dict[str, dict[str, Any]] = {
    "us_letter_paper": {"expected_m": 0.2794, "height_m": 0.2794, "width_m": 0.2159, "sigma_m": 0.001, "confidence": 0.98},
    "soda_can": {"expected_m": 0.122, "height_m": 0.122, "diameter_m": 0.066, "sigma_m": 0.0015, "confidence": 0.97},
    "outlet_switch_plate": {"expected_m": 0.114, "height_m": 0.114, "width_m": 0.070, "sigma_m": 0.003, "confidence": 0.96},
    "interior_doorframe": {"expected_m": 2.032, "height_m": 2.032, "width_m": 0.813, "sigma_m": 0.020, "confidence": 0.95},
    "door_standard": {"expected_m": 2.03, "height_m": 2.03, "width_m": 0.81, "sigma_m": 0.020, "confidence": 0.95},
    "ceiling_standard": {"expected_m": 2.44, "height_m": 2.44, "sigma_m": 0.10, "confidence": 0.80},
    "desk_top": {"expected_m": 0.74, "height_m": 0.74, "sigma_m": 0.035, "confidence": 0.88},
    "dining_table": {"expected_m": 0.75, "height_m": 0.75, "sigma_m": 0.035, "confidence": 0.85},
    "kitchen_counter": {"expected_m": 0.914, "height_m": 0.914, "sigma_m": 0.030, "confidence": 0.92},
    "counter_kitchen": {"expected_m": 0.91, "height_m": 0.91, "sigma_m": 0.030, "confidence": 0.92},
    "chair_seat": {"expected_m": 0.45, "height_m": 0.45, "sigma_m": 0.035, "confidence": 0.84},
    "couch_seat": {"expected_m": 0.43, "height_m": 0.43, "back_height_m": 0.85, "sigma_m": 0.045, "confidence": 0.82},
    "bed_mattress": {"expected_m": 0.58, "height_m": 0.58, "sigma_m": 0.060, "confidence": 0.76},
    "bookshelf_tall": {"expected_m": 1.80, "height_m": 1.80, "sigma_m": 0.120, "confidence": 0.72},
    "light_switch": {"expected_m": 1.20, "height_m": 1.20, "sigma_m": 0.030, "confidence": 0.93},
    "wall_outlet": {"expected_m": 0.35, "height_m": 0.35, "sigma_m": 0.035, "confidence": 0.90},
    "camera_eye_arcore": {"expected_m": 1.60, "height_m": 1.60, "sigma_m": 0.050, "confidence": 0.94},
}


def _load_anchor_priors() -> dict[str, dict[str, Any]]:
    try:
        import metric_anchors  # type: ignore

        priors = getattr(metric_anchors, "ANCHOR_PRIORS", None)
        if isinstance(priors, dict) and priors:
            return priors
    except Exception:
        pass
    return _FALLBACK_ANCHOR_PRIORS


MODEL_ALIASES: dict[str, str] = {
    "mage_accidental_ruler_teacher": "mage_ruler_teacher",
}


MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "depth_anything_v2": {
        "name": "depth_anything_v2",
        "display_name": "Depth Anything V2",
        "category": "depth",
        "role": "live_fallback",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "output_type": "relative_disparity",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8101/predict/depth",
        "vram_gb_min": 4.0,
        "strengths": ["crisp indoor boundaries", "fast consumer-GPU inference"],
        "failure_modes": ["global scale drift", "affine disparity shift", "edge flying pixels"],
        "sim_profile": {
            "default_scale": 0.72,
            "default_shift": 0.14,
            "noise_std_m": 0.018,
            "tilt_deg": 0.85,
            "speckle_ratio": 0.026,
            "floor_planarity_m": 0.028,
        },
    },
    "unidepth_v2": {
        "name": "unidepth_v2",
        "display_name": "UniDepth V2",
        "category": "depth",
        "role": "live_fallback",
        "license": "CC-BY-NC-4.0 / Research",
        "commercial_ok": False,
        "output_type": "metric_depth",
        "metric_calibrated": True,
        "default_endpoint": "http://127.0.0.1:8102/predict/depth",
        "vram_gb_min": 6.0,
        "strengths": ["camera-conditioned metric scale prior", "solid room proportions"],
        "failure_modes": ["intrinsics scale drift", "pitch/floor tilt on handheld pans"],
        "sim_profile": {
            "default_scale": 1.05,
            "default_shift": -0.02,
            "noise_std_m": 0.022,
            "tilt_deg": 1.10,
            "speckle_ratio": 0.017,
            "floor_planarity_m": 0.032,
        },
    },
    "moge": {
        "name": "moge",
        "display_name": "MoGe (Affine-Invariant 3D)",
        "category": "depth_3d",
        "role": "offline_teacher",
        "license": "MIT",
        "commercial_ok": True,
        "output_type": "affine_invariant_pointmap",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8103/predict/pointmap",
        "vram_gb_min": 6.0,
        "strengths": ["high floor planarity", "clean orthogonal walls", "low radial distortion"],
        "failure_modes": ["unknown global scale", "small affine offset"],
        "sim_profile": {
            "default_scale": 0.88,
            "default_shift": 0.05,
            "noise_std_m": 0.012,
            "tilt_deg": 0.35,
            "speckle_ratio": 0.011,
            "floor_planarity_m": 0.014,
        },
    },
    "mast3r_slam": {
        "name": "mast3r_slam",
        "display_name": "MASt3R-SLAM",
        "category": "sfm_3d",
        "role": "offline_teacher",
        "license": "CC-BY-NC-SA-4.0",
        "commercial_ok": False,
        "output_type": "multi_view_pointcloud",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8104/predict/sfm",
        "vram_gb_min": 8.0,
        "strengths": ["multi-view loop consistency", "minimal flying pixels"],
        "failure_modes": ["SfM global scale ambiguity", "sparse blank-wall gaps"],
        "sim_profile": {
            "default_scale": 1.18,
            "default_shift": 0.01,
            "noise_std_m": 0.010,
            "tilt_deg": 0.25,
            "speckle_ratio": 0.008,
            "floor_planarity_m": 0.012,
        },
    },
    "vggt": {
        "name": "vggt",
        "display_name": "VGGT (Visual Geometry Grounded Transformer)",
        "category": "sfm_3d",
        "role": "offline_teacher",
        "license": "Apache-2.0 / Research",
        "commercial_ok": True,
        "output_type": "multi_view_pointmap",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8105/predict/vggt",
        "vram_gb_min": 8.0,
        "strengths": ["fast feed-forward multi-view geometry", "strong architectural corners"],
        "failure_modes": ["global scale factor unknown", "slight shift across long halls"],
        "sim_profile": {
            "default_scale": 0.92,
            "default_shift": 0.03,
            "noise_std_m": 0.014,
            "tilt_deg": 0.40,
            "speckle_ratio": 0.012,
            "floor_planarity_m": 0.016,
        },
    },
    "map_anything": {
        "name": "map_anything",
        "display_name": "MapAnything (facebookresearch/map-anything)",
        "category": "depth_3d",
        "role": "live_fallback",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "output_type": "metric_rgb_6dof_pointmap",
        "metric_calibrated": True,
        "default_endpoint": "http://127.0.0.1:8108/predict/map_anything",
        "vram_gb_min": 6.0,
        "strengths": [
            "Apache-2.0 commercial-safe dense metric RGB+6DoF teacher",
            "live server fallback for Android devices lacking WebXR Depth API",
            "strong floor planarity & low edge bleed",
        ],
        "failure_modes": ["slight focal-length scale drift when intrinsics uncalibrated"],
        "sim_profile": {
            "default_scale": 1.01,
            "default_shift": 0.005,
            "noise_std_m": 0.011,
            "tilt_deg": 0.22,
            "speckle_ratio": 0.009,
            "floor_planarity_m": 0.011,
        },
    },
    "spatiallm_qwen": {
        "name": "spatiallm_qwen",
        "display_name": "SpatialLM-1.1 / 0.5 (Offline Silver-Label Teacher)",
        "category": "layout_teacher",
        "role": "offline_teacher",
        "license": "SpatialLM Non-Commercial License",
        "commercial_ok": False,
        "output_type": "oriented_furniture_boxes_and_archetypes",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8109/predict/spatiallm",
        "vram_gb_min": 8.0,
        "strengths": [
            "silver-label oriented furniture boxes & layout priors",
            "offline flywheel bootstrapping for compound-collider archetypes",
        ],
        "failure_modes": [
            "NON-COMMERCIAL weights — strictly forbidden in live_serving=True runtime",
            "box orientation jitter on partial scans",
        ],
        "sim_profile": {
            "confidence_bias": 0.02,
            "noise_std_m": 0.016,
        },
    },
    "mage_ruler_teacher": {
        "name": "mage_ruler_teacher",
        "display_name": "MAGE Accidental-Ruler Teacher (VGGT/MoGe + VLM + SAM MAP Scale)",
        "category": "ruler_teacher",
        "role": "offline_teacher",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "output_type": "accidental_rulers_and_map_scale",
        "metric_calibrated": True,
        "default_endpoint": "http://127.0.0.1:8110/predict/mage_ruler",
        "vram_gb_min": 6.0,
        "strengths": [
            "accidental-ruler 2D endpoint unprojection (outlet plates, doorframes, soda cans)",
            "Bayesian inverse-variance (1/sigma^2) MAP scale locking",
        ],
        "failure_modes": ["requires visible canonical indoor rulers or doorframe sweep"],
        "sim_profile": {
            "confidence_bias": 0.04,
            "noise_std_m": 0.008,
        },
    },
    "fire3d_prop_gen": {
        "name": "fire3d_prop_gen",
        "display_name": "Fire3D Bounds-Locked Visual Prop Generator",
        "category": "visual_gen",
        "role": "on_demand_visual",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "output_type": "bounds_locked_l3_visual_shell",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8111/generate/prop",
        "vram_gb_min": 6.0,
        "strengths": [
            "generates textured L3 prop shell strictly clamped inside calibrated compound-collider AABB",
            "never dictates or alters physics collision hulls",
        ],
        "failure_modes": ["generated raw mesh can have arbitrary scale before AABB clamping"],
        "sim_profile": {
            "raw_scale_jitter": 1.35,
            "raw_z_offset": 0.08,
        },
    },
    "qwen_qlora_director": {
        "name": "qwen_qlora_director",
        "display_name": "Qwen QLoRA RoomPlan Director (3 Bounded Moves)",
        "category": "director",
        "role": "live_director",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "output_type": "bounded_mcp_tool_call",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8001/v1/chat/completions",
        "vram_gb_min": 4.0,
        "strengths": [
            "reads compact deterministic cluster JSON — NEVER hallucinates raw 3D coordinates",
            "selects 1 of 3 bounded moves: sculpt_compound_collider | request_fog_of_war_nbv | trigger_bounds_locked_visual",
        ],
        "failure_modes": ["relies on accurate upstream ray-consistency error and Fog-of-War ratios"],
        "sim_profile": {
            "confidence_bias": 0.03,
            "noise_std_m": 0.005,
        },
    },
    "qwen2_5_vl": {
        "name": "qwen2_5_vl",
        "display_name": "Qwen2.5-VL",
        "category": "vlm",
        "role": "live_director",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "output_type": "semantic_anchors_and_stations",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8001/v1/chat/completions",
        "vram_gb_min": 6.0,
        "strengths": ["semantic metric anchor extraction", "outlier flagging", "station labeling"],
        "failure_modes": ["2D-to-3D projection jitter without depth verification"],
        "sim_profile": {
            "confidence_bias": 0.0,
            "noise_std_m": 0.015,
        },
    },
    "florence2_grounding": {
        "name": "florence2_grounding",
        "display_name": "Florence-2 Grounding",
        "category": "grounding",
        "role": "live_fallback",
        "license": "MIT",
        "commercial_ok": True,
        "output_type": "2d_boxes_and_labels",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8106/predict/grounding",
        "vram_gb_min": 2.0,
        "strengths": ["fast open-vocabulary object detection", "door/outlet/switch localization"],
        "failure_modes": ["no direct 3D depth without mask lifting"],
        "sim_profile": {
            "confidence_bias": -0.02,
            "noise_std_m": 0.018,
        },
    },
    "sam2_segmenter": {
        "name": "sam2_segmenter",
        "display_name": "SAM 2 Segmenter",
        "category": "segmentation",
        "role": "live_fallback",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "output_type": "instance_masks_and_edges",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8107/predict/segment",
        "vram_gb_min": 4.0,
        "strengths": ["crisp silhouette masks", "edge-bleed filtering", "under-furniture cutouts"],
        "failure_modes": ["requires prompt boxes or semantic labels"],
        "sim_profile": {
            "confidence_bias": 0.01,
            "noise_std_m": 0.010,
        },
    },
    "sam_segmenter": {
        "name": "sam_segmenter",
        "display_name": "SAM 2 / SAM 3 Accidental-Ruler & Object Segmenter",
        "category": "segmentation",
        "role": "live_fallback",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "output_type": "instance_masks_and_ruler_endpoints",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:8107/predict/segment",
        "vram_gb_min": 4.0,
        "strengths": [
            "object & accidental-ruler 2D masks",
            "sub-pixel 2D endpoint picking for doorframe/outlet/soda-can unprojection",
        ],
        "failure_modes": ["requires prompt boxes or semantic labels"],
        "sim_profile": {
            "confidence_bias": 0.02,
            "noise_std_m": 0.009,
        },
    },
    "ollama_vlm": {
        "name": "ollama_vlm",
        "display_name": "Ollama Local VLM",
        "category": "vlm",
        "role": "live_director",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "output_type": "semantic_anchors_and_stations",
        "metric_calibrated": False,
        "default_endpoint": "http://127.0.0.1:11434/api/chat",
        "vram_gb_min": 4.0,
        "strengths": ["zero-config local VLM serving", "privacy-preserving offline inference"],
        "failure_modes": ["smaller quantized checkpoints may miss small wall outlets"],
        "sim_profile": {
            "confidence_bias": -0.04,
            "noise_std_m": 0.020,
        },
    },
}


def _canonical_model_name(model_name: str) -> str:
    return MODEL_ALIASES.get(model_name, model_name)


def _extract_scan_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract a normalized raw scan dict from flexible caller payloads."""
    if isinstance(payload.get("scan_data"), dict):
        return payload["scan_data"]
    if isinstance(payload.get("scan"), dict):
        return payload["scan"]
    if "depth_points" in payload or "walkable" in payload:
        return payload
    if isinstance(payload.get("scan_path"), (str, Path)):
        p = Path(payload["scan_path"])
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    if isinstance(payload.get("points"), list) and payload["points"]:
        return {
            "schema_version": "2.0",
            "scan_id": str(payload.get("scan_id", "pointcloud_input")),
            "coord_system": str(payload.get("coord_system", "blender_z_up")),
            "floor_y": float(payload.get("floor_z", 0.0)),
            "walkable": [],
            "depth_points": payload["points"],
            "stations": list(payload.get("stations", []) or []),
        }
    return generate_sample_apartment_scan()


def _model_seed(model_name: str, payload: dict[str, Any]) -> int:
    base_seed = int(payload.get("seed", 1337))
    scan_id = str(_extract_scan_dict(payload).get("scan_id", "scan"))
    acc = base_seed
    for idx, ch in enumerate(f"{model_name}:{scan_id}"):
        acc = (acc * 131 + (idx + 1) * ord(ch)) & 0x7FFFFFFF
    return acc


def _infer_compound_archetype(label: str, z_min: float, z_max: float) -> str:
    lbl = label.lower()
    if "wall" in lbl or "ceiling" in lbl or "divider" in lbl:
        return "wall_plane"
    if "desk" in lbl or "table" in lbl or "chair" in lbl:
        return "slab_with_legs"
    if "couch" in lbl or "sofa" in lbl or "bed" in lbl or "door" in lbl:
        return "under_clearance_cut"
    if z_min >= 0.12 and z_max <= 1.10:
        return "slab_with_legs"
    return "box_solid"


def _cluster_scan_features(scan_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract deterministic room features (walls, furniture height plateaus, doorways, stations)."""
    norm = normalize_scan(scan_dict)
    features: list[dict[str, Any]] = []

    seen_labels: set[str] = set()
    for idx, st in enumerate(norm.stations):
        lbl = st.label.lower().strip()
        seen_labels.add(lbl)
        features.append(
            {
                "id": st.id or f"obj_{idx + 1:02d}",
                "label": lbl,
                "x": st.x,
                "y": st.y,
                "size_x": st.size_x,
                "size_y": st.size_y,
                "z_min": st.z_min,
                "z_max": st.z_max,
                "yaw_rad": st.yaw_rad,
                "archetype": _infer_compound_archetype(lbl, st.z_min, st.z_max),
                "source": "station",
            }
        )

    bands: dict[float, list[tuple[float, float, float]]] = {}
    for dp in norm.depth_points:
        if dp.z < 0.15:
            continue
        qz = round(round(dp.z / 0.10) * 0.10, 2)
        bands.setdefault(qz, []).append((dp.x, dp.y, dp.z))

    band_rules = [
        ("ceiling_wall", 2.30, 3.10, "ceiling_standard"),
        ("bookshelf", 1.65, 2.05, "bookshelf_tall"),
        ("couch", 0.80, 1.02, "couch_seat"),
        ("desk", 0.70, 0.79, "desk_top"),
        ("bed", 0.54, 0.66, "bed_mattress"),
        ("coffee_table", 0.40, 0.50, "chair_seat"),
    ]

    for idx, (label, z_lo, z_hi, anchor_cls) in enumerate(band_rules):
        pts: list[tuple[float, float, float]] = []
        for qz, bpts in bands.items():
            if z_lo <= qz <= z_hi:
                pts.extend(bpts)
        if len(pts) < 4:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]
        mean_z = sum(zs) / len(zs)
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        sx = max(0.30, min(3.5, max(xs) - min(xs)))
        sy = max(0.30, min(3.5, max(ys) - min(ys)))
        z_min = 0.68 if label == "desk" and mean_z >= 0.70 else (0.14 if label in ("couch", "bed") else 0.0)
        if label not in seen_labels:
            features.append(
                {
                    "id": f"obj_{len(features) + 1:02d}_{label}",
                    "label": label,
                    "anchor_class": anchor_cls,
                    "x": round(cx, 3),
                    "y": round(cy, 3),
                    "size_x": round(sx, 3),
                    "size_y": round(sy, 3),
                    "z_min": z_min,
                    "z_max": round(mean_z, 3),
                    "yaw_rad": 0.0,
                    "archetype": _infer_compound_archetype(label, z_min, mean_z),
                    "point_count": len(pts),
                    "source": "depth_cluster",
                }
            )

    if norm.walkable and any(f["label"] == "ceiling_wall" for f in features):
        wall_h = max(f["z_max"] for f in features if f["label"] == "ceiling_wall")
        if wall_h >= 2.20 and "doorway" not in seen_labels and "door_frame" not in seen_labels:
            mid = norm.walkable[len(norm.walkable) // 2]
            features.append(
                {
                    "id": "obj_door_portal",
                    "label": "door_frame",
                    "anchor_class": "interior_doorframe",
                    "x": round(mid.x, 3),
                    "y": round(mid.y, 3),
                    "size_x": 0.813,
                    "size_y": 0.25,
                    "z_min": 2.032,
                    "z_max": round(wall_h, 3),
                    "yaw_rad": 0.0,
                    "archetype": "under_clearance_cut",
                    "source": "architectural_prior",
                }
            )

    return features


def _map_label_to_anchor(label: str, z_max: float) -> tuple[str, float, float, float] | None:
    """Return (semantic_class, canonical_metric_target_m, base_confidence, sigma_m)."""
    priors = _load_anchor_priors()
    lbl = label.lower()

    def _prior_h(key: str, default_h: float, default_c: float, default_s: float) -> tuple[str, float, float, float]:
        entry = priors.get(key, {})
        h = float(
            entry.get(
                "expected_m",
                entry.get(
                    "metric_target_m",
                    entry.get("height_m", entry.get("height", entry.get("center_z", default_h))),
                ),
            )
        )
        c = float(entry.get("confidence_weight", entry.get("confidence", entry.get("weight", default_c))))
        s = float(entry.get("sigma_m", default_s))
        return key, h, c, s

    if "door" in lbl:
        return _prior_h("interior_doorframe", 2.032, 0.95, 0.020)
    if "ceiling" in lbl or "wall" in lbl:
        return _prior_h("ceiling_standard", 2.44, 0.80, 0.10)
    if "desk" in lbl:
        return _prior_h("desk_top", 0.74, 0.88, 0.035)
    if "counter" in lbl:
        return _prior_h("kitchen_counter", 0.914, 0.92, 0.030)
    if "dining" in lbl:
        return _prior_h("dining_table", 0.75, 0.85, 0.035)
    if "couch" in lbl or "sofa" in lbl:
        if z_max >= 0.65:
            return "couch_seat", 0.85, 0.82, 0.045
        return _prior_h("couch_seat", 0.43, 0.82, 0.045)
    if "chair" in lbl or "coffee_table" in lbl or "table" in lbl:
        return _prior_h("chair_seat", 0.45, 0.84, 0.035)
    if "bed" in lbl:
        return _prior_h("bed_mattress", 0.58, 0.78, 0.060)
    if "bookshelf" in lbl or "shelf" in lbl:
        return _prior_h("bookshelf_tall", 1.80, 0.74, 0.120)
    if "switch" in lbl:
        return _prior_h("light_switch", 1.20, 0.93, 0.030)
    if "outlet" in lbl:
        return _prior_h("wall_outlet", 0.35, 0.90, 0.035)
    return None


def _run_heuristic_sim_adapter(
    model_name: str,
    payload: dict[str, Any],
    backend_config: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic physics-consistent offline simulator for depth/3D, VLM, teachers, director & visual gen."""
    spec = MODEL_REGISTRY[model_name]
    profile = spec["sim_profile"]
    rng = random.Random(_model_seed(model_name, payload))
    scan_dict = _extract_scan_dict(payload)
    norm = normalize_scan(scan_dict)
    features = _cluster_scan_features(scan_dict)

    category = spec["category"]
    sim_scale = float(
        backend_config.get(
            "sim_scale",
            payload.get("sim_scale", profile.get("default_scale", 1.0)),
        )
    )
    sim_shift = float(
        backend_config.get(
            "sim_shift",
            payload.get("sim_shift", profile.get("default_shift", 0.0)),
        )
    )
    include_outliers = bool(backend_config.get("include_outliers", payload.get("include_outliers", True)))
    safe_scale = sim_scale if abs(sim_scale) > 1e-4 else 1.0

    # --- 1. Depth / 3D / MapAnything models ---
    if category in ("depth", "depth_3d", "sfm_3d"):
        noise_std = float(backend_config.get("noise_std_m", profile.get("noise_std_m", 0.015)))
        speckle_ratio = float(backend_config.get("speckle_ratio", profile.get("speckle_ratio", 0.015)))
        tilt_deg = float(profile.get("tilt_deg", 0.5))
        tilt_rad = math.radians(tilt_deg)

        max_pts = int(backend_config.get("max_sim_points", payload.get("max_sim_points", 600)))
        src_pts = norm.depth_points
        if not src_pts:
            src_pts = normalize_scan(generate_sample_apartment_scan()).depth_points
        step = max(1, len(src_pts) // max(1, max_pts))
        sampled = src_pts[::step][:max_pts]

        predicted_points: list[list[float]] = []
        speckle_count = 0
        floor_errors: list[float] = []

        for dp in sampled:
            tilt_dz = math.sin(tilt_rad) * (0.04 * dp.x - 0.03 * dp.y)
            jitter = rng.gauss(0.0, noise_std)
            is_speckle = rng.random() < speckle_ratio
            if is_speckle:
                speckle_count += 1
                jitter += rng.choice([-1.0, 1.0]) * rng.uniform(0.22, 0.55)

            z_raw = (dp.z + tilt_dz + jitter - sim_shift) / safe_scale
            x_raw = dp.x / safe_scale
            y_raw = dp.y / safe_scale
            predicted_points.append([round(x_raw, 4), round(y_raw, 4), round(z_raw, 4)])
            if dp.z <= 0.30 and not is_speckle:
                floor_errors.append(abs(tilt_dz + jitter))

        observed_anchors: list[dict[str, Any]] = []
        for idx, feat in enumerate(features):
            mapped = _map_label_to_anchor(feat["label"], feat["z_max"])
            if mapped is None:
                continue
            sem_cls, target_m, base_conf, sigma_m = mapped
            true_h = float(feat["z_min"]) if "door" in sem_cls and feat["z_min"] > 1.5 else float(feat["z_max"])
            raw_val = (true_h + rng.gauss(0.0, noise_std * 0.6) - sim_shift) / safe_scale
            observed_anchors.append(
                {
                    "anchor_id": f"{model_name}_anc_{idx + 1}",
                    "cluster_id": feat["id"],
                    "semantic_class": sem_cls,
                    "metric_target_m": round(target_m, 4),
                    "observed_raw_value": round(raw_val, 4),
                    "measure_kind": "height_above_floor",
                    "axis": "height",
                    "sigma_m": sigma_m,
                    "confidence": round(max(0.35, min(0.98, base_conf - 0.04)), 3),
                    "world_xy": [round(float(feat["x"]), 3), round(float(feat["y"]), 3)],
                    "source_model": model_name,
                }
            )

        eye_raw = (1.60 + rng.gauss(0.0, noise_std * 0.5) - sim_shift) / safe_scale
        observed_anchors.append(
            {
                "anchor_id": f"{model_name}_anc_camera_eye",
                "cluster_id": "arcore_pose",
                "semantic_class": "camera_eye_arcore",
                "metric_target_m": 1.60,
                "observed_raw_value": round(eye_raw, 4),
                "measure_kind": "height_above_floor",
                "axis": "height",
                "sigma_m": 0.05,
                "confidence": 0.93,
                "world_xy": [0.0, 0.0],
                "source_model": model_name,
            }
        )

        zs = [p[2] for p in predicted_points]
        planarity = (
            sum(floor_errors) / len(floor_errors)
            if floor_errors
            else float(profile.get("floor_planarity_m", 0.02))
        )
        return {
            "predicted_points": predicted_points,
            "anchors": observed_anchors,
            "depth_stats": {
                "point_count": len(predicted_points),
                "min_z_raw": round(min(zs), 4) if zs else 0.0,
                "max_z_raw": round(max(zs), 4) if zs else 0.0,
                "floor_planarity_error_m": round(max(0.006, planarity), 4),
                "flying_pixel_ratio": round(speckle_count / max(1, len(predicted_points)), 4),
                "estimated_tilt_deg": round(tilt_deg, 3),
            },
            "sim_ground_truth": {
                "applied_scale": round(safe_scale, 4),
                "applied_shift": round(sim_shift, 4),
            },
        }

    # --- 2. MAGE Accidental-Ruler Teacher ---
    if category == "ruler_teacher":
        noise_std = float(profile.get("noise_std_m", 0.008))
        ruler_defs = [
            ("ruler_outlet_01", "outlet_switch_plate", "height", 0.114, 0.003, [[0.71, 0.62], [0.71, 0.68]]),
            ("ruler_door_01", "interior_doorframe", "width", 0.813, 0.020, [[0.38, 0.18], [0.58, 0.18]]),
            ("ruler_door_h_01", "interior_doorframe", "height", 2.032, 0.020, [[0.38, 0.14], [0.38, 0.88]]),
            ("ruler_can_01", "soda_can", "height", 0.122, 0.0015, [[0.52, 0.51], [0.52, 0.56]]),
            ("ruler_desk_01", "desk_top", "height", 0.735, 0.035, [[0.60, 0.52], [0.60, 0.84]]),
        ]
        rulers: list[dict[str, Any]] = []
        for cid, r_cls, axis, exp_m, sigma_m, eps in ruler_defs:
            # Pure span rulers are shift-free (differences of 2 endpoints); heights include shift if present
            if axis == "width" or r_cls in ("outlet_switch_plate", "soda_can"):
                obs_raw = (exp_m + rng.gauss(0.0, sigma_m * 0.35)) / safe_scale
                mk = "span_size"
            else:
                obs_raw = (exp_m + rng.gauss(0.0, noise_std * 0.4) - sim_shift) / safe_scale
                mk = "height_above_floor"
            rulers.append(
                {
                    "anchor_id": f"mage_{cid}",
                    "cluster_id": cid,
                    "semantic_class": r_cls,
                    "ruler_class": r_cls,
                    "axis": axis,
                    "metric_target_m": exp_m,
                    "expected_m": exp_m,
                    "observed_raw_value": round(obs_raw, 5),
                    "observed_raw_m": round(obs_raw, 5),
                    "sigma_m": sigma_m,
                    "measure_kind": mk,
                    "endpoints_2d": eps,
                    "confidence": round(max(0.75, min(0.99, 1.0 - sigma_m * 3.0)), 3),
                    "source_model": model_name,
                }
            )
        if include_outliers:
            rulers.append(
                {
                    "anchor_id": "mage_outlier_bar_stool",
                    "cluster_id": "obj_stool_outlier",
                    "semantic_class": "chair_seat",
                    "ruler_class": "chair_seat",
                    "axis": "height",
                    "metric_target_m": 0.45,
                    "expected_m": 0.45,
                    "observed_raw_value": round((0.78 - sim_shift) / safe_scale, 5),
                    "observed_raw_m": round((0.78 - sim_shift) / safe_scale, 5),
                    "sigma_m": 0.035,
                    "measure_kind": "height_above_floor",
                    "endpoints_2d": [[0.20, 0.44], [0.20, 0.85]],
                    "confidence": 0.38,
                    "is_potential_outlier": True,
                    "source_model": model_name,
                }
            )

        map_scale_result: dict[str, Any] = {}
        try:
            import metric_anchors  # type: ignore

            # Span-based rulers give shift-invariant MAP scale lock
            span_rulers = [r for r in rulers if r["measure_kind"] == "span_size"]
            cal = metric_anchors.solve_map_scale(span_rulers or rulers)
            map_scale_result = cal.to_dict()
        except Exception:
            map_scale_result = {"scale": round(safe_scale, 4), "shift": 0.0, "needs_ruler_nbv": False}

        return {
            "anchors": rulers,
            "rulers": rulers,
            "map_scale_lock": map_scale_result,
            "sim_ground_truth": {"applied_scale": round(safe_scale, 4), "applied_shift": round(sim_shift, 4)},
        }

    # --- 3. SpatialLM-Qwen Offline Silver-Label Layout Teacher ---
    if category == "layout_teacher":
        oriented_boxes: list[dict[str, Any]] = []
        archetype_proposals: list[dict[str, Any]] = []
        for feat in features:
            if feat["label"] == "ceiling_wall":
                continue
            arch = feat.get("archetype") or _infer_compound_archetype(feat["label"], feat["z_min"], feat["z_max"])
            box = {
                "cluster_id": feat["id"],
                "label": feat["label"],
                "archetype": arch,
                "center_xyz": [
                    round(float(feat["x"]), 3),
                    round(float(feat["y"]), 3),
                    round(0.5 * (float(feat["z_min"]) + float(feat["z_max"])), 3),
                ],
                "size_xyz": [
                    round(float(feat["size_x"]), 3),
                    round(float(feat["size_y"]), 3),
                    round(max(0.10, float(feat["z_max"]) - float(feat["z_min"])), 3),
                ],
                "z_min": round(float(feat["z_min"]), 3),
                "z_max": round(float(feat["z_max"]), 3),
                "yaw_rad": round(float(feat.get("yaw_rad", 0.0)), 4),
                "carve_under": arch in ("slab_with_legs", "under_clearance_cut"),
                "confidence": 0.89,
                "silver_label_only": True,
            }
            oriented_boxes.append(box)
            archetype_proposals.append(
                {
                    "cluster_id": feat["id"],
                    "archetype": arch,
                    "seat_height_m": round(float(feat["z_max"]), 3) if arch == "slab_with_legs" else None,
                    "clearance_z_m": 0.14 if arch == "under_clearance_cut" else None,
                    "carve_under": arch in ("slab_with_legs", "under_clearance_cut"),
                }
            )
        return {
            "oriented_boxes": oriented_boxes,
            "stations": oriented_boxes,
            "archetype_proposals": archetype_proposals,
            "commercial_ok": False,
            "offline_teacher_only": True,
        }

    # --- 4. Fire3D On-Demand Bounds-Locked Visual Generator ---
    if category == "visual_gen":
        collider_aabb = payload.get("collider_aabb") or {
            "min_x": 0.0,
            "max_x": 1.2,
            "min_y": 0.0,
            "max_y": 0.65,
            "min_z": 0.0,
            "max_z": 0.75,
        }
        cid = str(payload.get("cluster_id", "obj_01"))
        jitter_s = float(profile.get("raw_scale_jitter", 1.35))
        raw_z_off = float(profile.get("raw_z_offset", 0.08))
        raw_bounds = {
            "min_x": round(float(collider_aabb.get("min_x", 0.0)) - 0.12, 4),
            "max_x": round(float(collider_aabb.get("max_x", 1.0)) * jitter_s, 4),
            "min_y": round(float(collider_aabb.get("min_y", 0.0)) - 0.08, 4),
            "max_y": round(float(collider_aabb.get("max_y", 0.6)) * jitter_s, 4),
            "min_z": round(raw_z_off, 4),
            "max_z": round(float(collider_aabb.get("max_z", 0.75)) * jitter_s + raw_z_off, 4),
        }
        clamped_bounds = {
            "min_x": round(float(collider_aabb.get("min_x", 0.0)), 4),
            "max_x": round(float(collider_aabb.get("max_x", 1.0)), 4),
            "min_y": round(float(collider_aabb.get("min_y", 0.0)), 4),
            "max_y": round(float(collider_aabb.get("max_y", 0.6)), 4),
            "min_z": 0.0,  # Hard floor contact lock
            "max_z": round(float(collider_aabb.get("max_z", 0.75)), 4),
        }
        return {
            "cluster_id": cid,
            "lod_stage": "L3",
            "physics_authoritative": False,
            "raw_generated_bounds": raw_bounds,
            "clamped_visual_bounds": clamped_bounds,
            "floor_locked": True,
            "tri_count": int(payload.get("visual_max_tris", 1200)),
            "has_pbr_uvs": True,
        }

    # --- 5. Qwen QLoRA Live RoomPlan Director (3 Bounded Moves Only) ---
    if category == "director":
        st = dict(payload.get("state_summary") or {})
        cid = str(st.get("target_cluster_id", payload.get("cluster_id", "obj_04")))
        aabb = st.get("aabb_m") or [0.58, 0.56, 0.84]
        unknown_ratio = float(st.get("unknown_under_ratio", 0.45))
        ray_err = float(st.get("ray_error_before", 0.16))
        sx, sy, sz = float(aabb[0]), float(aabb[1]), float(aabb[2])

        # Strictly select ONE of the 3 Bounded Moves — NEVER hallucinate raw 3D coordinates!
        if unknown_ratio >= 0.55 and ray_err < 0.15:
            move = "request_fog_of_war_nbv"
            tool_call = {
                "name": "evaluate_calibration_gate",
                "args": {
                    "cluster_id": cid,
                    "nbv_request": f"Tilt down under cluster {cid} to clear Fog of War (unknown_under_ratio={unknown_ratio:.2f})",
                },
            }
        elif ray_err <= 0.08 and unknown_ratio < 0.35 and payload.get("allow_visual_upgrade", True):
            move = "trigger_bounds_locked_visual"
            tool_call = {
                "name": "clamp_visual_shell",
                "args": {
                    "cluster_id": cid,
                    "collider_aabb": {
                        "min_x": 0.0,
                        "max_x": round(sx, 3),
                        "min_y": 0.0,
                        "max_y": round(sy, 3),
                        "min_z": 0.0,
                        "max_z": round(sz, 3),
                    },
                },
            }
        else:
            move = "sculpt_compound_collider"
            if sz >= 1.90 and min(sx, sy) <= 0.35:
                arch = "wall_plane"
                args = {"cluster_id": cid, "archetype": arch, "carve_under": False}
            elif 0.65 <= sz <= 0.92 and max(sx, sy) <= 1.60:
                arch = "slab_with_legs"
                seat_h = 0.45 if max(sx, sy) <= 0.80 else round(sz - 0.04, 3)
                args = {
                    "cluster_id": cid,
                    "archetype": arch,
                    "seat_height_m": seat_h,
                    "leg_radius_m": 0.025,
                    "carve_under": True,
                }
            elif 0.45 <= sz <= 1.05 and max(sx, sy) > 1.30:
                arch = "under_clearance_cut"
                args = {
                    "cluster_id": cid,
                    "archetype": arch,
                    "clearance_z_m": 0.14,
                    "carve_under": True,
                }
            else:
                arch = "box_solid"
                args = {"cluster_id": cid, "archetype": arch, "carve_under": False}
            tool_call = {"name": "fit_compound_collider", "args": args}

        return {
            "bounded_move": move,
            "allowed_moves": [
                "sculpt_compound_collider",
                "request_fog_of_war_nbv",
                "trigger_bounds_locked_visual",
            ],
            "hallucinated_raw_coords": False,
            "tool_call": tool_call,
            "state_summary": {
                "target_cluster_id": cid,
                "aabb_m": [round(sx, 4), round(sy, 4), round(sz, 4)],
                "unknown_under_ratio": round(unknown_ratio, 4),
                "ray_error_before": round(ray_err, 4),
            },
        }

    # --- 6. VLM / Grounding / Segmentation simulation ---
    conf_bias = float(profile.get("confidence_bias", 0.0))
    noise_std = float(profile.get("noise_std_m", 0.015))
    anchors: list[dict[str, Any]] = []
    stations: list[dict[str, Any]] = []
    bboxes_2d: list[dict[str, Any]] = []

    for idx, feat in enumerate(features):
        mapped = _map_label_to_anchor(feat["label"], feat["z_max"])
        if feat["label"] not in ("ceiling_wall",):
            stations.append(
                {
                    "id": feat["id"],
                    "label": feat["label"],
                    "archetype": feat.get("archetype", "box_solid"),
                    "center": [round(float(feat["x"]), 3), round(float(-feat["y"]), 3)],
                    "x": round(float(feat["x"]), 3),
                    "y": round(float(feat["y"]), 3),
                    "size": [
                        round(float(feat["size_x"]), 3),
                        round(float(feat["size_y"]), 3),
                        round(max(0.10, float(feat["z_max"]) - float(feat["z_min"])), 3),
                    ],
                    "z_min": round(float(feat["z_min"]), 3),
                    "z_max": round(float(feat["z_max"]), 3),
                    "has_under_clearance": feat["z_min"] > 0.10 or feat["label"] in ("desk", "door_frame", "couch"),
                    "source_model": model_name,
                }
            )
        if mapped is not None:
            sem_cls, target_m, base_conf, sigma_m = mapped
            true_h = float(feat["z_min"]) if "door" in sem_cls and feat["z_min"] > 1.5 else float(feat["z_max"])
            obs_raw = (true_h + rng.gauss(0.0, noise_std * 0.5) - sim_shift) / safe_scale
            u0 = round(0.10 + ((idx * 0.17) % 0.65), 3)
            v0 = round(0.15 + ((idx * 0.13) % 0.45), 3)
            bbox = [u0, v0, round(min(0.98, u0 + 0.18), 3), round(min(0.98, v0 + 0.30), 3)]
            conf = round(max(0.30, min(0.98, base_conf + conf_bias)), 3)
            anchors.append(
                {
                    "anchor_id": f"{model_name}_sem_{idx + 1}",
                    "cluster_id": feat["id"],
                    "semantic_class": sem_cls,
                    "metric_target_m": round(target_m, 4),
                    "observed_raw_value": round(obs_raw, 4),
                    "measure_kind": "height_above_floor",
                    "axis": "height",
                    "sigma_m": sigma_m,
                    "confidence": conf,
                    "bbox_2d": bbox,
                    "endpoints_2d": [[u0, v0], [u0, bbox[3]]],
                    "world_xy": [round(float(feat["x"]), 3), round(float(feat["y"]), 3)],
                    "source_model": model_name,
                    "is_potential_outlier": False,
                }
            )
            bboxes_2d.append(
                {
                    "label": feat["label"],
                    "semantic_class": sem_cls,
                    "bbox_2d": bbox,
                    "endpoints_2d": [[u0, v0], [u0, bbox[3]]],
                    "confidence": conf,
                    "mask_edge_sharpness": round(0.93 if "sam" in model_name else 0.80, 3),
                }
            )

    if model_name in ("qwen2_5_vl", "florence2_grounding", "ollama_vlm", "sam_segmenter"):
        for sem_cls, target_m, conf, sigma_m, xy in [
            ("light_switch", 1.20, 0.92 + conf_bias, 0.030, [2.95, 2.85]),
            ("wall_outlet", 0.35, 0.89 + conf_bias, 0.035, [0.45, 5.20]),
        ]:
            obs_raw = (target_m + rng.gauss(0.0, 0.01) - sim_shift) / safe_scale
            anchors.append(
                {
                    "anchor_id": f"{model_name}_{sem_cls}_1",
                    "cluster_id": f"wall_{sem_cls}",
                    "semantic_class": sem_cls,
                    "metric_target_m": target_m,
                    "observed_raw_value": round(obs_raw, 4),
                    "measure_kind": "height_above_floor",
                    "axis": "height",
                    "sigma_m": sigma_m,
                    "confidence": round(max(0.4, min(0.97, conf)), 3),
                    "bbox_2d": [0.72, 0.42, 0.76, 0.50],
                    "endpoints_2d": [[0.74, 0.42], [0.74, 0.50]],
                    "world_xy": xy,
                    "source_model": model_name,
                    "is_potential_outlier": False,
                }
            )

    if include_outliers and model_name in ("qwen2_5_vl", "florence2_grounding", "ollama_vlm"):
        outlier_raw = (2.35 - sim_shift) / safe_scale
        anchors.append(
            {
                "anchor_id": f"{model_name}_outlier_custom_unit",
                "cluster_id": "obj_custom_shelf",
                "semantic_class": "bookshelf_tall",
                "metric_target_m": 1.80,
                "observed_raw_value": round(outlier_raw, 4),
                "measure_kind": "height_above_floor",
                "axis": "height",
                "sigma_m": 0.12,
                "confidence": 0.42,
                "bbox_2d": [0.05, 0.08, 0.22, 0.92],
                "world_xy": [2.65, 1.38],
                "source_model": model_name,
                "is_potential_outlier": True,
                "outlier_reason": "Custom tall shelving unit exceeds canonical 1.80m prior.",
            }
        )

    out: dict[str, Any] = {
        "anchors": anchors,
        "stations": stations,
        "bboxes_2d": bboxes_2d,
    }
    if "sam" in model_name:
        out["edge_bleed_flags"] = [
            {
                "label": st["label"],
                "under_clearance_detected": bool(st.get("has_under_clearance")),
                "recommended_edge_erosion_px": 2,
            }
            for st in stations
        ]
    return out


def _run_http_adapter(
    model_name: str,
    payload: dict[str, Any],
    backend_config: dict[str, Any],
) -> dict[str, Any]:
    """Execute an open model over HTTP JSON (Ollama, vLLM, FastAPI local server)."""
    spec = MODEL_REGISTRY[model_name]
    endpoint = str(backend_config.get("endpoint") or spec["default_endpoint"])
    timeout_s = float(backend_config.get("timeout_s", 30.0))
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    extra_headers = backend_config.get("headers")
    if isinstance(extra_headers, dict):
        for k, v in extra_headers.items():
            headers[str(k)] = str(v)

    req_body: dict[str, Any] = {
        "model": backend_config.get("model_id", model_name),
        "input": payload,
    }
    if "request_body_override" in backend_config and isinstance(backend_config["request_body_override"], dict):
        req_body = dict(backend_config["request_body_override"])

    data = json.dumps(req_body).encode("utf-8")
    req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_bytes = resp.read()
            status_code = getattr(resp, "status", 200)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"HTTP backend error for {model_name} at {endpoint}: {exc}") from exc

    parsed = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        parsed = {"raw_response": parsed}
    parsed.setdefault("_http_status", status_code)
    parsed.setdefault("_endpoint", endpoint)
    return parsed


def _run_cli_adapter(
    model_name: str,
    payload: dict[str, Any],
    backend_config: dict[str, Any],
) -> dict[str, Any]:
    """Execute an open model via local subprocess CLI command template."""
    cmd_template = backend_config.get("command")
    if not cmd_template:
        raise ValueError(f"CLI backend for '{model_name}' requires backend_config['command'].")

    timeout_s = float(backend_config.get("timeout_s", 60.0))
    with tempfile.TemporaryDirectory(prefix=f"doom_cli_{model_name}_") as tmp:
        in_path = Path(tmp) / "input.json"
        out_path = Path(tmp) / "output.json"
        in_path.write_text(json.dumps(payload), encoding="utf-8")

        subst = {
            "model": model_name,
            "input_json": str(in_path),
            "output_json": str(out_path),
        }
        def _sub_tokens(text: str) -> str:
            out_s = str(text)
            for k, v in subst.items():
                out_s = out_s.replace("{" + k + "}", v)
            return out_s

        if isinstance(cmd_template, list):
            cmd = [_sub_tokens(part) for part in cmd_template]
            shell = False
        else:
            cmd = _sub_tokens(str(cmd_template))
            shell = True

        proc = subprocess.run(
            cmd,
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            shell=shell,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"CLI backend failed for '{model_name}' (rc={proc.returncode}): {proc.stderr.strip()}"
            )

        if out_path.exists():
            parsed = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            stdout = proc.stdout.strip()
            parsed = json.loads(stdout) if stdout else {}
        if not isinstance(parsed, dict):
            parsed = {"raw_response": parsed}
        return parsed


def _run_artifact_json_adapter(
    model_name: str,
    payload: dict[str, Any],
    backend_config: dict[str, Any],
) -> dict[str, Any]:
    """Ingest a precomputed offline GPU (e.g. GTX 1660) JSON artifact dump."""
    artifacts_map = backend_config.get("artifacts")
    artifact_path = None
    if isinstance(artifacts_map, dict) and model_name in artifacts_map:
        artifact_path = artifacts_map[model_name]
    elif backend_config.get("artifact_path"):
        artifact_path = backend_config["artifact_path"]
    elif payload.get("artifact_path"):
        artifact_path = payload["artifact_path"]

    if not artifact_path:
        raise ValueError(
            f"artifact_json backend for '{model_name}' requires 'artifact_path' or 'artifacts[{model_name}]'."
        )

    p = Path(artifact_path)
    if not p.exists():
        raise FileNotFoundError(f"Artifact JSON not found for '{model_name}': {p}")

    parsed = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        parsed = {"predicted_points": parsed}

    if "points" in parsed and "predicted_points" not in parsed:
        parsed["predicted_points"] = parsed["points"]
    if "predicted_points" in parsed and "depth_stats" not in parsed:
        pts = parsed["predicted_points"]
        zs = [float(pt[2]) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
        parsed["depth_stats"] = {
            "point_count": len(zs),
            "min_z_raw": round(min(zs), 4) if zs else 0.0,
            "max_z_raw": round(max(zs), 4) if zs else 0.0,
            "floor_planarity_error_m": float(parsed.get("floor_planarity_error_m", 0.02)),
            "flying_pixel_ratio": float(parsed.get("flying_pixel_ratio", 0.015)),
            "estimated_tilt_deg": float(parsed.get("estimated_tilt_deg", 0.5)),
        }
    parsed["_artifact_path"] = str(p)
    return parsed


def _resolve_model_backend_config(
    model_name: str,
    backend_config: dict[str, Any] | None,
) -> dict[str, Any]:
    cfg = dict(backend_config or {})
    per_model = cfg.get("models")
    if isinstance(per_model, dict) and isinstance(per_model.get(model_name), dict):
        merged = {k: v for k, v in cfg.items() if k != "models"}
        merged.update(per_model[model_name])
        return merged
    return cfg


def call_open_model(
    model_name: str,
    payload: dict[str, Any],
    backend_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Invoke a registered open-source model through http, cli, artifact_json, or heuristic_sim.

    Enforces the commercial-license serving guard: if `live_serving=True` (in `backend_config`
    or `payload`), non-commercial weights (e.g. `spatiallm_qwen`) are strictly refused.
    """
    canonical = _canonical_model_name(model_name)
    if canonical not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown model '{model_name}'. Registered models: {valid}")

    spec = MODEL_REGISTRY[canonical]
    cfg = _resolve_model_backend_config(canonical, backend_config)
    live_serving = bool(cfg.get("live_serving", payload.get("live_serving", False)))
    if live_serving and not spec["commercial_ok"]:
        raise PermissionError(
            f"Refused to invoke non-commercial model '{canonical}' (role={spec['role']}, "
            f"license='{spec['license']}') with live_serving=True. Use a commercial_ok model "
            "(e.g. 'map_anything', 'qwen_qlora_director', 'sam_segmenter')."
        )

    backend = str(cfg.get("backend", "heuristic_sim")).lower().strip()
    t0 = time.perf_counter()
    if backend == "heuristic_sim":
        output = _run_heuristic_sim_adapter(canonical, payload, cfg)
    elif backend == "http":
        output = _run_http_adapter(canonical, payload, cfg)
    elif backend == "cli":
        output = _run_cli_adapter(canonical, payload, cfg)
    elif backend == "artifact_json":
        output = _run_artifact_json_adapter(canonical, payload, cfg)
    else:
        raise ValueError(
            f"Unsupported backend '{backend}' for model '{canonical}'. "
            "Expected one of: heuristic_sim, http, cli, artifact_json."
        )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "ok": True,
        "model": canonical,
        "requested_name": model_name,
        "display_name": spec["display_name"],
        "category": spec["category"],
        "role": spec["role"],
        "license": spec["license"],
        "commercial_ok": spec["commercial_ok"],
        "output_type": spec["output_type"],
        "metric_calibrated": spec["metric_calibrated"],
        "backend": backend,
        "latency_ms": latency_ms,
        "output": output,
    }


def _estimate_model_scale_shift_from_anchors(anchors: list[dict[str, Any]]) -> tuple[float, float]:
    """Estimate (scale, shift) for a model purely from its anchor observations (no GT leakage)."""
    pairs: list[tuple[float, float]] = []
    for a in anchors:
        if a.get("is_potential_outlier"):
            continue
        raw = a.get("observed_raw_value")
        tgt = a.get("metric_target_m")
        if raw is None or tgt is None:
            continue
        raw_f, tgt_f = float(raw), float(tgt)
        if abs(raw_f) > 1e-4 and tgt_f > 0.05:
            pairs.append((raw_f, tgt_f))
    if not pairs:
        return 1.0, 0.0
    if len(pairs) == 1:
        return pairs[0][1] / pairs[0][0], 0.0

    n = float(len(pairs))
    sx = sum(x for x, _ in pairs)
    sy = sum(y for _, y in pairs)
    sxx = sum(x * x for x, _ in pairs)
    sxy = sum(x * y for x, y in pairs)
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-8:
        ratios = [y / x for x, y in pairs if abs(x) > 1e-4]
        return (sum(ratios) / len(ratios) if ratios else 1.0), 0.0
    scale = (n * sxy - sx * sy) / denom
    shift = (sy - scale * sx) / n
    return scale, shift


def _compute_inter_model_depth_agreement(depth_results: list[dict[str, Any]]) -> float:
    """Measure normalized relative height-distribution agreement across depth/3D models in [0, 1]."""
    if len(depth_results) < 2:
        return 1.0

    normalized_profiles: list[list[float]] = []
    for res in depth_results:
        pts = res["output"].get("predicted_points") or []
        zs = sorted(float(p[2]) for p in pts if isinstance(p, (list, tuple)) and len(p) >= 3)
        if len(zs) < 4:
            continue
        z_min, z_max = zs[0], zs[-1]
        span = max(1e-4, z_max - z_min)
        qs = [
            (zs[min(len(zs) - 1, int(q * (len(zs) - 1)))] - z_min) / span
            for q in (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
        ]
        normalized_profiles.append(qs)

    if len(normalized_profiles) < 2:
        return 1.0

    diffs: list[float] = []
    for i in range(len(normalized_profiles)):
        for j in range(i + 1, len(normalized_profiles)):
            p_i = normalized_profiles[i]
            p_j = normalized_profiles[j]
            mad = sum(abs(a - b) for a, b in zip(p_i, p_j)) / len(p_i)
            diffs.append(mad)

    mean_mad = sum(diffs) / len(diffs)
    return round(max(0.0, min(1.0, 1.0 - 2.0 * mean_mad)), 4)


def inspect_open_model_outputs(
    inputs: dict[str, Any],
    models: list[str] | None = None,
    backend_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run & inspect multiple open vision/3D models and produce an actionable arbitration report."""
    live_serving = bool((backend_config or {}).get("live_serving", inputs.get("live_serving", False)))
    if models:
        selected_models = list(models)
    elif live_serving:
        selected_models = ["depth_anything_v2", "map_anything", "qwen2_5_vl", "sam_segmenter"]
    else:
        selected_models = ["depth_anything_v2", "unidepth_v2", "moge", "map_anything", "qwen2_5_vl", "sam2_segmenter"]

    model_results: dict[str, dict[str, Any]] = {}
    depth_results: list[dict[str, Any]] = []
    vlm_results: list[dict[str, Any]] = []

    for m in selected_models:
        res = call_open_model(m, inputs, backend_config=backend_config)
        model_results[res["model"]] = res
        if res["category"] in ("depth", "depth_3d", "sfm_3d"):
            depth_results.append(res)
        else:
            vlm_results.append(res)

    planarity_errors: dict[str, float] = {}
    speckle_ratios: dict[str, float] = {}
    estimated_scales: dict[str, float] = {}
    estimated_shifts: dict[str, float] = {}
    model_quality_scores: dict[str, float] = {}

    for res in depth_results:
        m = res["model"]
        out = res["output"]
        ds = out.get("depth_stats") or {}
        plan_err = float(ds.get("floor_planarity_error_m", 0.025))
        speckle = float(ds.get("flying_pixel_ratio", 0.02))
        planarity_errors[m] = round(plan_err, 4)
        speckle_ratios[m] = round(speckle, 4)
        sc, sh = _estimate_model_scale_shift_from_anchors(out.get("anchors") or [])
        estimated_scales[m] = round(sc, 4)
        estimated_shifts[m] = round(sh, 4)
        q_score = (
            1.0
            - min(0.5, plan_err * 8.0)
            - min(0.35, speckle * 6.0)
            - min(0.15, abs(sh) * 0.4)
        )
        model_quality_scores[m] = round(max(0.0, min(1.0, q_score)), 4)

    inter_model_agreement = _compute_inter_model_depth_agreement(depth_results)
    mean_planarity = (
        round(sum(planarity_errors.values()) / len(planarity_errors), 4)
        if planarity_errors
        else 0.0
    )
    mean_speckle = (
        round(sum(speckle_ratios.values()) / len(speckle_ratios), 4)
        if speckle_ratios
        else 0.0
    )

    scale_vals = list(estimated_scales.values()) or [1.0]
    shift_vals = list(estimated_shifts.values()) or [0.0]
    min_scale, max_scale = min(scale_vals), max(scale_vals)
    scale_spread_ratio = round((max_scale - min_scale) / max(1e-4, sum(scale_vals) / len(scale_vals)), 4)
    shift_spread_m = round(max(shift_vals) - min(shift_vals), 4)
    max_abs_shift_m = round(max(abs(v) for v in shift_vals), 4)

    recommended_depth_model: str | None = None
    if model_quality_scores:
        recommended_depth_model = max(model_quality_scores.items(), key=lambda kv: kv[1])[0]

    fused_anchors: list[dict[str, Any]] = []
    seen_anchor_keys: set[tuple[str, str]] = set()
    if recommended_depth_model and recommended_depth_model in model_results:
        for anc in model_results[recommended_depth_model]["output"].get("anchors") or []:
            key = (str(anc.get("semantic_class")), str(anc.get("source_model")))
            if key not in seen_anchor_keys:
                seen_anchor_keys.add(key)
                fused_anchors.append(dict(anc))

    for res in vlm_results:
        for anc in res["output"].get("anchors") or []:
            sem = str(anc.get("semantic_class", ""))
            key = (sem, str(anc.get("anchor_id", res["model"])))
            if key not in seen_anchor_keys:
                seen_anchor_keys.add(key)
                fused_anchors.append(dict(anc))

    fused_stations_by_label: dict[str, dict[str, Any]] = {}
    for res in vlm_results:
        for st in res["output"].get("stations") or []:
            lbl = str(st.get("label", "station")).lower()
            if lbl not in fused_stations_by_label:
                fused_stations_by_label[lbl] = dict(st)
    fused_stations = list(fused_stations_by_label.values())

    detected_issues: list[str] = []
    if any(abs(s - 1.0) > 0.06 for s in scale_vals) or scale_spread_ratio > 0.08:
        detected_issues.append("scale_drift_detected")
    if max_abs_shift_m > 0.04 or shift_spread_m > 0.05:
        detected_issues.append("affine_shift_detected")
    if mean_speckle > 0.018:
        detected_issues.append("flying_pixel_edge_bleed_detected")
    if mean_planarity > 0.03:
        detected_issues.append("floor_tilt_or_planarity_drift")
    if any(st.get("has_under_clearance") for st in fused_stations):
        detected_issues.append("under_furniture_or_doorway_overhang_present")
    if any(a.get("is_potential_outlier") for a in fused_anchors):
        detected_issues.append("potential_outlier_anchors_flagged")

    primary_shift = abs(estimated_shifts.get(recommended_depth_model or "", 0.0))
    if recommended_depth_model == "depth_anything_v2" and primary_shift > 0.05:
        recommended_cal_mode = "affine"
    elif primary_shift > 0.04 or max_abs_shift_m > 0.06:
        recommended_cal_mode = "affine"
    else:
        recommended_cal_mode = "scale_only"

    fused_points: list[list[float]] = []
    if recommended_depth_model and recommended_depth_model in model_results:
        fused_points = list(model_results[recommended_depth_model]["output"].get("predicted_points") or [])

    unique_anchor_classes = sorted({str(a.get("semantic_class", "")) for a in fused_anchors if a.get("semantic_class")})

    diagnostics: dict[str, Any] = {
        "models_inspected": list(model_results.keys()),
        "live_serving": live_serving,
        "all_commercial_ok": all(res["commercial_ok"] for res in model_results.values()),
        "depth_model_count": len(depth_results),
        "vlm_model_count": len(vlm_results),
        "inter_model_depth_agreement": inter_model_agreement,
        "floor_planarity_error_m": mean_planarity,
        "per_model_floor_planarity_m": planarity_errors,
        "outlier_speckle_ratio": mean_speckle,
        "per_model_speckle_ratio": speckle_ratios,
        "anchor_count": len(fused_anchors),
        "unique_anchor_classes": unique_anchor_classes,
        "estimated_scales": estimated_scales,
        "estimated_shifts_m": estimated_shifts,
        "estimated_scale_spread": {
            "min": round(min_scale, 4),
            "max": round(max_scale, 4),
            "spread_ratio": scale_spread_ratio,
        },
        "estimated_shift_spread_m": shift_spread_m,
        "model_quality_scores": model_quality_scores,
        "detected_issues": detected_issues,
    }

    arbitration: dict[str, Any] = {
        "recommended_depth_model": recommended_depth_model,
        "recommended_calibration_mode": recommended_cal_mode,
        "recommended_inlier_threshold_m": 0.10 if mean_speckle <= 0.02 else 0.12,
        "needs_edge_bleed_filtering": mean_speckle > 0.015,
        "preserve_headroom_required": any(st.get("has_under_clearance") for st in fused_stations),
        "summary": (
            f"Selected '{recommended_depth_model or 'none'}' as primary 3D source "
            f"(agreement={inter_model_agreement:.2f}, planarity={mean_planarity:.3f}m, "
            f"speckle={mean_speckle:.3f}); use '{recommended_cal_mode}' RANSAC calibration "
            f"across {len(fused_anchors)} anchor observations."
        ),
    }

    compact_model_summaries = {
        m: {
            "category": res["category"],
            "role": res["role"],
            "license": res["license"],
            "commercial_ok": res["commercial_ok"],
            "backend": res["backend"],
            "latency_ms": res["latency_ms"],
            "anchor_count": len(res["output"].get("anchors") or []),
            "station_count": len(res["output"].get("stations") or []),
            "depth_stats": res["output"].get("depth_stats"),
        }
        for m, res in model_results.items()
    }

    return {
        "diagnostics": diagnostics,
        "arbitration": arbitration,
        "fused_anchors": fused_anchors,
        "fused_stations": fused_stations,
        "fused_points": fused_points,
        "model_summaries": compact_model_summaries,
        "model_results": model_results,
    }


__all__ = [
    "MODEL_ALIASES",
    "MODEL_REGISTRY",
    "call_open_model",
    "inspect_open_model_outputs",
]
