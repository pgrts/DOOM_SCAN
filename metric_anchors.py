"""Metric anchor priors, MAGE-style accidental rulers & robust RANSAC/MAP depth calibration.

Pure Python standard library (zero mandatory pip dependencies) so it runs
identically in host Python 3.10-3.14 and inside Blender 5.2 LTS / 4.x.

Purpose:
  Open-source monocular depth & 3D reconstruction models (Depth Anything V2,
  UniDepth, MoGe, MASt3R, VGGT) often suffer from unknown scale or affine shift
  drift. This module provides:
    1. Canonical indoor metric priors & variance-ranked "accidental rulers"
       (outlet switch plates, interior doorframes, soda cans, US letter paper,
       counters, chairs, desks, ceilings, ARCore trails).
    2. Automatic geometric anchor detection from scans or 3D point clouds.
    3. Deterministic RANSAC + Huber-IRLS calibration (`affine`, `scale_only`,
       `disparity_affine`) resistant to outlier anchors.
    4. Inverse-variance MAP scale fusion (`solve_map_scale`) with posterior
       uncertainty and Next-Best-View scale-lock cues.
    5. 2-Point Doorframe Persistent Origin Alignment (`align_scan_to_doorframe`)
       for Manhattan-locked session-to-session AR persistence.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Sequence

from doom_core import (
    CELL_MEASURED_OOB,
    CELL_WALKABLE,
    BlockoutParams,
    DepthSample,
    NormalizedScan,
    normalize_scan,
    solve_heightmap,
)


ANCHOR_PRIORS: dict[str, dict[str, Any]] = {
    # Ranked MAGE-style "accidental rulers" (exact -> very_tight -> tight -> moderate -> loose)
    "us_letter_paper": {
        "length": 0.2794,
        "width": 0.2159,
        "height": 0.2794,
        "metric_target_m": 0.2794,
        "measure_kind": "span_size",
        "sigma_m": 0.001,
        "rank": "exact",
        "min_m": 0.277,
        "max_m": 0.282,
        "tolerance_m": 0.005,
        "confidence_weight": 0.99,
        "description": "US Letter paper sheet (8.5 in x 11 in = 0.2159m x 0.2794m).",
    },
    "soda_can": {
        "height": 0.122,
        "diameter": 0.066,
        "width": 0.066,
        "metric_target_m": 0.122,
        "measure_kind": "span_size",
        "sigma_m": 0.0015,
        "rank": "exact",
        "min_m": 0.119,
        "max_m": 0.125,
        "tolerance_m": 0.005,
        "confidence_weight": 0.98,
        "description": "Standard 12oz beverage can (12.2cm tall x 6.6cm diameter) for tabletop scale lock.",
    },
    "outlet_switch_plate": {
        "width": 0.070,
        "height": 0.114,
        "metric_target_m": 0.114,
        "measure_kind": "span_size",
        "sigma_m": 0.003,
        "rank": "very_tight",
        "min_m": 0.108,
        "max_m": 0.120,
        "tolerance_m": 0.008,
        "confidence_weight": 0.96,
        "description": "US single-gang wall outlet / light-switch faceplate (11.4cm x 7.0cm).",
    },
    "interior_doorframe": {
        "height": 2.032,
        "width": 0.813,
        "metric_target_m": 2.032,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.020,
        "rank": "tight",
        "min_m": 1.98,
        "max_m": 2.13,
        "tolerance_m": 0.06,
        "confidence_weight": 0.95,
        "description": "Standard interior doorframe (80 in tall x 32 in wide); global room scale + origin.",
    },
    "door_standard": {
        "height": 2.03,
        "width": 0.81,
        "metric_target_m": 2.03,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.020,
        "rank": "tight",
        "min_m": 1.95,
        "max_m": 2.13,
        "tolerance_m": 0.08,
        "confidence_weight": 0.95,
        "description": "Standard interior residential doorway (80 in x 32 in).",
    },
    "kitchen_counter": {
        "height": 0.914,
        "metric_target_m": 0.914,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.030,
        "rank": "moderate",
        "min_m": 0.88,
        "max_m": 0.95,
        "tolerance_m": 0.04,
        "confidence_weight": 0.92,
        "description": "Standard kitchen countertop height (36 in Z-axis sanity check).",
    },
    "doorknob": {
        "height": 0.914,
        "center_z": 0.914,
        "metric_target_m": 0.914,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.030,
        "rank": "moderate",
        "min_m": 0.86,
        "max_m": 0.97,
        "tolerance_m": 0.05,
        "confidence_weight": 0.90,
        "description": "Standard residential doorknob/handle height (36 in Z-axis sanity check).",
    },
    "counter_kitchen": {
        "height": 0.91,
        "metric_target_m": 0.91,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.030,
        "rank": "moderate",
        "min_m": 0.88,
        "max_m": 0.94,
        "tolerance_m": 0.04,
        "confidence_weight": 0.92,
        "description": "Standard kitchen countertop height (36 in).",
    },
    "dining_table": {
        "height": 0.75,
        "metric_target_m": 0.75,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.030,
        "rank": "moderate",
        "min_m": 0.72,
        "max_m": 0.78,
        "tolerance_m": 0.05,
        "confidence_weight": 0.88,
        "description": "Standard dining table top surface height above floor.",
    },
    "light_switch": {
        "center_z": 1.20,
        "height": 1.20,
        "metric_target_m": 1.20,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.040,
        "rank": "moderate",
        "min_m": 1.12,
        "max_m": 1.28,
        "tolerance_m": 0.06,
        "confidence_weight": 0.90,
        "description": "Standard wall light switch center height (~48 in).",
    },
    "wall_outlet": {
        "center_z": 0.35,
        "height": 0.35,
        "metric_target_m": 0.35,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.040,
        "rank": "moderate",
        "min_m": 0.30,
        "max_m": 0.45,
        "tolerance_m": 0.06,
        "confidence_weight": 0.88,
        "description": "Standard wall electrical receptacle center height (~14 in).",
    },
    "chair_seat": {
        "height": 0.450,
        "metric_target_m": 0.450,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.035,
        "rank": "loose",
        "min_m": 0.43,
        "max_m": 0.48,
        "tolerance_m": 0.05,
        "confidence_weight": 0.82,
        "description": "Standard dining/office chair seat height (0.43-0.48m rough prior).",
    },
    "desk_top": {
        "height": 0.735,
        "metric_target_m": 0.735,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.035,
        "rank": "loose",
        "min_m": 0.71,
        "max_m": 0.76,
        "tolerance_m": 0.05,
        "confidence_weight": 0.90,
        "description": "Standard work desk top surface height (0.71-0.76m rough prior).",
    },
    "couch_seat": {
        "height": 0.43,
        "back_height": 0.85,
        "metric_target_m": 0.43,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.040,
        "rank": "loose",
        "min_m": 0.39,
        "max_m": 0.48,
        "tolerance_m": 0.06,
        "confidence_weight": 0.80,
        "description": "Standard sofa/couch seat height (with ~0.85m backrest).",
    },
    "bed_mattress": {
        "height": 0.58,
        "metric_target_m": 0.58,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.055,
        "rank": "loose",
        "min_m": 0.50,
        "max_m": 0.68,
        "tolerance_m": 0.08,
        "confidence_weight": 0.78,
        "description": "Standard bed mattress top surface height above floor.",
    },
    "ceiling_standard": {
        "height": 2.44,
        "metric_target_m": 2.44,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.090,
        "rank": "loose",
        "min_m": 2.35,
        "max_m": 2.75,
        "tolerance_m": 0.15,
        "confidence_weight": 0.80,
        "description": "Standard residential ceiling height (8 ft).",
    },
    "bookshelf_tall": {
        "height": 1.80,
        "metric_target_m": 1.80,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.110,
        "rank": "loose",
        "min_m": 1.65,
        "max_m": 2.05,
        "tolerance_m": 0.12,
        "confidence_weight": 0.72,
        "description": "Standard tall residential bookcase/bookshelf height.",
    },
    "camera_eye_arcore": {
        "height": 1.60,
        "metric_target_m": 1.60,
        "measure_kind": "height_above_floor",
        "sigma_m": 0.180,
        "rank": "loose",
        "min_m": 1.20,
        "max_m": 1.80,
        "tolerance_m": 0.25,
        "confidence_weight": 0.55,
        "description": "Typical handheld/eye-level ARCore phone height above floor.",
    },
}

_VALID_CALIBRATION_MODES = ("affine", "scale_only", "disparity_affine")

# Ensure every prior entry exposes `expected_m` alongside `metric_target_m` & `sigma_m`
for _prior_entry in ANCHOR_PRIORS.values():
    _prior_entry.setdefault("expected_m", _prior_entry["metric_target_m"])

# Alias matching MAGE accidental-ruler naming conventions
INDOOR_RULER_PRIORS: dict[str, dict[str, Any]] = ANCHOR_PRIORS


@dataclass(frozen=True)
class MetricAnchorObservation:
    """Single observed indoor metric anchor pairing a raw measurement with a metric prior."""

    anchor_id: str
    semantic_class: str
    metric_target_m: float
    observed_raw_value: float
    measure_kind: str = "height_above_floor"
    confidence: float = 0.8
    bbox_2d: tuple[float, float, float, float] | None = None
    world_xy: tuple[float, float] | None = None
    source_model: str = "vlm"
    sigma_m: float = 0.05
    cluster_id: str = ""
    axis: str = "height"

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "semantic_class": self.semantic_class,
            "metric_target_m": float(self.metric_target_m),
            "observed_raw_value": float(self.observed_raw_value),
            "measure_kind": self.measure_kind,
            "confidence": float(self.confidence),
            "bbox_2d": list(self.bbox_2d) if self.bbox_2d is not None else None,
            "world_xy": list(self.world_xy) if self.world_xy is not None else None,
            "source_model": self.source_model,
            "sigma_m": float(self.sigma_m),
            "cluster_id": self.cluster_id,
            "axis": self.axis,
        }


@dataclass(frozen=True)
class DepthCalibrationResult:
    """Solved robust depth calibration mapping raw model outputs to metric meters."""

    scale: float
    shift: float
    mode: str
    inlier_count: int
    total_anchors: int
    inlier_ids: list[str]
    rmse_m: float
    max_abs_error_m: float
    confidence_score: float
    anchors_used: list[dict[str, Any]]
    scale_uncertainty: float = 0.0
    needs_ruler_nbv: bool = False
    nbv_cue: str = ""

    def apply_to_value(self, raw: float) -> float:
        r = float(raw)
        if self.mode == "scale_only":
            return self.scale * r
        if self.mode == "disparity_affine":
            denom = self.scale * r + self.shift
            if denom <= 1e-6:
                denom = 1e-6
            return 1.0 / denom
        return self.scale * r + self.shift

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": float(self.scale),
            "shift": float(self.shift),
            "mode": self.mode,
            "inlier_count": int(self.inlier_count),
            "total_anchors": int(self.total_anchors),
            "inlier_ids": list(self.inlier_ids),
            "rmse_m": round(float(self.rmse_m), 6),
            "max_abs_error_m": round(float(self.max_abs_error_m), 6),
            "confidence_score": round(float(self.confidence_score), 4),
            "anchors_used": list(self.anchors_used),
            "scale_uncertainty": round(float(self.scale_uncertainty), 6),
            "needs_ruler_nbv": bool(self.needs_ruler_nbv),
            "nbv_cue": self.nbv_cue,
        }


def _resolve_prior_dimension(
    prior: dict[str, Any] | None, axis: str
) -> float | None:
    if not prior:
        return None
    ax = axis.strip().lower()
    if ax in prior and isinstance(prior[ax], (int, float)):
        return float(prior[ax])
    if ax in ("z", "height", "height_above_floor"):
        for key in ("height", "center_z", "metric_target_m"):
            if key in prior:
                return float(prior[key])
    if ax in ("x", "y", "width", "span"):
        for key in ("width", "diameter", "length", "metric_target_m"):
            if key in prior:
                return float(prior[key])
    if ax in ("length", "depth"):
        for key in ("length", "width", "metric_target_m"):
            if key in prior:
                return float(prior[key])
    if ax == "diameter":
        for key in ("diameter", "width", "metric_target_m"):
            if key in prior:
                return float(prior[key])
    return float(prior.get("metric_target_m", 0.0)) or None


def register_accidental_ruler(
    cluster_id: str,
    semantic_class: str | None = None,
    axis: str = "height",
    observed_raw: float | None = None,
    expected_m: float | None = None,
    sigma_m: float | None = None,
    *,
    ruler_class: str | None = None,
    observed_raw_m: float | None = None,
    endpoints_2d: Sequence[Sequence[float]] | None = None,
) -> MetricAnchorObservation:
    """Create a variance-ranked MAGE-style accidental-ruler observation.

    Automatically resolves canonical dimensions and ``sigma_m`` from
    ``ANCHOR_PRIORS`` / ``INDOOR_RULER_PRIORS`` when ``expected_m`` or
    ``sigma_m`` are omitted. Supports both ``semantic_class`` / ``observed_raw``
    and ``ruler_class`` / ``observed_raw_m`` / ``endpoints_2d`` keyword aliases.
    """
    sem = str(semantic_class or ruler_class or "custom_ruler").strip()
    ax = str(axis or "height").strip().lower()
    prior = ANCHOR_PRIORS.get(sem)

    raw_val = observed_raw if observed_raw is not None else observed_raw_m
    if raw_val is None:
        raise ValueError("Must provide observed_raw (or observed_raw_m).")

    if expected_m is None:
        resolved_expected = _resolve_prior_dimension(prior, ax)
        if resolved_expected is None or resolved_expected <= 0.0:
            raise ValueError(
                f"Cannot infer expected_m for semantic_class={sem!r}, axis={ax!r}; "
                "provide expected_m explicitly or use a known ANCHOR_PRIORS key."
            )
    else:
        resolved_expected = float(expected_m)

    if sigma_m is None:
        resolved_sigma = float(prior["sigma_m"]) if prior and "sigma_m" in prior else 0.05
    else:
        resolved_sigma = float(sigma_m)
    resolved_sigma = max(1e-4, resolved_sigma)

    measure_kind = (
        "span_size"
        if ax in ("width", "length", "depth", "diameter", "span", "span_3d", "x", "y")
        else "height_above_floor"
    )
    if prior and "confidence_weight" in prior:
        conf = float(prior["confidence_weight"])
    else:
        conf = max(0.25, min(0.99, 1.0 / (1.0 + 5.0 * resolved_sigma)))

    bbox: tuple[float, float, float, float] | None = None
    if endpoints_2d is not None and len(endpoints_2d) >= 2:
        p0, p1 = endpoints_2d[0], endpoints_2d[1]
        if len(p0) >= 2 and len(p1) >= 2:
            bbox = (
                float(min(p0[0], p1[0])),
                float(min(p0[1], p1[1])),
                float(max(p0[0], p1[0])),
                float(max(p0[1], p1[1])),
            )

    cid = str(cluster_id or "scene").strip()
    return MetricAnchorObservation(
        anchor_id=f"ruler_{cid}_{sem}_{ax}",
        semantic_class=sem,
        metric_target_m=resolved_expected,
        observed_raw_value=float(raw_val),
        measure_kind=measure_kind,
        confidence=round(conf, 4),
        bbox_2d=bbox,
        source_model="accidental_ruler",
        sigma_m=resolved_sigma,
        cluster_id=cid,
        axis=ax,
    )


def _coerce_observation(
    item: MetricAnchorObservation | dict[str, Any], index: int
) -> MetricAnchorObservation:
    if isinstance(item, MetricAnchorObservation):
        return item
    if not isinstance(item, dict):
        raise TypeError(f"Expected MetricAnchorObservation or dict, got {type(item).__name__}")

    sem = str(item.get("semantic_class", "unknown"))
    axis = str(item.get("axis", "height"))
    prior = ANCHOR_PRIORS.get(sem)
    default_target = _resolve_prior_dimension(prior, axis) or 0.0
    target = float(item.get("metric_target_m", item.get("expected_m", default_target)))
    raw_key = "observed_raw_value" if "observed_raw_value" in item else "observed_raw"
    raw_val = float(item[raw_key])
    measure_kind = str(
        item.get("measure_kind", prior["measure_kind"] if prior else "height_above_floor")
    )
    conf = float(item.get("confidence", prior["confidence_weight"] if prior else 0.8))
    sigma = float(item.get("sigma_m", prior["sigma_m"] if prior and "sigma_m" in prior else 0.05))
    bbox_raw = item.get("bbox_2d")
    bbox: tuple[float, float, float, float] | None = None
    if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) >= 4:
        bbox = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))
    xy_raw = item.get("world_xy")
    xy: tuple[float, float] | None = None
    if isinstance(xy_raw, (list, tuple)) and len(xy_raw) >= 2:
        xy = (float(xy_raw[0]), float(xy_raw[1]))
    return MetricAnchorObservation(
        anchor_id=str(item.get("anchor_id", f"anchor_{index + 1}")),
        semantic_class=sem,
        metric_target_m=target,
        observed_raw_value=raw_val,
        measure_kind=measure_kind,
        confidence=max(0.01, min(1.0, conf)),
        bbox_2d=bbox,
        world_xy=xy,
        source_model=str(item.get("source_model", "vlm")),
        sigma_m=max(1e-4, sigma),
        cluster_id=str(item.get("cluster_id", "")),
        axis=axis,
    )


def solve_map_scale(
    rulers: Sequence[MetricAnchorObservation | dict[str, Any]],
    prior_scale: float = 1.0,
    prior_sigma: float = 0.25,
) -> DepthCalibrationResult:
    """Maximum-a-Posteriori (inverse-variance ``1 / sigma_m^2`` + Huber clipping) scale fusion.

    Fuses multiple MAGE-style accidental rulers of differing variance ranks
    (e.g., exact 1.5mm soda cans, 3mm outlet plates, 20mm doorframes, 35mm
    chairs) with a Gaussian prior ``N(prior_scale, prior_sigma^2)`` while
    robustly down-weighting or rejecting inconsistent outlier rulers.

    Returns a ``DepthCalibrationResult`` populated with ``scale_uncertainty``,
    ``needs_ruler_nbv``, and actionable ``nbv_cue``.
    """
    p_scale = float(prior_scale) if math.isfinite(prior_scale) and prior_scale > 0 else 1.0
    p_sigma = max(1e-4, float(prior_sigma))
    prior_prec = 1.0 / (p_sigma * p_sigma)

    total = len(rulers)
    coerced = [_coerce_observation(r, idx) for idx, r in enumerate(rulers)]
    valid = [
        o
        for o in coerced
        if math.isfinite(o.metric_target_m)
        and math.isfinite(o.observed_raw_value)
        and math.isfinite(o.sigma_m)
        and o.metric_target_m > 1e-6
        and o.observed_raw_value > 1e-6
    ]

    default_nbv_cue = "Sweep past a doorframe or light switch to lock scale"
    if not valid:
        return DepthCalibrationResult(
            scale=p_scale,
            shift=0.0,
            mode="scale_only",
            inlier_count=0,
            total_anchors=total,
            inlier_ids=[],
            rmse_m=0.0,
            max_abs_error_m=0.0,
            confidence_score=0.0,
            anchors_used=[],
            scale_uncertainty=p_sigma,
            needs_ruler_nbv=True,
            nbv_cue=default_nbv_cue,
        )

    # Robust consensus initialization: evaluate each ruler's implied scale under clipped MAP loss
    huber_z = 2.5
    outlier_z = 4.0
    cand_scales = [o.metric_target_m / o.observed_raw_value for o in valid] + [p_scale]

    def clipped_map_objective(s: float) -> float:
        loss = 0.5 * prior_prec * ((s - p_scale) ** 2)
        for o in valid:
            sig = max(1e-4, o.sigma_m)
            z = abs(s * o.observed_raw_value - o.metric_target_m) / sig
            if z <= huber_z:
                loss += 0.5 * z * z
            elif z <= outlier_z:
                loss += huber_z * (z - 0.5 * huber_z)
            else:
                loss += huber_z * (outlier_z - 0.5 * huber_z)
        return loss

    scale = min(cand_scales, key=clipped_map_objective)

    # Huber-clipped inverse-variance IRLS MAP solver
    for _ in range(25):
        num = prior_prec * p_scale
        den = prior_prec
        for o in valid:
            sig = max(1e-4, o.sigma_m)
            err = abs(scale * o.observed_raw_value - o.metric_target_m)
            z = err / sig
            if z > outlier_z:
                h_w = 0.0
            elif z > huber_z:
                h_w = huber_z / z
            else:
                h_w = 1.0
            inv_var = h_w / (sig * sig)
            num += inv_var * o.observed_raw_value * o.metric_target_m
            den += inv_var * o.observed_raw_value * o.observed_raw_value
        if den <= 1e-12:
            break
        new_scale = num / den
        if abs(new_scale - scale) < 1e-10:
            scale = new_scale
            break
        scale = new_scale

    # Compute posterior uncertainty from prior + inlier Fisher information
    post_prec = prior_prec
    inlier_ids: list[str] = []
    inlier_errors: list[float] = []
    anchors_used: list[dict[str, Any]] = []

    for o in coerced:
        sig = max(1e-4, o.sigma_m)
        pred = scale * o.observed_raw_value
        err = abs(pred - o.metric_target_m)
        z = err / sig
        is_inlier = (
            math.isfinite(err)
            and o.observed_raw_value > 1e-6
            and o.metric_target_m > 1e-6
            and z <= outlier_z
        )
        if is_inlier:
            h_w = 1.0 if z <= huber_z else (huber_z / z)
            post_prec += (h_w / (sig * sig)) * (o.observed_raw_value ** 2)
            inlier_ids.append(o.anchor_id)
            inlier_errors.append(err)
        entry = o.to_dict()
        entry["predicted_m"] = round(pred, 6)
        entry["abs_error_m"] = round(err, 6)
        entry["z_score"] = round(z, 3)
        entry["is_inlier"] = is_inlier
        anchors_used.append(entry)

    scale_uncertainty = 1.0 / math.sqrt(max(1e-12, post_prec))
    inlier_count = len(inlier_ids)
    rmse_m = (
        math.sqrt(sum(e * e for e in inlier_errors) / inlier_count)
        if inlier_count > 0
        else 0.0
    )
    max_abs_err = max(inlier_errors) if inlier_errors else 0.0

    # Lock scale once posterior std <= 4% and at least 1 inlier ruler contributed
    needs_nbv = bool(inlier_count == 0 or scale_uncertainty > 0.04)
    nbv_cue = default_nbv_cue if needs_nbv else ""

    if inlier_count == 0:
        conf_score = 0.0
    else:
        unc_factor = max(0.0, min(1.0, 1.0 - scale_uncertainty / 0.12))
        inlier_ratio = inlier_count / max(1, total)
        conf_score = round(
            max(0.0, min(1.0, 0.65 * unc_factor + 0.35 * inlier_ratio)),
            4,
        )

    return DepthCalibrationResult(
        scale=float(scale),
        shift=0.0,
        mode="scale_only",
        inlier_count=inlier_count,
        total_anchors=total,
        inlier_ids=inlier_ids,
        rmse_m=float(rmse_m),
        max_abs_error_m=float(max_abs_err),
        confidence_score=float(conf_score),
        anchors_used=anchors_used,
        scale_uncertainty=float(scale_uncertainty),
        needs_ruler_nbv=needs_nbv,
        nbv_cue=nbv_cue,
    )


def align_scan_to_doorframe(
    scan: NormalizedScan | dict[str, Any],
    corner_a_xy: tuple[float, float],
    corner_b_xy: tuple[float, float],
    expected_width_m: float = 0.813,
) -> dict[str, Any]:
    """2-Point Doorframe Persistent Origin Alignment (Manhattan lock across AR sessions).

    Translates the world XY origin to the doorframe midpoint and rotates XY so
    the vector ``corner_a -> corner_b`` aligns along ``+X``. Cross-checks the
    observed doorframe span against ``expected_width_m`` (default 0.813m = 32 in).
    """
    norm = normalize_scan(scan) if isinstance(scan, dict) else scan
    ax, ay = float(corner_a_xy[0]), float(corner_a_xy[1])
    bx, by = float(corner_b_xy[0]), float(corner_b_xy[1])
    mx = 0.5 * (ax + bx)
    my = 0.5 * (ay + by)

    dx = bx - ax
    dy = by - ay
    observed_w = math.hypot(dx, dy)
    theta = math.atan2(dy, dx) if observed_w > 1e-9 else 0.0
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    def transform_xy(px: float, py: float) -> tuple[float, float]:
        tx = px - mx
        ty = py - my
        rx = tx * cos_t + ty * sin_t
        ry = -tx * sin_t + ty * cos_t
        return round(rx, 4), round(ry, 4)

    aligned_walkable: list[dict[str, Any]] = []
    for w in norm.walkable:
        nx_w, ny_w = transform_xy(w.x, w.y)
        aligned_walkable.append({"x": nx_w, "y": ny_w, "r": w.radius, "t": w.t})

    aligned_depth: list[list[float]] = []
    for dp in norm.depth_points:
        nx_d, ny_d = transform_xy(dp.x, dp.y)
        aligned_depth.append([nx_d, ny_d, round(dp.z, 4)])

    aligned_stations: list[dict[str, Any]] = []
    for st in norm.stations:
        nx_s, ny_s = transform_xy(st.x, st.y)
        aligned_stations.append(
            {
                "id": st.id,
                "label": st.label,
                "center": [nx_s, ny_s],
                "size": [round(st.size_x, 4), round(st.size_y, 4), round(st.z_max - st.z_min, 4)],
                "z_min": round(st.z_min, 4),
                "z_max": round(st.z_max, 4),
                "yaw_rad": round(st.yaw_rad - theta, 6),
            }
        )

    exp_w = max(1e-3, float(expected_width_m))
    scale_ratio = (exp_w / observed_w) if observed_w > 1e-6 else 1.0
    width_err = observed_w - exp_w
    scale_consistent = abs(width_err) <= 0.06

    ruler_obs = register_accidental_ruler(
        cluster_id="doorframe_origin",
        semantic_class="interior_doorframe",
        axis="width",
        observed_raw=observed_w,
        expected_m=exp_w,
    )

    aligned_scan_dict: dict[str, Any] = {
        "schema_version": norm.schema_version,
        "scan_id": norm.scan_id,
        "updated_at": norm.updated_at,
        "coord_system": "blender_z_up",
        "floor_y": norm.floor_y,
        "oob_height_threshold_m": norm.oob_height_threshold_m,
        "walkable": aligned_walkable,
        "depth_points": aligned_depth,
        "stations": aligned_stations,
    }

    half_w = round(0.5 * observed_w, 4)
    return {
        "aligned_scan": aligned_scan_dict,
        "origin_midpoint_xy": [round(mx, 4), round(my, 4)],
        "rotation_rad": round(-theta, 6),
        "rotation_deg": round(math.degrees(-theta), 3),
        "observed_width_m": round(observed_w, 4),
        "expected_width_m": round(exp_w, 4),
        "width_error_m": round(width_err, 4),
        "scale_ratio": round(scale_ratio, 6),
        "scale_consistent": scale_consistent,
        "doorframe_corners_aligned": [[-half_w, 0.0], [half_w, 0.0]],
        "ruler_observation": ruler_obs.to_dict(),
    }


def _eval_model(raw: float, scale: float, shift: float, mode: str) -> float:
    if mode == "scale_only":
        return scale * raw
    if mode == "disparity_affine":
        denom = scale * raw + shift
        if denom <= 1e-6:
            return float("inf")
        return 1.0 / denom
    return scale * raw + shift


def _solve_wls_scale_only(
    xs: list[float], ys: list[float], weights: list[float]
) -> float | None:
    num = sum(w * x * y for x, y, w in zip(xs, ys, weights))
    den = sum(w * x * x for x, w in zip(xs, weights))
    if den <= 1e-12:
        return None
    return num / den


def _solve_wls_affine(
    xs: list[float], ys: list[float], weights: list[float]
) -> tuple[float, float] | None:
    sw = sum(weights)
    sx = sum(w * x for x, w in zip(xs, weights))
    sy = sum(w * y for y, w in zip(ys, weights))
    sxx = sum(w * x * x for x, w in zip(xs, weights))
    sxy = sum(w * x * y for x, y, w in zip(xs, ys, weights))
    det = sw * sxx - sx * sx
    if abs(det) <= 1e-12:
        return None
    scale = (sw * sxy - sx * sy) / det
    shift = (sxx * sy - sx * sxy) / det
    return scale, shift


def _huber_irls_fit(
    xs: list[float],
    ys: list[float],
    confs: list[float],
    mode: str,
    init_scale: float,
    init_shift: float,
    huber_delta: float,
    iterations: int = 15,
) -> tuple[float, float]:
    scale = init_scale
    shift = 0.0 if mode == "scale_only" else init_shift
    delta = max(1e-4, huber_delta)

    for _ in range(iterations):
        weights: list[float] = []
        for x, y, c in zip(xs, ys, confs):
            pred = _eval_model(x, scale, shift, mode)
            err = abs(pred - y) if math.isfinite(pred) else delta * 100.0
            huber_w = 1.0 if err <= delta else (delta / max(err, 1e-9))
            w = max(1e-4, c) * huber_w
            if mode == "disparity_affine":
                # First-order Jacobian scaling: |1/(s*x+b) - y| ~= y^2 * |(s*x+b) - 1/y|
                w *= max(1e-4, y * y) ** 2
            weights.append(w)

        if mode == "scale_only":
            new_s = _solve_wls_scale_only(xs, ys, weights)
            if new_s is None or not math.isfinite(new_s):
                break
            if abs(new_s - scale) < 1e-9:
                scale = new_s
                break
            scale = new_s
            shift = 0.0
        elif mode == "affine":
            res = _solve_wls_affine(xs, ys, weights)
            if res is None:
                break
            new_s, new_b = res
            if not (math.isfinite(new_s) and math.isfinite(new_b)):
                break
            if abs(new_s - scale) < 1e-9 and abs(new_b - shift) < 1e-9:
                scale, shift = new_s, new_b
                break
            scale, shift = new_s, new_b
        else:  # disparity_affine
            inv_ys = [1.0 / max(1e-6, y) for y in ys]
            res = _solve_wls_affine(xs, inv_ys, weights)
            if res is None:
                break
            new_s, new_b = res
            if not (math.isfinite(new_s) and math.isfinite(new_b)):
                break
            if any((new_s * x + new_b) <= 1e-6 for x in xs):
                cand_s = 0.5 * (scale + new_s)
                cand_b = 0.5 * (shift + new_b)
                if any((cand_s * x + cand_b) <= 1e-6 for x in xs):
                    break
                new_s, new_b = cand_s, cand_b
            if abs(new_s - scale) < 1e-9 and abs(new_b - shift) < 1e-9:
                scale, shift = new_s, new_b
                break
            scale, shift = new_s, new_b

    return scale, shift


def calibrate_depth_with_anchors(
    observations: Sequence[MetricAnchorObservation | dict[str, Any]],
    mode: str = "affine",
    inlier_threshold_m: float = 0.12,
) -> DepthCalibrationResult:
    """Robust RANSAC + Huber-IRLS calibration from observed metric anchors.

    Supports:
      - ``"affine"``: ``metric = scale * raw + shift``
      - ``"scale_only"``: ``metric = scale * raw`` (``shift = 0.0``)
      - ``"disparity_affine"``: ``metric = 1.0 / (scale * raw + shift)``

    Automatically falls back cleanly to ``"scale_only"`` when given 0-1 valid
    anchors or degenerate collinear raw values with zero variance.
    """
    if mode not in _VALID_CALIBRATION_MODES:
        raise ValueError(
            f"Unsupported calibration mode {mode!r}; expected one of {_VALID_CALIBRATION_MODES}"
        )

    thresh = max(1e-4, float(inlier_threshold_m))
    total = len(observations)
    coerced = [_coerce_observation(obs, idx) for idx, obs in enumerate(observations)]

    valid: list[MetricAnchorObservation] = []
    for obs in coerced:
        if not (
            math.isfinite(obs.metric_target_m)
            and math.isfinite(obs.observed_raw_value)
            and math.isfinite(obs.confidence)
        ):
            continue
        if obs.metric_target_m <= 1e-6:
            continue
        if mode in ("scale_only", "disparity_affine") and abs(obs.observed_raw_value) <= 1e-9:
            continue
        valid.append(obs)

    if not valid:
        return DepthCalibrationResult(
            scale=1.0,
            shift=0.0,
            mode="scale_only",
            inlier_count=0,
            total_anchors=total,
            inlier_ids=[],
            rmse_m=0.0,
            max_abs_error_m=0.0,
            confidence_score=0.0,
            anchors_used=[],
            scale_uncertainty=0.25,
            needs_ruler_nbv=True,
            nbv_cue="Sweep past a doorframe or light switch to lock scale",
        )

    raw_vals = [o.observed_raw_value for o in valid]
    raw_span = max(raw_vals) - min(raw_vals)
    effective_mode = mode
    if len(valid) < 2 or (mode in ("affine", "disparity_affine") and raw_span <= 1e-9):
        effective_mode = "scale_only"

    candidates: list[tuple[float, float]] = []
    n = len(valid)

    if effective_mode == "scale_only":
        for o in valid:
            if abs(o.observed_raw_value) > 1e-9:
                s = o.metric_target_m / o.observed_raw_value
                if math.isfinite(s) and s > 0.0:
                    candidates.append((s, 0.0))
        if not candidates:
            candidates.append((1.0, 0.0))
    else:
        if n <= 30:
            pair_indices = [(i, j) for i in range(n) for j in range(i + 1, n)]
        else:
            step = max(1, n // 25)
            sampled = list(range(0, n, step))[:25]
            pair_indices = [
                (sampled[a], sampled[b])
                for a in range(len(sampled))
                for b in range(a + 1, len(sampled))
            ]

        for i, j in pair_indices:
            xi, yi = valid[i].observed_raw_value, valid[i].metric_target_m
            xj, yj = valid[j].observed_raw_value, valid[j].metric_target_m
            if abs(xj - xi) <= 1e-9:
                continue
            if effective_mode == "affine":
                s = (yj - yi) / (xj - xi)
                b = yi - s * xi
                if math.isfinite(s) and math.isfinite(b) and s > 0.0:
                    candidates.append((s, b))
            else:  # disparity_affine
                di = 1.0 / yi
                dj = 1.0 / yj
                s = (dj - di) / (xj - xi)
                b = di - s * xi
                if math.isfinite(s) and math.isfinite(b) and abs(s) > 1e-9:
                    if (s * xi + b) > 1e-6 and (s * xj + b) > 1e-6:
                        candidates.append((s, b))

        if effective_mode == "affine":
            for o in valid:
                if abs(o.observed_raw_value) > 1e-9:
                    s = o.metric_target_m / o.observed_raw_value
                    if math.isfinite(s) and s > 0.0:
                        candidates.append((s, 0.0))
        elif effective_mode == "disparity_affine":
            for o in valid:
                if o.observed_raw_value > 1e-9:
                    s = (1.0 / o.metric_target_m) / o.observed_raw_value
                    if math.isfinite(s) and s > 0.0:
                        candidates.append((s, 0.0))

        if not candidates:
            effective_mode = "scale_only"
            for o in valid:
                if abs(o.observed_raw_value) > 1e-9:
                    s = o.metric_target_m / o.observed_raw_value
                    if math.isfinite(s) and s > 0.0:
                        candidates.append((s, 0.0))
            if not candidates:
                candidates.append((1.0, 0.0))

    best_model = candidates[0]
    best_score: tuple[float, int, float] = (float("inf"), 0, float("inf"))
    thresh_sq = thresh * thresh

    for s, b in candidates:
        msac_loss = 0.0
        inlier_cnt = 0
        inlier_err_sum = 0.0
        for o in valid:
            pred = _eval_model(o.observed_raw_value, s, b, effective_mode)
            err = abs(pred - o.metric_target_m) if math.isfinite(pred) else thresh * 10.0
            c = max(0.05, o.confidence)
            if err <= thresh:
                inlier_cnt += 1
                inlier_err_sum += err * err
                msac_loss += c * (err * err)
            else:
                msac_loss += c * thresh_sq
        score = (round(msac_loss, 9), -inlier_cnt, round(inlier_err_sum, 9))
        if score < best_score:
            best_score = score
            best_model = (s, b)

    best_s, best_b = best_model

    def get_inliers(s: float, b: float, m: str) -> list[MetricAnchorObservation]:
        out: list[MetricAnchorObservation] = []
        for o in valid:
            pred = _eval_model(o.observed_raw_value, s, b, m)
            if math.isfinite(pred) and abs(pred - o.metric_target_m) <= thresh:
                out.append(o)
        return out

    inliers = get_inliers(best_s, best_b, effective_mode)
    if not inliers:
        inliers = list(valid)

    inlier_raws = [o.observed_raw_value for o in inliers]
    if effective_mode in ("affine", "disparity_affine") and (
        len(inliers) < 2 or (max(inlier_raws) - min(inlier_raws)) <= 1e-9
    ):
        effective_mode = "scale_only"
        xs_s = [o.observed_raw_value for o in inliers if abs(o.observed_raw_value) > 1e-9]
        ys_s = [o.metric_target_m for o in inliers if abs(o.observed_raw_value) > 1e-9]
        ws_s = [max(0.05, o.confidence) for o in inliers if abs(o.observed_raw_value) > 1e-9]
        s_init = _solve_wls_scale_only(xs_s, ys_s, ws_s) if xs_s else 1.0
        best_s = s_init if (s_init is not None and math.isfinite(s_init)) else 1.0
        best_b = 0.0

    for _ in range(2):
        xs = [o.observed_raw_value for o in inliers]
        ys = [o.metric_target_m for o in inliers]
        cs = [max(0.05, o.confidence) for o in inliers]
        best_s, best_b = _huber_irls_fit(
            xs,
            ys,
            cs,
            effective_mode,
            best_s,
            best_b,
            huber_delta=0.5 * thresh,
            iterations=15,
        )
        refreshed = get_inliers(best_s, best_b, effective_mode)
        if len(refreshed) >= (2 if effective_mode != "scale_only" else 1):
            ref_raws = [o.observed_raw_value for o in refreshed]
            if effective_mode == "scale_only" or (max(ref_raws) - min(ref_raws)) > 1e-9:
                inliers = refreshed

    inlier_id_set = {o.anchor_id for o in inliers}
    inlier_errors: list[float] = []
    anchors_used: list[dict[str, Any]] = []

    for o in coerced:
        pred = _eval_model(o.observed_raw_value, best_s, best_b, effective_mode)
        err = abs(pred - o.metric_target_m) if math.isfinite(pred) else float("inf")
        is_inlier = o.anchor_id in inlier_id_set and math.isfinite(err) and err <= thresh
        if is_inlier:
            inlier_errors.append(err)
        entry = o.to_dict()
        entry["predicted_m"] = round(pred, 6) if math.isfinite(pred) else None
        entry["abs_error_m"] = round(err, 6) if math.isfinite(err) else None
        entry["is_inlier"] = is_inlier
        anchors_used.append(entry)

    inlier_ids = [e["anchor_id"] for e in anchors_used if e["is_inlier"]]
    inlier_count = len(inlier_ids)
    rmse_m = (
        math.sqrt(sum(e * e for e in inlier_errors) / inlier_count)
        if inlier_count > 0
        else 0.0
    )
    max_abs_err = max(inlier_errors) if inlier_errors else 0.0

    # Estimate scale uncertainty from inlier sigmas
    info_sum = sum(
        (o.observed_raw_value ** 2) / (max(1e-4, o.sigma_m) ** 2)
        for o in coerced
        if o.anchor_id in inlier_id_set
    )
    scale_unc = 1.0 / math.sqrt(max(1.0, info_sum)) if inlier_count > 0 else 0.25
    needs_nbv = bool(inlier_count < 2 and scale_unc > 0.04)

    if inlier_count == 0:
        conf_score = 0.0
    else:
        inlier_ratio = inlier_count / max(1, total)
        err_factor = max(0.0, 1.0 - rmse_m / thresh)
        mean_conf = (
            sum(o.confidence for o in coerced if o.anchor_id in inlier_id_set) / inlier_count
        )
        support_factor = 0.40 + 0.60 * min(1.0, inlier_count / 3.0)
        raw_score = (0.35 * inlier_ratio + 0.35 * err_factor + 0.30 * mean_conf) * support_factor
        conf_score = round(max(0.0, min(1.0, raw_score)), 4)

    return DepthCalibrationResult(
        scale=float(best_s),
        shift=0.0 if effective_mode == "scale_only" else float(best_b),
        mode=effective_mode,
        inlier_count=inlier_count,
        total_anchors=total,
        inlier_ids=inlier_ids,
        rmse_m=float(rmse_m),
        max_abs_error_m=float(max_abs_err),
        confidence_score=float(conf_score),
        anchors_used=anchors_used,
        scale_uncertainty=float(scale_unc),
        needs_ruler_nbv=needs_nbv,
        nbv_cue="Sweep past a doorframe or light switch to lock scale" if needs_nbv else "",
    )


def apply_calibration_to_point_cloud(
    points: Sequence[Sequence[float]],
    calibration: DepthCalibrationResult | dict[str, Any],
    axis: str = "all",
) -> list[list[float]]:
    """Apply solved depth calibration to a 3D point cloud ``[[x, y, z], ...]``.

    Args:
      points: Sequence of 3D points ``[x, y, z]``.
      calibration: ``DepthCalibrationResult`` or serialized dict from ``.to_dict()``.
      axis: ``"all"`` (scales XY isotropically alongside Z calibration) or
        ``"z_only"`` (leaves XY untouched and calibrates Z only).
    """
    if axis not in ("all", "z_only"):
        raise ValueError(f"Unsupported axis {axis!r}; expected 'all' or 'z_only'")

    if isinstance(calibration, DepthCalibrationResult):
        cal = calibration
    elif isinstance(calibration, dict):
        cal = DepthCalibrationResult(
            scale=float(calibration.get("scale", 1.0)),
            shift=float(calibration.get("shift", 0.0)),
            mode=str(calibration.get("mode", "affine")),
            inlier_count=int(calibration.get("inlier_count", 0)),
            total_anchors=int(calibration.get("total_anchors", 0)),
            inlier_ids=list(calibration.get("inlier_ids", [])),
            rmse_m=float(calibration.get("rmse_m", 0.0)),
            max_abs_error_m=float(calibration.get("max_abs_error_m", 0.0)),
            confidence_score=float(calibration.get("confidence_score", 0.0)),
            anchors_used=list(calibration.get("anchors_used", [])),
        )
    else:
        raise TypeError(
            f"Expected DepthCalibrationResult or dict, got {type(calibration).__name__}"
        )

    out: list[list[float]] = []
    for pt in points:
        if len(pt) < 3:
            continue
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        z_cal = cal.apply_to_value(z)
        if axis == "z_only":
            out.append([x, y, z_cal])
        else:
            if cal.mode == "disparity_affine":
                ratio = (z_cal / z) if abs(z) > 1e-6 else 1.0
                out.append([x * ratio, y * ratio, z_cal])
            else:
                out.append([cal.scale * x, cal.scale * y, z_cal])
    return out


def _map_station_label_to_anchor(label: str) -> str | None:
    low = label.strip().lower()
    if "doorframe" in low:
        return "interior_doorframe"
    if "doorknob" in low or "knob" in low:
        return "doorknob"
    if "door" in low or "lintel" in low or "portal" in low:
        return "door_standard"
    if "ceiling" in low:
        return "ceiling_standard"
    if "desk" in low or "workstation" in low:
        return "desk_top"
    if "dining" in low or "table" in low:
        if "coffee" in low:
            return "chair_seat"
        return "dining_table"
    if "counter" in low or "kitchen" in low:
        return "counter_kitchen"
    if "couch" in low or "sofa" in low:
        return "couch_seat"
    if "chair" in low or "stool" in low:
        return "chair_seat"
    if "bed" in low or "mattress" in low:
        return "bed_mattress"
    if "bookshelf" in low or "bookcase" in low or "shelf" in low:
        return "bookshelf_tall"
    if "plate" in low:
        return "outlet_switch_plate"
    if "switch" in low:
        return "light_switch"
    if "outlet" in low or "socket" in low:
        return "wall_outlet"
    if "can" in low:
        return "soda_can"
    if "paper" in low or "letter" in low:
        return "us_letter_paper"
    return None


def _classify_plateau_height(
    height_m: float, area_m2: float, span_max_m: float
) -> tuple[str, float, float, float] | None:
    """Match a geometric horizontal plateau to a canonical indoor semantic prior."""
    if 2.25 <= height_m <= 2.95 and (area_m2 >= 0.40 or span_max_m >= 1.20):
        p = ANCHOR_PRIORS["ceiling_standard"]
        return ("ceiling_standard", p["height"], 0.78, p["sigma_m"])
    if 1.65 <= height_m <= 2.02 and area_m2 >= 0.15:
        p = ANCHOR_PRIORS["bookshelf_tall"]
        return ("bookshelf_tall", p["height"], 0.72, p["sigma_m"])
    if 0.88 <= height_m <= 0.96 and area_m2 >= 0.25:
        if span_max_m >= 1.25:
            p = ANCHOR_PRIORS["couch_seat"]
            return ("couch_seat", p["back_height"], 0.70, p["sigma_m"])
        p = ANCHOR_PRIORS["counter_kitchen"]
        return ("counter_kitchen", p["height"], 0.82, p["sigma_m"])
    if 0.80 <= height_m < 0.88 and area_m2 >= 0.35 and span_max_m >= 1.10:
        p = ANCHOR_PRIORS["couch_seat"]
        return ("couch_seat", p["back_height"], 0.76, p["sigma_m"])
    if 0.68 <= height_m <= 0.79 and area_m2 >= 0.20:
        if area_m2 >= 1.10:
            p = ANCHOR_PRIORS["dining_table"]
            return ("dining_table", p["height"], 0.84, p["sigma_m"])
        p = ANCHOR_PRIORS["desk_top"]
        return ("desk_top", p["height"], 0.85, p["sigma_m"])
    if 0.52 <= height_m <= 0.66 and area_m2 >= 0.90:
        p = ANCHOR_PRIORS["bed_mattress"]
        return ("bed_mattress", p["height"], 0.80, p["sigma_m"])
    if 0.40 <= height_m <= 0.50 and area_m2 >= 0.12:
        p = ANCHOR_PRIORS["chair_seat"]
        return ("chair_seat", p["height"], 0.75, p["sigma_m"])
    return None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.floor(pct * (len(s) - 1)))))
    return s[idx]


def detect_geometric_metric_anchors(
    scan_or_points: Any,
    floor_z: float = 0.0,
) -> list[MetricAnchorObservation]:
    """Automatically detect candidate metric anchors from a scan or 3D point cloud.

    Accepts:
      - ``NormalizedScan``
      - raw scan ``dict`` (WebXR Y-up or Blender Z-up)
      - 3D point cloud ``[[x, y, z], ...]`` (Z-up meters, adjusted by ``floor_z``)
    """
    scan: NormalizedScan | None = None
    points_xyz: list[tuple[float, float, float]] = []

    if isinstance(scan_or_points, NormalizedScan):
        scan = scan_or_points
        for dp in scan.depth_points:
            h = dp.z - floor_z
            if math.isfinite(dp.x) and math.isfinite(dp.y) and math.isfinite(h):
                points_xyz.append((dp.x, dp.y, h))
    elif isinstance(scan_or_points, dict):
        scan = normalize_scan(scan_or_points)
        for dp in scan.depth_points:
            h = dp.z - floor_z
            if math.isfinite(dp.x) and math.isfinite(dp.y) and math.isfinite(h):
                points_xyz.append((dp.x, dp.y, h))
    elif isinstance(scan_or_points, (list, tuple)):
        for pt in scan_or_points:
            if isinstance(pt, DepthSample):
                h = pt.z - floor_z
                if math.isfinite(pt.x) and math.isfinite(pt.y) and math.isfinite(h):
                    points_xyz.append((pt.x, pt.y, h))
            elif isinstance(pt, (list, tuple)) and len(pt) >= 3:
                x, y, z = float(pt[0]), float(pt[1]), float(pt[2]) - floor_z
                if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                    points_xyz.append((x, y, z))

    anchors: list[MetricAnchorObservation] = []
    counter = 0

    def next_id(prefix: str, sem: str) -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}_{sem}_{counter}"

    # 1. Explicit labeled stations (highest semantic reliability)
    if scan is not None and scan.stations:
        for st in scan.stations:
            sem = _map_station_label_to_anchor(st.label)
            if sem is None:
                continue
            prior = ANCHOR_PRIORS[sem]
            if sem in ("light_switch", "wall_outlet", "doorknob"):
                obs_val = 0.5 * (st.z_min + st.z_max)
                target = float(prior.get("center_z", prior["metric_target_m"]))
            elif sem in ("door_standard", "interior_doorframe"):
                obs_val = st.z_min if st.z_min >= 1.20 else st.z_max
                target = float(prior["height"])
            elif sem == "couch_seat" and st.z_max >= 0.70:
                obs_val = st.z_max
                target = float(prior["back_height"])
            else:
                obs_val = st.z_max
                target = float(prior["metric_target_m"])

            if obs_val > 0.05:
                anchors.append(
                    MetricAnchorObservation(
                        anchor_id=next_id("station", sem),
                        semantic_class=sem,
                        metric_target_m=target,
                        observed_raw_value=round(obs_val, 4),
                        measure_kind=str(prior["measure_kind"]),
                        confidence=float(prior["confidence_weight"]),
                        world_xy=(round(st.x, 3), round(st.y, 3)),
                        source_model="station_box",
                        sigma_m=float(prior.get("sigma_m", 0.04)),
                        cluster_id=st.id,
                    )
                )

    # 2. Spatial 2D grid clustering of horizontal height plateaus & lintel overhangs
    if points_xyz:
        cell = 0.15
        buckets: dict[tuple[int, int], list[float]] = {}
        for x, y, z in points_xyz:
            if z < 0.10:
                continue
            gx = int(math.floor(x / cell))
            gy = int(math.floor(y / cell))
            lst = buckets.get((gx, gy))
            if lst is None:
                buckets[(gx, gy)] = [z]
            elif len(lst) < 64:
                lst.append(z)

        lintel_cells: dict[tuple[int, int], tuple[float, float]] = {}
        cell_top_z: dict[tuple[int, int], float] = {}
        for key, zs in buckets.items():
            z_lo = _percentile(zs, 0.10) if len(zs) >= 3 else min(zs)
            z_hi = _percentile(zs, 0.85)
            cell_top_z[key] = z_hi
            if z_lo >= 1.65 and z_hi <= 3.10:
                lintel_cells[key] = (z_lo, z_hi)

        visited: set[tuple[int, int]] = set()
        plateaus: list[dict[str, Any]] = []
        for start_key, _start_z in sorted(cell_top_z.items()):
            if start_key in visited:
                continue
            q: deque[tuple[int, int]] = deque([start_key])
            visited.add(start_key)
            comp_cells: list[tuple[int, int]] = []
            comp_zs: list[float] = []
            while q:
                cx, cy = q.popleft()
                cz = cell_top_z[(cx, cy)]
                comp_cells.append((cx, cy))
                comp_zs.append(cz)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nk = (cx + dx, cy + dy)
                    if nk in cell_top_z and nk not in visited:
                        if abs(cell_top_z[nk] - cz) <= 0.08:
                            visited.add(nk)
                            q.append(nk)

            if len(comp_cells) < 4:
                continue
            gxs = [c[0] for c in comp_cells]
            gys = [c[1] for c in comp_cells]
            area_m2 = len(comp_cells) * cell * cell
            span_x = (max(gxs) - min(gxs) + 1) * cell
            span_y = (max(gys) - min(gys) + 1) * cell
            med_z = _percentile(comp_zs, 0.50)
            cx_m = (sum(gxs) / len(gxs) + 0.5) * cell
            cy_m = (sum(gys) / len(gys) + 0.5) * cell
            plateaus.append(
                {
                    "area_m2": area_m2,
                    "span_max_m": max(span_x, span_y),
                    "height_m": med_z,
                    "world_xy": (round(cx_m, 3), round(cy_m, 3)),
                }
            )

        plateaus.sort(key=lambda item: item["area_m2"], reverse=True)
        seen_ceiling = False
        for pl in plateaus:
            match = _classify_plateau_height(
                pl["height_m"], pl["area_m2"], pl["span_max_m"]
            )
            if match is None:
                continue
            sem, target_m, conf, sig_m = match
            if sem == "ceiling_standard":
                if seen_ceiling:
                    continue
                seen_ceiling = True
            anchors.append(
                MetricAnchorObservation(
                    anchor_id=next_id("geo", sem),
                    semantic_class=sem,
                    metric_target_m=float(target_m),
                    observed_raw_value=round(pl["height_m"], 4),
                    measure_kind="height_above_floor",
                    confidence=round(conf, 3),
                    world_xy=pl["world_xy"],
                    source_model="geometric_plateau",
                    sigma_m=float(sig_m),
                )
            )

        if lintel_cells:
            l_vis: set[tuple[int, int]] = set()
            for sk in sorted(lintel_cells.keys()):
                if sk in l_vis:
                    continue
                lq: deque[tuple[int, int]] = deque([sk])
                l_vis.add(sk)
                l_comp: list[tuple[int, int]] = []
                l_zmins: list[float] = []
                while lq:
                    cx, cy = lq.popleft()
                    l_comp.append((cx, cy))
                    l_zmins.append(lintel_cells[(cx, cy)][0])
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nk = (cx + dx, cy + dy)
                        if nk in lintel_cells and nk not in l_vis:
                            if abs(lintel_cells[nk][0] - lintel_cells[(cx, cy)][0]) <= 0.10:
                                l_vis.add(nk)
                                lq.append(nk)
                l_area = len(l_comp) * cell * cell
                l_zmin = _percentile(l_zmins, 0.50)
                if 1.80 <= l_zmin <= 2.22 and 0.06 <= l_area <= 1.20:
                    cx_m = (sum(c[0] for c in l_comp) / len(l_comp) + 0.5) * cell
                    cy_m = (sum(c[1] for c in l_comp) / len(l_comp) + 0.5) * cell
                    anchors.append(
                        MetricAnchorObservation(
                            anchor_id=next_id("geo_lintel", "door_standard"),
                            semantic_class="door_standard",
                            metric_target_m=float(ANCHOR_PRIORS["door_standard"]["height"]),
                            observed_raw_value=round(l_zmin, 4),
                            measure_kind="height_above_floor",
                            confidence=0.86,
                            world_xy=(round(cx_m, 3), round(cy_m, 3)),
                            source_model="geometric_doorway",
                            sigma_m=float(ANCHOR_PRIORS["door_standard"]["sigma_m"]),
                        )
                    )

    # 3. Doorway horizontal width gaps between tall walls along walkable trail
    #    (Allows 1-2 unmeasured air-margin cells between shoulder trail and door jambs)
    if scan is not None and scan.walkable and scan.depth_points:
        solved = solve_heightmap(
            scan, BlockoutParams(cell_size=0.10, unmeasured_oob_mode="none")
        )
        cs = solved.cell_size
        door_candidates: list[tuple[float, float, float]] = []

        def is_tall_wall(gx_i: int, gy_i: int) -> bool:
            return (
                solved.cell_kind[gy_i][gx_i] == CELL_MEASURED_OOB
                and solved.cell_z_max[gy_i][gx_i] >= 2.00
            )

        for gy in range(1, solved.ny - 1):
            gx = 1
            while gx < solved.nx - 1:
                if not is_tall_wall(gx, gy) and is_tall_wall(gx - 1, gy):
                    start = gx
                    has_walk = False
                    while gx < solved.nx - 1 and not is_tall_wall(gx, gy):
                        if solved.cell_kind[gy][gx] == CELL_WALKABLE:
                            has_walk = True
                        gx += 1
                    end = gx
                    width_m = (end - start) * cs
                    if has_walk and end < solved.nx and is_tall_wall(end, gy) and 0.65 <= width_m <= 1.25:
                        cx = solved.origin_x + 0.5 * (start + end) * cs
                        cy = solved.origin_y + (gy + 0.5) * cs
                        door_candidates.append((cx, cy, width_m))
                else:
                    gx += 1

        for gx in range(1, solved.nx - 1):
            gy = 1
            while gy < solved.ny - 1:
                if not is_tall_wall(gx, gy) and is_tall_wall(gx, gy - 1):
                    start = gy
                    has_walk = False
                    while gy < solved.ny - 1 and not is_tall_wall(gx, gy):
                        if solved.cell_kind[gy][gx] == CELL_WALKABLE:
                            has_walk = True
                        gy += 1
                    end = gy
                    width_m = (end - start) * cs
                    if has_walk and end < solved.ny and is_tall_wall(gx, end) and 0.65 <= width_m <= 1.25:
                        cx = solved.origin_x + (gx + 0.5) * cs
                        cy = solved.origin_y + 0.5 * (start + end) * cs
                        door_candidates.append((cx, cy, width_m))
                else:
                    gy += 1

        merged_doors: list[list[tuple[float, float, float]]] = []
        for cand in door_candidates:
            placed = False
            for grp in merged_doors:
                gx_m = sum(p[0] for p in grp) / len(grp)
                gy_m = sum(p[1] for p in grp) / len(grp)
                if math.hypot(cand[0] - gx_m, cand[1] - gy_m) <= 0.60:
                    grp.append(cand)
                    placed = True
                    break
            if not placed:
                merged_doors.append([cand])

        for grp in merged_doors:
            if len(grp) < 2:
                continue
            avg_x = sum(p[0] for p in grp) / len(grp)
            avg_y = sum(p[1] for p in grp) / len(grp)
            med_w = _percentile([p[2] for p in grp], 0.50)
            anchors.append(
                MetricAnchorObservation(
                    anchor_id=next_id("geo_gap", "door_standard"),
                    semantic_class="door_standard",
                    metric_target_m=float(ANCHOR_PRIORS["door_standard"]["width"]),
                    observed_raw_value=round(med_w, 4),
                    measure_kind="span_size",
                    confidence=0.76,
                    world_xy=(round(avg_x, 3), round(avg_y, 3)),
                    source_model="geometric_doorway",
                    sigma_m=float(ANCHOR_PRIORS["door_standard"]["sigma_m"]),
                    axis="width",
                )
            )

    # 4. ARCore camera/floor trail prior when floor_y records camera elevation
    if scan is not None and scan.walkable and abs(scan.floor_y) >= 0.85:
        cam_h = abs(scan.floor_y)
        if 0.85 <= cam_h <= 2.20:
            first_w = scan.walkable[0]
            anchors.append(
                MetricAnchorObservation(
                    anchor_id=next_id("arcore", "camera_eye_arcore"),
                    semantic_class="camera_eye_arcore",
                    metric_target_m=float(ANCHOR_PRIORS["camera_eye_arcore"]["height"]),
                    observed_raw_value=round(cam_h, 4),
                    measure_kind="height_above_floor",
                    confidence=0.45,
                    world_xy=(round(first_w.x, 3), round(first_w.y, 3)),
                    source_model="arcore_trail",
                    sigma_m=float(ANCHOR_PRIORS["camera_eye_arcore"]["sigma_m"]),
                )
            )

    return anchors
