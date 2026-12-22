"""CLI entry point for generating DOOM_SCAN SFT + DPO + Qwen QLoRA distillation datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from open_models.distill_pipeline import build_distillation_dataset


def _parse_backend_config(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    candidate = Path(raw)
    if candidate.exists() and candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return json.loads(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run DOOM_SCAN open-model teacher distillation (MAGE + MapAnything + SpatialLM-Qwen + "
            "Fire3D -> SFT, DPO, and Qwen QLoRA flywheel JSONL datasets)."
        )
    )
    parser.add_argument(
        "--scan",
        type=str,
        default=None,
        help="Optional path to input apartment_scan.json (defaults to built-in 2.5D sample apartment).",
    )
    parser.add_argument(
        "--variants",
        type=int,
        default=6,
        help="Number of augmented room layout & depth-drift variants to generate (default: 6).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "data" / "distillation"),
        help="Output directory for sft_trajectories.jsonl, dpo_preferences.jsonl, dataset_manifest.json.",
    )
    parser.add_argument(
        "--target-max-tris",
        type=int,
        default=5000,
        help="Target maximum triangle budget per digital twin (default: 5000).",
    )
    parser.add_argument(
        "--lod",
        type=int,
        choices=[0, 1, 2],
        default=1,
        help="Initial digital twin LOD level: 0=detailed, 1=game-ready, 2=ultra-low-poly (default: 1).",
    )
    parser.add_argument(
        "--backend-config",
        type=str,
        default=None,
        help="Optional JSON string or path to JSON file configuring http/cli/artifact_json/heuristic_sim backends.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for room augmentation (default: 42).",
    )

    args = parser.parse_args(argv)

    scans: list[dict[str, Any]] | None = None
    if args.scan:
        scan_path = Path(args.scan)
        scans = [json.loads(scan_path.read_text(encoding="utf-8"))]

    backend_cfg = _parse_backend_config(args.backend_config)
    result = build_distillation_dataset(
        scans=scans,
        num_augmented_variants=args.variants,
        output_dir=args.output_dir,
        target_max_tris=args.target_max_tris,
        lod_level=args.lod,
        backend_config=backend_cfg,
        seed=args.seed,
    )

    summary = {
        "ok": True,
        "manifest": result["manifest"],
        "output_files": result["output_files"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
