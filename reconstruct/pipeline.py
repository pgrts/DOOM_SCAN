"""End-to-end DOOM_SCAN v2 Reconstruction Pipeline (local ARCore depth or Colab MapAnything PLY).

Usage:
    python -m reconstruct.pipeline --bundle captures/scan_20261222.zip --out captures/out_scan
    python -m reconstruct.pipeline --bundle captures/scan.zip --dense-ply mapanything.ply --out captures/out_scan
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import zipfile

from reconstruct.anchors import generate_anchors
from reconstruct.bundle import (
    create_synthetic_chair_bundle,
    load_capture_bundle,
    read_ply_xyz,
    unproject_bundle_depth_points,
    write_ply_xyz,
)
from reconstruct.voxels import build_voxel_occupancy


def run_reconstruction(
    bundle_path: str | Path,
    output_dir: str | Path,
    *,
    dense_ply_path: str | Path | None = None,
    voxel_size_m: float = 0.04,
    gremlin_height_m: float = 0.12,
    depth_stride: int = 2,
) -> dict[str, Any]:
    """Run full v2 reconstruction: depth/dense cloud -> 3D ray-carved voxels -> generate_anchors() -> Teacher brief."""
    bundle = load_capture_bundle(bundle_path)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    arcore_pts, rays = unproject_bundle_depth_points(bundle, stride=depth_stride)
    extra_dense_pts: list[tuple[float, float, float]] = []
    if dense_ply_path and Path(dense_ply_path).exists():
        extra_dense_pts = read_ply_xyz(dense_ply_path)

    all_points = extra_dense_pts if extra_dense_pts else arcore_pts
    ply_out = write_ply_xyz(all_points, out_dir / "reconstruction.ply")

    grid = build_voxel_occupancy(
        rays,
        voxel_size_m=voxel_size_m,
        extra_solid_points=extra_dense_pts if extra_dense_pts else None,
        phone_free_positions=bundle.walkable_points_blender(),
    )
    clearance_report = grid.analyze_gremlin_clearances(gremlin_height_m=gremlin_height_m)
    anchors_report = generate_anchors(bundle, points_3d=all_points, crops_dir=out_dir / "anchor_crops")

    # Save JSON artifacts
    (out_dir / "voxels.json").write_text(json.dumps(clearance_report, indent=2), encoding="utf-8")
    (out_dir / "anchors.json").write_text(json.dumps(anchors_report, indent=2), encoding="utf-8")

    # Compact Teacher Brief (drop this + keyframe thumbnails into Neon/Claude for Blender MCP sculpting)
    teacher_brief = {
        "schema_version": "doom_teacher_brief_v2",
        "bundle": bundle.summary(),
        "reconstruction_source": "mapanything_dense_ply" if extra_dense_pts else "arcore_raw_depth",
        "point_count": len(all_points),
        "ray_count": len(rays),
        "gremlin_clearances": {
            "voxel_size_m": clearance_report["voxel_size_m"],
            "solid_voxels": clearance_report["solid_voxels"],
            "empty_voxels": clearance_report["empty_voxels"],
            "gremlin_under_furniture_passable_m2": clearance_report["gremlin_under_furniture_passable_m2"],
            "gremlin_fog_of_war_under_m2": clearance_report["gremlin_fog_of_war_under_m2"],
            "max_measured_under_clearance_m": clearance_report["max_measured_under_clearance_m"],
            "nbv_cues": clearance_report["nbv_cues"],
        },
        "anchors": {
            "gold_count": anchors_report["gold_count"],
            "total_candidates": anchors_report["total_candidates"],
            "accidental_ruler_scale": anchors_report["accidental_ruler_scale"],
            "downstream_relocalization_check": anchors_report["downstream_relocalization_check"],
            "top_anchors": anchors_report["anchors"][:10],
        },
        "keyframes": [
            {
                "kf_id": k.kf_id,
                "rgb_file": k.rgb_file,
                "depth_mode": k.depth_mode,
                "camera_xyz_blender": [round(v, 3) for v in k.camera_position_blender(bundle.floor_y_arcore)],
                "manual_snap": k.manual_snap,
            }
            for k in bundle.keyframes
        ],
    }
    (out_dir / "teacher_brief.json").write_text(json.dumps(teacher_brief, indent=2), encoding="utf-8")

    # Package twin_package.zip for easy transfer from Colab -> PC/Teacher
    pkg_zip = out_dir / "twin_package.zip"
    with zipfile.ZipFile(pkg_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ("reconstruction.ply", "voxels.json", "anchors.json", "teacher_brief.json"):
            fpath = out_dir / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)

    return {
        "ok": True,
        "output_dir": str(out_dir),
        "ply_path": str(ply_out),
        "package_zip": str(pkg_zip),
        "teacher_brief": teacher_brief,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="DOOM_SCAN v2 Reconstruction & Spatial-Temporal Anchor Pipeline")
    p.add_argument("--bundle", default=None, help="Path to capture bundle .zip or directory (omit with --demo)")
    p.add_argument("--demo", action="store_true", help="Generate & reconstruct synthetic open-leg chair demo bundle")
    p.add_argument("--dense-ply", default=None, help="Optional MapAnything/VGGT dense ASCII .ply to fuse")
    p.add_argument("--out", default="captures/out_demo", help="Output directory for PLY, anchors.json & teacher_brief.json")
    p.add_argument("--voxel-size", type=float, default=0.04, help="3D voxel resolution in meters (default: 0.04, use 0.02 on Colab)")
    p.add_argument("--stride", type=int, default=2, help="Depth pixel subsample stride (default: 2)")
    args = p.parse_args(argv)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.demo or not args.bundle:
        bundle_p = create_synthetic_chair_bundle(out_dir / "synthetic_chair_bundle.zip")
    else:
        bundle_p = Path(args.bundle).resolve()

    res = run_reconstruction(
        bundle_p,
        out_dir,
        dense_ply_path=args.dense_ply,
        voxel_size_m=args.voxel_size,
        depth_stride=args.stride,
    )
    print(json.dumps(res["teacher_brief"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
