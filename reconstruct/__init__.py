"""DOOM_SCAN v2 Reconstruction & Spatial-Temporal Anchoring Package (zero-pip stdlib core)."""

from reconstruct.anchors import (
    INDOOR_RULER_PRIORS,
    generate_anchors,
    relocalize_session_4dof,
    solve_map_scale,
)
from reconstruct.bundle import (
    CaptureBundle,
    CaptureKeyframe,
    arcore_pose_to_blender_xyz,
    create_synthetic_chair_bundle,
    load_capture_bundle,
    read_ply_xyz,
    unproject_bundle_depth_points,
    write_ply_xyz,
)
from reconstruct.voxels import (
    OCC_EMPTY,
    OCC_SOLID,
    OCC_UNKNOWN,
    VoxelOccupancyGrid,
    build_voxel_occupancy,
)

__all__ = [
    "CaptureBundle",
    "CaptureKeyframe",
    "INDOOR_RULER_PRIORS",
    "OCC_EMPTY",
    "OCC_SOLID",
    "OCC_UNKNOWN",
    "VoxelOccupancyGrid",
    "arcore_pose_to_blender_xyz",
    "build_voxel_occupancy",
    "create_synthetic_chair_bundle",
    "generate_anchors",
    "load_capture_bundle",
    "read_ply_xyz",
    "relocalize_session_4dof",
    "solve_map_scale",
    "unproject_bundle_depth_points",
    "write_ply_xyz",
]
