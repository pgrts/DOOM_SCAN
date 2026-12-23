"""DOOM_SCAN v2 Capture Bundle I/O, Depth Unprojection, PLY Export & Synthetic Chair Generator.

Coordinate conventions:
  - ARCore world: right-handed Y-up (X right, Y up, -Z forward).
  - Blender / DOOM_SCAN world: right-handed Z-up (X = tx, Y = -tz, Z = ty - floor_y).

Pure Python stdlib (zero pip dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
from typing import Any
import zipfile


def arcore_pose_to_blender_xyz(
    tx: float, ty: float, tz: float, floor_y: float = 0.0
) -> tuple[float, float, float]:
    """Convert ARCore right-handed Y-up coordinates into Blender Z-up meters (floor at z=0)."""
    return (float(tx), float(-tz), float(ty - floor_y))


def quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> list[list[float]]:
    """Convert unit quaternion (qx, qy, qz, qw) to 3x3 rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _mat3_vec(m: list[list[float]], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat3_t_vec(m: list[list[float]], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    )


@dataclass
class CaptureKeyframe:
    kf_id: str
    index: int
    timestamp_ns: int
    tracking_state: str
    rgb_file: str
    depth_file: str | None
    conf_file: str | None
    depth_width: int
    depth_height: int
    depth_mode: str
    intrinsics: dict[str, float]
    camera_pose: dict[str, Any]
    active_anchors: list[dict[str, Any]] = field(default_factory=list)
    manual_snap: bool = False
    aux_rgb_file: str | None = None

    def camera_position_arcore(self) -> tuple[float, float, float]:
        p = self.camera_pose
        return (float(p.get("tx", 0.0)), float(p.get("ty", 0.0)), float(p.get("tz", 0.0)))

    def camera_position_blender(self, floor_y: float = 0.0) -> tuple[float, float, float]:
        tx, ty, tz = self.camera_position_arcore()
        return arcore_pose_to_blender_xyz(tx, ty, tz, floor_y=floor_y)

    def camera_rotation_arcore(self) -> list[list[float]]:
        p = self.camera_pose
        return quat_to_rot_matrix(
            float(p.get("qx", 0.0)),
            float(p.get("qy", 0.0)),
            float(p.get("qz", 0.0)),
            float(p.get("qw", 1.0)),
        )

    def project_arcore_point(self, pt_arcore: tuple[float, float, float]) -> tuple[float, float, float] | None:
        """Project an ARCore world 3D point into this keyframe's pixel coords (u, v, depth_m)."""
        cam_pos = self.camera_position_arcore()
        rot = self.camera_rotation_arcore()
        rel = (pt_arcore[0] - cam_pos[0], pt_arcore[1] - cam_pos[1], pt_arcore[2] - cam_pos[2])
        # ARCore camera space: +X right, +Y up, -Z forward
        cx, cy, cz = _mat3_t_vec(rot, rel)
        depth_m = -cz
        if depth_m <= 0.15:
            return None
        fx = float(self.intrinsics.get("fx", 500.0))
        fy = float(self.intrinsics.get("fy", 500.0))
        px = float(self.intrinsics.get("cx", 320.0))
        py = float(self.intrinsics.get("cy", 240.0))
        u = (cx / depth_m) * fx + px
        v = (-cy / depth_m) * fy + py
        w = float(self.intrinsics.get("width", 640))
        h = float(self.intrinsics.get("height", 480))
        if 0.0 <= u < w and 0.0 <= v < h:
            return (u, v, depth_m)
        return None


@dataclass
class CaptureBundle:
    source_path: Path
    session_id: str
    manifest: dict[str, Any]
    keyframes: list[CaptureKeyframe]
    anchors_raw: dict[str, Any]
    floor_y_arcore: float = 0.0
    walkable_trace: list[dict[str, Any]] = field(default_factory=list)

    def read_member_bytes(self, rel_path: str | None) -> bytes | None:
        if not rel_path:
            return None
        if self.source_path.is_dir():
            p = self.source_path / rel_path
            return p.read_bytes() if p.exists() else None
        with zipfile.ZipFile(self.source_path, "r") as zf:
            try:
                return zf.read(rel_path)
            except KeyError:
                return None

    def walkable_points_blender(self) -> list[tuple[float, float, float]]:
        pts: list[tuple[float, float, float]] = []
        if self.walkable_trace:
            for row in self.walkable_trace:
                pts.append(
                    arcore_pose_to_blender_xyz(
                        float(row.get("tx", 0.0)),
                        float(row.get("ty", self.floor_y_arcore)),
                        float(row.get("tz", 0.0)),
                        floor_y=self.floor_y_arcore,
                    )
                )
        else:
            for kf in self.keyframes:
                pts.append(kf.camera_position_blender(self.floor_y_arcore))
        return pts

    def summary(self) -> dict[str, Any]:
        depth_kfs = sum(1 for k in self.keyframes if k.depth_file)
        aux_kfs = sum(1 for k in self.keyframes if getattr(k, "aux_rgb_file", None))
        return {
            "session_id": self.session_id,
            "schema_version": self.manifest.get("schema_version", "doom_capture_v2"),
            "device_model": self.manifest.get("device_model", "unknown"),
            "keyframe_count": len(self.keyframes),
            "depth_keyframe_count": depth_kfs,
            "aux_camera_keyframe_count": aux_kfs,
            "walkable_trace_points": len(self.walkable_trace),
            "raw_anchor_count": len(self.anchors_raw.get("anchors") or []),
            "plane_count": len(self.anchors_raw.get("planes") or []),
            "floor_y_arcore": round(self.floor_y_arcore, 4),
        }


def load_capture_bundle(path: str | Path) -> CaptureBundle:
    """Load a DOOM_SCAN v2 capture bundle from either a .zip archive or unpacked folder."""
    src = Path(path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Capture bundle not found: {src}")

    def _read_text(name: str) -> str | None:
        if src.is_dir():
            f = src / name
            return f.read_text(encoding="utf-8") if f.exists() else None
        with zipfile.ZipFile(src, "r") as zf:
            try:
                return zf.read(name).decode("utf-8")
            except KeyError:
                return None

    manifest_raw = _read_text("manifest.json")
    manifest = json.loads(manifest_raw) if manifest_raw else {}
    anchors_txt = _read_text("anchors_raw.json")
    anchors_raw = json.loads(anchors_txt) if anchors_txt else {"anchors": [], "planes": [], "floor_y_arcore": 0.0}
    poses_txt = _read_text("poses.jsonl") or ""
    walk_txt = _read_text("walkable_trace.jsonl") or ""

    keyframes: list[CaptureKeyframe] = []
    for line in poses_txt.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        kf = CaptureKeyframe(
            kf_id=str(row.get("kf_id", f"kf_{len(keyframes) + 1:04d}")),
            index=int(row.get("index", len(keyframes) + 1)),
            timestamp_ns=int(row.get("timestamp_ns", 0)),
            tracking_state=str(row.get("tracking_state", "TRACKING")),
            rgb_file=str(row.get("rgb_file", "")),
            depth_file=row.get("depth_file"),
            conf_file=row.get("conf_file"),
            depth_width=int(row.get("depth_width", 0)),
            depth_height=int(row.get("depth_height", 0)),
            depth_mode=str(row.get("depth_mode", "none")),
            intrinsics=dict(row.get("intrinsics") or {}),
            camera_pose=dict(row.get("camera_pose") or {}),
            active_anchors=list(row.get("active_anchors") or []),
            manual_snap=bool(row.get("manual_snap", False)),
        )
        kf.aux_rgb_file = row.get("aux_rgb_file")
        keyframes.append(kf)

    walkable_trace: list[dict[str, Any]] = []
    for line in walk_txt.splitlines():
        line = line.strip()
        if line:
            walkable_trace.append(json.loads(line))

    floor_y = float(
        manifest.get("floor_y_arcore", anchors_raw.get("floor_y_arcore", 0.0))
    )
    session_id = str(manifest.get("session_id") or src.stem)
    return CaptureBundle(
        source_path=src,
        session_id=session_id,
        manifest=manifest,
        keyframes=keyframes,
        anchors_raw=anchors_raw,
        floor_y_arcore=floor_y,
        walkable_trace=walkable_trace,
    )


def unproject_bundle_depth_points(
    bundle: CaptureBundle,
    *,
    stride: int = 2,
    min_depth_m: float = 0.25,
    max_depth_m: float = 4.5,
    min_confidence: int = 64,
    max_points: int = 40000,
) -> tuple[list[tuple[float, float, float]], list[tuple[tuple[float, float, float], tuple[float, float, float]]]]:
    """Unproject 16-bit millimeter depth maps in a CaptureBundle into Blender Z-up points & camera rays.

    Returns `(points_xyz, rays)` where each ray is `(cam_origin_blender, hit_point_blender)`.
    """
    points: list[tuple[float, float, float]] = []
    rays: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    step = max(1, int(stride))
    floor_y = bundle.floor_y_arcore

    for kf in bundle.keyframes:
        if not kf.depth_file or kf.depth_width <= 0 or kf.depth_height <= 0:
            continue
        depth_bytes = bundle.read_member_bytes(kf.depth_file)
        if not depth_bytes or len(depth_bytes) < kf.depth_width * kf.depth_height * 2:
            continue
        conf_bytes = bundle.read_member_bytes(kf.conf_file) if kf.conf_file else None

        dw, dh = kf.depth_width, kf.depth_height
        kf_step = 1 if dw <= 80 else step
        img_w = float(kf.intrinsics.get("width", dw)) or float(dw)
        img_h = float(kf.intrinsics.get("height", dh)) or float(dh)
        # ARCore depth shares the RGB optical axis but may have a different aspect ratio
        # (Pixel: 640x480 4:3 CPU image vs 160x90 16:9 depth). It is a uniform-scale
        # center crop, NOT an anisotropic stretch: s = max(dw/img_w, dh/img_h).
        s = max(dw / img_w, dh / img_h)
        crop_x = (img_w * s - dw) * 0.5
        crop_y = (img_h * s - dh) * 0.5
        fx = float(kf.intrinsics.get("fx", 500.0)) * s
        fy = float(kf.intrinsics.get("fy", 500.0)) * s
        # +0.5/-0.5 maps pixel-center conventions between resolutions
        cx = (float(kf.intrinsics.get("cx", img_w * 0.5)) + 0.5) * s - 0.5 - crop_x
        cy = (float(kf.intrinsics.get("cy", img_h * 0.5)) + 0.5) * s - 0.5 - crop_y

        cam_ar = kf.camera_position_arcore()
        rot = kf.camera_rotation_arcore()
        cam_bl = arcore_pose_to_blender_xyz(*cam_ar, floor_y=floor_y)

        for r in range(0, dh, kf_step):
            row_off = r * dw
            for c in range(0, dw, kf_step):
                idx = row_off + c
                if conf_bytes is not None and idx < len(conf_bytes):
                    if conf_bytes[idx] < min_confidence:
                        continue
                mm = struct.unpack_from("<H", depth_bytes, idx * 2)[0]
                d_m = mm * 0.001
                if d_m < min_depth_m or d_m > max_depth_m:
                    continue
                # ARCore camera space: +X right, +Y up, -Z forward
                x_cam = ((c - cx) / max(1e-6, fx)) * d_m
                y_cam = -((r - cy) / max(1e-6, fy)) * d_m
                z_cam = -d_m
                wx, wy, wz = _mat3_vec(rot, (x_cam, y_cam, z_cam))
                pt_bl = arcore_pose_to_blender_xyz(
                    cam_ar[0] + wx, cam_ar[1] + wy, cam_ar[2] + wz, floor_y=floor_y
                )
                points.append(pt_bl)
                rays.append((cam_bl, pt_bl))
                if len(points) >= max_points:
                    return points, rays

    return points, rays


def write_ply_xyz(
    points: list[tuple[float, float, float]],
    out_path: str | Path,
    colors: list[tuple[int, int, int]] | None = None,
) -> Path:
    """Write an ASCII PLY point cloud with XYZ+RGB (compatible with SpatialLM, Blender & CloudCompare)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    use_colors = colors is not None and len(colors) == len(points)
    with p.open("w", encoding="utf-8") as fh:
        fh.write(header)
        if use_colors and colors is not None:
            for (x, y, z), (r, g, b) in zip(points, colors):
                fh.write(f"{x:.4f} {y:.4f} {z:.4f} {int(r) & 255} {int(g) & 255} {int(b) & 255}\n")
        else:
            for x, y, z in points:
                fh.write(f"{x:.4f} {y:.4f} {z:.4f} 180 180 180\n")
    return p


def read_ply_xyz(path: str | Path) -> list[tuple[float, float, float]]:
    """Read an ASCII PLY point cloud into a list of (x, y, z) tuples."""
    p = Path(path)
    lines = p.read_text(encoding="utf-8").splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.strip() == "end_header":
            start = i + 1
            break
    pts: list[tuple[float, float, float]] = []
    for line in lines[start:]:
        parts = line.split()
        if len(parts) >= 3:
            pts.append((float(parts[0]), float(parts[1]), float(parts[2])))
    return pts


def _look_at_quat_arcore(
    cam_pos: tuple[float, float, float], target: tuple[float, float, float]
) -> tuple[float, float, float, float]:
    """Build ARCore camera-to-world quaternion (+X right, +Y up, -Z forward)."""
    fx = target[0] - cam_pos[0]
    fy = target[1] - cam_pos[1]
    fz = target[2] - cam_pos[2]
    fn = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
    # -Z camera axis points toward target -> +Z camera axis is -forward
    zx, zy, zz = -fx / fn, -fy / fn, -fz / fn
    # Up hint (0, 1, 0)
    rx = 1.0 * zz - 0.0 * zy
    ry = 0.0 * zx - 0.0 * zz
    rz = 0.0 * zy - 1.0 * zx
    rn = math.sqrt(rx * rx + ry * ry + rz * rz) or 1.0
    rx, ry, rz = rx / rn, ry / rn, rz / rn
    ux = zy * rz - zz * ry
    uy = zz * rx - zx * rz
    uz = zx * ry - zy * rx

    # Rotation matrix columns = (R, U, Z)
    m00, m01, m02 = rx, ux, zx
    m10, m11, m12 = ry, uy, zy
    m20, m21, m22 = rz, uz, zz
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    return (qx, qy, qz, qw)


def _ray_box_intersect(
    orig: tuple[float, float, float],
    direction: tuple[float, float, float],
    box: tuple[float, float, float, float, float, float],
) -> float | None:
    """Slab ray-AABB intersection returning nearest positive t or None."""
    bmin = (box[0], box[1], box[2])
    bmax = (box[3], box[4], box[5])
    tmin, tmax = 0.05, 10.0
    for i in range(3):
        d = direction[i]
        o = orig[i]
        if abs(d) < 1e-8:
            if o < bmin[i] or o > bmax[i]:
                return None
        else:
            t1 = (bmin[i] - o) / d
            t2 = (bmax[i] - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    return tmin if tmin >= 0.05 else None


def create_synthetic_chair_bundle(out_zip_path: str | Path, *, num_keyframes: int = 10) -> Path:
    """Create a realistic synthetic v2 capture bundle (room + open-leg chair + 3 ARCore anchors).

    Scene in Blender Z-up meters:
      - Floor at z=0.0m, back wall at y=2.6m (x in [-1.5, 1.5], z in [0, 2.4])
      - Open-leg chair centered at (0.0, 1.2):
          * Seat slab: x in [-0.28, 0.28], y in [0.92, 1.48], z in [0.42, 0.48] (0.42m open under-space!)
          * Backrest:  x in [-0.28, 0.28], y in [1.42, 1.48], z in [0.48, 0.92]
          * 4 thin corner legs from z=0.0 to z=0.42
      - 3 native ARCore anchors:
          * anchor_01 ("doorframe_corner_1"): static on back wall (-0.80, 2.58, 1.20)
          * anchor_02 ("doorframe_corner_2"): static on back wall (0.013, 2.58, 1.20)  -> 0.813m apart!
          * anchor_03 ("wall_outlet_01"):     static on back wall (0.95, 2.58, 0.45)
    """
    out_p = Path(out_zip_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    floor_y = -1.10

    # Scene boxes in Blender Z-up: (min_x, min_y, min_z, max_x, max_y, max_z)
    boxes_bl = [
        (-1.8, -0.5, -0.05, 1.8, 2.8, 0.0),      # Floor
        (-1.8, 2.55, 0.0, 1.8, 2.65, 2.40),      # Back wall
        (-0.28, 0.92, 0.42, 0.28, 1.48, 0.48),   # Chair seat slab (0.42m open underneath!)
        (-0.28, 1.42, 0.48, 0.28, 1.48, 0.92),   # Chair backrest
        (-0.26, 0.94, 0.0, -0.21, 0.99, 0.42),   # Leg FL
        (0.21, 0.94, 0.0, 0.26, 0.99, 0.42),     # Leg FR
        (-0.26, 1.41, 0.0, -0.21, 1.46, 0.42),   # Leg BL
        (0.21, 1.41, 0.0, 0.26, 1.46, 0.42),     # Leg BR
    ]

    # Convert boxes to ARCore Y-up: (ax = bx, ay = bz + floor_y, az = -by)
    boxes_ar = [
        (b[0], b[2] + floor_y, -b[4], b[3], b[5] + floor_y, -b[1])
        for b in boxes_bl
    ]

    # 3 static anchors (Blender XYZ -> ARCore XYZ)
    anchors_bl = [
        ("anchor_01", "doorframe_corner_1", (-0.80, 2.55, 1.20)),
        ("anchor_02", "doorframe_corner_2", (0.013, 2.55, 1.20)),
        ("anchor_03", "wall_outlet_01", (0.95, 2.55, 0.45)),
    ]

    dw, dh = 40, 30
    fx, fy, cx, cy = 32.0, 32.0, 20.0, 15.0
    # Tiny valid 1x1 JPEG stub so bundle structure mirrors real phone output
    tiny_jpeg = (
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c"
        b"\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c"
        b" $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x0b\x08\x00\x01\x00\x01"
        b"\x01\x01\x11\x00\xff\xc4\x00\x14\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x00\x00\x00\x00\x00\x00\x09\xff\xc4\x00\x14\x10\x01\x00\x00\x00\x00\x00\x00"
        b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xda\x00\x08\x01\x01\x00\x00?\x00"
        b"\xd2\xcf \xff\xd9"
    )

    poses_lines: list[str] = []
    with zipfile.ZipFile(out_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(num_keyframes):
            t_frac = i / max(1, num_keyframes - 1)
            # Orbit in front of the chair, dipping low on half the frames to see UNDER the chair!
            angle = -0.85 + 1.70 * t_frac
            cam_bl_x = 1.35 * math.sin(angle)
            cam_bl_y = 1.20 - 1.35 * math.cos(angle)
            cam_bl_z = 0.28 if (i % 2 == 1) else 1.15
            cam_ar = (cam_bl_x, cam_bl_z + floor_y, -cam_bl_y)
            target_ar = (0.0, (0.30 if i % 2 == 1 else 0.75) + floor_y, -1.55)
            qx, qy, qz, qw = _look_at_quat_arcore(cam_ar, target_ar)
            rot = quat_to_rot_matrix(qx, qy, qz, qw)

            depth_buf = bytearray(dw * dh * 2)
            conf_buf = bytearray(dw * dh)
            for r in range(dh):
                for c in range(dw):
                    vx = (c - cx) / fx
                    vy = -(r - cy) / fy
                    vz = -1.0
                    vn = math.sqrt(vx * vx + vy * vy + vz * vz)
                    ray_dir = _mat3_vec(rot, (vx / vn, vy / vn, vz / vn))
                    best_t: float | None = None
                    for box in boxes_ar:
                        hit_t = _ray_box_intersect(cam_ar, ray_dir, box)
                        if hit_t is not None and (best_t is None or hit_t < best_t):
                            best_t = hit_t
                    if best_t is not None:
                        # Convert Euclidean ray distance to Z-depth along optical axis
                        z_depth = best_t * (1.0 / vn)
                        mm = max(0, min(65535, int(round(z_depth * 1000.0))))
                        struct.pack_into("<H", depth_buf, (r * dw + c) * 2, mm)
                        conf_buf[r * dw + c] = 220

            kf_id = f"kf_{i + 1:04d}"
            rgb_rel = f"frames/{kf_id}.jpg"
            depth_rel = f"depth/{kf_id}_depth.bin"
            conf_rel = f"depth/{kf_id}_conf.bin"
            zf.writestr(rgb_rel, tiny_jpeg)
            zf.writestr(depth_rel, bytes(depth_buf))
            zf.writestr(conf_rel, bytes(conf_buf))

            # Log live ARCore anchor poses with tiny realistic millimeter jitter (~2mm)
            active_anchors = []
            for aid, lbl, (bx, by, bz) in anchors_bl:
                jitter = 0.002 * math.sin(i * 1.3 + len(aid))
                active_anchors.append(
                    {
                        "anchor_id": aid,
                        "label": lbl,
                        "tracking_state": "TRACKING",
                        "tx": round(bx + jitter, 5),
                        "ty": round(bz + floor_y, 5),
                        "tz": round(-by, 5),
                        "qx": 0.0,
                        "qy": 0.0,
                        "qz": 0.0,
                        "qw": 1.0,
                    }
                )

            poses_lines.append(
                json.dumps(
                    {
                        "kf_id": kf_id,
                        "index": i + 1,
                        "timestamp_ns": 1_000_000_000 + i * 500_000_000,
                        "manual_snap": i in (0, num_keyframes - 1),
                        "tracking_state": "TRACKING",
                        "rgb_file": rgb_rel,
                        "depth_file": depth_rel,
                        "conf_file": conf_rel,
                        "depth_width": dw,
                        "depth_height": dh,
                        "depth_mode": "raw_16bit_mm",
                        "intrinsics": {
                            "fx": fx,
                            "fy": fy,
                            "cx": cx,
                            "cy": cy,
                            "width": dw,
                            "height": dh,
                        },
                        "camera_pose": {
                            "tx": round(cam_ar[0], 5),
                            "ty": round(cam_ar[1], 5),
                            "tz": round(cam_ar[2], 5),
                            "qx": round(qx, 6),
                            "qy": round(qy, 6),
                            "qz": round(qz, 6),
                            "qw": round(qw, 6),
                        },
                        "active_anchors": active_anchors,
                    }
                )
            )

        zf.writestr("poses.jsonl", "\n".join(poses_lines) + "\n")
        zf.writestr(
            "anchors_raw.json",
            json.dumps(
                {
                    "floor_y_arcore": floor_y,
                    "anchors": [
                        {
                            "anchor_id": aid,
                            "label": lbl,
                            "created_keyframe": 1,
                            "tracking_state": "TRACKING",
                            "tx": bx,
                            "ty": bz + floor_y,
                            "tz": -by,
                            "qx": 0.0,
                            "qy": 0.0,
                            "qz": 0.0,
                            "qw": 1.0,
                        }
                        for aid, lbl, (bx, by, bz) in anchors_bl
                    ],
                    "planes": [
                        {
                            "type": "HORIZONTAL_UPWARD_FACING",
                            "extent_x": 3.6,
                            "extent_z": 3.3,
                            "center_xyz": [0.0, floor_y, -1.15],
                        }
                    ],
                },
                indent=2,
            ),
        )
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema_version": "doom_capture_v2",
                    "session_id": "synthetic_chair_room",
                    "coord_system": "arcore_y_up_right_handed",
                    "device_model": "Synthetic Pixel 8a",
                    "android_sdk": 35,
                    "keyframe_count": num_keyframes,
                    "anchor_count": len(anchors_bl),
                    "floor_y_arcore": floor_y,
                },
                indent=2,
            ),
        )

    return out_p
