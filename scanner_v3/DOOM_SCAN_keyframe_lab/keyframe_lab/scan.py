"""Load a DOOM Anchors scan (schema doom_capture_v3) into one consistent map frame.

Map frame: metres, Z up, floor at z = 0. x = ARCore x, y = -ARCore z, z = ARCore y - floor.
Camera frame here is the OpenCV one: x right, y down, z forward.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

A2M = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # ARCore world axes -> map axes
CV = np.diag([1.0, -1.0, -1.0])  # OpenCV camera -> ARCore camera


def rigid(p: dict) -> np.ndarray:
    """Pose dict to 4x4."""
    x, y, z, w = (float(p[k]) for k in ("qx", "qy", "qz", "qw"))
    n = (x * x + y * y + z * z + w * w) ** 0.5
    x, y, z, w = x / n, y / n, z / n, w / n
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = [float(p[k]) for k in ("tx", "ty", "tz")]
    return m


class Frame:
    """One photo. R, t map OpenCV camera coordinates into the map."""

    def __init__(self, scan: "Scan", row: dict, R: np.ndarray, t: np.ndarray):
        self.scan, self.row, self.R, self.t = scan, row, R, t
        self.id = row["kf_id"]
        self.time = row["timestamp_ns"] / 1e9
        self.segment = int(row.get("segment", 0))
        i = row["intrinsics"]
        self.K = np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1.0]])
        self.size = (int(i["width"]), int(i["height"]))
        self.blur = float(row.get("blur_px", 0.0))

    def image(self) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.scan.read(self.row["rgb_file"]), np.uint8), cv2.IMREAD_COLOR)

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = (np.asarray(X) - self.t) @ self.R
        z = c[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = c[:, :2] / z[:, None] * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]
        return uv, z

    def _photo_pixels(self, w: int, h: int) -> np.ndarray:
        """Photo pixel for the centre of every depth pixel."""
        c, r = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
        uv = self.row.get("image_to_depth_uv")
        W, H = self.size
        if uv:
            o = np.array(uv[0:2])
            M = np.stack([(np.array(uv[2:4]) - o) / W, (np.array(uv[4:6]) - o) / H], 1)
            return (np.stack([c, r], -1) - o) @ np.linalg.inv(M).T
        s = max(w / W, h / H)  # older scans: assume a centred crop
        return np.stack([(c * w - w / 2) / s + W / 2, (r * h - h / 2) / s + H / 2], -1)

    def points(self, kind: str = "smooth", stride: int = 3, max_m: float = 4.0, min_conf: int = 100) -> np.ndarray:
        """Depth as map points. kind 'raw' uses only confident pixels; 'smooth' covers more but is less exact."""
        row = self.row
        name = row.get("smooth_file") if kind == "smooth" else row.get("depth_file")
        if not name:
            return np.zeros((0, 3))
        w, h = (row["smooth_width"], row["smooth_height"]) if kind == "smooth" else (row["depth_width"], row["depth_height"])
        d = np.frombuffer(self.scan.read(name), "<u2").reshape(h, w) / 1000.0
        ok = (d > 0.3) & (d < max_m)
        R, t = self.R, self.t
        if kind == "raw":
            if row.get("conf_file"):
                ok &= np.frombuffer(self.scan.read(row["conf_file"]), np.uint8).reshape(h, w) >= min_conf
            if row.get("depth_pose_in_anchor") and row.get("ref_anchor") is not None:
                R, t = self.scan.to_map(self.scan.anchors[int(row["ref_anchor"])] @ rigid(row["depth_pose_in_anchor"]))
        keep = np.zeros_like(ok)
        keep[::stride, ::stride] = True
        ok &= keep
        px = self._photo_pixels(w, h)[ok]
        z = d[ok]
        cam = np.stack([(px[:, 0] - self.K[0, 2]) / self.K[0, 0] * z, (px[:, 1] - self.K[1, 2]) / self.K[1, 1] * z, z], 1)
        return cam @ R.T + t


class Scan:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path)
        self.manifest = json.loads(self.read("manifest.json"))
        self.label = self.manifest.get("label", self.path.stem)
        raw = json.loads(self.read("anchors_raw.json"))
        self.floor_y = float(self.manifest.get("floor_y_arcore", 0.0))
        self.anchors = {int(a["id"]): rigid(a) for a in raw["anchors"] if "id" in a}
        self.frames: list[Frame] = []
        for line in self.read("poses.jsonl").decode().splitlines():
            row = json.loads(line)
            P = rigid(row["camera_pose"])
            if row.get("ref_anchor") is not None and int(row["ref_anchor"]) in self.anchors:
                # Final anchor pose x pose in anchor: undoes any mid-scan move of ARCore's world.
                P = self.anchors[int(row["ref_anchor"])] @ rigid(row["pose_in_anchor"])
            self.frames.append(Frame(self, row, *self.to_map(P)))
        self.events = self._jsonl("events.jsonl")
        self.walk = []  # (time, map position, heading unit xy)
        for r in self._jsonl("walkable_trace.jsonl"):
            P = rigid({**r, "qx": 0, "qy": 0, "qz": 0, "qw": 1})
            if r.get("anchor") is not None and int(r["anchor"]) in self.anchors:
                P = self.anchors[int(r["anchor"])] @ rigid(r["pose_in_anchor"])
            R, t = self.to_map(P)
            self.walk.append((r["timestamp_ns"] / 1e9, t, R[:2, 2]))
        self.marks = []
        for r in self._jsonl("marks.jsonl"):
            if int(r["anchor"]) in self.anchors:
                self.marks.append(self.to_map(self.anchors[int(r["anchor"])] @ rigid(r["pose_in_anchor"]))[1])
        self.track = self._track()

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "zip"}

    def __setstate__(self, d):
        self.__dict__.update(d)
        self.zip = zipfile.ZipFile(self.path)

    def _names(self) -> set[str]:
        return set(self.zip.namelist())

    def read(self, name: str) -> bytes:
        return self.zip.read(name)

    def _jsonl(self, name: str) -> list[dict]:
        return [json.loads(x) for x in self.read(name).decode().splitlines() if x] if name in self._names() else []

    def to_map(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = A2M @ P[:3, 3]
        t[2] -= self.floor_y
        return A2M @ P[:3, :3] @ CV, t

    def _track(self) -> dict:
        """Every tracked frame: what the phone would know from ARCore alone while playing."""
        out: dict = {"t": [], "R": [], "p": [], "seg": [], "R_raw": [], "p_raw": []}
        if "track.csv" not in self._names():
            return out
        for line in self.read("track.csv").decode().splitlines()[1:]:
            v = line.split(",")
            if len(v) < 19:
                continue
            keys = ("tx", "ty", "tz", "qx", "qy", "qz", "qw")
            rel, world = dict(zip(keys, v[4:11])), dict(zip(keys, v[11:18]))
            if int(v[3]) not in self.anchors:
                continue
            R, p = self.to_map(self.anchors[int(v[3])] @ rigid(rel))
            Rw, pw = self.to_map(rigid(world))
            for k, x in zip(("t", "seg", "R", "p", "R_raw", "p_raw"), (int(v[0]) / 1e9, int(v[2]), R, p, Rw, pw)):
                out[k].append(x)
        return {k: np.array(v) for k, v in out.items()}


def yaw_of(R: np.ndarray) -> float:
    """Heading of a near-vertical-axis rotation, radians."""
    return float(np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1]))


def rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
