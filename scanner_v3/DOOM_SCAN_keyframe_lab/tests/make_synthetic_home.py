"""Renders a small fake apartment and writes v3 scan zips, so the lab can be tested with known answers.

It has two identical doors, two identical sinks in different rooms, bare walls, night lighting,
motion blur, tracking drift and world shifts.
"""
from __future__ import annotations

import ctypes
import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

C = r"""
#include <math.h>
void render(int nq,const double*q,const unsigned char*tex,int ts,int w,int h,const double*K,const double*R,const double*c,float*depth,float*rgb){
 for(int y=0;y<h;y++)for(int x=0;x<w;x++){double a=(x+.5-K[2])/K[0],b=(y+.5-K[3])/K[1];
  double d[3];for(int i=0;i<3;i++)d[i]=R[i*3]*a+R[i*3+1]*b+R[i*3+2];
  double best=1e9;int bi=-1;double bu=0,bv=0;
  for(int i=0;i<nq;i++){const double*o=q+i*13,*u=o+3,*v=o+6,*n=o+9;double dn=d[0]*n[0]+d[1]*n[1]+d[2]*n[2];if(fabs(dn)<1e-9)continue;
   double t=((o[0]-c[0])*n[0]+(o[1]-c[1])*n[1]+(o[2]-c[2])*n[2])/dn;if(t<.05||t>=best)continue;
   double p[3];for(int k=0;k<3;k++)p[k]=c[k]+t*d[k]-o[k];
   double uu=(p[0]*u[0]+p[1]*u[1]+p[2]*u[2])/(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);if(uu<0||uu>1)continue;
   double vv=(p[0]*v[0]+p[1]*v[1]+p[2]*v[2])/(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);if(vv<0||vv>1)continue;best=t;bi=i;bu=uu;bv=vv;}
  int k=y*w+x;depth[k]=bi<0?0:best;if(bi<0){rgb[3*k]=rgb[3*k+1]=rgb[3*k+2]=0;continue;}
  double fx=bu*(ts-1),fy=bv*(ts-1);int ix=fx,iy=fy;if(ix>ts-2)ix=ts-2;if(iy>ts-2)iy=ts-2;double ax=fx-ix,ay=fy-iy;
  const unsigned char*T=tex+(long)q[bi*13+12]*ts*ts*3;
  for(int j=0;j<3;j++){double s=(T[(iy*ts+ix)*3+j]*(1-ax)+T[(iy*ts+ix+1)*3+j]*ax)*(1-ay)+(T[((iy+1)*ts+ix)*3+j]*(1-ax)+T[((iy+1)*ts+ix+1)*3+j]*ax)*ay;rgb[3*k+j]=s;}}}
"""
TS = 512
W, H = 960, 540
FOCAL = 700.0


def _lib():
    d = Path(tempfile.mkdtemp())
    (d / "r.c").write_text(C)
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(d / "r.c"), "-o", str(d / "r.so"), "-lm"], check=True)
    return ctypes.CDLL(str(d / "r.so"))


class Home:
    def __init__(self, seed: int = 3, posters: bool = True, moved: bool = False):
        self.lib = _lib()
        self.rng = np.random.default_rng(seed)
        self.quads, self.tex, self.names = [], [], []
        plain = self._plain((205, 210, 212)); wood = self._wood(); door = self._door(); ceil = self._plain((235, 235, 235))
        walls = [((0, 0), (8, 0)), ((8, 0), (8, 6)), ((8, 6), (0, 6)), ((0, 6), (0, 0)),
                 ((4, 0), (4, 2.2)), ((4, 3.2), (4, 6)), ((4, 3.6), (6.0, 3.6)), ((7.0, 3.6), (8, 3.6))]
        self.walls = walls
        for a, b in walls:
            self._add([*a, 0], [b[0] - a[0], b[1] - a[1], 0], [0, 0, 2.5], plain, "wall")
        for i in range(4):
            for j in range(3):
                self._add([i * 2, j * 2, 0], [2, 0, 0], [0, 2, 0], wood, "floor")
        self._add([0, 0, 2.5], [8, 0, 0], [0, 6, 0], ceil, "ceiling")
        # Two identical doors with the same surroundings, in different rooms.
        self._add([0.02, 1.2, 0], [0, 0.85, 0], [0, 0, 2.05], door, "door A")
        self._add([4.02, 0.9, 0], [0, 0.85, 0], [0, 0, 2.05], door, "door B")
        # The same sink twice: one beside the kitchen poster, one in the far room.
        sink = self._art()
        self._add([3.4, 0.02, 0.7], [-0.8, 0, 0], [0, 0, 0.6], sink, "sink K")
        self._add([6.3, 5.98, 0.7], [0.8, 0, 0], [0, 0, 0.6], sink, "sink B")
        if posters:
            for o, u, h in [([1.2, 0.02, 1.0], [0.8, 0, 0], 0.7), ([0.02, 3.6, 1.1], [0, 0.9, 0], 0.7), ([2.2, 5.98, 1.1], [0.9, 0, 0], 0.8),
                            ([3.98, 4.6, 1.2], [0, 0.6, 0], 0.6), ([6.2, 0.02, 1.1], [0.9, 0, 0], 0.7), ([7.98, 1.6, 1.1], [0, 0.7, 0], 0.7),
                            ([5.0, 5.98, 1.0], [0.8, 0, 0], 0.8), ([7.98, 4.6, 1.0], [0, 0.7, 0], 0.8), ([4.6, 3.58, 1.2], [0.7, 0, 0], 0.6)]:
                self._add(o, u, [0, 0, h], self._art(), "poster")
        d = np.array([0.7, -0.5, 0]) if moved else np.zeros(3)
        self._box(np.array([1.5, 4.6, 0.0]) + d, (1.0, 0.7, 0.75), self._art(), "movable box")
        self._box(np.array([6.4, 1.6, 0.0]), (0.8, 0.6, 0.5), self._art(), "fixed bench")
        self.q = np.array(self.quads, np.float64)
        self.t = np.array(self.tex, np.uint8)

    def _tex(self, a):
        self.tex.append(cv2.resize(a, (TS, TS), interpolation=cv2.INTER_AREA)); return len(self.tex) - 1

    def _plain(self, c):
        return self._tex(np.full((TS, TS, 3), c, np.uint8))

    def _wood(self):
        n = cv2.resize(self.rng.normal(0, 1, (64, 6)), (TS, TS), interpolation=cv2.INTER_CUBIC)
        a = np.array([60, 85, 120]) + n[..., None] * 9
        a[:: TS // 12] -= 25
        return self._tex(a.clip(0, 255).astype(np.uint8))

    def _door(self):
        a = np.full((820, 340, 3), 180, np.uint8)
        for y in (60, 440):
            for x in (40, 190):
                cv2.rectangle(a, (x, y), (x + 110, y + 320), (120, 125, 130), 6)
                cv2.rectangle(a, (x + 16, y + 16), (x + 94, y + 304), (215, 215, 215), 4)
        cv2.circle(a, (310, 400), 13, (30, 40, 50), -1); cv2.rectangle(a, (298, 430), (322, 470), (60, 60, 70), -1)
        cv2.putText(a, "2B", (130, 40), 0, 1.0, (40, 40, 40), 3)
        return self._tex(a)

    def _art(self):
        a = np.full((TS, TS, 3), self.rng.integers(60, 220, 3), np.uint8)
        for _ in range(55):
            p, q = self.rng.integers(0, TS, 2).tolist(), self.rng.integers(0, TS, 2).tolist()
            c = self.rng.integers(0, 255, 3).tolist()
            k = self.rng.integers(0, 3)
            if k == 0: cv2.circle(a, p, int(self.rng.integers(6, 70)), c, -1, cv2.LINE_AA)
            elif k == 1: cv2.rectangle(a, p, (p[0] + 60, p[1] + 34), c, -1)
            else: cv2.line(a, p, q, c, int(self.rng.integers(2, 9)), cv2.LINE_AA)
        return self._tex(a)

    def _add(self, o, u, v, tex, name):
        u, v = np.array(u, float), np.array(v, float)
        n = np.cross(u, v)
        self.quads.append([*o, *u, *v, *(n / np.linalg.norm(n)), tex]); self.names.append(name)

    def _box(self, o, s, tex, name):
        x, y, z = s; o = np.array(o, float)
        for p, u, v in [((0, 0, 0), (x, 0, 0), (0, 0, z)), ((x, 0, 0), (0, y, 0), (0, 0, z)), ((x, y, 0), (-x, 0, 0), (0, 0, z)),
                        ((0, y, 0), (0, -y, 0), (0, 0, z)), ((0, 0, z), (x, 0, 0), (0, y, 0))]:
            self._add(o + p, u, v, tex, name)

    def render(self, R, c, w=W, h=H, f=FOCAL):
        K = np.array([f * w / W, f * w / W, w / 2, h / 2])
        depth, rgb = np.zeros(w * h, np.float32), np.zeros(w * h * 3, np.float32)
        P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        R, c = np.ascontiguousarray(R, np.float64), np.ascontiguousarray(c, np.float64)
        self.lib.render(len(self.q), P(self.q), P(self.t), TS, w, h, P(K), P(R), P(c), P(depth), P(rgb))
        return depth.reshape(h, w), rgb.reshape(h, w, 3)


ROUTE = [(1.2, 1.0), (3.0, 1.2), (3.0, 2.7), (1.0, 2.9), (0.9, 5.2), (3.2, 5.3), (3.2, 2.7), (4.8, 2.7), (5.2, 1.0), (7.3, 0.9), (7.3, 2.8),
         (6.5, 3.0), (6.5, 4.6), (4.9, 5.1), (7.3, 5.2), (6.5, 4.4), (6.5, 3.0), (4.8, 2.7), (3.0, 2.7), (1.6, 1.4)]


def wander(seed: int, legs: int = 17) -> list:
    """A random walk along the same connected spots, as a player might move."""
    rng = np.random.default_rng(seed)
    spots = sorted(set(ROUTE)); link = {a: set() for a in spots}
    for a, b in zip(ROUTE[:-1], ROUTE[1:]):
        link[a].add(b); link[b].add(a)
    out = [spots[rng.integers(len(spots))]]
    while len(out) < legs:
        go = sorted(link[out[-1]] - ({out[-2]} if len(out) > 1 and len(link[out[-1]]) > 1 else set()))
        out.append(go[rng.integers(len(go))])
    return out


def camera_path(reverse: bool, seed: int, hz: int = 30, route=None, pace: float = 0.7, turn: float = 45.0):
    """Walk the route, pausing at each point to pan around, phone held upright."""
    rng = np.random.default_rng(seed)
    ROUTE = route or globals()["ROUTE"]
    pts = np.array(ROUTE[::-1] if reverse else ROUTE, float) + rng.normal(0, 0.07, (len(ROUTE), 2))
    P, yaw, pitch, walking = [], [], [], []
    y = np.arctan2(*(pts[1] - pts[0])[::-1])
    for a, b in zip(pts[:-1], pts[1:]):
        want = np.arctan2(*(b - a)[::-1])
        swing = (want - y + np.pi) % (2 * np.pi) - np.pi
        n = max(int(abs(swing) / np.radians(turn) * hz), 1)
        for k in range(n):
            s = (k + 1) / n
            P.append(a + 0.12 * np.array([np.sin(6 * s), 1 - np.cos(6 * s)])); yaw.append(y + swing * s); pitch.append(-0.25 - 0.1 * np.sin(5 * s)); walking.append(False)
        y = want
        n = max(int(np.linalg.norm(b - a) / pace * hz), 1)
        for k in range(n):
            s = (k + 1) / n
            P.append(a + (b - a) * s); yaw.append(y + 0.5 * np.sin(s * 5)); pitch.append(-0.2 - 0.2 * np.sin(s * 4)); walking.append(True)
    P = np.array(P)
    k = np.ones(9) / 9
    P = np.stack([np.convolve(np.pad(P[:, i], 4, "edge"), k, "valid") for i in range(2)], 1)
    z = 1.40 + 0.03 * np.sin(np.arange(len(P)) * 0.35) + rng.normal(0, 0.002, len(P))
    return np.c_[P, z], np.array(yaw), np.array(pitch), walking


def _rot(yaw, pitch):
    """Camera (OpenCV axes) to world, phone upright: the sensor's long side is vertical."""
    f = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    right = np.array([np.sin(yaw), -np.cos(yaw), 0])
    down = np.cross(f, right)
    return np.stack([down, -right, f], 1)


def _quat(R):
    w = np.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-3:
        return (R[2, 1] - R[1, 2]) / 4 / w, (R[0, 2] - R[2, 0]) / 4 / w, (R[1, 0] - R[0, 1]) / 4 / w, w
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
    q = [0.0] * 4; q[i] = s / 4; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s; q[3] = (R[k, j] - R[j, k]) / s
    return tuple(q)


def _json(P):
    q = _quat(P[:3, :3])
    return dict(tx=P[0, 3], ty=P[1, 3], tz=P[2, 3], qx=q[0], qy=q[1], qz=q[2], qw=q[3])


def record(home: Home, out: Path, label: str, seed: int, reverse=False, night=False, shifts=True, drift=1.0, **path) -> dict:
    """Write one scan zip. Returns the true camera poses for checking."""
    rng = np.random.default_rng(seed)
    P, yaw, pitch, walking = camera_path(reverse, seed, **path)
    M2A = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    CV = np.diag([1.0, -1.0, -1.0])
    n = len(P)
    true = []
    for i in range(n):
        T = np.eye(4); T[:3, :3] = M2A @ _rot(yaw[i], pitch[i]) @ CV; T[:3, 3] = M2A @ P[i]; true.append(T)
    # ARCore's world: an arbitrary start pose, slow drift, and sudden moves of the whole world.
    def yawT(a, t):
        T = np.eye(4); c, s = np.cos(a), np.sin(a); T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]; T[:3, 3] = t; return T
    world = yawT(rng.uniform(-3, 3), [*rng.uniform(-3, 3, 1), -1.3, *rng.uniform(-3, 3, 1)])
    slow = [np.eye(4)]
    bias = rng.normal(0, 1)
    for i in range(1, n):
        step = np.linalg.norm(P[i] - P[i - 1])
        slow.append(slow[-1] @ yawT(np.radians(0.06) * step * bias * drift + rng.normal(0, 2e-5), rng.normal(0, 0.004, 3) * np.sqrt(step) * [1, 0.2, 1] * drift))
    jump_at = {int(n * 0.35): yawT(0.06, [0.4, 0.02, -0.5]), int(n * 0.7): yawT(-0.04, [-0.6, -0.01, 0.3])} if shifts else {}
    J = [np.eye(4)]
    for i in range(1, n):
        J.append(jump_at[i] @ J[-1] if i in jump_at else J[-1])
    est = [J[i] @ world @ slow[i] @ true[i] for i in range(n)]
    anchors, ref = {}, []
    for i in range(n):
        near = min(anchors, key=lambda a: np.linalg.norm((J[i] @ anchors[a])[:3, 3] - est[i][:3, 3]), default=None)
        if near is None or np.linalg.norm((J[i] @ anchors[near])[:3, 3] - est[i][:3, 3]) > 2.0:
            near = len(anchors) + 1
            T = np.eye(4); T[:3, 3] = est[i][:3, 3]; anchors[near] = np.linalg.inv(J[i]) @ T
        ref.append(near)
    rows, track, walk, events, kept = [], ["t_ns,mode,segment,anchor,ax,ay,az,aqx,aqy,aqz,aqw,wx,wy,wz,wqx,wqy,wqz,wqw,floor_y"], [], [], []
    buf = io.BytesIO()
    floor = lambda i: float((J[i] @ world)[1, 3])
    with zipfile.ZipFile(buf, "w") as z:
        last = -99
        for i in range(n):
            t = 10**12 + int(i / 30 * 1e9)
            rel = np.linalg.inv(J[i] @ anchors[ref[i]]) @ est[i]
            a, b = _json(rel), _json(est[i])
            k = ("tx", "ty", "tz", "qx", "qy", "qz", "qw")
            track.append(",".join([str(t), "WALK" if walking[i] else "STAND", "0", str(ref[i])] + [f"{a[x]:.6f}" for x in k] + [f"{b[x]:.6f}" for x in k] + [f"{floor(i):.4f}"]))
            if i in jump_at:
                events.append(dict(timestamp_ns=t, type="WORLD_SHIFT", metres=0.6, degrees=3, segment=0))
            if walking[i] and i % 4 == 0:
                walk.append(dict(timestamp_ns=t, tx=b["tx"], ty=b["ty"], tz=b["tz"], anchor=ref[i], pose_in_anchor=a))
            moved = last < 0 or np.linalg.norm(P[i] - P[last]) > 0.15 or abs(yaw[i] - yaw[last]) + abs(pitch[i] - pitch[last]) > 0.21
            if not moved or i - last < 8:
                continue
            spin = abs(yaw[i] - yaw[max(i - 1, 0)]) * 30
            last = i
            R = _rot(yaw[i], pitch[i])
            _, rgb = home.render(R, P[i])
            gain = 0.45 if night else 1.0
            img = rgb * gain * (np.array([0.75, 0.95, 1.1]) if night else 1.0) * rng.uniform(0.9, 1.1)
            blur = spin * 0.012 * FOCAL
            if blur > 1.5:
                img = cv2.blur(img, (1, int(blur)))  # turning smears along the sensor's short side
            img = img + rng.normal(0, 7 if night else 3, img.shape)
            id_ = f"kf_{len(rows) + 1:04d}"
            z.writestr(f"frames/{id_}.jpg", cv2.imencode(".jpg", img.clip(0, 255).astype(np.uint8), [1, 88])[1].tobytes())
            d, _ = home.render(R, P[i], 160, 90)
            sm = (d * (1 + 0.02 * cv2.resize(rng.normal(0, 1, (9, 16)), (160, 90))) * 1000).clip(0, 65535).astype("<u2")
            z.writestr(f"depth/{id_}_smooth.bin", sm.tobytes())
            rows.append(dict(kf_id=id_, index=len(rows) + 1, timestamp_ns=t, tracking_state="TRACKING", mode="WALK" if walking[i] else "STAND", segment=0,
                             rgb_file=f"frames/{id_}.jpg", blur_px=blur, camera_pose=b, ref_anchor=ref[i], pose_in_anchor=a, depth_file=None, conf_file=None,
                             depth_width=0, depth_height=0, depth_mode="none", smooth_file=f"depth/{id_}_smooth.bin", smooth_width=160, smooth_height=90,
                             intrinsics=dict(fx=FOCAL, fy=FOCAL, cx=W / 2, cy=H / 2, width=W, height=H), image_to_depth_uv=[0, 0, 1, 0, 0, 1]))
            kept.append(i)
        lines = lambda r: "\n".join(json.dumps(x) for x in r) + "\n"
        z.writestr("poses.jsonl", lines(rows)); z.writestr("track.csv", "\n".join(track) + "\n")
        z.writestr("walkable_trace.jsonl", lines(walk)); z.writestr("events.jsonl", lines(events) if events else "")
        z.writestr("anchors_raw.json", json.dumps(dict(floor_y_arcore=floor(n - 1), planes=[], anchors=[dict(_json(J[-1] @ anchors[k]), id=k, anchor_id=f"ref_{k}", label="reference") for k in anchors])))
        z.writestr("manifest.json", json.dumps(dict(schema_version="doom_capture_v3", session_id=label, label=label, floor_y_arcore=floor(n - 1), device_model="synthetic", keyframe_count=len(rows))))
    out.write_bytes(buf.getvalue())
    return dict(P=P, yaw=yaw, pitch=pitch, frames=kept, home=home)
