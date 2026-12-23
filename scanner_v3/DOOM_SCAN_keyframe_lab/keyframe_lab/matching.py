"""Photo matching: features, 3D landmarks from the map scan, and position from matches."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .scan import Frame, Scan, rz, wrap, yaw_of

MAX_LONG_SIDE = 1280
MAX_SPREAD_M = 0.06
MAX_SPREAD_RAD = 0.035
_sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.02)


def features(frame: Frame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel positions, RootSIFT descriptors, grey image."""
    g = cv2.cvtColor(frame.image(), cv2.COLOR_BGR2GRAY)
    s = min(1.0, MAX_LONG_SIDE / max(g.shape))
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    small = cv2.createCLAHE(2.0, (8, 8)).apply(small)
    k, d = _sift.detectAndCompute(small, None)
    if d is None or not len(k):
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32), g
    d = np.sqrt(d / (np.abs(d).sum(1, keepdims=True) + 1e-9)).astype(np.float32)
    return np.array([p.pt for p in k]) / s, d, g


@dataclass
class Fix:
    """Where a photo from the test scan lands in the map scan: X_map = Rz(yaw) X_test + t."""

    frame: int
    voter: int  # the stored photo that contributed most
    yaw: float
    t: np.ndarray
    inliers: int
    error_px: float

    def move(self, p: np.ndarray) -> np.ndarray:
        return rz(self.yaw) @ p + self.t


class Landmarks:
    """Every point of the map scan that several photos agree on: 3D position, look, and which photo saw it."""

    def __init__(self, scan: Scan):
        self.scan = scan
        self.feats = [features(f) for f in scan.frames]
        X, D, F = [], [], []
        for i in range(len(scan.frames)):
            x, ok = self._triangulate(i)
            X.append(x[ok]); D.append(self.feats[i][1][ok]); F.append(np.full(ok.sum(), i))
        self.X, self.D, self.F = np.concatenate(X), np.concatenate(D), np.concatenate(F)

    def _partners(self, i: int, n: int = 5) -> list[int]:
        fs, a = self.scan.frames, self.scan.frames[i]
        out = []
        for j, b in enumerate(fs):
            base = np.linalg.norm(a.t - b.t)
            if j == i or a.segment != b.segment or not 0.06 < base < 1.2 or a.R[:, 2] @ b.R[:, 2] < 0.8:
                continue
            out.append((abs(base - 0.3) + 0.02 * abs(a.time - b.time), j))
        return [j for _, j in sorted(out)[:n]]

    def _triangulate(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """3D positions from pairs of photos whose relative pose ARCore already knows."""
        a, (pa, da, _) = self.scan.frames[i], self.feats[i]
        n = len(pa)
        guesses: list[list[np.ndarray]] = [[] for _ in range(n)]
        ray_a = np.c_[(pa - a.K[:2, 2]) / [a.K[0, 0], a.K[1, 1]], np.ones(n)] @ a.R.T if n else np.zeros((0, 3))
        for j in self._partners(i):
            b, (pb, db, _) = self.scan.frames[j], self.feats[j]
            if len(pb) < 2 or n < 2:
                continue
            S = da @ db.T
            best = np.argpartition(-S, 1, axis=1)[:, :2]
            v = np.take_along_axis(S, best, 1)
            order = np.argsort(-v, 1)
            best, v = np.take_along_axis(best, order, 1), np.take_along_axis(v, order, 1)
            dist = np.sqrt(np.maximum(2 - 2 * v, 0))
            ok = np.nonzero(dist[:, 0] < 0.8 * dist[:, 1])[0]
            if not len(ok):
                continue
            q = pb[best[ok, 0]]
            u = ray_a[ok] / np.linalg.norm(ray_a[ok], axis=1, keepdims=True)
            w = np.c_[(q - b.K[:2, 2]) / [b.K[0, 0], b.K[1, 1]], np.ones(len(q))] @ b.R.T
            w /= np.linalg.norm(w, axis=1, keepdims=True)
            c = (u * w).sum(1)
            det = 1 - c * c
            good = det > np.sin(np.radians(1.5)) ** 2
            o = b.t - a.t
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (u @ o - c * (w @ o)) / det
            Y = a.t + u * s[:, None]
            with np.errstate(invalid="ignore"):
                e1, z1 = b.project(Y)
                good &= (s > 0.25) & (s < 6) & (z1 > 0.2) & (np.linalg.norm(e1 - q, axis=1) < 0.005 * max(b.size))
            for r in np.nonzero(good)[0]:
                guesses[ok[r]].append(Y[r])
        X, keep = np.zeros((n, 3)), np.zeros(n, bool)
        for r, g in enumerate(guesses):
            if len(g) >= 2:
                g = np.array(g); m = np.median(g, 0)
                d = np.linalg.norm(m - a.t)
                if (np.linalg.norm(g - m, axis=1) < 0.03 + 0.02 * d).sum() >= 2:
                    X[r], keep[r] = m, True
        return X, keep

    def match(self, d: np.ndarray, use: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Feature -> landmark matches. `use` limits the search to some landmarks, so look-alikes elsewhere don't matter."""
        idx = np.arange(len(self.D)) if use is None else use
        if len(d) < 4 or len(idx) < 14:
            return np.zeros(0, int), np.zeros(0, int)
        S = d @ (self.D if use is None else self.D[idx]).T
        k = min(12, S.shape[1] - 1)
        top = np.argpartition(-S, k, axis=1)[:, :k]
        v = np.take_along_axis(S, top, 1)
        o = np.argsort(-v, 1)
        top, v = idx[np.take_along_axis(top, o, 1)], np.take_along_axis(v, o, 1)
        dist = np.sqrt(np.maximum(2 - 2 * v, 0))
        away = np.linalg.norm(self.X[top] - self.X[top[:, :1]], axis=2) > 0.10
        rival = np.where(away.any(1), dist[np.arange(len(d)), np.argmax(away, 1)], dist[:, -1])
        i = np.nonzero((dist[:, 0] < 0.85 * rival) & (dist[:, 0] < 0.75))[0]
        return i, top[i, 0]


def solve(frame: Frame, px: np.ndarray, X: np.ndarray, index: int, voter: int, need: int) -> Fix | None:
    """Camera position from matches. Gravity is already known, so only heading and x, y, z are solved."""
    if len(px) < need:
        return None
    tol = 0.006 * max(frame.size)
    cv2.setRNGSeed(1)
    ok, rv, tv, inl = cv2.solvePnPRansac(X.astype(np.float64), px.astype(np.float64), frame.K, None,
                                         iterationsCount=300, reprojectionError=tol, flags=cv2.SOLVEPNP_AP3P)
    if not ok or inl is None or len(inl) < need:
        return None
    Rc = cv2.Rodrigues(rv)[0].T
    D = Rc @ frame.R.T  # rotation test map -> map scan; must be a pure turn about vertical
    if np.degrees(np.arccos(np.clip(D[2, 2], -1, 1))) > 12:
        return None
    a = yaw_of(D)
    c = (-Rc @ tv).ravel()
    keep = inl.ravel()
    for _ in range(12):  # refine heading and position with gravity fixed
        R = rz(a) @ frame.R
        q = (X[keep] - c) @ R
        z = np.maximum(q[:, 2], 0.05)
        f = np.array([frame.K[0, 0], frame.K[1, 1]])
        r = q[:, :2] / z[:, None] * f + frame.K[:2, 2] - px[keep]
        dq_c = -R.T
        w = X[keep] - c
        dq_a = np.c_[w[:, 1], -w[:, 0], np.zeros(len(w))] @ R
        J = np.zeros((len(keep), 2, 4))
        for k in range(3):
            J[:, :, k] = f * (dq_c[:2, k] / z[:, None] - q[:, :2] * dq_c[2, k] / z[:, None] ** 2)
        J[:, :, 3] = f * (dq_a[:, :2] / z[:, None] - q[:, :2] * dq_a[:, 2:] / z[:, None] ** 2)
        n = np.linalg.norm(r, axis=1)
        h = np.where(n < tol / 2, 1.0, tol / 2 / np.maximum(n, 1e-9))
        A = np.einsum("nki,n,nkj->ij", J, h, J) + 1e-6 * np.eye(4)
        try:
            step = -np.linalg.solve(A, np.einsum("nki,n,nk->i", J, h, r))
        except np.linalg.LinAlgError:
            return None
        c, a = c + step[:3], a + step[3]
        if np.abs(step).max() < 1e-6:
            break
    R = rz(a) @ frame.R
    q = (X - c) @ R
    e = np.linalg.norm(q[:, :2] / np.maximum(q[:, 2:], 0.05) * f + frame.K[:2, 2] - px, axis=1)
    good = (e < tol) & (q[:, 2] > 0.1)
    if good.sum() < need:
        return None
    # A small flat patch seen from far away fits many positions almost equally well. Drop those.
    try:
        spread = np.sqrt(np.diag(np.linalg.inv(A)) * max(float(np.median(e[good])), 1.0) ** 2)
    except np.linalg.LinAlgError:
        return None
    if np.linalg.norm(spread[:3]) > MAX_SPREAD_M or spread[3] > MAX_SPREAD_RAD:
        return None
    return Fix(index, voter, float(wrap(a)), c - rz(a) @ frame.t, int(good.sum()), float(np.median(e[good])))


class Truth:
    """Best available answer for where a test scan really lies in the map: many photos have to agree."""

    def __init__(self, scan: Scan, fixes: list[Fix]):
        self.scan = scan
        self.fixes: list[Fix] = []
        self.support = 0
        if len(fixes) < 6:
            return
        P = np.array([scan.frames[f.frame].t for f in fixes])
        yaw = np.array([f.yaw for f in fixes])
        T = np.array([f.t for f in fixes])
        votes = np.zeros(len(fixes), int)
        for i, f in enumerate(fixes):
            here = P @ rz(f.yaw).T + f.t
            own = np.einsum("nij,nj->ni", np.array([rz(y) for y in yaw]), P) + T
            votes[i] = len({(fixes[k].voter) for k in np.nonzero((np.linalg.norm(here - own, axis=1) < 0.7) & (np.abs(wrap(yaw - f.yaw)) < 0.2))[0]})
        b = fixes[int(np.argmax(votes))]
        here = P @ rz(b.yaw).T + b.t
        agree = [k for k in range(len(fixes)) if np.linalg.norm(fixes[k].move(P[k]) - here[k]) < 0.7 and abs(wrap(yaw[k] - b.yaw)) < 0.2]
        self.fixes = [fixes[k] for k in agree]
        self.support = int(votes.max())
        self._t = np.array([scan.frames[f.frame].time for f in self.fixes])
        self._a = np.array([f.voter for f in self.fixes])

    def at(self, time: float, p: np.ndarray, window: float = 6.0):
        """(position in map, heading offset) for a test-scan position, or None if too few photos can vouch."""
        if self.support < 3:
            return None
        ok = np.abs(self._t - time) < window
        k = np.nonzero(ok)[0]
        if len(k) < 4 or len(set(self._a[k])) < 2:
            return None
        k = k[np.argsort(np.abs(self._t[k] - time))[:15]]
        pos = np.median([self.fixes[i].move(p) for i in k], 0)
        y0 = self.fixes[k[0]].yaw
        return pos, float(y0 + np.median(wrap([self.fixes[i].yaw - y0 for i in k])))
