"""Which photos of the scan are worth keeping, and finding the phone from them.

The twin is treated as fixed. While the phone knows where it is, only stored photos taken near that spot,
facing a similar way, with no wall in between are ever compared. A sink in another room is never a candidate.
"""
from __future__ import annotations

import numpy as np

from .map25d import Map25D
from .matching import Fix, Landmarks, Truth, features, solve
from .scan import Scan, rz, wrap

REACH_M = 2.0
FACING = np.cos(np.radians(50))
GOOD_FIX_M = 0.12
NEED = 12  # matches that must agree


class KeyMap:
    def __init__(self, scan: Scan, log=print):
        self.scan = scan
        self.map = Map25D(scan)
        self.marks = Landmarks(scan)
        self.p = np.array([f.t for f in scan.frames])
        self.look = np.array([f.R[:, 2] for f in scan.frames])
        self.of = [np.nonzero(self.marks.F == i)[0] for i in range(len(scan.frames))]
        self.size = np.array([len(x) for x in self.of])
        self.keep = np.nonzero(self.size >= 20)[0]
        log(f"  {len(scan.frames)} photos, {len(self.keep)} usable as keyframes, {len(self.marks.X)} landmarks")

    def _clear(self, p: np.ndarray, ks: np.ndarray) -> np.ndarray:
        """No wall or tall furniture between the phone and where each stored photo was taken."""
        s = np.linspace(0, 1, 30)[:, None, None]
        line = p[:2] + (self.p[ks][:, :2] - p[:2]) * s
        ij = np.floor((line - self.map.origin) / self.map.cell).astype(int).clip(0, np.array(self.map.shape) - 1)
        tall = (self.map.top[ij[..., 0], ij[..., 1]] > 1.2) & (self.map.kind[ij[..., 0], ij[..., 1]] != 1)
        return tall.sum(0) < 2

    def nearby(self, p: np.ndarray, look: np.ndarray, stored: np.ndarray, limit: int = 3) -> np.ndarray:
        """Stored photos that could show what the phone sees from here, best first."""
        d = np.linalg.norm(self.p[stored] - p, axis=1)
        c = self.look[stored] @ look
        ok = (d < REACH_M) & (c > FACING)
        ks = stored[ok]
        if not len(ks):
            return ks
        rank = d[ok] / 1.0 + np.degrees(np.arccos(np.clip(c[ok], -1, 1))) / 35 - 0.25 * np.log(self.size[ks] / 50)
        ks = ks[np.argsort(rank)]
        return ks[self._clear(p, ks[:12])[: len(ks[:12])].nonzero()[0]][:limit]

    def find(self, frame, feats, ks: np.ndarray, index: int) -> tuple[Fix | None, int]:
        """Position from one new photo against some stored photos. Also returns how many landmarks were compared."""
        use = np.concatenate([self.of[k] for k in ks]) if len(ks) else np.zeros(0, int)
        px, d, _ = feats
        i, lm = self.marks.match(d, use)
        if len(i) < NEED:
            return None, len(use)
        voter = int(np.bincount(self.marks.F[lm]).argmax())
        return solve(frame, px[i], self.marks.X[lm], index, voter, NEED), len(use)


class TestScan:
    """A second walk through the same home, with a reference answer for where the phone really was."""

    def __init__(self, home: KeyMap, scan: Scan, log=print):
        self.home, self.scan = home, scan
        self.feats = [features(f) for f in scan.frames]
        fixes = []
        for i, f in enumerate(scan.frames):
            px, d, _ = self.feats[i]
            a, lm = home.marks.match(d)
            if len(a) >= NEED:
                x = solve(f, px[a], home.marks.X[lm], i, int(np.bincount(home.marks.F[lm]).argmax()), NEED)
                if x:
                    fixes.append(x)
        self.truth = Truth(scan, fixes)
        self.ref = [self.truth.at(f.time, f.t) for f in scan.frames]
        self.ok = self.truth.support >= 3
        log(f"  {scan.label}: {len(scan.frames)} photos, reference position for {sum(r is not None for r in self.ref)}")

    def error(self, fix: Fix, i: int) -> float:
        pos, yaw = self.ref[i]
        e = float(np.linalg.norm(fix.move(self.scan.frames[i].t) - pos))
        return e if abs(wrap(fix.yaw - yaw)) < 0.12 else max(e, 1.0)


def choose(home: KeyMap, tests: list[TestScan], limit: int = 80, log=print) -> tuple[np.ndarray, list[tuple[int, float]]]:
    """Greedy keyframe choice: keep adding the stored photo that makes the most new views findable.

    A view counts as fully covered once two different keyframes can find it.
    """
    views, helps = [], []
    for t in tests:
        for i, f in enumerate(t.scan.frames):
            if t.ref[i] is None:
                continue
            pos, yaw = t.ref[i]
            row = np.zeros(len(home.p), bool)
            for k in home.nearby(pos, rz(yaw) @ f.R[:, 2], home.keep, limit=8):
                fix, _ = home.find(f, t.feats[i], np.array([k]), i)
                row[k] = fix is not None and t.error(fix, i) < GOOD_FIX_M
            helps.append(row); views.append((t, i))
    H = np.array(helps).reshape(-1, len(home.p))
    possible = max(int(H.any(1).sum()), 1)
    have, chosen, curve = np.zeros(len(H)), [], []
    while len(chosen) < limit:
        gain = (np.where(have == 0, 1.0, np.where(have == 1, 0.35, 0.0))[:, None] * H).sum(0)
        gain[chosen] = 0
        k = int(np.argmax(gain))
        if gain[k] < 0.75:
            break
        chosen.append(k); have += H[:, k]
        curve.append((len(chosen), float((have > 0).sum() / possible)))
    log(f"  {len(chosen)} of {len(home.keep)} photos kept; they cover {curve[-1][1] if curve else 0:.0%} of the views any photo could")
    return np.array(chosen, int), curve
