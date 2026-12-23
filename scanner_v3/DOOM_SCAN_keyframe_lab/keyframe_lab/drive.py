"""Replay a walk as if it were a live game. ARCore runs every frame; the policy decides when a photo is worth checking."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .keyframes import GOOD_FIX_M, KeyMap, TestScan
from .lstm import LookModel
from .matching import Fix
from .scan import rz, wrap

HZ = 10
BEST_OF = 2  # stored photos compared per look
FRESH_LOCK_M = 0.25


def angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.arccos(np.clip(a @ b, -1, 1)))


def sense(home: KeyMap, stored: np.ndarray, p, R, p0, R0, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """The model's inputs for this moment, and the stored photos worth comparing from here."""
    look, look0 = R[:, 2], R0[:, 2]
    v = (p - p0) / dt
    tilt, tilt0 = np.arcsin(np.clip(look[2], -1, 1)), np.arcsin(np.clip(look0[2], -1, 1))
    ks = home.nearby(p, look, stored, limit=BEST_OF)
    if len(ks):
        k = ks[0]
        near = [np.linalg.norm(home.p[k] - p), angle(home.look[k], look), np.log(home.size[ks].sum())]
    else:
        near = [2.5, 1.2, 0.0]
    x = [np.linalg.norm(v[:2]), v[2], angle(look, look0) / dt, (tilt - tilt0) / dt, tilt, p[2], len(ks), *near]
    return np.array(x), ks


class Walk:
    """A test scan at 10 steps per second, with the reference position for training and scoring."""

    def __init__(self, test: TestScan):
        self.test = test
        T = test.scan.track
        k = np.unique(np.searchsorted(T["t"], np.arange(T["t"][0], T["t"][-1], 1 / HZ)).clip(0, len(T["t"]) - 1))
        self.t, self.p, self.R, self.seg = T["t"][k], T["p"][k], T["R"][k], T["seg"][k]
        self.photo_t = np.array([f.time for f in test.scan.frames])
        self.ref = [test.truth.at(t, p) for t, p in zip(self.t, self.p)]

    def lesson(self, home: KeyMap, stored: np.ndarray):
        """Training rows: what was sensed, and whether each recorded photo would have found the phone."""
        X, Y, M = [], np.zeros(len(self.t)), np.zeros(len(self.t))
        last = None
        for n, (t, p, R, ref) in enumerate(zip(self.t, self.p, self.R, self.ref)):
            if ref is None:
                X.append(X[-1] if X else np.zeros(10)); last = None
                continue
            P, Q = ref[0], rz(ref[1]) @ R
            q = last or (P, Q)
            x, ks = sense(home, stored, P, Q, *q, 1 / HZ)
            last = (P, Q)
            X.append(x)
            i = int(np.searchsorted(self.photo_t, t))
            if len(ks) and i < len(self.photo_t) and self.photo_t[i] - t < 1 / HZ and self.test.ref[i] is not None:
                fix, _ = home.find(self.test.scan.frames[i], self.test.feats[i], ks, i)
                Y[n], M[n] = fix is not None and self.test.error(fix, i) < GOOD_FIX_M, 1
        return np.array(X), Y, M


@dataclass
class Outcome:
    name: str
    looks_per_min: float = 0.0
    success: float = 0.0  # share of looks that found the phone
    first_lock_s: float = float("nan")
    typical_cm: float = float("nan")
    p95_cm: float = float("nan")
    lost: int = 0
    wrong_s: float = 0.0  # seconds believing it was more than 50 cm away from the truth
    compared: float = 0.0  # landmarks per look
    ms: float = 0.0  # matching time per look on this PC
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    compared_ids: list = field(default_factory=list)
    errors: np.ndarray = field(default_factory=lambda: np.zeros(0))


def play(home: KeyMap, walk: Walk, stored: np.ndarray, *, every: float | None = None, model: LookModel | None = None,
         need: float = 0.0, whole_home: bool = False, drift: float = 0.035, name: str = "", skip: int = 0) -> Outcome:
    """every: fixed timer in seconds. model + need: look when (chance of a fix) x (likely drift in m) > need.

    whole_home: no memory. Every look searches all usable photos and believes the answer.
    """
    test, frames = walk.test, walk.test.scan.frames
    out = Outcome(name)
    yaw, off, locked, first = 0.0, np.zeros(3), False, float("nan")
    rival: tuple[Fix, float] | None = None
    unsure, doubt, misses, last_look = 0.03, 0.0, 0, -1e9
    state = model.start() if model else None
    prev, next_photo, looks, hits, tracked_s, spent, compared = None, 0, 0, 0, 0.0, 0.0, []
    rows = []
    t0 = walk.t[0]
    for n, (t, p, R) in enumerate(zip(walk.t, walk.p, walk.R)):
        if n < skip:
            continue
        if n > skip and walk.seg[n] != walk.seg[n - 1]:
            locked, rival = False, None  # ARCore itself jumped: start over
        here, facing = rz(yaw) @ p + off, rz(yaw) @ R
        moved = np.linalg.norm(p - walk.p[n - 1]) if n > skip else 0.0
        turned = angle(R[:, 2], walk.R[n - 1][:, 2]) if n > skip else 0.0
        unsure += float(drift * moved + 0.004 * turned)
        chance, ks = 0.3, np.zeros(0, int)
        if locked and not whole_home:
            x, ks = sense(home, stored, here, facing, *(prev or (here, facing)), 1 / HZ)
            if model:
                chance, state = model.step(x, state)
        prev = (here, facing)
        if whole_home:
            want = t - last_look >= every
        elif not locked:
            want = True
        elif every is not None:
            want = t - last_look >= every
        else:
            want = len(ks) > 0 and chance * unsure > need and t - last_look > 0.3
        while next_photo < len(frames) and walk.photo_t[next_photo] < t:
            next_photo += 1
        if want and next_photo < len(frames) and walk.photo_t[next_photo] - t < 1 / HZ and t - last_look > 0.15:
            i, f = next_photo, frames[next_photo]
            search = home.keep if whole_home else (ks if locked else stored)
            began = time.perf_counter()
            fix, count = home.find(f, test.feats[i], search, i) if len(search) else (None, 0)
            took = time.perf_counter() - began
            if locked or whole_home:
                looks += 1; spent += took; compared.append(count); hits += fix is not None
                out.compared_ids.append((t, search))
            last_look = t
            if whole_home:
                if fix:
                    yaw, off = fix.yaw, fix.t
                    if not locked:
                        locked, first = True, t - walk.t[skip]
            elif fix:
                spot = fix.move(f.t)
                ok_floor = home.map.near_walkable(spot[:2])[0]
                gap = np.linalg.norm(spot - (rz(yaw) @ f.t + off))
                agree = rival is not None and rival[0].frame != fix.frame and t - rival[1] < 15 and \
                    np.linalg.norm(rival[0].move(f.t) - spot) < 0.25 and abs(wrap(rival[0].yaw - fix.yaw)) < 0.12
                if locked and gap < 0.12 + 2.5 * unsure and abs(wrap(fix.yaw - yaw)) < 0.15:
                    k = float(np.clip(unsure**2 / (unsure**2 + 0.03**2), 0.35, 1))
                    aim = rz(yaw) @ f.t + off + k * (spot - (rz(yaw) @ f.t + off))
                    yaw = yaw + k * float(wrap(fix.yaw - yaw)); off = aim - rz(yaw) @ f.t
                    unsure, doubt, misses, rival = 0.03, 0.0, 0, None
                elif ok_floor and agree and (not locked or gap < 1.0):
                    # Locked: two looks may correct a drift of up to 1 m. They can never move the player to another room.
                    if not locked and first != first:
                        first = t - walk.t[skip]
                    yaw, off, locked, rival = fix.yaw, fix.t, True, None
                    unsure, doubt, misses = FRESH_LOCK_M, 0.0, 0  # a new lock is rough: check it again soon
                    state = model.start() if model else None
                elif ok_floor:
                    rival = (fix, t)
            elif locked and len(ks):
                # Expected to see something and didn't. Enough of these in a row means the position itself is suspect.
                misses += 1; doubt += np.log(max(1 - min(chance, 0.9), 1e-3))
                if misses >= 8 and doubt < np.log(0.002):
                    locked, rival = False, None; out.lost += 1
        if locked:
            tracked_s += 1 / HZ
            if walk.ref[n] is not None:
                b = rz(yaw) @ p + off
                e = float(np.linalg.norm(b - walk.ref[n][0]))
                rows.append((t - t0, b[0], b[1], e)); out.wrong_s += (e > 0.5) / HZ
    r = np.array(rows).reshape(-1, 4)
    out.path, out.first_lock_s = r, first
    out.looks_per_min = looks / max(tracked_s / 60, 1e-6)
    out.success = hits / max(looks, 1)
    out.compared = float(np.mean(compared)) if compared else 0.0
    out.ms = spent / max(looks, 1) * 1000
    if len(r):
        out.typical_cm, out.p95_cm = float(np.median(r[:, 3]) * 100), float(np.percentile(r[:, 3], 95) * 100)
    return out


def trials(home: KeyMap, walk: Walk, stored: np.ndarray, starts=(0, 23, 47, 71), **how) -> Outcome:
    """The same setting from several start moments, pooled, so one lucky photo can't decide the result."""
    runs = [play(home, walk, stored, skip=s, **how) for s in starts if s < len(walk.t) - 100]
    out = runs[0]
    for f in ("looks_per_min", "success", "compared", "ms", "wrong_s"):
        setattr(out, f, float(np.mean([getattr(r, f) for r in runs])))
    locks = [r.first_lock_s for r in runs if r.first_lock_s == r.first_lock_s]
    out.first_lock_s = float(np.mean(locks)) if locks else float("nan")
    out.lost = sum(r.lost for r in runs)
    out.compared_ids = [x for r in runs for x in r.compared_ids]
    e = np.concatenate([r.path[:, 3] for r in runs])
    if len(e):
        out.typical_cm, out.p95_cm = float(np.median(e) * 100), float(np.percentile(e, 95) * 100)
    out.errors = e
    return out
