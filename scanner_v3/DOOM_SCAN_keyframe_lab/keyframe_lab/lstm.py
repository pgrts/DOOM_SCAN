"""A very small LSTM in plain numpy: "if I took a photo right now, would it find me?"

It reads movement and what the twin says should be in view, ten times a second. It never sees the photo,
because the point is to decide whether a photo is worth taking.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

NAMES = ["speed", "vertical speed", "turn rate", "tilt rate", "tilt", "height", "keyframes nearby", "distance to best", "angle to best", "detail in best"]


def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class LookModel:
    """hidden = 0 gives a plain logistic model with no memory, used as the comparison."""

    def __init__(self, hidden: int = 12, seed: int = 0, n: int = len(NAMES)):
        r = np.random.default_rng(seed)
        self.h, self.n = hidden, n
        self.mean, self.std = np.zeros(n), np.ones(n)
        self.w = {"V": r.normal(0, 0.05, hidden + n + 1)}
        if hidden:
            self.w["W"] = r.normal(0, 0.25 / np.sqrt(hidden), (4 * hidden, n + hidden + 1))
            self.w["W"][hidden : 2 * hidden, -1] = 1.0  # start out remembering

    # -- one step, as it would run on the phone
    def start(self):
        return np.zeros(self.h), np.zeros(self.h)

    def step(self, x: np.ndarray, state):
        x = np.clip((x - self.mean) / self.std, -5, 5)
        h, c = state
        if self.h:
            z = self.w["W"] @ np.r_[x, h, 1.0]
            i, f, o, g = _sig(z[: self.h]), _sig(z[self.h : 2 * self.h]), _sig(z[2 * self.h : 3 * self.h]), np.tanh(z[3 * self.h :])
            c = f * c + i * g
            h = o * np.tanh(c)
        return float(_sig(self.w["V"] @ np.r_[h, x, 1.0])), (h, c)

    # -- training
    def _run(self, X, Y, M, grads: bool):
        """X: batch x time x n (already scaled). Loss only where M = 1, i.e. where a photo exists."""
        B, T, _ = X.shape
        H, V = self.h, self.w["V"]
        h, c, mem, P = np.zeros((B, H)), np.zeros((B, H)), [], np.zeros((B, T))
        one = np.ones((B, 1))
        for t in range(T):
            if H:
                u = np.c_[X[:, t], h, one]
                z = u @ self.w["W"].T
                i, f, o, g = _sig(z[:, :H]), _sig(z[:, H : 2 * H]), _sig(z[:, 2 * H : 3 * H]), np.tanh(z[:, 3 * H :])
                c0, c = c, f * c + i * g
                th = np.tanh(c)
                h = o * th
                mem.append((u, i, f, o, g, c0, th))
            P[:, t] = _sig(np.c_[h, X[:, t], one] @ V)
        n = max(M.sum(), 1)
        loss = -(M * (Y * np.log(P + 1e-9) + (1 - Y) * np.log(1 - P + 1e-9))).sum() / n
        if not grads:
            return loss, P, None
        G = {k: np.zeros_like(v) for k, v in self.w.items()}
        dh, dc = np.zeros((B, H)), np.zeros((B, H))
        E = M * (P - Y) / n
        for t in range(T - 1, -1, -1):
            if H:
                u, i, f, o, g, c0, th = mem[t]
                ht = o * th
            else:
                ht = h
            G["V"] += E[:, t] @ np.c_[ht, X[:, t], one]
            if H:
                dh = dh + E[:, t : t + 1] * V[:H]
                dct = dc + dh * o * (1 - th**2)
                dz = np.c_[dct * g * i * (1 - i), dct * c0 * f * (1 - f), dh * th * o * (1 - o), dct * i * (1 - g**2)]
                G["W"] += dz.T @ u
                dh = dz @ self.w["W"][:, self.n : self.n + H]
                dc = dct * f
        return loss, P, G

    def fit(self, runs, epochs: int = 260, lr: float = 0.02, length: int = 80, decay: float = 1e-4, seed: int = 0, rescale: bool = True) -> list[float]:
        """runs: list of (features T x n, label T, has_photo T)."""
        rng = np.random.default_rng(seed)
        if rescale:
            A = np.concatenate([r[0] for r in runs])
            self.mean, self.std = A.mean(0), A.std(0) + 1e-6
        X, Y, M = [], [], []
        for x, y, m in runs:
            x = np.clip((x - self.mean) / self.std, -5, 5)
            for s in range(0, max(len(x) - length // 2, 1), length // 2):
                pad = length - len(x[s : s + length])
                X.append(np.pad(x[s : s + length], ((0, pad), (0, 0)))); Y.append(np.pad(y[s : s + length], (0, pad))); M.append(np.pad(m[s : s + length], (0, pad)))
        X, Y, M = np.array(X), np.array(Y, float), np.array(M, float)
        m1 = {k: np.zeros_like(v) for k, v in self.w.items()}
        m2 = {k: np.zeros_like(v) for k, v in self.w.items()}
        step, hist = 0, []
        for e in range(epochs):
            order, total = rng.permutation(len(X)), 0.0
            for b in range(0, len(X), 16):
                k = order[b : b + 16]
                loss, _, G = self._run(X[k], Y[k], M[k], True)
                total += loss * len(k); step += 1
                norm = np.sqrt(sum((g**2).sum() for g in G.values()))
                rate = lr * 0.5 * (1 + np.cos(np.pi * e / epochs))
                for q in self.w:
                    g = G[q] * min(1.0, 1.0 / (norm + 1e-9))
                    m1[q] = 0.9 * m1[q] + 0.1 * g
                    m2[q] = 0.999 * m2[q] + 0.001 * g**2
                    self.w[q] -= rate * (m1[q] / (1 - 0.9**step) / (np.sqrt(m2[q] / (1 - 0.999**step)) + 1e-8) + decay * self.w[q])
            hist.append(total / len(X))
        return hist

    def predict(self, x: np.ndarray) -> np.ndarray:
        s, out = self.start(), []
        for row in x:
            p, s = self.step(row, s)
            out.append(p)
        return np.array(out)

    def numbers(self) -> int:
        return sum(v.size for v in self.w.values())

    def save(self, path: Path) -> None:
        np.savez(path, h=self.h, mean=self.mean, std=self.std, **self.w)

    @classmethod
    def load(cls, path: Path) -> "LookModel":
        z = np.load(path)
        m = cls(int(z["h"]), n=len(z["mean"]))
        m.mean, m.std = z["mean"], z["std"]
        m.w = {k: z[k] for k in m.w}
        return m


def ranking(p: np.ndarray, y: np.ndarray) -> float:
    """Chance that a photo that worked was rated above one that didn't. 0.5 is guessing, 1 is perfect."""
    a, b = p[y > 0.5], p[y < 0.5]
    if not len(a) or not len(b):
        return float("nan")
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())
