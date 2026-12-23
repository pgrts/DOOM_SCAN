"""python -m keyframe_lab MAP.zip LEARN.zip [MORE_LEARN.zip ...] TEST.zip

The first scan is the map. The last is held back for testing. Everything in between is for choosing and learning.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import report
from .drive import Walk, trials
from .keyframes import KeyMap, TestScan, choose
from .lstm import LookModel, ranking
from .scan import Scan

TIMERS = (0.5, 1, 2, 3, 5, 8, 12, 20)
NEEDS = (0.04, 0.06, 0.08, 0.12, 0.17, 0.25, 0.35)
COVER = 0.90


def train(lessons) -> tuple[LookModel, LookModel]:
    simple, lstm = LookModel(0), LookModel(8)
    simple.fit(lessons, epochs=60)
    lstm.fit(lessons, epochs=30, lr=0.01, decay=1e-2)
    return simple, lstm


def score(model, lessons) -> float:
    return ranking(np.concatenate([model.predict(x)[m > 0] for x, _, m in lessons]), np.concatenate([y[m > 0] for _, y, m in lessons]))


def run(zips: list[Path], out: Path, target_cm: float = 5.0, log=print) -> dict:
    if len(zips) < 3:
        raise SystemExit("Give at least three scans: a map, one to learn from, and one to test on.")
    out.mkdir(parents=True, exist_ok=True)
    log(f"Map: {zips[0].name}")
    home = KeyMap(Scan(zips[0]), log=log)
    log("Lining up the other scans with the map")
    scans = [TestScan(home, Scan(z), log=log) for z in zips[1:]]
    if not scans[-1].ok:
        raise SystemExit(f"{zips[-1].name} could not be lined up with the map. Is it the same home? Try slower turns and more light.")
    learn = [s for s in scans[:-1] if s.ok]
    if not learn:
        raise SystemExit("None of the learning scans could be lined up with the map.")
    log("Choosing keyframes")
    order, curve = choose(home, learn, log=lambda *_: None)
    n = next((k for k, c in curve if c >= COVER), len(order))
    stored = order[:n]
    log(f"  {n} of {len(home.keep)} photos cover {curve[n - 1][1]:.0%} of the views any photo could")
    log("Learning when to look")
    lessons = [Walk(s).lesson(home, stored) for s in learn]
    simple, lstm = train(lessons)
    walk = Walk(scans[-1])
    held = [walk.lesson(home, stored)]
    scores = {"simple": score(simple, held), "lstm": score(lstm, held)}
    log("Replaying the test walk")
    rows = {
        "timer": [trials(home, walk, stored, every=s, name=f"every {s:g} s") for s in TIMERS],
        "simple": [trials(home, walk, stored, model=simple, need=q, name=f"setting {q:g}") for q in NEEDS],
        "lstm": [trials(home, walk, stored, model=lstm, need=q, name=f"setting {q:g}") for q in NEEDS],
    }
    brute = trials(home, walk, stored, every=1 / 3, whole_home=True)
    best = {k: report.pick(v, target_cm) for k, v in rows.items()}
    report.write(out / "report.html", home, stored, curve, [s.scan.label for s in learn], scans[-1].scan.label, rows, brute, target_cm, best, scores)

    use = np.concatenate([home.of[k] for k in stored])
    new = {int(k): i for i, k in enumerate(stored)}
    np.savez_compressed(out / "keyframes.npz", position=home.p[stored], looking=home.look[stored], landmark=home.marks.X[use].astype(np.float32),
                        descriptor=(home.marks.D[use] * 255).round().astype(np.uint8), keyframe_of_landmark=np.array([new[int(k)] for k in home.marks.F[use]]))
    simple.save(out / "look_simple.npz"); lstm.save(out / "look_lstm.npz")
    m = home.map
    np.savez_compressed(out / "map25d.npz", origin=m.origin, cell=m.cell, kind=m.kind, top=m.top, underside=m.underside)
    line = lambda o: {"name": o.name, "photos_per_min": round(o.looks_per_min, 1), "typical_cm": round(o.typical_cm, 1), "worst5_cm": round(o.p95_cm, 1), "seconds_over_50cm": round(o.wrong_s, 1)}
    (out / "results.json").write_text(json.dumps({"keyframes": [home.scan.frames[k].id for k in stored], "scores": scores, "brute": line(brute),
                                                  **{k: [line(o) for o in v] for k, v in rows.items()}}, indent=2).replace("NaN", "null"))
    log("")
    log(f"Whole-home search:  {brute.looks_per_min:5.1f} photos/min  {brute.typical_cm:5.1f} cm typical  {brute.wrong_s:.0f} s in the wrong place")
    for k, name, _ in report.SERIES:
        b = best[k]
        log(f"{name + ':':26s}" + (f"{b.looks_per_min:5.1f} photos/min  {b.typical_cm:5.1f} cm typical" if b else f"never reached {target_cm:g} cm"))
    log(f"Report: {out / 'report.html'}")
    return dict(home=home, stored=stored, curve=curve, rows=rows, brute=brute, best=best, scores=scores, walk=walk, models=(simple, lstm))


def main() -> None:
    p = argparse.ArgumentParser(description="Choose localization keyframes and test how few photos are enough.")
    p.add_argument("scans", type=Path, nargs="+", help="map scan, learning scans, then the test scan last")
    p.add_argument("--out", type=Path, default=Path("captures/keyframe_report"))
    p.add_argument("--target-cm", type=float, default=5.0)
    a = p.parse_args()
    run(a.scans, a.out, a.target_cm)


if __name__ == "__main__":
    main()
