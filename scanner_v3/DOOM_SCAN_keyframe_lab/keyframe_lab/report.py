"""One self-contained page: the keyframes to store, and how few photos are enough on a walk the tool never saw."""
from __future__ import annotations

import base64
import html
import json

import cv2
import numpy as np

SERIES = [("timer", "Fixed timer", "#338ced"), ("simple", "Smart timing, no memory", "#e76624"), ("lstm", "Smart timing, LSTM", "#00a888")]


def _img(a: np.ndarray, kind: str = ".png") -> str:
    b = cv2.imencode(kind, a)[1]
    return f"data:image/{'png' if kind == '.png' else 'jpeg'};base64," + base64.b64encode(b).decode()


def map_picture(home, stored, path) -> np.ndarray:
    m = home.map
    s = max(4, min(12, int(900 / max(m.shape))))
    img = (m.image(s) * 0.72).astype(np.uint8)
    for a, b in zip(path[:-1], path[1:]):
        if b[0] - a[0] < 1.0:
            cv2.line(img, m.pixel(a[1:3], s), m.pixel(b[1:3], s), (70, 70, 240) if b[3] > 0.2 else (255, 255, 255), 2, cv2.LINE_AA)
    for k in stored:
        p, q = m.pixel(home.p[k], s), m.pixel(home.p[k][:2] + home.look[k][:2] * 0.32, s)
        cv2.line(img, p, q, (59, 200, 250), 2, cv2.LINE_AA)
        cv2.circle(img, p, 5, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(img, p, 4, (59, 200, 250), -1, cv2.LINE_AA)
    return img


def chart(rows: dict) -> str:
    """Typical error against photos per minute. Lower left is better."""
    W, H, L, B, T, R = 860, 380, 56, 48, 16, 200
    pts = [(o.looks_per_min, o.typical_cm) for k, *_ in SERIES for o in rows[k] if o.typical_cm == o.typical_cm and o.looks_per_min > 0]
    if not pts:
        return ""
    lo, hi = min(p[0] for p in pts) * 0.85, max(p[0] for p in pts) * 1.15
    top = max(10.0, float(np.ceil(max(p[1] for p in pts) / 5) * 5))
    X = lambda v: L + (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) * (W - L - R)
    Y = lambda v: T + (1 - v / top) * (H - T - B)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Typical position error against photos per minute">']
    for v in np.arange(0, top + 0.1, 5 if top <= 30 else 10):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{"#474747" if v == 0 else "#303030"}"/><text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g} cm</text>')
    for v in (1, 2, 5, 10, 20, 50, 100):
        if lo < v < hi:
            out.append(f'<text x="{X(v):.1f}" y="{H - B + 20}" text-anchor="middle">{v}</text>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">Photos checked per minute</text>')
    for n, (key, name, colour) in enumerate(SERIES):
        line = sorted((o.looks_per_min, o.typical_cm, o.p95_cm) for o in rows[key] if o.typical_cm == o.typical_cm and o.looks_per_min > 0)
        out.append(f'<polyline fill="none" stroke="{colour}" stroke-width="2" points="{" ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b, _ in line)}"/>')
        for a, b, c in line:
            tip = f"{name}: {a:.0f} photos a minute, {b:.1f} cm typical, {c:.0f} cm worst 5%"
            out.append(f'<g class="pt" data-tip="{tip}" tabindex="0"><circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="13" fill="transparent"/><circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="4.5" fill="{colour}" stroke="#191919" stroke-width="2"/></g>')
        y = T + 14 + n * 24
        out.append(f'<line x1="{W - R + 14}" x2="{W - R + 32}" y1="{y}" y2="{y}" stroke="{colour}" stroke-width="3"/><text x="{W - R + 38}" y="{y + 4}" class="ink">{name}</text>')
    return "".join(out) + "</svg>"


def pick(rows: list, target: float):
    """Fewest photos per minute that meets the target, counting a setting only if every busier one meets it too."""
    best = None
    for o in sorted(rows, key=lambda o: -o.looks_per_min):
        if not (o.typical_cm <= target and o.wrong_s == 0):
            break
        best = o
    return best


def write(path, home, stored, curve, trained_on, tested_on, rows, brute, target, best, scores) -> None:
    def tr(o, label):
        return (f"<tr><td>{label}</td><td>{o.looks_per_min:.1f}</td><td>{o.success:.0%}</td><td>{o.typical_cm:.1f} cm</td><td>{o.p95_cm:.0f} cm</td>"
                f"<td>{o.wrong_s:.0f} s</td><td>{o.compared:,.0f}</td><td>{o.ms:.0f} ms</td></tr>")

    body = tr(brute, "Search the whole home, no memory")
    for key, name, _ in SERIES:
        body += "".join(tr(o, f"{name}, {o.name}") for o in rows[key])
    b = best["simple"]
    t = best["timer"]
    if b and t and t.looks_per_min > b.looks_per_min:
        head = f"<b>{b.looks_per_min:.0f} photos a minute</b> kept the phone within {b.typical_cm:.0f} cm, typically. A fixed timer needed {t.looks_per_min:.0f}."
    elif b:
        head = f"<b>{b.looks_per_min:.0f} photos a minute</b> kept the phone within {b.typical_cm:.0f} cm, typically."
    else:
        head = f"No setting reached {target:.0f} cm without a wrong place. Rescan with slower turns, or put up a poster in plain rooms."
    if b:
        head += f" In the worst 5% of moments it was {b.p95_cm:.0f} cm or more off."
    show = b or min(rows["simple"], key=lambda o: o.typical_cm if o.typical_cm == o.typical_cm else 1e9)
    thumbs = ""
    for n, k in enumerate(stored[:12]):
        f = home.scan.frames[k]
        im = f.image()
        up = f.R.T @ np.array([0, 0, 1.0])
        im = np.rot90(im, int(np.round(np.degrees(np.arctan2(up[0], -up[1])) / 90)) % 4)
        h = 200
        thumbs += f'<figure><img src="{_img(cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_AREA), ".jpg")}" alt="Keyframe {n + 1}"><figcaption>{n + 1}. {home.size[k]} landmarks</figcaption></figure>'
    reach = next((c for n, c in curve if n == len(stored)), 0)
    memory = scores["lstm"] - scores["simple"]
    verdict = ("The LSTM predicted this better, so memory helps in your home." if memory > 0.02 else
               "The two are about equal here, so compare their lines in the chart. If those are close too, use the simpler one." if memory > -0.02 else
               "The LSTM did worse, probably because it had too few walks to learn from.")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Keyframe report</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1000px;margin:0 auto;padding:24px;background:#0b0b0b;color:#efefef}}
h1{{font-size:28px;margin:0}}h2{{font-size:20px;margin:40px 0 8px}}.dim,figcaption{{color:#9c9c9c}}.lead{{font-size:20px}}
.panel{{background:#191919;border-radius:8px;padding:14px;overflow-x:auto;position:relative}}svg{{width:100%;min-width:620px;font-size:13px}}svg text{{fill:#9c9c9c}}svg .ink{{fill:#efefef}}
.pt{{outline:none}}.pt:hover circle:last-child,.pt:focus circle:last-child{{r:7}}#tip{{position:fixed;background:#303030;padding:6px 10px;border-radius:4px;font-size:14px;pointer-events:none;display:none}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{text-align:left;padding:7px 9px;border-bottom:1px solid #303030;font-variant-numeric:tabular-nums;white-space:nowrap}}
img.map{{max-width:100%;border-radius:8px}}.row{{display:flex;flex-wrap:wrap;gap:10px}}figure{{margin:0;font-size:13px}}figure img{{height:200px;border-radius:4px;display:block}}</style>
<h1>Keyframe report</h1><p class="dim">Learned from: {html.escape(", ".join(trained_on))}. Tested on a walk it never saw: {html.escape(tested_on)}.</p>
<p class="lead">{head}</p>
<h2>How few photos are enough?</h2><p class="dim">ARCore tracks every frame. A photo is checked only to correct drift. Lower and further left is better.</p>
<div class="panel">{chart(rows)}</div><div id="tip"></div>
<h2>Stored keyframes</h2><p>{len(stored)} of {len(home.keep)} usable scan photos are enough to find {reach:.0%} of the views that any photo could.</p>
<p class="dim">Yellow dots: stored keyframes, with the direction they face. White line: the test walk as the phone believed it, red where it was more than 20 cm off. Green: walked floor. Cyan: walls.</p>
<img class="map" src="{_img(map_picture(home, stored, show.path))}" alt="2.5D map with stored keyframes">
<h2>Most useful keyframes</h2><div class="row">{thumbs}</div>
<h2>Does memory help?</h2><p>Both models guess whether a photo would work before it is taken. Score on the test walk, where 0.5 is guessing and 1 is perfect: <b>{scores["simple"]:.2f}</b> without memory, <b>{scores["lstm"]:.2f}</b> with the LSTM. {verdict}</p>
<h2>All results</h2><div class="panel"><table><tr><th>Method</th><th>Photos/min</th><th>Found</th><th>Typical</th><th>Worst 5%</th><th>Over 50 cm off</th><th>Landmarks compared</th><th>Matching time</th></tr>{body}</table></div>
<p class="dim">Matching time is for this PC and leaves out finding features in the photo. Each row pools several start times. Errors measure agreement between scans, not a tape measure.</p>
<script>const t=document.getElementById('tip');document.querySelectorAll('.pt').forEach(p=>{{const s=e=>{{const r=p.getBoundingClientRect();t.textContent=p.dataset.tip;t.style.display='block';t.style.left=Math.min(r.left+16,innerWidth-t.offsetWidth-8)+'px';t.style.top=(r.top-34)+'px'}};p.onmouseenter=p.onfocus=s;p.onmouseleave=p.onblur=()=>t.style.display='none'}})</script></html>"""
    path.write_text(page, encoding="utf-8")
