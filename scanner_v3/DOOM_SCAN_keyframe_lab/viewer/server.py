"""Lean PC Bundle Receiver & Side-by-Side Inspector Server for DOOM_SCAN v2.

Receives `bundle.zip` directly from the native Pixel 8a ARCore app (`POST /api/bundle/upload`),
runs local 3D ray-carved voxel + spatial-temporal `generate_anchors()` analysis, serves the
Side-by-Side Keyframe <-> 3D Twin inspector (`http://localhost:8000`), and pushes sculpted
twins to Blender 5.2 (:9876).

Zero external Python dependencies (stdlib only).

Usage:
    python -m viewer.server
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from twin_mcp.bridge import BlenderBridgeError, push_scene
from twin_mcp.mcp_server import DoomMcpV2Server
from twin_mcp.twin_builder import compile_archetype_parts, export_multiplayer_twin
from reconstruct.bundle import create_synthetic_chair_bundle, load_capture_bundle, read_ply_xyz
from reconstruct.pipeline import run_reconstruction

REPO_ROOT = Path(__file__).resolve().parent.parent
VIEWER_DIR = Path(__file__).resolve().parent
DEFAULT_CAPTURES_DIR = REPO_ROOT / "captures"


def detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def _safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip())
    return cleaned.strip("._") or f"scan_{int(time.time())}"


class ReceiverState:
    def __init__(
        self,
        *,
        captures_dir: Path = DEFAULT_CAPTURES_DIR,
        lan_url: str = "http://127.0.0.1:8000",
        blender_host: str = "127.0.0.1",
        blender_port: int = 9876,
    ) -> None:
        self.captures_dir = Path(captures_dir).resolve()
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.lan_url = lan_url
        self.blender_host = blender_host
        self.blender_port = int(blender_port)
        self.lock = threading.Lock()
        self.mcp = DoomMcpV2Server(
            workspace_dir=self.captures_dir / "active",
            blender_host=self.blender_host,
            blender_port=self.blender_port,
        )

    def session_zip_path(self, session_id: str) -> Path:
        return self.captures_dir / f"{_safe_id(session_id)}.zip"

    def session_out_dir(self, session_id: str) -> Path:
        return self.captures_dir / f"{_safe_id(session_id)}_out"

    def list_sessions(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        zips = sorted(
            self.captures_dir.glob("*.zip"),
            key=lambda p: (not p.stem.startswith("demo_"), p.stem),
            reverse=True,
        )
        for zp in zips:
            sid = zp.stem
            out_dir = self.session_out_dir(sid)
            brief_p = out_dir / "teacher_brief.json"
            brief = json.loads(brief_p.read_text(encoding="utf-8")) if brief_p.exists() else None
            items.append(
                {
                    "session_id": sid,
                    "size_kb": round(zp.stat().st_size / 1024.0, 1),
                    "reconstructed": brief is not None,
                    "keyframe_count": brief["bundle"]["keyframe_count"] if brief else None,
                    "gold_anchors": brief["anchors"]["gold_count"] if brief else None,
                }
            )
        return items

    def ingest_bundle_bytes(self, session_id: str, zip_bytes: bytes) -> dict[str, Any]:
        sid = _safe_id(session_id)
        zp = self.session_zip_path(sid)
        out_dir = self.session_out_dir(sid)
        with self.lock:
            zp.write_bytes(zip_bytes)
            res = run_reconstruction(zp, out_dir, voxel_size_m=0.04)
            spec = self.mcp.load_spec()
            spec["session_id"] = sid
            spec["anchors"] = res["teacher_brief"]["anchors"]["top_anchors"]
            self.mcp.save_spec(spec)
        return {"ok": True, "session_id": sid, "zip_path": str(zp), "teacher_brief": res["teacher_brief"]}

    def create_demo_session(self) -> dict[str, Any]:
        sid = "demo_chair_room"
        zp = self.session_zip_path(sid)
        out_dir = self.session_out_dir(sid)
        with self.lock:
            create_synthetic_chair_bundle(zp, num_keyframes=10)
            res = run_reconstruction(zp, out_dir, voxel_size_m=0.04)
            spec = {
                "schema_version": "doom_scene_spec_v2",
                "session_id": sid,
                "floor_bounds": {"min_x": -1.8, "max_x": 1.8, "min_y": -0.5, "max_y": 2.8},
                "walls": [
                    {
                        "cluster_id": "wall_back",
                        "label": "back_wall",
                        "archetype": "wall_plane",
                        "x": 0.0,
                        "y": 2.60,
                        "size_x": 3.60,
                        "size_y": 0.10,
                        "z_min": 0.0,
                        "z_max": 2.40,
                        "yaw_rad": 0.0,
                        "confidence": 0.95,
                    }
                ],
                "clusters": [
                    {
                        "cluster_id": "chair_01",
                        "label": "open_leg_chair",
                        "archetype": "slab_with_legs",
                        "x": 0.0,
                        "y": 1.20,
                        "size_x": 0.56,
                        "size_y": 0.56,
                        "z_min": 0.0,
                        "z_max": 0.92,
                        "seat_height_m": 0.42,
                        "leg_radius_m": 0.025,
                        "yaw_rad": 0.0,
                        "confidence": 0.92,
                    }
                ],
                "anchors": res["teacher_brief"]["anchors"]["top_anchors"],
                "rulers": [],
            }
            self.mcp.save_spec(spec)
        return {"ok": True, "session_id": sid, "teacher_brief": res["teacher_brief"], "scene_spec": spec}

    def get_live_confident_twin(self, min_confidence: float = 0.80) -> dict[str, Any]:
        """Return ONLY high-confidence sculpted Blender MCP boxes + gold anchors for the phone AR overlay."""
        spec = self.mcp.load_spec()
        boxes: list[dict[str, Any]] = []
        for w in spec.get("walls") or []:
            conf = float(w.get("confidence", 0.90))
            if conf < min_confidence:
                continue
            cw = compile_archetype_parts({**w, "archetype": "wall_plane"})
            for p in cw["parts"]:
                boxes.append({**p, "kind": "wall", "cluster_id": cw["cluster_id"], "confidence": conf})
        for cl in spec.get("clusters") or []:
            conf = float(cl.get("confidence", 0.90))
            if conf < min_confidence:
                continue
            cc = compile_archetype_parts(cl)
            for p in cc["parts"]:
                boxes.append(
                    {
                        **p,
                        "kind": "passable" if cc["gremlin_passable"] else "solid",
                        "cluster_id": cc["cluster_id"],
                        "confidence": conf,
                    }
                )
        gold_anchors = [
            {
                "anchor_id": a.get("anchor_id"),
                "label": a.get("label"),
                "xyz": a.get("xyz_blender") or a.get("xyz") or [0.0, 0.0, 0.0],
            }
            for a in (spec.get("anchors") or [])
            if a.get("tier") == "gold"
        ]
        return {
            "ok": True,
            "session_id": spec.get("session_id", "active"),
            "min_confidence": min_confidence,
            "boxes": boxes,
            "gold_anchors": gold_anchors,
        }

    def get_session_payload(self, session_id: str, max_points: int = 12000) -> dict[str, Any]:
        sid = _safe_id(session_id)
        zp = self.session_zip_path(sid)
        out_dir = self.session_out_dir(sid)
        if not zp.exists():
            raise FileNotFoundError(f"Unknown session: {sid}")
        if not (out_dir / "teacher_brief.json").exists() or not (out_dir / "anchors.json").exists():
            run_reconstruction(zp, out_dir, voxel_size_m=0.04)
        else:
            # Upgrade previously cached 0-anchor or pre-visual-scoring runs automatically
            try:
                prev_anc = json.loads((out_dir / "anchors.json").read_text(encoding="utf-8"))
                anc_list = prev_anc.get("anchors") or []
                needs_upgrade = int(prev_anc.get("total_candidates", 0)) == 0 or (
                    bool(anc_list) and "visual_score" not in (anc_list[0].get("metrics") or {})
                )
                if needs_upgrade:
                    run_reconstruction(zp, out_dir, voxel_size_m=0.04)
            except Exception:
                run_reconstruction(zp, out_dir, voxel_size_m=0.04)

        bundle = load_capture_bundle(zp)
        brief = json.loads((out_dir / "teacher_brief.json").read_text(encoding="utf-8"))
        anchors_doc = json.loads((out_dir / "anchors.json").read_text(encoding="utf-8"))
        for a in anchors_doc.get("anchors") or []:
            if a.get("crop_file") and (out_dir / str(a["crop_file"])).exists():
                a["crop_url"] = f"/api/session/{sid}/anchor-crop/{a['anchor_id']}.jpg"
            else:
                a["crop_url"] = None
        ply_pts = read_ply_xyz(out_dir / "reconstruction.ply") if (out_dir / "reconstruction.ply").exists() else []
        step = max(1, len(ply_pts) // max(100, max_points))
        sampled_pts = [[round(p[0], 3), round(p[1], 3), round(p[2], 3)] for p in ply_pts[::step]]

        kfs_meta = []
        for kf in bundle.keyframes:
            cx, cy, cz = kf.camera_position_blender(bundle.floor_y_arcore)
            kfs_meta.append(
                {
                    "kf_id": kf.kf_id,
                    "rgb_url": f"/api/session/{sid}/frame/{kf.kf_id}.jpg",
                    "aux_rgb_url": f"/api/session/{sid}/aux/{kf.kf_id}.jpg" if kf.aux_rgb_file else None,
                    "depth_mode": kf.depth_mode,
                    "intrinsics": kf.intrinsics,
                    "camera_xyz_blender": [round(cx, 3), round(cy, 3), round(cz, 3)],
                    "camera_pose_arcore": kf.camera_pose,
                    "manual_snap": kf.manual_snap,
                }
            )

        spec = self.mcp.load_spec()
        compiled_walls = [compile_archetype_parts({**w, "archetype": "wall_plane"}) for w in (spec.get("walls") or [])]
        compiled_clusters = [compile_archetype_parts(c) for c in (spec.get("clusters") or [])]
        phone_trace = [[round(p[0], 3), round(p[1], 3), round(p[2], 3)] for p in bundle.walkable_points_blender()]

        return {
            "ok": True,
            "session_id": sid,
            "teacher_brief": brief,
            "anchors": anchors_doc,
            "points": sampled_pts,
            "total_points": len(ply_pts),
            "keyframes": kfs_meta,
            "phone_trace": phone_trace,
            "scene_spec": spec,
            "compiled_walls": compiled_walls,
            "compiled_clusters": compiled_clusters,
        }


def make_handler(state: ReceiverState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            self._send_bytes(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def _read_body(self, max_bytes: int = 250 * 1024 * 1024) -> bytes:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length < 0 or length > max_bytes:
                raise ValueError("Payload exceeds limit")
            return self.rfile.read(length) if length else b""

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Session-Id")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._send_bytes(200, (VIEWER_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "lan_url": state.lan_url,
                        "captures_dir": str(state.captures_dir),
                        "blender_target": f"{state.blender_host}:{state.blender_port}",
                    },
                )
                return

            if path == "/api/sessions":
                self._send_json(200, {"ok": True, "lan_url": state.lan_url, "sessions": state.list_sessions()})
                return

            if path == "/api/multiplayer-twin":
                self._send_json(200, export_multiplayer_twin(state.mcp.load_spec()))
                return

            if path == "/api/twin/live":
                qs = parse_qs(parsed.query)
                min_conf = float((qs.get("min_confidence") or ["0.80"])[0])
                self._send_json(200, state.get_live_confident_twin(min_confidence=min_conf))
                return

            # GET /api/session/<sid>/anchor-crop/<aid>.jpg
            m_crop = re.match(r"^/api/session/([^/]+)/anchor-crop/([^/]+)\.jpg$", path)
            if m_crop:
                sid, aid = _safe_id(m_crop.group(1)), _safe_id(m_crop.group(2))
                crop_p = state.session_out_dir(sid) / "anchor_crops" / f"{aid}.jpg"
                if not crop_p.exists():
                    self._send_json(404, {"ok": False, "error": "Anchor crop not found"})
                    return
                self._send_bytes(200, crop_p.read_bytes(), "image/jpeg")
                return

            # GET /api/session/<sid>/aux/<kf_id>.jpg
            m_aux = re.match(r"^/api/session/([^/]+)/aux/([^/]+)\.jpg$", path)
            if m_aux:
                sid, kf_id = _safe_id(m_aux.group(1)), _safe_id(m_aux.group(2))
                zp = state.session_zip_path(sid)
                if not zp.exists():
                    self._send_json(404, {"ok": False, "error": "Session not found"})
                    return
                bundle = load_capture_bundle(zp)
                raw = bundle.read_member_bytes(f"frames_aux/{kf_id}_aux.jpg")
                if not raw:
                    self._send_json(404, {"ok": False, "error": "Aux camera frame not found"})
                    return
                self._send_bytes(200, raw, "image/jpeg")
                return

            # GET /api/session/<sid>/frame/<kf_id>.jpg
            m_frame = re.match(r"^/api/session/([^/]+)/frame/([^/]+)\.jpg$", path)
            if m_frame:
                sid, kf_id = _safe_id(m_frame.group(1)), _safe_id(m_frame.group(2))
                zp = state.session_zip_path(sid)
                if not zp.exists():
                    self._send_json(404, {"ok": False, "error": "Session not found"})
                    return
                bundle = load_capture_bundle(zp)
                raw = bundle.read_member_bytes(f"frames/{kf_id}.jpg")
                if not raw:
                    self._send_json(404, {"ok": False, "error": "Keyframe image not found"})
                    return
                self._send_bytes(200, raw, "image/jpeg")
                return

            # GET /api/session/<sid>
            m_sess = re.match(r"^/api/session/([^/]+)$", path)
            if m_sess:
                try:
                    payload = state.get_session_payload(m_sess.group(1))
                    self._send_json(200, payload)
                except FileNotFoundError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            self._send_json(404, {"ok": False, "error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/bundle/upload":
                try:
                    qs = parse_qs(parsed.query)
                    sid = _safe_id(
                        self.headers.get("X-Session-Id")
                        or (qs.get("session_id", [None])[0])
                        or f"scan_{int(time.time())}"
                    )
                    is_async = (qs.get("async", ["0"])[0] or "0").lower() in ("1", "true", "yes")
                    auto_blender = (qs.get("auto_blender", ["0"])[0] or "0").lower() in ("1", "true", "yes")
                    raw = self._read_body()
                    if not raw:
                        self._send_json(400, {"ok": False, "error": "Empty bundle zip body"})
                        return

                    if is_async:
                        zp = state.session_zip_path(sid)
                        zp.write_bytes(raw)
                        # Anchor scans are only stored; keyframe_lab reads them from captures/.
                        if (qs.get("raw_only", ["0"])[0] or "0").lower() in ("1", "true", "yes"):
                            print(f"[WIFI UPLOAD] {sid} ({len(raw) / (1024 * 1024):.1f} MB) saved -> {zp}", flush=True)
                            self._send_json(200, {"ok": True, "session_id": sid, "zip_path": str(zp), "status": "saved"})
                            return
                        print(
                            f"[WIFI UPLOAD] {sid} ({len(raw) / (1024 * 1024):.1f} MB) saved -> "
                            f"starting background sculpt (auto_blender={auto_blender})...",
                            flush=True,
                        )

                        def _bg_sculpt() -> None:
                            try:
                                from twin_mcp.spatial_agent import run_spatial_sculpt

                                with state.lock:
                                    r = run_spatial_sculpt(
                                        zp,
                                        mcp=state.mcp,
                                        workspace_dir=state.captures_dir / "active",
                                        output_dir=state.session_out_dir(sid),
                                        push_blender=False,
                                        blender_host=state.blender_host,
                                        blender_port=state.blender_port,
                                    )
                                bl_msg = "skipped"
                                if auto_blender:
                                    try:
                                        bl = push_scene(
                                            state.mcp.spec_path,
                                            repo_root=REPO_ROOT,
                                            host=state.blender_host,
                                            port=state.blender_port,
                                        )
                                        bl_msg = f"OK ({bl.get('objects_created')} objs, {bl.get('total_tris')} tris)"
                                    except Exception as bl_exc:
                                        bl_msg = f"Blender offline ({bl_exc})"
                                print(
                                    f"[AUTO-SCULPT DONE] {sid}: {r['walls_count']} walls, "
                                    f"{r['clusters_count']} clusters, {r['gold_anchors']} gold anchors | Blender: {bl_msg}",
                                    flush=True,
                                )
                            except Exception as bg_exc:
                                print(f"[AUTO-SCULPT ERROR] {sid}: {bg_exc}", flush=True)

                        threading.Thread(target=_bg_sculpt, daemon=True).start()
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "session_id": sid,
                                "zip_path": str(zp),
                                "size_bytes": len(raw),
                                "status": "saved_and_sculpting",
                            },
                        )
                        return

                    res = state.ingest_bundle_bytes(str(sid), raw)
                    print(
                        f"[BUNDLE UPLOAD] {res['session_id']} -> "
                        f"{res['teacher_brief']['bundle']['keyframe_count']} KFs, "
                        f"{res['teacher_brief']['anchors']['gold_count']} gold anchors",
                        flush=True,
                    )
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if path == "/api/demo":
                try:
                    res = state.create_demo_session()
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            m_sculpt = re.match(r"^/api/session/([^/]+)/sculpt$", path)
            if m_sculpt:
                try:
                    from twin_mcp.spatial_agent import run_spatial_sculpt

                    sid = _safe_id(m_sculpt.group(1))
                    zp = state.session_zip_path(sid)
                    if not zp.exists():
                        self._send_json(404, {"ok": False, "error": f"Session not found: {sid}"})
                        return
                    raw_body = self._read_body(max_bytes=1024 * 1024)
                    opts = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                    with state.lock:
                        res = run_spatial_sculpt(
                            zp,
                            mcp=state.mcp,
                            workspace_dir=state.captures_dir / "active",
                            output_dir=state.session_out_dir(sid),
                            ollama_model=opts.get("ollama_model") or None,
                            push_blender=bool(opts.get("push_blender", False)),
                            blender_host=state.blender_host,
                            blender_port=state.blender_port,
                        )
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if path == "/api/blender/clear":
                try:
                    from twin_mcp.bridge import clear_collection

                    removed = clear_collection(
                        "DOOM_TWIN",
                        repo_root=REPO_ROOT,
                        host=state.blender_host,
                        port=state.blender_port,
                    )
                    state.mcp.save_spec(
                        {
                            "schema_version": "doom_scene_spec_v2",
                            "session_id": "cleared",
                            "floor_bounds": {"min_x": -1.5, "max_x": 1.5, "min_y": -0.5, "max_y": 2.5},
                            "walls": [],
                            "clusters": [],
                            "anchors": [],
                            "rulers": [],
                        }
                    )
                    self._send_json(200, {"ok": True, "removed": removed})
                except Exception as exc:
                    self._send_json(502, {"ok": False, "error": str(exc)})
                return

            if path == "/api/spatiallm/import":
                try:
                    from twin_mcp.spatiallm_bridge import import_spatiallm_layout

                    raw_body = self._read_body(max_bytes=5 * 1024 * 1024)
                    opts = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                    layout_src = opts.get("layout_text") or opts.get("layout_path")
                    if not layout_src:
                        self._send_json(400, {"ok": False, "error": "Missing layout_text or layout_path"})
                        return
                    sid = opts.get("session_id")
                    bp = state.session_zip_path(_safe_id(sid)) if sid else None
                    with state.lock:
                        res = import_spatiallm_layout(
                            layout_src,
                            mcp=state.mcp,
                            workspace_dir=state.captures_dir,
                            bundle_path=bp if (bp and bp.exists()) else None,
                            push_blender=bool(opts.get("push_blender", False)),
                            blender_host=state.blender_host,
                            blender_port=state.blender_port,
                        )
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if path == "/api/blender/push":
                try:
                    spec_p = state.mcp.spec_path
                    if not spec_p.exists():
                        state.mcp.save_spec(state.mcp.load_spec())
                    res = push_scene(
                        spec_p,
                        repo_root=REPO_ROOT,
                        host=state.blender_host,
                        port=state.blender_port,
                    )
                    self._send_json(200, {"ok": True, "result": res})
                except BlenderBridgeError as exc:
                    self._send_json(502, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            self._send_json(404, {"ok": False, "error": f"Not found: {path}"})

    return Handler


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="DOOM_SCAN v2 PC Bundle Receiver & Side-by-Side Viewer")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--captures-dir", default=str(DEFAULT_CAPTURES_DIR))
    p.add_argument("--blender-host", default="127.0.0.1")
    p.add_argument("--blender-port", type=int, default=9876)
    a = p.parse_args(argv)

    lan_ip = detect_lan_ip()
    lan_url = f"http://{lan_ip}:{a.port}"
    state = ReceiverState(
        captures_dir=Path(a.captures_dir),
        lan_url=lan_url,
        blender_host=a.blender_host,
        blender_port=a.blender_port,
    )
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(state))
    print("=" * 66)
    print("  DOOM_SCAN v2 — PC BUNDLE RECEIVER & SIDE-BY-SIDE INSPECTOR")
    print("=" * 66)
    print(f"  Side-by-Side Viewer  : http://localhost:{a.port}")
    print(f"  Android App PC URL   : {lan_url}  (Wi-Fi; allow TCP {a.port} in Windows Firewall)")
    print(f"  USB Cable Shortcut   : adb reverse tcp:{a.port} tcp:{a.port}  -> use http://127.0.0.1:{a.port}")
    print(f"  Captures Directory   : {state.captures_dir}")
    print(f"  Blender MCP Target   : {a.blender_host}:{a.blender_port}")
    print("=" * 66)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
