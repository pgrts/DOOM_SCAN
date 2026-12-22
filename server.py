"""Local PC server for DOOM_SCAN (Pixel 8a WebXR scanner + live Blender 5.2 bridge).

Zero external Python dependencies (stdlib only; tested on Python 3.12-3.14).

Usage on Windows:
    python server.py
    python server.py --live-blender
    python server.py --port 8000 --blender-port 9876 --lod 1
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from blender_bridge import BlenderBridgeError, push_doom_blockout
from doom_core import (
    BlockoutParams,
    apply_scan_delta,
    generate_sample_apartment_scan,
    normalize_scan,
    solve_blockout,
)

REPO_ROOT = Path(__file__).resolve().parent
WEB_DIR = REPO_ROOT / "web"
DATA_DIR = REPO_ROOT / "data"
DEFAULT_SCAN_PATH = DATA_DIR / "apartment_scan.json"
SAMPLE_SCAN_PATH = DATA_DIR / "sample_apartment_scan.json"


def detect_lan_ip() -> str:
    """Return this PC's primary LAN IPv4 address without sending network traffic."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip:
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def parse_blockout_params(mapping: dict[str, Any]) -> BlockoutParams:
    """Parse BlockoutParams from JSON dict or URL query parameters."""

    def get_val(key: str, default: Any) -> Any:
        raw = mapping.get(key, default)
        if isinstance(raw, list):
            raw = raw[0] if raw else default
        return raw

    def to_bool(val: Any) -> bool:
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in ("1", "true", "yes", "on")

    return BlockoutParams(
        cell_size=float(get_val("cell_size", 0.25)),
        walkable_radius=float(get_val("walkable_radius", 0.34)),
        capsule_max_step=float(get_val("capsule_max_step", 1.25)),
        oob_margin=float(get_val("oob_margin", 0.75)),
        oob_height=float(get_val("oob_height", 2.60)),
        floor_thickness=float(get_val("floor_thickness", 0.12)),
        curb_height=float(get_val("curb_height", 0.1016)),
        ceiling_height=float(get_val("ceiling_height", 2.60)),
        include_ceiling=to_bool(get_val("include_ceiling", False)),
        include_colliders=to_bool(get_val("include_colliders", True)),
        include_hide_zones=to_bool(get_val("include_hide_zones", False)),
        station_mode=str(get_val("station_mode", "separate")),
        oob_mode=str(get_val("oob_mode", "iceblock")),
        lod=int(get_val("lod", 1)),
        center_origin=to_bool(get_val("center_origin", False)),
        smooth_pinholes=to_bool(get_val("smooth_pinholes", True)),
        collection_name=str(get_val("collection_name", "DOOM_SCAN")),
        doom_palette=str(get_val("doom_palette", "iceblock")),
    ).clamped()


class ScanServerState:
    """Thread-safe shared state for scan persistence and live Blender auto-push."""

    def __init__(
        self,
        scan_path: Path,
        lan_url: str,
        live_blender: bool = False,
        blender_host: str = "127.0.0.1",
        blender_port: int = 9876,
        default_params: BlockoutParams | None = None,
    ) -> None:
        self.scan_path = scan_path
        self.lan_url = lan_url
        self.live_blender = live_blender
        self.blender_host = blender_host
        self.blender_port = blender_port
        self.default_params = (default_params or BlockoutParams()).clamped()
        self.lock = threading.Lock()
        self.last_blender_push = 0.0
        self.sync_counter = 0
        self._blender_push_lock = threading.Lock()

        self.scan_path.parent.mkdir(parents=True, exist_ok=True)

    def _empty_scan(self) -> dict[str, Any]:
        return {
            "schema_version": "1.1",
            "scan_id": "empty",
            "coord_system": "webxr_y_up",
            "floor_y": 0.0,
            "walkable": [],
            "oob_marks": [],
            "stations": [],
            "furniture": [],
            "sectors": [],
        }

    def read_raw_scan(self) -> dict[str, Any]:
        with self.lock:
            if not self.scan_path.exists():
                return self._empty_scan()
            return json.loads(self.scan_path.read_text(encoding="utf-8"))

    def write_raw_scan(self, data: dict[str, Any]) -> dict[str, Any]:
        enriched = dict(data)
        enriched.setdefault("schema_version", "1.1")
        enriched.setdefault("coord_system", "webxr_y_up")
        enriched["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp_path = self.scan_path.with_suffix(".json.tmp")
        encoded = json.dumps(enriched, indent=2)
        with self.lock:
            tmp_path.write_text(encoded, encoding="utf-8")
            tmp_path.replace(self.scan_path)
            self.sync_counter += 1
        return enriched

    def apply_delta_and_save(self, delta: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            existing = (
                json.loads(self.scan_path.read_text(encoding="utf-8"))
                if self.scan_path.exists()
                else self._empty_scan()
            )
            merged = apply_scan_delta(existing, delta)
            merged["updated_at"] = datetime.now(timezone.utc).isoformat()
            tmp_path = self.scan_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
            tmp_path.replace(self.scan_path)
            self.sync_counter += 1
            return merged

    def trigger_live_blender_async(self, params: BlockoutParams | None = None) -> None:
        if not self.live_blender:
            return
        now = time.monotonic()
        if now - self.last_blender_push < 1.5:
            return
        self.last_blender_push = now
        use_params = params or self.default_params

        def _worker() -> None:
            if not self._blender_push_lock.acquire(blocking=False):
                return
            try:
                res = push_doom_blockout(
                    scan_path=self.scan_path,
                    params=use_params,
                    repo_root=REPO_ROOT,
                    host=self.blender_host,
                    port=self.blender_port,
                    timeout=20.0,
                )
                objs = res.get("objects_created", "?")
                ms = res.get("elapsed_ms", "?")
                print(f"[BLENDER LIVE] Rebuilt DOOM_SCAN ({objs} objs, {ms}ms)")
            except BlenderBridgeError as exc:
                print(f"[BLENDER LIVE] Skipped ({exc})")
            finally:
                self._blender_push_lock.release()

        threading.Thread(target=_worker, daemon=True).start()


def make_handler(state: ScanServerState) -> type[BaseHTTPRequestHandler]:
    class DoomScanHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self._send_bytes(code, raw, "application/json; charset=utf-8")

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            if length > 20 * 1024 * 1024:
                raise ValueError("Payload too large (>20MB)")
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                html = (WEB_DIR / "index.html").read_bytes()
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if path in ("/preview", "/preview.html"):
                html = (WEB_DIR / "preview.html").read_bytes()
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if path == "/api/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "lan_url": state.lan_url,
                        "scan_path": str(state.scan_path),
                        "live_blender": state.live_blender,
                        "blender_target": f"{state.blender_host}:{state.blender_port}",
                        "sync_counter": state.sync_counter,
                    },
                )
                return

            if path in ("/api/scan", "/scan"):
                self._send_json(200, state.read_raw_scan())
                return

            if path == "/api/colliders":
                qs = parse_qs(parsed.query)
                params = parse_blockout_params(qs) if qs else state.default_params
                raw_scan = state.read_raw_scan()
                solved = solve_blockout(normalize_scan(raw_scan), params)
                prev = solved.to_preview_dict()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "stats": prev["stats"],
                        "colliders": prev["colliders"],
                        "hide_pockets": prev["hide_pockets"],
                    },
                )
                return

            if path == "/api/preview":
                qs = parse_qs(parsed.query)
                params = parse_blockout_params(qs) if qs else state.default_params
                raw_scan = state.read_raw_scan()
                solved = solve_blockout(normalize_scan(raw_scan), params)
                self._send_json(
                    200,
                    {
                        "lan_url": state.lan_url,
                        "scan_path": str(state.scan_path),
                        "raw_scan": raw_scan,
                        "preview": solved.to_preview_dict(),
                    },
                )
                return

            self._send_json(404, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/scan/delta":
                try:
                    delta = self._read_json_body()
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                    return

                saved = state.apply_delta_and_save(delta)
                solved = solve_blockout(normalize_scan(saved), state.default_params)
                stats = solved.stats()
                ar_feedback = solved.to_ar_feedback_dict()
                appended = len(delta.get("walkable_append", []) or [])
                print(
                    f"[DELTA #{state.sync_counter}] +{appended} pts "
                    f"(total {len(saved.get('walkable', []))} | {stats['walkable_area_m2']}m²) | "
                    f"Walls: {stats['boundary_wall_segments']} | OOB: {stats['oob_iceblocks']} | "
                    f"Colliders: {stats['compound_colliders']}"
                )
                state.trigger_live_blender_async()
                self._send_json(200, {"ok": True, "stats": stats, "ar": ar_feedback})
                return

            if path in ("/api/scan", "/scan"):
                try:
                    data = self._read_json_body()
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                    return

                saved = state.write_raw_scan(data)
                solved = solve_blockout(normalize_scan(saved), state.default_params)
                stats = solved.stats()
                print(
                    f"[SYNC #{state.sync_counter}] "
                    f"Walkable: {len(saved.get('walkable', []))} pts ({stats['walkable_area_m2']}m²) | "
                    f"OOB iceblocks: {stats['oob_iceblocks']} ({stats['compression_ratio']}x) | "
                    f"Stations: {stats['stations']} | Sectors: {stats['height_sectors']}"
                )
                state.trigger_live_blender_async()
                self._send_json(
                    200,
                    {"ok": True, "stats": stats, "ar": solved.to_ar_feedback_dict()},
                )
                return

            if path == "/api/load-sample":
                if SAMPLE_SCAN_PATH.exists():
                    sample = json.loads(SAMPLE_SCAN_PATH.read_text(encoding="utf-8"))
                else:
                    sample = generate_sample_apartment_scan()
                saved = state.write_raw_scan(sample)
                solved = solve_blockout(normalize_scan(saved), state.default_params)
                stats = solved.stats()
                print(
                    f"[SAMPLE LOADED] Walkable: {len(saved['walkable'])} pts | "
                    f"OOB iceblocks: {stats['oob_iceblocks']} | "
                    f"Colliders: {stats['compound_colliders']} | Hide pockets: {stats['hide_pockets']}"
                )
                state.trigger_live_blender_async()
                self._send_json(200, {"ok": True, "stats": stats})
                return

            if path == "/api/push-blender":
                try:
                    body = self._read_json_body()
                    params = parse_blockout_params(body) if body else state.default_params
                    if not state.scan_path.exists():
                        state.write_raw_scan(generate_sample_apartment_scan())
                    result = push_doom_blockout(
                        scan_path=state.scan_path,
                        params=params,
                        repo_root=REPO_ROOT,
                        host=state.blender_host,
                        port=state.blender_port,
                        timeout=30.0,
                    )
                    self._send_json(200, {"ok": True, "result": result})
                except BlenderBridgeError as exc:
                    self._send_json(502, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            self._send_json(404, {"error": f"Not found: {path}"})

    return DoomScanHandler


def ensure_self_signed_cert(cert_path: Path, key_path: Path, lan_ip: str) -> bool:
    """Generate a local self-signed TLS cert via openssl if requested via --https."""
    if cert_path.exists() and key_path.exists():
        return True
    openssl = shutil.which("openssl")
    if not openssl:
        return False
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        openssl,
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-days",
        "30",
        "-subj",
        f"/CN={lan_ip}",
        "-addext",
        f"subjectAltName=IP:{lan_ip},IP:127.0.0.1,DNS:localhost",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode == 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DOOM_SCAN local WebXR server + Blender 5.2 bridge")
    p.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    p.add_argument("--scan-file", default=str(DEFAULT_SCAN_PATH), help="Path to apartment_scan.json")
    p.add_argument(
        "--live-blender",
        action="store_true",
        help="Automatically rebuild DOOM_SCAN inside Blender (:9876) as phone scans arrive",
    )
    p.add_argument("--blender-host", default="127.0.0.1", help="Blender MCP addon host")
    p.add_argument("--blender-port", type=int, default=9876, help="Blender MCP addon TCP port")
    p.add_argument("--lod", type=int, default=1, choices=[0, 1, 2], help="Default LOD tier (0/1/2)")
    p.add_argument("--cell-size", type=float, default=0.25, help="Default voxel cell size in meters")
    p.add_argument("--https", action="store_true", help="Serve HTTPS (auto-creates dev cert via openssl)")
    p.add_argument("--cert", default=str(DATA_DIR / "dev_cert.pem"), help="TLS certificate path")
    p.add_argument("--key", default=str(DATA_DIR / "dev_key.pem"), help="TLS private key path")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    lan_ip = detect_lan_ip()
    scheme = "https" if args.https else "http"
    lan_url = f"{scheme}://{lan_ip}:{args.port}"

    default_params = BlockoutParams(lod=args.lod, cell_size=args.cell_size).clamped()
    state = ScanServerState(
        scan_path=Path(args.scan_file).resolve(),
        lan_url=lan_url,
        live_blender=args.live_blender,
        blender_host=args.blender_host,
        blender_port=args.blender_port,
        default_params=default_params,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))

    if args.https:
        cert_p, key_p = Path(args.cert), Path(args.key)
        if not ensure_self_signed_cert(cert_p, key_p, lan_ip):
            print("ERROR: --https requested but openssl was not found and no cert/key exist.", file=sys.stderr)
            sys.exit(1)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(cert_p), keyfile=str(key_p))
        server.socket = ctx.wrap_socket(server.socket, server_side=True)

    print("=" * 68)
    print("  DOOM_SCAN LOCAL SERVER READY (DROP 1: AR WIREFRAME + COLLIDERS)")
    print("=" * 68)
    print(f"  PC Automap & 3D Ferret Sim : {scheme}://localhost:{args.port}/preview")
    print(f"  Pixel 8a WebXR Scanner     : {lan_url}")
    print(f"  Scan JSON Output           : {state.scan_path}")
    print(f"  Live Blender Push (:9876)  : {'ON' if args.live_blender else 'OFF (use --live-blender or /preview button)'}")
    if not args.https:
        print("-" * 68)
        print("  PIXEL 8a CHROME ONE-TIME SETUP (same Wi-Fi):")
        print("  1. Open: chrome://flags/#unsafely-treat-insecure-origin-as-secure")
        print(f"  2. Enable & enter: {lan_url}")
        print(f"  3. Relaunch Chrome -> open {lan_url} -> tap START AR")
    print("=" * 68)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down DOOM_SCAN server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
