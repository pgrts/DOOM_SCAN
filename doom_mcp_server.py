"""Standalone zero-dependency MCP server (stdio JSON-RPC 2.0) for DOOM_SCAN 2.5D.

Bridges clean 2.5D WALKABLE + OOB_HEIGHT heightmap tools directly to Blender 5.2 / 4.x
(`mcp-for-blender` addon on 127.0.0.1:9876). Zero pip installs needed on Python 3.14.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from blender_bridge import (
    BlenderBridgeError,
    clear_doom_blockout,
    ping_blender,
    push_doom_blockout,
)
from doom_core import (
    BlockoutParams,
    apply_scan_delta,
    generate_sample_apartment_scan,
    ingest_point_cloud_to_depth_points,
    load_scan_file,
    normalize_scan,
    solve_heightmap,
)

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SCAN_PATH = REPO_ROOT / "data" / "apartment_scan.json"
SAMPLE_SCAN_PATH = REPO_ROOT / "data" / "sample_apartment_scan.json"

SERVER_INFO = {
    "name": "doom-scan-blender-mcp",
    "version": "2.0.0",
}

HEIGHTMAP_PARAM_PROPERTIES: dict[str, Any] = {
    "scan_path": {
        "type": "string",
        "description": "Path to apartment_scan.json (defaults to data/apartment_scan.json).",
    },
    "cell_size": {
        "type": "number",
        "minimum": 0.05,
        "maximum": 0.50,
        "default": 0.10,
        "description": "2D grid resolution in meters (default 0.10m for crisp room & furniture edges).",
    },
    "walkable_radius": {"type": "number", "minimum": 0.10, "maximum": 1.00, "default": 0.28},
    "oob_margin": {"type": "number", "minimum": 0.10, "maximum": 2.00, "default": 0.40},
    "height_quantize_m": {
        "type": "number",
        "minimum": 0.02,
        "maximum": 0.50,
        "default": 0.10,
        "description": "Vertical quantization step in meters so flat tops (couches, desks, walls) greedy-merge cleanly.",
    },
    "height_percentile": {
        "type": "number",
        "minimum": 0.50,
        "maximum": 0.99,
        "default": 0.90,
        "description": "Per-cell Z percentile (0.90 rejects depth spikes while preserving true top height).",
    },
    "min_depth_hits": {"type": "integer", "minimum": 1, "maximum": 10, "default": 1},
    "min_oob_height": {"type": "number", "default": 0.1016},
    "max_oob_height": {"type": "number", "default": 2.80},
    "default_wall_height": {"type": "number", "default": 2.40},
    "unmeasured_oob_mode": {
        "type": "string",
        "enum": ["perimeter", "solid", "none"],
        "default": "perimeter",
        "description": "'perimeter' adds outer border walls next to walkable space; 'none' shows only real depth-measured OOB; 'solid' fills entire bounding box.",
    },
    "smooth_heights": {
        "type": "boolean",
        "default": True,
        "description": "Apply 3x3 edge-preserving median filter across measured OOB cells to kill depth speckle.",
    },
    "include_stations": {"type": "boolean", "default": True},
    "include_4in_curb": {"type": "boolean", "default": False},
    "hide_default_cube": {"type": "boolean", "default": True},
    "doom_palette": {
        "type": "string",
        "enum": ["heightmap", "iceblock", "doom_classic"],
        "default": "heightmap",
    },
    "center_origin": {"type": "boolean", "default": False},
    "collection_name": {"type": "string", "default": "DOOM_SCAN"},
    "export_glb_path": {"type": "string"},
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "ping_blender",
        "description": "Verify connection to Blender 5.2 / 4.x mcp-for-blender addon (:9876) and return version & scene info.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_scan_summary",
        "description": "Inspect apartment_scan.json: walkable area, depth point count, distinct measured Z-height levels, and greedy block compression.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {"type": "string"},
                "cell_size": {"type": "number", "default": 0.10},
                "height_quantize_m": {"type": "number", "default": 0.10},
                "unmeasured_oob_mode": {
                    "type": "string",
                    "enum": ["perimeter", "solid", "none"],
                    "default": "perimeter",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "solve_heightmap",
        "description": "Solve the pure-Python 2.5D WALKABLE + OOB_HEIGHT grid without modifying Blender.",
        "inputSchema": {
            "type": "object",
            "properties": {
                k: v
                for k, v in HEIGHTMAP_PARAM_PROPERTIES.items()
                if k not in ("collection_name", "export_glb_path", "hide_default_cube")
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "build_doom_blockout",
        "description": "Build or rebuild the 1:1 2.5D WALKABLE + OOB_HEIGHT heightmap mesh inside Blender 5.2 / 4.x.",
        "inputSchema": {
            "type": "object",
            "properties": HEIGHTMAP_PARAM_PROPERTIES,
            "additionalProperties": False,
        },
    },
    {
        "name": "ingest_point_cloud",
        "description": "Ingest an offline 3D point cloud (e.g. from Depth Anything / MASt3R / VGGT on your GTX 1660) straight into the (X, Y) -> OOB_HEIGHT grid.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "points": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "description": "List of [x, y, z] points in meters.",
                },
                "coord_system": {"type": "string", "enum": ["blender_z_up", "webxr_y_up"], "default": "blender_z_up"},
                "floor_z": {"type": "number", "default": 0.0},
                "replace": {"type": "boolean", "default": True},
                "push_to_blender": {"type": "boolean", "default": False},
            },
            "required": ["points"],
            "additionalProperties": False,
        },
    },
    {
        "name": "load_sample_apartment",
        "description": "Load the realistic 2.5D sample apartment (walls 2.5m, bookshelf 1.8m, couch 0.85m, desk 0.75m, bed 0.6m, table 0.45m, floor clutter 0.25m) into data/apartment_scan.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "push_to_blender": {"type": "boolean", "default": False},
                "cell_size": {"type": "number", "default": 0.10},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "clear_doom_blockout",
        "description": "Cleanly remove only the DOOM_SCAN collection from Blender without disturbing the :9876 MCP socket.",
        "inputSchema": {
            "type": "object",
            "properties": {"collection_name": {"type": "string", "default": "DOOM_SCAN"}},
            "additionalProperties": False,
        },
    },
]


class DoomMcpServer:
    """Pure-stdlib JSON-RPC 2.0 MCP server."""

    def __init__(
        self,
        blender_host: str = "127.0.0.1",
        blender_port: int = 9876,
        default_scan_path: Path = DEFAULT_SCAN_PATH,
    ) -> None:
        self.blender_host = blender_host
        self.blender_port = int(blender_port)
        self.default_scan_path = Path(default_scan_path).resolve()

    def _resolve_scan_path(self, raw_path: str | None) -> Path:
        if raw_path:
            return Path(raw_path).expanduser().resolve()
        if self.default_scan_path.exists():
            return self.default_scan_path
        if SAMPLE_SCAN_PATH.exists():
            return SAMPLE_SCAN_PATH
        self.default_scan_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_scan_path.write_text(json.dumps(generate_sample_apartment_scan()), encoding="utf-8")
        return self.default_scan_path

    def _extract_params(self, args: dict[str, Any]) -> BlockoutParams:
        allowed = set(BlockoutParams.__dataclass_fields__.keys())
        filtered = {k: v for k, v in args.items() if k in allowed and v is not None}
        return BlockoutParams(**filtered).clamped()

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = arguments or {}
        if name == "ping_blender":
            return ping_blender(host=self.blender_host, port=self.blender_port)

        if name == "get_scan_summary":
            scan_p = self._resolve_scan_path(args.get("scan_path"))
            scan = load_scan_file(scan_p)
            solved = solve_heightmap(scan, self._extract_params(args))
            return {
                "scan_path": str(scan_p),
                "scan_id": scan.scan_id,
                "updated_at": scan.updated_at,
                "floor_y": scan.floor_y,
                "solved_stats": solved.stats(),
            }

        if name == "solve_heightmap":
            scan_p = self._resolve_scan_path(args.get("scan_path"))
            scan = load_scan_file(scan_p)
            solved = solve_heightmap(scan, self._extract_params(args))
            return {"scan_path": str(scan_p), "preview": solved.to_preview_dict()}

        if name == "build_doom_blockout":
            scan_p = self._resolve_scan_path(args.get("scan_path"))
            return push_doom_blockout(
                scan_path=scan_p,
                params=self._extract_params(args),
                repo_root=REPO_ROOT,
                host=self.blender_host,
                port=self.blender_port,
                export_glb_path=args.get("export_glb_path"),
            )

        if name == "ingest_point_cloud":
            depth_pts = ingest_point_cloud_to_depth_points(
                args["points"],
                floor_z=float(args.get("floor_z", 0.0)),
                coord_system=str(args.get("coord_system", "blender_z_up")),
            )
            existing = (
                json.loads(self.default_scan_path.read_text(encoding="utf-8"))
                if self.default_scan_path.exists()
                else {"schema_version": "2.0", "coord_system": "webxr_y_up", "walkable": [], "depth_points": []}
            )
            delta = {"depth_points": depth_pts} if args.get("replace", True) else {"depth_append": depth_pts}
            merged = apply_scan_delta(existing, delta)
            self.default_scan_path.parent.mkdir(parents=True, exist_ok=True)
            self.default_scan_path.write_text(json.dumps(merged), encoding="utf-8")
            solved = solve_heightmap(normalize_scan(merged))
            out: dict[str, Any] = {"ingested_points": len(depth_pts), "stats": solved.stats()}
            if args.get("push_to_blender"):
                out["blender"] = push_doom_blockout(
                    scan_path=self.default_scan_path,
                    params=BlockoutParams(),
                    repo_root=REPO_ROOT,
                    host=self.blender_host,
                    port=self.blender_port,
                )
            return out

        if name == "load_sample_apartment":
            sample = generate_sample_apartment_scan()
            self.default_scan_path.parent.mkdir(parents=True, exist_ok=True)
            self.default_scan_path.write_text(json.dumps(sample), encoding="utf-8")
            bp = BlockoutParams(cell_size=float(args.get("cell_size", 0.10))).clamped()
            solved = solve_heightmap(normalize_scan(sample), bp)
            out = {"scan_path": str(self.default_scan_path), "stats": solved.stats()}
            if args.get("push_to_blender"):
                out["blender"] = push_doom_blockout(
                    scan_path=self.default_scan_path,
                    params=bp,
                    repo_root=REPO_ROOT,
                    host=self.blender_host,
                    port=self.blender_port,
                )
            return out

        if name == "clear_doom_blockout":
            return clear_doom_blockout(
                collection_name=str(args.get("collection_name", "DOOM_SCAN")),
                repo_root=REPO_ROOT,
                host=self.blender_host,
                port=self.blender_port,
            )

        raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                result = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                        "isError": False,
                    },
                }
            except (BlenderBridgeError, ValueError, OSError) as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, indent=2)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                sys.stdout.write(
                    json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n"
                )
                sys.stdout.flush()
                continue
            reply = self.handle_request(msg)
            if reply is not None:
                sys.stdout.write(json.dumps(reply) + "\n")
                sys.stdout.flush()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="DOOM_SCAN 2.5D Blender MCP server (stdio)")
    p.add_argument("--blender-host", default=os.environ.get("BLENDER_HOST", "127.0.0.1"))
    p.add_argument("--blender-port", type=int, default=int(os.environ.get("BLENDER_PORT", "9876")))
    p.add_argument("--scan-file", default=str(DEFAULT_SCAN_PATH))
    args = p.parse_args(argv)
    DoomMcpServer(
        blender_host=args.blender_host,
        blender_port=args.blender_port,
        default_scan_path=Path(args.scan_file),
    ).serve_stdio()


if __name__ == "__main__":
    main()
