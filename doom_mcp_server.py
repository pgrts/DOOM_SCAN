"""Standalone zero-dependency MCP server (stdio JSON-RPC 2.0) for DOOM_SCAN.

Exposes parameterized DOOM procedural blockout tools that bridge directly to
your running Blender 5.2 / 4.x `mcp-for-blender` addon on 127.0.0.1:9876.

Works out of the box on Windows + Python 3.14 with zero pip installs:
    python doom_mcp_server.py
    python doom_mcp_server.py --blender-host 127.0.0.1 --blender-port 9876
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
    generate_sample_apartment_scan,
    load_scan_file,
    normalize_scan,
    solve_blockout,
)

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SCAN_PATH = REPO_ROOT / "data" / "apartment_scan.json"
SAMPLE_SCAN_PATH = REPO_ROOT / "data" / "sample_apartment_scan.json"

SERVER_INFO = {
    "name": "doom-scan-blender-mcp",
    "version": "1.0.0",
}

BLOCKOUT_PARAM_PROPERTIES: dict[str, Any] = {
    "scan_path": {
        "type": "string",
        "description": "Path to apartment_scan.json (defaults to data/apartment_scan.json).",
    },
    "lod": {
        "type": "integer",
        "enum": [0, 1, 2],
        "default": 1,
        "description": "Detail tier: 0 = raw monolithic OOB iceblocks, 1 = DOOM sectors + 4-inch OOB curb + procedural stations, 2 = enhanced digital twin with corner pillars & sector lights.",
    },
    "cell_size": {
        "type": "number",
        "minimum": 0.08,
        "maximum": 1.0,
        "default": 0.25,
        "description": "2D occupancy voxel size in meters.",
    },
    "walkable_radius": {
        "type": "number",
        "minimum": 0.10,
        "maximum": 1.50,
        "default": 0.34,
        "description": "Phone/body walkable clearance radius in meters carved out of the OOB iceblock.",
    },
    "oob_margin": {
        "type": "number",
        "minimum": 0.20,
        "maximum": 3.00,
        "default": 0.75,
        "description": "Outer solid OOB iceblock border padding around scanned space in meters.",
    },
    "oob_height": {
        "type": "number",
        "minimum": 0.40,
        "maximum": 6.00,
        "default": 2.60,
        "description": "Height of OOB iceblock walls/volumes in meters.",
    },
    "floor_thickness": {
        "type": "number",
        "minimum": 0.02,
        "maximum": 0.50,
        "default": 0.12,
        "description": "Walkable floor slab thickness in meters (extends downward from Z=0).",
    },
    "curb_height": {
        "type": "number",
        "minimum": 0.02,
        "maximum": 0.50,
        "default": 0.1016,
        "description": "Height of the OOB boundary curb reference trim in meters (default 0.1016m = 4 inches).",
    },
    "ceiling_height": {
        "type": "number",
        "minimum": 1.50,
        "maximum": 6.00,
        "default": 2.60,
        "description": "Ceiling elevation in meters when include_ceiling is true or LOD 2 lights are added.",
    },
    "include_ceiling": {
        "type": "boolean",
        "default": False,
        "description": "Whether to add an overhead ceiling slab.",
    },
    "oob_mode": {
        "type": "string",
        "enum": ["iceblock", "walls_only"],
        "default": "iceblock",
        "description": "'iceblock' emits solid greedy-merged OOB volumes; 'walls_only' emits only the 1-cell border shell.",
    },
    "station_mode": {
        "type": "string",
        "enum": ["separate", "merge_into_oob", "ignore"],
        "default": "separate",
        "description": "'separate' spawns station objects; 'merge_into_oob' absorbs stations into the OOB iceblock to save compute; 'ignore' omits stations.",
    },
    "doom_palette": {
        "type": "string",
        "enum": ["iceblock", "doom_classic", "cyber_grid"],
        "default": "iceblock",
        "description": "Material palette applied to Solid & Material viewport shaders.",
    },
    "center_origin": {
        "type": "boolean",
        "default": False,
        "description": "If true, centers the solved blockout around world origin (0, 0, 0).",
    },
    "collection_name": {
        "type": "string",
        "default": "DOOM_SCAN",
        "description": "Blender collection name rebuilt non-destructively on each run.",
    },
    "export_glb_path": {
        "type": "string",
        "description": "Optional output path to export the DOOM_SCAN blockout as a .glb asset.",
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "ping_blender",
        "description": "Verify connection to the running Blender 5.2 / 4.x mcp-for-blender addon (:9876) and return Blender version and scene collections.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_scan_summary",
        "description": "Inspect the latest 3-label apartment scan JSON (walkable breadcrumbs, OOB iceblock count & compression ratio, stations, and bounds).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {
                    "type": "string",
                    "description": "Optional path to a scan JSON file (defaults to data/apartment_scan.json).",
                },
                "cell_size": {"type": "number", "default": 0.25},
                "walkable_radius": {"type": "number", "default": 0.34},
                "station_mode": {
                    "type": "string",
                    "enum": ["separate", "merge_into_oob", "ignore"],
                    "default": "separate",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "solve_doom_grid",
        "description": "Run the pure-Python occupancy grid and greedy OOB iceblock solver without modifying Blender, returning full geometry stats and merged rectangles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                k: v
                for k, v in BLOCKOUT_PARAM_PROPERTIES.items()
                if k not in ("collection_name", "export_glb_path")
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "build_doom_blockout",
        "description": "Build or rebuild the parameterized DOOM procedural blockout inside Blender 5.2 / 4.x from the latest Pixel 8a WebXR scan JSON (or sample apartment).",
        "inputSchema": {
            "type": "object",
            "properties": BLOCKOUT_PARAM_PROPERTIES,
            "additionalProperties": False,
        },
    },
    {
        "name": "load_sample_apartment",
        "description": "Write a realistic sample 3-label apartment scan (hallway, living room around OOB coffee table, bedroom, couch/chair/bed) to data/apartment_scan.json and optionally build it in Blender immediately.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "push_to_blender": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, immediately pushes the sample apartment blockout into Blender (:9876).",
                },
                "lod": {"type": "integer", "enum": [0, 1, 2], "default": 1},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "clear_doom_blockout",
        "description": "Cleanly remove only the DOOM_SCAN collection from Blender without disturbing other scene objects or the :9876 MCP socket.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "collection_name": {"type": "string", "default": "DOOM_SCAN"},
            },
            "additionalProperties": False,
        },
    },
]


class DoomMcpServer:
    """Pure-stdlib JSON-RPC 2.0 MCP tool server."""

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
        self.default_scan_path.write_text(
            json.dumps(generate_sample_apartment_scan(), indent=2), encoding="utf-8"
        )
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
            params = self._extract_params(args)
            solved = solve_blockout(scan, params)
            return {
                "scan_path": str(scan_p),
                "scan_id": scan.scan_id,
                "updated_at": scan.updated_at,
                "floor_y": scan.floor_y,
                "oob_height_threshold_m": scan.oob_height_threshold_m,
                "raw_counts": {
                    "walkable_samples": len(scan.walkable),
                    "stations": len(scan.stations),
                    "oob_marks": len(scan.oob_marks),
                },
                "solved_stats": solved.stats(),
            }

        if name == "solve_doom_grid":
            scan_p = self._resolve_scan_path(args.get("scan_path"))
            scan = load_scan_file(scan_p)
            params = self._extract_params(args)
            solved = solve_blockout(scan, params)
            return {
                "scan_path": str(scan_p),
                "preview": solved.to_preview_dict(),
            }

        if name == "build_doom_blockout":
            scan_p = self._resolve_scan_path(args.get("scan_path"))
            params = self._extract_params(args)
            return push_doom_blockout(
                scan_path=scan_p,
                params=params,
                repo_root=REPO_ROOT,
                host=self.blender_host,
                port=self.blender_port,
                export_glb_path=args.get("export_glb_path"),
            )

        if name == "load_sample_apartment":
            sample = generate_sample_apartment_scan()
            self.default_scan_path.parent.mkdir(parents=True, exist_ok=True)
            self.default_scan_path.write_text(json.dumps(sample, indent=2), encoding="utf-8")
            solved = solve_blockout(
                normalize_scan(sample), BlockoutParams(lod=int(args.get("lod", 1)))
            )
            out: dict[str, Any] = {
                "scan_path": str(self.default_scan_path),
                "stats": solved.stats(),
            }
            if args.get("push_to_blender"):
                out["blender"] = push_doom_blockout(
                    scan_path=self.default_scan_path,
                    params=BlockoutParams(lod=int(args.get("lod", 1))),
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

        # Notifications have no id and expect no response
        if req_id is None:
            return None

        if method == "initialize":
            client_proto = params.get("protocolVersion") or "2024-11-05"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto,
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
                        "content": [
                            {"type": "text", "text": json.dumps(result, indent=2)}
                        ],
                        "isError": False,
                    },
                }
            except (BlenderBridgeError, ValueError, OSError) as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps({"error": str(exc)}, indent=2)}
                        ],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        """Read newline-delimited JSON-RPC messages from stdin and write replies to stdout."""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue

            reply = self.handle_request(msg)
            if reply is not None:
                sys.stdout.write(json.dumps(reply) + "\n")
                sys.stdout.flush()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="DOOM_SCAN parameterized Blender MCP server (stdio)")
    p.add_argument(
        "--blender-host",
        default=os.environ.get("BLENDER_HOST", "127.0.0.1"),
        help="Blender mcp-for-blender addon host (default: 127.0.0.1)",
    )
    p.add_argument(
        "--blender-port",
        type=int,
        default=int(os.environ.get("BLENDER_PORT", "9876")),
        help="Blender mcp-for-blender addon TCP port (default: 9876)",
    )
    p.add_argument(
        "--scan-file",
        default=str(DEFAULT_SCAN_PATH),
        help="Default path to apartment_scan.json",
    )
    args = p.parse_args(argv)
    server = DoomMcpServer(
        blender_host=args.blender_host,
        blender_port=args.blender_port,
        default_scan_path=Path(args.scan_file),
    )
    server.serve_stdio()


if __name__ == "__main__":
    main()
