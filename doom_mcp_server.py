"""Standalone zero-dependency MCP server (stdio JSON-RPC 2.0) for DOOM_SCAN.

Exposes parameterized DOOM procedural blockout, compound collider, and 2.5D headroom
sector tools bridged directly to Blender 5.2 / 4.x `mcp-for-blender` on 127.0.0.1:9876.

Works out of the box on Windows + Python 3.14 with zero pip installs:
    python doom_mcp_server.py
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
    FURNITURE_PRESETS,
    SECTOR_PRESETS,
    BlockoutParams,
    generate_sample_apartment_scan,
    load_scan_file,
    normalize_scan,
    raycast_colliders,
    solve_blockout,
)

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SCAN_PATH = REPO_ROOT / "data" / "apartment_scan.json"
SAMPLE_SCAN_PATH = REPO_ROOT / "data" / "sample_apartment_scan.json"

SERVER_INFO = {
    "name": "doom-scan-blender-mcp",
    "version": "1.1.0",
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
        "description": "Detail tier: 0 = raw monolithic OOB iceblocks, 1 = DOOM sectors + 4-inch OOB curb + compound furniture templates, 2 = enhanced digital twin with corner pillars & sector lights.",
    },
    "cell_size": {"type": "number", "minimum": 0.08, "maximum": 1.0, "default": 0.25},
    "walkable_radius": {"type": "number", "minimum": 0.10, "maximum": 1.50, "default": 0.34},
    "oob_margin": {"type": "number", "minimum": 0.20, "maximum": 3.00, "default": 0.75},
    "oob_height": {"type": "number", "minimum": 0.40, "maximum": 6.00, "default": 2.60},
    "floor_thickness": {"type": "number", "minimum": 0.02, "maximum": 0.50, "default": 0.12},
    "curb_height": {"type": "number", "minimum": 0.02, "maximum": 0.50, "default": 0.1016},
    "ceiling_height": {"type": "number", "minimum": 1.50, "maximum": 6.00, "default": 2.60},
    "include_ceiling": {"type": "boolean", "default": False},
    "include_colliders": {
        "type": "boolean",
        "default": True,
        "description": "Include wireframe DOOM_Compound_Colliders object matching exact ferret/grapple physics sub-boxes.",
    },
    "include_hide_zones": {
        "type": "boolean",
        "default": False,
        "description": "Include translucent DOOM_Hide_Zones volumes for detected under-bed, under-desk, and closet crawlspaces.",
    },
    "oob_mode": {"type": "string", "enum": ["iceblock", "walls_only"], "default": "iceblock"},
    "station_mode": {
        "type": "string",
        "enum": ["separate", "merge_into_oob", "ignore"],
        "default": "separate",
    },
    "doom_palette": {
        "type": "string",
        "enum": ["iceblock", "doom_classic", "cyber_grid"],
        "default": "iceblock",
    },
    "center_origin": {"type": "boolean", "default": False},
    "collection_name": {"type": "string", "default": "DOOM_SCAN"},
    "export_glb_path": {"type": "string"},
    "export_colliders_json_path": {
        "type": "string",
        "description": "Optional path to write compound OBB physics colliders JSON for Three.js/Rapier/Godot.",
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "ping_blender",
        "description": "Verify connection to the running Blender 5.2 / 4.x mcp-for-blender addon (:9876) and return Blender version and scene collections.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_scan_summary",
        "description": "Inspect the latest apartment scan JSON (walkable area, OOB iceblocks, compound collider count, height sectors, and hide pockets).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {"type": "string"},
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
        "description": "Run the pure-Python occupancy grid, greedy OOB iceblock, compound collider, and 2.5D height sector solver without modifying Blender.",
        "inputSchema": {
            "type": "object",
            "properties": {
                k: v
                for k, v in BLOCKOUT_PARAM_PROPERTIES.items()
                if k not in ("collection_name", "export_glb_path", "export_colliders_json_path")
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_physics_colliders",
        "description": "Return exact world-space compound OBB colliders and hide pockets for ferret/grapple physics, with an optional 3D grapple raycast test.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scan_path": {"type": "string"},
                "lod": {"type": "integer", "enum": [0, 1, 2], "default": 1},
                "cell_size": {"type": "number", "default": 0.25},
                "ray_origin": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Optional [x, y, z] Blender-space grapple ray origin to test against compound colliders.",
                },
                "ray_dir": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Optional [dx, dy, dz] Blender-space grapple ray direction.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "add_furniture_item",
        "description": "Add a parametric compound furniture template (bed, chair, couch, table, desk, shelf, dresser) to apartment_scan.json with accurate negative-space clearance.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["bed", "chair", "couch", "table", "desk", "shelf", "dresser"],
                },
                "x": {"type": "number", "description": "Blender X position in meters."},
                "y": {"type": "number", "description": "Blender Y position in meters."},
                "size": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Optional [width, depth, height] in meters.",
                },
                "clearance_bottom": {
                    "type": "number",
                    "description": "Open crawlspace under item in meters (e.g. 0.26 for bed, 0.68 for table, 0.0 for dresser).",
                },
                "yaw_rad": {"type": "number", "default": 0.0},
                "shelf_count": {"type": "integer", "default": 4},
                "push_to_blender": {"type": "boolean", "default": False},
                "lod": {"type": "integer", "enum": [0, 1, 2], "default": 1},
            },
            "required": ["kind", "x", "y"],
            "additionalProperties": False,
        },
    },
    {
        "name": "add_height_sector",
        "description": "Stamp a DOOM 2.5D headroom sector (closet, doorway, alcove, low_ceiling) with ceiling_z lintel and optional closet shelf/grapple rod.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["closet", "doorway", "alcove", "low_ceiling"],
                },
                "x": {"type": "number", "description": "Blender X center in meters."},
                "y": {"type": "number", "description": "Blender Y center in meters."},
                "size": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "ceiling_z": {"type": "number", "default": 2.05},
                "floor_z": {"type": "number", "default": 0.0},
                "shelf_z": {"type": "number"},
                "rod_z": {"type": "number"},
                "yaw_rad": {"type": "number", "default": 0.0},
                "push_to_blender": {"type": "boolean", "default": False},
            },
            "required": ["kind", "x", "y"],
            "additionalProperties": False,
        },
    },
    {
        "name": "build_doom_blockout",
        "description": "Build or rebuild the parameterized DOOM procedural blockout, compound colliders, and 2.5D height sectors inside Blender 5.2 / 4.x.",
        "inputSchema": {
            "type": "object",
            "properties": BLOCKOUT_PARAM_PROPERTIES,
            "additionalProperties": False,
        },
    },
    {
        "name": "load_sample_apartment",
        "description": "Write the realistic sample apartment scan (hallway, living room, compound bed/chair/couch/desk/shelf, doorway lintel, and closet) to data/apartment_scan.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "push_to_blender": {"type": "boolean", "default": False},
                "lod": {"type": "integer", "enum": [0, 1, 2], "default": 1},
                "include_hide_zones": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "clear_doom_blockout",
        "description": "Cleanly remove only the DOOM_SCAN collection from Blender without disturbing other scene objects or the :9876 MCP socket.",
        "inputSchema": {
            "type": "object",
            "properties": {"collection_name": {"type": "string", "default": "DOOM_SCAN"}},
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

    def _read_or_init_default_raw(self) -> dict[str, Any]:
        if self.default_scan_path.exists():
            return json.loads(self.default_scan_path.read_text(encoding="utf-8"))
        if SAMPLE_SCAN_PATH.exists():
            raw = json.loads(SAMPLE_SCAN_PATH.read_text(encoding="utf-8"))
        else:
            raw = generate_sample_apartment_scan()
        self.default_scan_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_scan_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        return raw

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
                "measured_ceiling_z": scan.measured_ceiling_z,
                "oob_height_threshold_m": scan.oob_height_threshold_m,
                "raw_counts": {
                    "walkable_samples": len(scan.walkable),
                    "stations_and_furniture": len(scan.stations),
                    "height_sectors": len(scan.sectors),
                    "oob_marks": len(scan.oob_marks),
                },
                "solved_stats": solved.stats(),
            }

        if name == "solve_doom_grid":
            scan_p = self._resolve_scan_path(args.get("scan_path"))
            scan = load_scan_file(scan_p)
            params = self._extract_params(args)
            solved = solve_blockout(scan, params)
            return {"scan_path": str(scan_p), "preview": solved.to_preview_dict()}

        if name == "get_physics_colliders":
            scan_p = self._resolve_scan_path(args.get("scan_path"))
            scan = load_scan_file(scan_p)
            params = self._extract_params(args)
            solved = solve_blockout(scan, params)
            prev = solved.to_preview_dict()
            out: dict[str, Any] = {
                "scan_path": str(scan_p),
                "stats": prev["stats"],
                "colliders": prev["colliders"],
                "hide_pockets": prev["hide_pockets"],
            }
            if args.get("ray_origin") and args.get("ray_dir"):
                hit = raycast_colliders(
                    tuple(float(v) for v in args["ray_origin"]),
                    tuple(float(v) for v in args["ray_dir"]),
                    solved.colliders,
                )
                if hit is not None:
                    cb = hit["collider"]
                    out["raycast_hit"] = {
                        "distance": hit["distance"],
                        "point": hit["point"],
                        "normal": hit["normal"],
                        "collider_id": cb.id,
                        "label": cb.label,
                        "kind": cb.kind,
                        "part": cb.part,
                    }
                else:
                    out["raycast_hit"] = None
            return out

        if name == "add_furniture_item":
            raw = self._read_or_init_default_raw()
            kind = str(args["kind"]).lower()
            preset = FURNITURE_PRESETS.get(kind, FURNITURE_PRESETS["station"])
            bx, by = float(args["x"]), float(args["y"])
            # Convert Blender XY -> stored WebXR XZ if raw scan is WebXR-based
            is_blender = raw.get("coord_system") == "blender_z_up"
            cx, cz = (bx, by) if is_blender else (bx, -by)
            furn = list(raw.get("furniture", []) or [])
            item_id = f"furn_{kind}_{len(furn) + 1}"
            entry = {
                "id": item_id,
                "class": kind,
                "center": [round(cx, 3), round(cz, 3)],
                "size": list(args.get("size") or preset["size"]),
                "clearance_bottom": (
                    float(args["clearance_bottom"])
                    if args.get("clearance_bottom") is not None
                    else float(preset["clearance_bottom"])
                ),
                "yaw_rad": float(args.get("yaw_rad", 0.0)),
                "shelf_count": int(args.get("shelf_count", preset.get("shelf_count", 4))),
            }
            furn.append(entry)
            raw["furniture"] = furn
            self.default_scan_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            solved = solve_blockout(normalize_scan(raw), BlockoutParams(lod=int(args.get("lod", 1))))
            out = {"added": entry, "stats": solved.stats()}
            if args.get("push_to_blender"):
                out["blender"] = push_doom_blockout(
                    scan_path=self.default_scan_path,
                    params=BlockoutParams(lod=int(args.get("lod", 1))),
                    repo_root=REPO_ROOT,
                    host=self.blender_host,
                    port=self.blender_port,
                )
            return out

        if name == "add_height_sector":
            raw = self._read_or_init_default_raw()
            kind = str(args["kind"]).lower()
            preset = SECTOR_PRESETS.get(kind, SECTOR_PRESETS["closet"])
            bx, by = float(args["x"]), float(args["y"])
            is_blender = raw.get("coord_system") == "blender_z_up"
            cx, cz = (bx, by) if is_blender else (bx, -by)
            sectors = list(raw.get("sectors", []) or [])
            entry = {
                "id": f"sector_{kind}_{len(sectors) + 1}",
                "class": kind,
                "center": [round(cx, 3), round(cz, 3)],
                "size": list(args.get("size") or preset["size"]),
                "floor_z": float(args.get("floor_z", preset["floor_z"])),
                "ceiling_z": float(args.get("ceiling_z", preset["ceiling_z"])),
                "shelf_z": args.get("shelf_z", preset["shelf_z"]),
                "rod_z": args.get("rod_z", preset["rod_z"]),
                "yaw_rad": float(args.get("yaw_rad", 0.0)),
            }
            sectors.append(entry)
            raw["sectors"] = sectors
            self.default_scan_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            solved = solve_blockout(normalize_scan(raw))
            out = {"added": entry, "stats": solved.stats()}
            if args.get("push_to_blender"):
                out["blender"] = push_doom_blockout(
                    scan_path=self.default_scan_path,
                    params=BlockoutParams(),
                    repo_root=REPO_ROOT,
                    host=self.blender_host,
                    port=self.blender_port,
                )
            return out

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
                export_colliders_json_path=args.get("export_colliders_json_path"),
            )

        if name == "load_sample_apartment":
            sample = generate_sample_apartment_scan()
            self.default_scan_path.parent.mkdir(parents=True, exist_ok=True)
            self.default_scan_path.write_text(json.dumps(sample, indent=2), encoding="utf-8")
            bp = BlockoutParams(
                lod=int(args.get("lod", 1)),
                include_hide_zones=bool(args.get("include_hide_zones", False)),
            )
            solved = solve_blockout(normalize_scan(sample), bp)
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
    p.add_argument("--blender-host", default=os.environ.get("BLENDER_HOST", "127.0.0.1"))
    p.add_argument("--blender-port", type=int, default=int(os.environ.get("BLENDER_PORT", "9876")))
    p.add_argument("--scan-file", default=str(DEFAULT_SCAN_PATH))
    args = p.parse_args(argv)
    server = DoomMcpServer(
        blender_host=args.blender_host,
        blender_port=args.blender_port,
        default_scan_path=Path(args.scan_file),
    )
    server.serve_stdio()


if __name__ == "__main__":
    main()
