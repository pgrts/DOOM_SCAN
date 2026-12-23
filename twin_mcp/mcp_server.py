"""Lean zero-dependency MCP Server (stdio JSON-RPC 2.0) for DOOM_SCAN v2.

Gives any Teacher LLM (Neon, Claude, or a future distilled Qwen) 10 crisp atomic tools
to inspect real capture bundles / Colab reconstructions, judge spatial-temporal anchors,
sculpt 11cm gremlin-fighter compound colliders in Blender 5.2 (:9876), and log every
verified Teacher action into `teacher_trajectories.jsonl` for future distillation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from twin_mcp.bridge import (
    BlenderBridgeError,
    ping_blender,
    push_scene,
    replace_cluster,
)
from twin_mcp.twin_builder import (
    ARCHETYPES,
    compile_archetype_parts,
    export_multiplayer_twin,
)
from reconstruct.anchors import (
    INDOOR_RULER_PRIORS,
    generate_anchors,
    relocalize_session_4dof,
    solve_map_scale,
)
from reconstruct.bundle import load_capture_bundle
from reconstruct.pipeline import run_reconstruction

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE = REPO_ROOT / "captures" / "active"

SERVER_INFO = {"name": "doom-scan-v2-mcp", "version": "2.0.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "ping_blender",
        "description": "Verify connection to Blender 5.2 (:9876) and return version & object count.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "inspect_bundle",
        "description": "Run 3D ray-carved voxel occupancy + spatial-temporal generate_anchors() on a Pixel 8a capture bundle (and optional Colab MapAnything PLY) and return the Teacher brief.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle_path": {"type": "string"},
                "dense_ply_path": {"type": "string"},
                "voxel_size_m": {"type": "number", "default": 0.04},
            },
            "required": ["bundle_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_anchors",
        "description": "Score spatial-temporal anchor candidates (visibility, baseline, temporal stability, static prior, 4-DoF relocalization check) and store gold anchors on the active scene.",
        "inputSchema": {
            "type": "object",
            "properties": {"bundle_path": {"type": "string"}},
            "required": ["bundle_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "register_accidental_ruler",
        "description": "Register a physical indoor ruler (outlet plate, doorframe, soda can, US letter, counter) and compute Bayesian MAP scale.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ruler_id": {"type": "string"},
                "semantic_class": {"type": "string", "enum": sorted(INDOOR_RULER_PRIORS.keys())},
                "observed_raw": {"type": "number"},
                "expected_m": {"type": "number"},
                "sigma_m": {"type": "number"},
            },
            "required": ["semantic_class", "observed_raw"],
            "additionalProperties": False,
        },
    },
    {
        "name": "relocalize_session",
        "description": "Solve closed-form 4-DoF rigid transform (dx, dy, dz, yaw) aligning live anchor observations into the saved apartment digital twin.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "live_points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "map_points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
            },
            "required": ["live_points", "map_points"],
            "additionalProperties": False,
        },
    },
    {
        "name": "upsert_wall",
        "description": "Add or update a Manhattan-snapped structural wall_plane in the active scene spec.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "size_x": {"type": "number"},
                "size_y": {"type": "number"},
                "z_max": {"type": "number", "default": 2.45},
                "yaw_rad": {"type": "number", "default": 0.0},
                "confidence": {"type": "number", "default": 0.92},
            },
            "required": ["cluster_id", "x", "y", "size_x", "size_y"],
            "additionalProperties": False,
        },
    },
    {
        "name": "upsert_cluster",
        "description": "Add or update a compound-collider furniture/clutter cluster (box_solid | slab_with_legs | under_clearance_cut | wall_plane) and optionally hot-replace just that cluster in Blender.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "string"},
                "label": {"type": "string"},
                "archetype": {"type": "string", "enum": list(ARCHETYPES)},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "size_x": {"type": "number"},
                "size_y": {"type": "number"},
                "z_min": {"type": "number", "default": 0.0},
                "z_max": {"type": "number", "default": 0.85},
                "yaw_rad": {"type": "number", "default": 0.0},
                "seat_height_m": {"type": "number"},
                "clearance_z_m": {"type": "number", "default": 0.14},
                "leg_radius_m": {"type": "number", "default": 0.025},
                "confidence": {"type": "number", "default": 0.90},
                "push_to_blender": {"type": "boolean", "default": False},
            },
            "required": ["cluster_id", "archetype", "x", "y", "size_x", "size_y"],
            "additionalProperties": False,
        },
    },
    {
        "name": "carve_under",
        "description": "Carve an open 11-12cm gremlin crawlspace under an existing cluster (switches it to slab_with_legs or under_clearance_cut).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cluster_id": {"type": "string"},
                "clearance_z_m": {"type": "number", "default": 0.14},
                "use_legs": {"type": "boolean", "default": False},
                "seat_height_m": {"type": "number"},
                "push_to_blender": {"type": "boolean", "default": False},
            },
            "required": ["cluster_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "auto_sculpt_bundle",
        "description": "Run Pass-1 geometric + accidental-ruler auto-sculpting (Manhattan walls, 3D ray-carved furniture clearances, MAP scale) and optional Pass-2 local Qwen2.5-VL refinement on a capture bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle_path": {"type": "string"},
                "dense_ply_path": {"type": "string"},
                "ollama_model": {"type": "string"},
                "push_blender": {"type": "boolean", "default": False},
            },
            "required": ["bundle_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "import_spatiallm_layout",
        "description": "Import Manycore SpatialLM-Qwen-0.5B / SpatialLM1.1 layout output (Wall/Door/Window/Bbox), extract doorframe gold anchors & accidental rulers, upgrade furniture boxes with 3D ray-carved under-clearances, and optionally push to Blender 5.2.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layout_text_or_path": {"type": "string"},
                "bundle_path": {"type": "string"},
                "push_blender": {"type": "boolean", "default": False},
            },
            "required": ["layout_text_or_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "build_in_blender",
        "description": "Build or rebuild the active scene_spec.json inside Blender 5.2 (:9876) and optionally export .glb / .blend.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "collection_name": {"type": "string", "default": "DOOM_TWIN"},
                "export_glb_path": {"type": "string"},
                "save_blend_path": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "export_multiplayer_twin",
        "description": "Export privacy-safe simplified gremlin-fighter multiplayer twin JSON (strictly zero camera frames).",
        "inputSchema": {
            "type": "object",
            "properties": {"output_path": {"type": "string"}},
            "additionalProperties": False,
        },
    },
]


class DoomMcpV2Server:
    def __init__(
        self,
        *,
        workspace_dir: Path = DEFAULT_WORKSPACE,
        blender_host: str = "127.0.0.1",
        blender_port: int = 9876,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.spec_path = self.workspace_dir / "scene_spec.json"
        self.trajectory_path = self.workspace_dir / "teacher_trajectories.jsonl"
        self.blender_host = blender_host
        self.blender_port = int(blender_port)

    def load_spec(self) -> dict[str, Any]:
        if self.spec_path.exists():
            return json.loads(self.spec_path.read_text(encoding="utf-8"))
        return {
            "schema_version": "doom_scene_spec_v2",
            "session_id": "active",
            "floor_bounds": {"min_x": -2.0, "max_x": 2.0, "min_y": -1.0, "max_y": 3.0},
            "walls": [],
            "clusters": [],
            "anchors": [],
            "rulers": [],
        }

    def save_spec(self, spec: dict[str, Any]) -> Path:
        self.spec_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.spec_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        tmp.replace(self.spec_path)
        return self.spec_path

    def _log_trajectory(self, tool_name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        rec = {
            "timestamp_ms": int(time.time() * 1000),
            "tool_call": {"name": tool_name, "args": args},
            "result_ok": bool(result.get("ok", True)),
            "summary": {
                k: result[k]
                for k in ("cluster_id", "archetype", "clearance_below_m", "gremlin_passable", "scale", "gold_count")
                if k in result
            },
        }
        with self.trajectory_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = dict(arguments or {})

        if name == "ping_blender":
            return ping_blender(host=self.blender_host, port=self.blender_port)

        if name == "inspect_bundle":
            out_dir = self.workspace_dir / "recon"
            res = run_reconstruction(
                args["bundle_path"],
                out_dir,
                dense_ply_path=args.get("dense_ply_path"),
                voxel_size_m=float(args.get("voxel_size_m", 0.04)),
            )
            brief = res["teacher_brief"]
            spec = self.load_spec()
            spec["session_id"] = brief["bundle"]["session_id"]
            spec["anchors"] = brief["anchors"]["top_anchors"]
            self.save_spec(spec)
            return {"ok": True, "output_dir": res["output_dir"], "teacher_brief": brief}

        if name == "generate_anchors":
            bundle = load_capture_bundle(args["bundle_path"])
            report = generate_anchors(bundle)
            spec = self.load_spec()
            spec["session_id"] = bundle.session_id
            spec["anchors"] = report["anchors"]
            self.save_spec(spec)
            self._log_trajectory(name, args, {"ok": True, "gold_count": report["gold_count"]})
            return {"ok": True, **report}

        if name == "register_accidental_ruler":
            spec = self.load_spec()
            rulers = list(spec.get("rulers") or [])
            rulers.append(
                {
                    "ruler_id": str(args.get("ruler_id") or f"ruler_{len(rulers)+1}"),
                    "semantic_class": str(args["semantic_class"]),
                    "observed_raw": float(args["observed_raw"]),
                    **({"expected_m": float(args["expected_m"])} if "expected_m" in args else {}),
                    **({"sigma_m": float(args["sigma_m"])} if "sigma_m" in args else {}),
                }
            )
            spec["rulers"] = rulers
            self.save_spec(spec)
            scale_res = solve_map_scale(rulers)
            out = {"ok": True, **scale_res}
            self._log_trajectory(name, args, out)
            return out

        if name == "relocalize_session":
            live = [tuple(float(v) for v in p[:3]) for p in args["live_points"]]
            ref = [tuple(float(v) for v in p[:3]) for p in args["map_points"]]
            return {"ok": True, **relocalize_session_4dof(live, ref)}

        if name == "upsert_wall":
            spec = self.load_spec()
            cid = str(args["cluster_id"])
            wall_entry = {
                "cluster_id": cid,
                "label": "wall",
                "archetype": "wall_plane",
                "x": float(args["x"]),
                "y": float(args["y"]),
                "size_x": float(args["size_x"]),
                "size_y": float(args["size_y"]),
                "z_min": 0.0,
                "z_max": float(args.get("z_max", 2.45)),
                "yaw_rad": float(args.get("yaw_rad", 0.0)),
                "confidence": max(0.0, min(1.0, float(args.get("confidence", 0.92)))),
            }
            walls = [w for w in (spec.get("walls") or []) if w.get("cluster_id") != cid]
            walls.append(wall_entry)
            spec["walls"] = walls
            self.save_spec(spec)
            compiled = compile_archetype_parts(wall_entry)
            out = {"ok": True, **compiled}
            self._log_trajectory(name, args, out)
            return out

        if name == "upsert_cluster":
            spec = self.load_spec()
            cid = str(args["cluster_id"])
            entry = {
                "cluster_id": cid,
                "label": str(args.get("label") or cid),
                "archetype": str(args["archetype"]),
                "x": float(args["x"]),
                "y": float(args["y"]),
                "size_x": float(args["size_x"]),
                "size_y": float(args["size_y"]),
                "z_min": float(args.get("z_min", 0.0)),
                "z_max": float(args.get("z_max", 0.85)),
                "yaw_rad": float(args.get("yaw_rad", 0.0)),
                "clearance_z_m": float(args.get("clearance_z_m", 0.14)),
                "leg_radius_m": float(args.get("leg_radius_m", 0.025)),
                "confidence": max(0.0, min(1.0, float(args.get("confidence", 0.90)))),
            }
            if args.get("seat_height_m") is not None:
                entry["seat_height_m"] = float(args["seat_height_m"])
            clusters = [c for c in (spec.get("clusters") or []) if c.get("cluster_id") != cid]
            clusters.append(entry)
            spec["clusters"] = clusters
            self.save_spec(spec)
            compiled = compile_archetype_parts(entry)
            out: dict[str, Any] = {"ok": True, **compiled}
            if args.get("push_to_blender"):
                out["blender"] = replace_cluster(
                    entry, repo_root=REPO_ROOT, host=self.blender_host, port=self.blender_port
                )
            self._log_trajectory(name, args, out)
            return out

        if name == "carve_under":
            spec = self.load_spec()
            cid = str(args["cluster_id"])
            target = next((c for c in (spec.get("clusters") or []) if c.get("cluster_id") == cid), None)
            if target is None:
                raise ValueError(f"Cluster '{cid}' not found in scene_spec.json. Call upsert_cluster first.")
            target = dict(target)
            target["archetype"] = "slab_with_legs" if args.get("use_legs") else "under_clearance_cut"
            target["clearance_z_m"] = float(args.get("clearance_z_m", 0.14))
            if args.get("seat_height_m") is not None:
                target["seat_height_m"] = float(args["seat_height_m"])
            spec["clusters"] = [target if c.get("cluster_id") == cid else c for c in spec["clusters"]]
            self.save_spec(spec)
            compiled = compile_archetype_parts(target)
            out = {"ok": True, **compiled}
            if args.get("push_to_blender"):
                out["blender"] = replace_cluster(
                    target, repo_root=REPO_ROOT, host=self.blender_host, port=self.blender_port
                )
            self._log_trajectory(name, args, out)
            return out

        if name == "auto_sculpt_bundle":
            from twin_mcp.spatial_agent import run_spatial_sculpt

            return run_spatial_sculpt(
                args["bundle_path"],
                mcp=self,
                workspace_dir=self.workspace_dir,
                dense_ply_path=args.get("dense_ply_path"),
                ollama_model=args.get("ollama_model"),
                push_blender=bool(args.get("push_blender", False)),
                blender_host=self.blender_host,
                blender_port=self.blender_port,
            )

        if name == "import_spatiallm_layout":
            from twin_mcp.spatiallm_bridge import import_spatiallm_layout

            return import_spatiallm_layout(
                args["layout_text_or_path"],
                mcp=self,
                workspace_dir=self.workspace_dir,
                bundle_path=args.get("bundle_path"),
                push_blender=bool(args.get("push_blender", False)),
                blender_host=self.blender_host,
                blender_port=self.blender_port,
            )

        if name == "build_in_blender":
            if not self.spec_path.exists():
                self.save_spec(self.load_spec())
            return push_scene(
                self.spec_path,
                collection_name=str(args.get("collection_name", "DOOM_TWIN")),
                export_glb_path=args.get("export_glb_path"),
                save_blend_path=args.get("save_blend_path"),
                repo_root=REPO_ROOT,
                host=self.blender_host,
                port=self.blender_port,
            )

        if name == "export_multiplayer_twin":
            return export_multiplayer_twin(self.load_spec(), out_path=args.get("output_path"))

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
            try:
                res = self.call_tool(str(params.get("name", "")), params.get("arguments") or {})
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2)}], "isError": False},
                }
            except (BlenderBridgeError, ValueError, KeyError, FileNotFoundError, OSError) as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps({"error": str(exc)})}], "isError": True},
                }
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_stdio(self) -> None:
        if sys.stdin.isatty():
            sys.stderr.write(
                "DOOM_SCAN v2 MCP server (stdio JSON-RPC 2.0) ready.\n"
                "  - Normally launched automatically by your MCP client (Claude / Cursor / Antigravity).\n"
                "  - To run the PC receiver & Side-by-Side Viewer instead, run: python -m viewer.server\n"
                "  - Press Ctrl+C to exit.\n"
            )
            sys.stderr.flush()
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError as exc:
                    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n")
                    sys.stdout.flush()
                    continue
                reply = self.handle_request(msg)
                if reply is not None:
                    sys.stdout.write(json.dumps(reply) + "\n")
                    sys.stdout.flush()
        except KeyboardInterrupt:
            pass


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="DOOM_SCAN v2 Blender MCP server (stdio)")
    p.add_argument("--workspace", default=str(DEFAULT_WORKSPACE))
    p.add_argument("--blender-host", default=os.environ.get("BLENDER_HOST", "127.0.0.1"))
    p.add_argument("--blender-port", type=int, default=int(os.environ.get("BLENDER_PORT", "9876")))
    a = p.parse_args(argv)
    DoomMcpV2Server(
        workspace_dir=Path(a.workspace),
        blender_host=a.blender_host,
        blender_port=a.blender_port,
    ).serve_stdio()


if __name__ == "__main__":
    main()
