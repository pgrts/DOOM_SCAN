"""TCP socket bridge to ahujasid/mcp-for-blender running inside Blender 5.2 / 4.x.

Speaks the mcp-for-blender addon protocol on 127.0.0.1:9876 and tolerates both
plain JSON and NUL-terminated JSON responses (avoiding timeout hangs across
addon versions 2.x).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import socket
import subprocess
from typing import Any

from doom_core import BlockoutParams

RESULT_MARKER = "__DOOM_SCAN_RESULT__:"


class BlenderBridgeError(RuntimeError):
    """Raised when the Blender MCP addon socket is unreachable or returns an error."""


def _recv_json_response(sock: socket.socket, timeout: float = 30.0) -> dict[str, Any]:
    """Read incrementally until a complete JSON object arrives (with or without NUL)."""
    sock.settimeout(timeout)
    chunks: list[bytes] = []
    while True:
        try:
            chunk = sock.recv(8192)
        except socket.timeout as exc:
            if chunks:
                raw = b"".join(chunks).replace(b"\x00", b"").strip()
                try:
                    return json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    pass
            raise BlenderBridgeError(
                f"Timed out after {timeout:.0f}s waiting for Blender addon response."
            ) from exc

        if not chunk:
            if not chunks:
                raise BlenderBridgeError("Blender addon closed the socket without sending a response.")
            raw = b"".join(chunks).replace(b"\x00", b"").strip()
            try:
                return json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise BlenderBridgeError(f"Incomplete JSON from Blender: {raw[:200]!r}") from exc

        chunks.append(chunk)
        candidate = b"".join(chunks).replace(b"\x00", b"").strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate.decode("utf-8"))
            if isinstance(parsed, dict):
                return parsed
            return {"status": "success", "result": parsed}
        except json.JSONDecodeError:
            # Wait for more bytes
            continue


def send_blender_command(
    command_type: str,
    params: dict[str, Any] | None = None,
    host: str = "127.0.0.1",
    port: int = 9876,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Send a single JSON command to the mcp-for-blender addon TCP listener."""
    payload = json.dumps({"type": command_type, "params": params or {}}).encode("utf-8")
    try:
        with socket.create_connection((host, int(port)), timeout=min(5.0, timeout)) as sock:
            sock.sendall(payload)
            response = _recv_json_response(sock, timeout=timeout)
    except OSError as exc:
        raise BlenderBridgeError(
            f"Cannot connect to Blender MCP addon at {host}:{port} ({exc}). "
            "In Blender, open the 3D Viewport N-sidebar -> 'MCP for Blender' -> Start MCP Server."
        ) from exc

    if response.get("status") == "error":
        raise BlenderBridgeError(str(response.get("message", "Blender addon reported an error")))
    return response


def _extract_marked_json(response: dict[str, Any]) -> dict[str, Any]:
    """Extract the __DOOM_SCAN_RESULT__ JSON payload from execute_code stdout/result."""
    res = response.get("result", response)
    text_candidates: list[str] = []
    if isinstance(res, dict):
        for key in ("result", "stdout", "output", "message"):
            val = res.get(key)
            if isinstance(val, str):
                text_candidates.append(val)
    elif isinstance(res, str):
        text_candidates.append(res)

    for text in text_candidates:
        for line in reversed(text.splitlines()):
            if RESULT_MARKER in line:
                raw_json = line.split(RESULT_MARKER, 1)[1].strip()
                return json.loads(raw_json)
    return {"raw_response": response}


def ping_blender(host: str = "127.0.0.1", port: int = 9876) -> dict[str, Any]:
    """Verify Blender addon connectivity and return version + scene info."""
    code = (
        "import bpy, json\n"
        "info = {\n"
        "  'blender_version': bpy.app.version_string,\n"
        "  'blender_version_tuple': list(bpy.app.version),\n"
        "  'scene': bpy.context.scene.name,\n"
        "  'collections': [c.name for c in bpy.data.collections],\n"
        "  'object_count': len(bpy.data.objects),\n"
        "}\n"
        f"print({RESULT_MARKER!r} + json.dumps(info))\n"
    )
    resp = send_blender_command("execute_code", {"code": code}, host=host, port=port, timeout=10.0)
    return _extract_marked_json(resp)


def push_doom_blockout(
    scan_path: str | Path,
    params: BlockoutParams | dict[str, Any] | None = None,
    repo_root: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 9876,
    export_glb_path: str | Path | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Trigger parameterized 2.5D DOOM heightmap generation inside running Blender."""
    root = Path(repo_root or Path(__file__).resolve().parent).resolve()
    scan_abs = Path(scan_path).resolve()
    if isinstance(params, BlockoutParams):
        params_dict = asdict(params.clamped())
    elif isinstance(params, dict):
        allowed = set(BlockoutParams.__dataclass_fields__.keys())
        filtered = {k: v for k, v in params.items() if k in allowed}
        params_dict = asdict(BlockoutParams(**filtered).clamped())
    else:
        params_dict = asdict(BlockoutParams())

    export_str = str(Path(export_glb_path).resolve()) if export_glb_path else None

    code = f"""
import importlib, json, sys
repo_root = {str(root)!r}
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
import doom_core
import blender_scripts.doom_blockout as doom_blockout
importlib.reload(doom_core)
importlib.reload(doom_blockout)
res = doom_blockout.build_doom_blockout(
    scan_path={str(scan_abs)!r},
    params={params_dict!r},
    export_glb_path={export_str!r},
)
print({RESULT_MARKER!r} + json.dumps(res))
""".strip()

    resp = send_blender_command("execute_code", {"code": code}, host=host, port=port, timeout=timeout)
    return _extract_marked_json(resp)


def clear_doom_blockout(
    collection_name: str = "DOOM_SCAN",
    repo_root: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 9876,
) -> dict[str, Any]:
    """Remove only the DOOM_SCAN collection inside Blender without disturbing the MCP addon."""
    root = Path(repo_root or Path(__file__).resolve().parent).resolve()
    code = f"""
import importlib, json, sys
repo_root = {str(root)!r}
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
import blender_scripts.doom_blockout as doom_blockout
importlib.reload(doom_blockout)
removed = doom_blockout.clear_blockout_collection({str(collection_name)!r})
print({RESULT_MARKER!r} + json.dumps({{"cleared": True, "collection": {str(collection_name)!r}, "removed_objects": removed}}))
""".strip()
    resp = send_blender_command("execute_code", {"code": code}, host=host, port=port, timeout=15.0)
    return _extract_marked_json(resp)


def run_headless_blender(
    blender_exe: str,
    scan_path: str | Path,
    params: dict[str, Any] | None = None,
    save_blend_path: str | Path | None = None,
    export_glb_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Optional offline fallback: run Blender in --background mode to build/export a blockout."""
    root = Path(repo_root or Path(__file__).resolve().parent).resolve()
    script_path = root / "blender_scripts" / "doom_blockout.py"
    cmd = [
        blender_exe,
        "--background",
        "--python",
        str(script_path),
        "--",
        "--scan",
        str(Path(scan_path).resolve()),
        "--params-json",
        json.dumps(params or {}),
    ]
    if save_blend_path:
        cmd.extend(["--save-blend", str(Path(save_blend_path).resolve())])
    if export_glb_path:
        cmd.extend(["--export-glb", str(Path(export_glb_path).resolve())])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    for line in reversed(proc.stdout.splitlines()):
        if RESULT_MARKER in line:
            return json.loads(line.split(RESULT_MARKER, 1)[1].strip())
    if proc.returncode != 0:
        raise BlenderBridgeError(
            f"Headless Blender exited with code {proc.returncode}:\n{proc.stderr[-1000:]}"
        )
    return {"stdout": proc.stdout[-1000:]}


def _coerce_blockout_params_dict(params: BlockoutParams | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(params, BlockoutParams):
        return asdict(params.clamped())
    if isinstance(params, dict):
        allowed = set(BlockoutParams.__dataclass_fields__.keys())
        filtered = {k: v for k, v in params.items() if k in allowed and v is not None}
        return asdict(BlockoutParams(**filtered).clamped())
    return asdict(BlockoutParams())


def _coerce_twin_params_dict(twin_params: Any) -> dict[str, Any]:
    if twin_params is None:
        return {}
    if hasattr(twin_params, "__dataclass_fields__"):
        return asdict(twin_params)
    if isinstance(twin_params, dict):
        return {k: v for k, v in twin_params.items() if v is not None}
    raise TypeError(f"Unsupported twin_params type: {type(twin_params).__name__}")


def push_digital_twin(
    scan_path: str | Path,
    blockout_params: BlockoutParams | dict[str, Any] | None = None,
    twin_params: Any = None,
    repo_root: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 9876,
    export_glb_path: str | Path | None = None,
    save_blend_path: str | Path | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Trigger parameterized LOD0-LOD2 digital twin generation inside running Blender (:9876)."""
    root = Path(repo_root or Path(__file__).resolve().parent).resolve()
    scan_abs = Path(scan_path).resolve()
    bp_dict = _coerce_blockout_params_dict(blockout_params)
    tp_dict = _coerce_twin_params_dict(twin_params)
    export_str = str(Path(export_glb_path).resolve()) if export_glb_path else None
    save_str = str(Path(save_blend_path).resolve()) if save_blend_path else None

    code = f"""
import importlib, json, sys
repo_root = {str(root)!r}
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
import doom_core
import metric_anchors
import blender_scripts.digital_twin_lod as digital_twin_lod
importlib.reload(doom_core)
importlib.reload(metric_anchors)
importlib.reload(digital_twin_lod)
res = digital_twin_lod.build_digital_twin(
    scan_path={str(scan_abs)!r},
    blockout_params={bp_dict!r},
    twin_params={tp_dict!r},
    export_glb_path={export_str!r},
    save_blend_path={save_str!r},
)
print({RESULT_MARKER!r} + json.dumps(res))
""".strip()

    resp = send_blender_command("execute_code", {"code": code}, host=host, port=port, timeout=timeout)
    return _extract_marked_json(resp)


def push_single_cluster_replace(
    cluster_id: str,
    archetype: str,
    bounds: dict[str, Any],
    *,
    seat_height_m: float | None = None,
    leg_radius_m: float = 0.025,
    clearance_z_m: float = 0.14,
    carve_under: bool = True,
    collection_name: str = "DOOM_DIGITAL_TWIN",
    lod_level: int = 1,
    label: str | None = None,
    repo_root: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 9876,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Hot-replace a single compound-collider cluster inside running Blender without rebuilding the room."""
    root = Path(repo_root or Path(__file__).resolve().parent).resolve()
    code = f"""
import importlib, json, sys
repo_root = {str(root)!r}
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
import blender_scripts.digital_twin_lod as digital_twin_lod
importlib.reload(digital_twin_lod)
res = digital_twin_lod.replace_single_cluster(
    cluster_id={str(cluster_id)!r},
    archetype={str(archetype)!r},
    bounds={dict(bounds)!r},
    seat_height_m={seat_height_m!r},
    leg_radius_m={float(leg_radius_m)!r},
    clearance_z_m={float(clearance_z_m)!r},
    carve_under={bool(carve_under)!r},
    collection_name={str(collection_name)!r},
    lod_level={int(lod_level)!r},
    label={label!r},
)
print({RESULT_MARKER!r} + json.dumps(res))
""".strip()

    resp = send_blender_command("execute_code", {"code": code}, host=host, port=port, timeout=timeout)
    return _extract_marked_json(resp)


def run_headless_digital_twin(
    blender_exe: str,
    scan_path: str | Path,
    blockout_params: BlockoutParams | dict[str, Any] | None = None,
    twin_params: Any = None,
    save_blend_path: str | Path | None = None,
    export_glb_path: str | Path | None = None,
    export_multiplayer_json_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Invoke blender_scripts/digital_twin_lod.py in headless Blender --background mode."""
    root = Path(repo_root or Path(__file__).resolve().parent).resolve()
    script_path = root / "blender_scripts" / "digital_twin_lod.py"
    bp_dict = _coerce_blockout_params_dict(blockout_params)
    tp_dict = _coerce_twin_params_dict(twin_params)

    cmd = [
        blender_exe,
        "--background",
        "--python",
        str(script_path),
        "--",
        "--scan",
        str(Path(scan_path).resolve()),
        "--blockout-params-json",
        json.dumps(bp_dict),
        "--twin-params-json",
        json.dumps(tp_dict),
    ]
    if save_blend_path:
        cmd.extend(["--save-blend", str(Path(save_blend_path).resolve())])
    if export_glb_path:
        cmd.extend(["--export-glb", str(Path(export_glb_path).resolve())])
    if export_multiplayer_json_path:
        cmd.extend(["--export-multiplayer-json", str(Path(export_multiplayer_json_path).resolve())])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
    for line in reversed(proc.stdout.splitlines()):
        if RESULT_MARKER in line:
            return json.loads(line.split(RESULT_MARKER, 1)[1].strip())
    if proc.returncode != 0:
        raise BlenderBridgeError(
            f"Headless Blender digital twin exited with code {proc.returncode}:\n{proc.stderr[-1000:]}"
        )
    return {"stdout": proc.stdout[-1000:]}

