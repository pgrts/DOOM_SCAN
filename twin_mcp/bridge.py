"""Minimal TCP socket bridge to mcp-for-blender running inside Blender 5.2 / 4.x (:9876)."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
from typing import Any

RESULT_MARKER = "__DOOM_V2_RESULT__:"


class BlenderBridgeError(RuntimeError):
    """Raised when Blender MCP (:9876) is unreachable or returns an error."""


def _recv_json(sock: socket.socket, timeout: float = 30.0) -> dict[str, Any]:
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
            raise BlenderBridgeError(f"Timed out after {timeout:.0f}s waiting for Blender.") from exc

        if not chunk:
            if not chunks:
                raise BlenderBridgeError("Blender closed socket with empty response.")
            raw = b"".join(chunks).replace(b"\x00", b"").strip()
            return json.loads(raw.decode("utf-8"))

        chunks.append(chunk)
        candidate = b"".join(chunks).replace(b"\x00", b"").strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {"status": "success", "result": parsed}
        except json.JSONDecodeError:
            continue


def send_command(
    command_type: str,
    params: dict[str, Any] | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 9876,
    timeout: float = 30.0,
) -> dict[str, Any]:
    payload = json.dumps({"type": command_type, "params": params or {}}).encode("utf-8")
    try:
        with socket.create_connection((host, int(port)), timeout=min(5.0, timeout)) as sock:
            sock.sendall(payload)
            resp = _recv_json(sock, timeout=timeout)
    except OSError as exc:
        raise BlenderBridgeError(
            f"Cannot connect to Blender MCP at {host}:{port} ({exc}). "
            "Open Blender -> N-sidebar -> MCP for Blender -> Start MCP Server."
        ) from exc

    if resp.get("status") == "error":
        raise BlenderBridgeError(str(resp.get("message", "Blender addon returned error")))
    return resp


def _extract_marked(resp: dict[str, Any]) -> dict[str, Any]:
    res = resp.get("result", resp)
    texts: list[str] = []
    if isinstance(res, dict):
        for k in ("result", "stdout", "output", "message"):
            v = res.get(k)
            if isinstance(v, str):
                texts.append(v)
    elif isinstance(res, str):
        texts.append(res)

    for text in texts:
        for line in reversed(text.splitlines()):
            if RESULT_MARKER in line:
                return json.loads(line.split(RESULT_MARKER, 1)[1].strip())
    return {"raw_response": resp}


def ping_blender(host: str = "127.0.0.1", port: int = 9876) -> dict[str, Any]:
    code = (
        "import bpy, json\n"
        "info = {'blender_version': bpy.app.version_string, 'scene': bpy.context.scene.name, "
        "'objects': len(bpy.data.objects)}\n"
        f"print({RESULT_MARKER!r} + json.dumps(info))\n"
    )
    return _extract_marked(send_command("execute_code", {"code": code}, host=host, port=port, timeout=10.0))


def _load_twin_builder_snippet(root: Path) -> str:
    tb_path = (root / "twin_mcp" / "twin_builder.py").resolve()
    return (
        "import importlib.util, json, sys\n"
        f"_spec = importlib.util.spec_from_file_location('_doom_scan_twin_builder', {str(tb_path)!r})\n"
        "tb = importlib.util.module_from_spec(_spec)\n"
        "_spec.loader.exec_module(tb)\n"
    )


def push_scene(
    scene_spec_path: str | Path,
    *,
    collection_name: str = "DOOM_TWIN",
    export_glb_path: str | Path | None = None,
    save_blend_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 9876,
    timeout: float = 40.0,
) -> dict[str, Any]:
    root = Path(repo_root or Path(__file__).resolve().parent.parent).resolve()
    spec_abs = Path(scene_spec_path).resolve()
    glb_str = str(Path(export_glb_path).resolve()) if export_glb_path else None
    blend_str = str(Path(save_blend_path).resolve()) if save_blend_path else None
    code = (
        _load_twin_builder_snippet(root)
        + f"""res = tb.build_scene_in_blender(
    scene_spec_path={str(spec_abs)!r},
    collection_name={collection_name!r},
    export_glb_path={glb_str!r},
    save_blend_path={blend_str!r},
)
print({RESULT_MARKER!r} + json.dumps(res))"""
    )
    return _extract_marked(send_command("execute_code", {"code": code}, host=host, port=port, timeout=timeout))


def replace_cluster(
    cluster_spec: dict[str, Any],
    *,
    collection_name: str = "DOOM_TWIN",
    repo_root: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 9876,
    timeout: float = 20.0,
) -> dict[str, Any]:
    root = Path(repo_root or Path(__file__).resolve().parent.parent).resolve()
    code = (
        _load_twin_builder_snippet(root)
        + f"""res = tb.replace_single_cluster_in_blender(
    cluster_spec={dict(cluster_spec)!r},
    collection_name={collection_name!r},
)
print({RESULT_MARKER!r} + json.dumps(res))"""
    )
    return _extract_marked(send_command("execute_code", {"code": code}, host=host, port=port, timeout=timeout))


def clear_collection(
    collection_name: str = "DOOM_TWIN",
    *,
    repo_root: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 9876,
) -> dict[str, Any]:
    root = Path(repo_root or Path(__file__).resolve().parent.parent).resolve()
    code = (
        _load_twin_builder_snippet(root)
        + f"""removed = tb.clear_twin_collection({collection_name!r})
print({RESULT_MARKER!r} + json.dumps({{"cleared": True, "collection": {collection_name!r}, "removed_objects": removed}}))"""
    )
    return _extract_marked(send_command("execute_code", {"code": code}, host=host, port=port, timeout=15.0))


def run_headless(
    blender_exe: str,
    scene_spec_path: str | Path,
    *,
    export_glb_path: str | Path | None = None,
    save_blend_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root or Path(__file__).resolve().parent.parent).resolve()
    script = root / "twin_mcp" / "twin_builder.py"
    cmd = [blender_exe, "--background", "--python", str(script), "--", "--spec", str(Path(scene_spec_path).resolve())]
    if export_glb_path:
        cmd.extend(["--export-glb", str(Path(export_glb_path).resolve())])
    if save_blend_path:
        cmd.extend(["--save-blend", str(Path(save_blend_path).resolve())])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    for line in reversed(proc.stdout.splitlines()):
        if RESULT_MARKER in line:
            return json.loads(line.split(RESULT_MARKER, 1)[1].strip())
    if proc.returncode != 0:
        raise BlenderBridgeError(f"Headless Blender failed ({proc.returncode}):\n{proc.stderr[-800:]}")
    return {"stdout": proc.stdout[-800:]}
