# DOOM_SCAN v2 — Native ARCore Capture → Colab MapAnything → Spatial-Temporal Anchors → Blender 5.2 MCP

Lean, real-data-first pipeline for building **90%-confident, game-ready apartment digital twins** (11 cm gremlin-fighter gameplay, real under-chair / under-recliner crawlspaces, persistent cross-session anchoring) without WebXR hacks or synthetic bloat.

> The previous v1 WebXR/heuristic prototype is preserved intact on branch **`archive/v1-prototype`**.

---

## Clean 4-Part Architecture

```text
DOOM_SCAN/
├── android_capture/               # 1. Our own tiny native Android Kotlin + ARCore recorder app
│   └── app/src/main/java/com/doomscan/capture/
│       ├── MainActivity.kt        #    Barebones 2-CAM view + live high-confidence Blender MCP AR wireframe + REC/ANCHOR/SNAP/EXPORT
│       ├── CaptureBundleWriter.kt #    RGB JPEG + optional 2nd-cam aux JPEG + K + 6DoF + 16-bit depth + anchor tracks + 3D phone trace -> bundle.zip
│       ├── AuxCameraCapture.kt    #    Experimental concurrent Camera2 front PiP + aux frame capture (graceful fallback if HAL locks)
│       ├── TwinOverlayRenderer.kt #    GLES 2.0 wireframe overlay polling /api/twin/live (>=0.80 confidence only; zero noisy iceblocks)
│       └── CameraBackgroundRenderer.kt
├── reconstruct/                   # 2. Pure-stdlib 3D reconstruction, ray-carved voxels & anchoring
│   ├── bundle.py                  #    Capture bundle I/O, 16-bit depth unprojection, PLY I/O, open-leg chair demo generator
│   ├── voxels.py                  #    True 3D ray-carved SOLID | EMPTY | UNKNOWN occupancy + strict 3D phone free-space carving + 11-12cm crawlspaces
│   ├── anchors.py                 #    Spatial-temporal generate_anchors(), accidental-ruler MAP scale, 4-DoF Kabsch relocalization
│   └── pipeline.py                #    Runs local ARCore depth OR fuses Colab MapAnything PLY -> teacher_brief.json + twin_package.zip
├── colab/
│   └── reconstruct_mapanything.ipynb  # Real Google Colab GPU notebook: MapAnything (Apache 2.0) + voxels + generate_anchors() + keyframe contact sheet
├── twin_mcp/                      # 3. Lean Blender 5.2 LTS / 4.x "Hands" (renamed from blender_mcp to never collide with Blender's blender_mcp.py addon)
│   ├── bridge.py                  #    :9876 TCP socket bridge (push_scene, replace_cluster, clear_collection via direct path load)
│   ├── twin_builder.py            #    4 compound-collider archetypes (wall_plane, box_solid, slab_with_legs, under_clearance_cut) + privacy-safe multiplayer JSON
│   └── mcp_server.py              #    Stdio JSON-RPC 2.0 MCP server + automatic teacher_trajectories.jsonl logging
└── viewer/                        # 4. Thin PC Bundle Receiver & Side-by-Side Keyframe <-> 3D Twin Inspector
    ├── server.py                  #    Receives bundle.zip uploads from Pixel 8a, serves /api/twin/live for phone AR overlay & pushes to Blender :9876
    └── index.html                 #    Left: captured RGB keyframes + projected gold anchors | Right: 3D point cloud + colliders + POV lock
```

---

## How Anchoring Works in v2

1. **Within a capture:** Native ARCore tracks live `Anchor` objects (continuously refined via ARCore loop-closures) and logs each anchor's pose on every keyframe (`poses.jsonl`), while **MapAnything** on Colab jointly resolves multi-view RGB geometry across the whole walk.
2. **Spatial-temporal judging (`generate_anchors()`):** Scores every candidate anchor across the walk by multi-view visibility + parallax baseline, temporal pose drift (mm), static architectural prior (doorframes/walls/outlets vs movable clutter), dense surface support, and a **downstream 4-DoF relocalization self-test (< 2 cm RMSE gate)** → outputs ranked `gold` / `silver` / `reject` anchors in `anchors.json`.
3. **Coming back tomorrow:** Match live phone frames against your saved gold anchors/keyframes → `relocalize_session_4dof` solves the exact `(dx, dy, dz, yaw)` offset into your saved twin and drops 1 live ARCore anchor for 60 fps local tracking.

---

## Quickstart

### 1. Run the PC Bundle Receiver & Side-by-Side Inspector (Zero Pip Installs)

```powershell
python -m viewer.server
```

Open `http://localhost:8000` and click **Load Open-Leg Chair Demo** to inspect the side-by-side keyframe ↔ 3D point cloud + gold anchors + open `0.42m` under-chair crawlspace immediately (and push it to Blender 5.2 `:9876`).

> **Note:** `python -m twin_mcp.mcp_server` is a stdio JSON-RPC server meant to be launched by an MCP client (Claude/Cursor/etc.), not run interactively in a shell. Run `python -m viewer.server` in your terminal.

### 2. Build & Install Our Own Native ARCore Capture App on Pixel 8a

1. Open `DOOM_SCAN/android_capture` in **Android Studio** (or build via Gradle on your PC with internet access: `.\gradlew assembleDebug`).
2. Connect your Pixel 8a via USB (USB Debugging enabled) and click **Run** (or `adb install app/build/outputs/apk/debug/app-debug.apk`).
3. Inside the app:
   - Enter your PC's LAN URL shown by `viewer.server` (e.g. `http://192.168.1.100:8000`). The app polls `/api/twin/live?min_confidence=0.80` to render **only high-confidence sculpted Blender MCP wireframes + gold anchors** in live AR.
   - Optionally tap **2-CAM** to enable concurrent front Camera2 PiP + `frames_aux/` capture alongside ARCore (gracefully falls back if the device HAL locks the second stream).
   - Tap **ANCHOR** on 2–3 static spots (e.g. left & right corners of a doorframe, plus an outlet/wall corner).
   - Tap **REC**, walk slowly for 15–20 seconds (wherever the phone physically passes is logged as a strict 3D `walkable_trace.jsonl` free-space sphere so peering over beds/tables never erases furniture underneath), then tap **EXPORT**.
   - Your `scan_*.zip` bundle automatically uploads to `captures/` on your PC (and saves a copy on the phone for direct upload to Google Colab).

### 3. Run Real GPU Reconstruction on Google Colab (`colab/reconstruct_mapanything.ipynb`)

1. Open `colab/reconstruct_mapanything.ipynb` in Google Colab (select a T4 / L4 / A100 GPU runtime).
2. Upload your Pixel 8a `scan_*.zip` bundle.
3. Run all cells to generate `mapanything_dense.ply`, 3 cm ray-carved 3D voxels, `anchors.json`, `teacher_brief.json`, and `keyframe_grid.jpg` packed into **`twin_package.zip`**.
4. Drop `teacher_brief.json` + `keyframe_grid.jpg` into your Teacher LLM (Neon / Claude) connected to `python -m twin_mcp.mcp_server` to sculpt your clean Blender 5.2 digital twin and log gold distillation trajectories to `teacher_trajectories.jsonl`.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
