# DOOM_SCAN 2.5D — Guided RoomPlan Flywheel & Toy-Soldier Digital Twin

Clean 1:1 **Pixel 8a WebXR Depth Scanner** + **0.10m 2.5D Heightmap & Fog-of-War Solver** + **MAGE Accidental-Ruler MAP Scale Calibration** + **Qwen QLoRA Trajectory Flywheel** + **Parameterized Blender 5.2 LTS / 4.x Digital Twin (`L0`–`L3` / `LOD0`–`LOD2`)** — zero external Python dependencies in core runtime (`stdlib` only, Python 3.10–3.14).

---

## Core Architecture (The Trifecta)

1. **Game-Engine Performance (`blender_scripts/digital_twin_lod.py`)**
   - Parameterized `LOD0` (detailed) → `LOD1` (game-ready) → `LOD2` (ultra-low-poly) + staged capture `L0` (<5s floor + Manhattan walls + origin beacon) → `L1` (knee-height `SOLID | EMPTY | UNKNOWN` Fog-of-War cover) → `L2` (4-archetype compound colliders) → `L3` (bounds-locked visual detail).
   - Automatic game-ready mesh optimization: unseen floor-contact bottom-face culling, vertex welding, coplanar planar dissolution (`bmesh.ops.dissolve_limit`), strict `target_max_tris` budget enforcement, cubic box UV projection, `UCX_*` collision hulls, and `TWIN_NavMesh_Walkable`.
   - 100% Blender 5.2 LTS / 4.x safe (no removed 5.0 APIs such as `use_auto_smooth`, `bgl`, or `read_factory_settings`).

2. **Spatial Accuracy & 10–12cm Toy-Soldier Physics (`metric_anchors.py`, `doom_core.py`)**
   - **MAGE-Style Accidental Rulers & MAP Scale Fusion**: 18 variance-ranked indoor metric priors (`outlet_switch_plate` 11.4×7.0cm `σ=0.003m`, `soda_can` 12.2cm `σ=0.0015m`, `us_letter_paper` 27.94×21.59cm `σ=0.001m`, `interior_doorframe` 2.032×0.813m `σ=0.020m`, `kitchen_counter` 0.914m `σ=0.030m`, `chair_seat`, `desk_top`) fused via Bayesian inverse-variance (`1/σ²`) + Huber outlier clamping (`solve_map_scale`), plus RANSAC/MSAC + Huber-IRLS depth calibration (`calibrate_depth_with_anchors`).
   - **2-Point Doorframe Persistent Origin (`align_scan_to_doorframe`)**: tap Corner A & Corner B of a standard 0.813m doorframe to lock Manhattan world origin (`+X`) across AR sessions and cross-check scale.
   - **4 LLM-Friendly Compound Collider Archetypes**:
     - `wall_plane` — Manhattan-snapped vertical slab for crisp wall-bouncing
     - `box_solid` — floor-resting solid AABB with bottom-face culling
     - `slab_with_legs` — tabletop/seat slab + 4 corner legs leaving **open physical space underneath** for 11cm toy soldiers
     - `under_clearance_cut` — couches/beds/cabinets with an explicit carved `0.14m` crawlspace underneath
   - **Bounds-Locked Visual Shells (`clamp_visual_mesh_to_collider`)**: hard-clamps on-demand Fire3D/Meshy L3 visual props strictly inside the calibrated collider AABB with floor-contact lock so visual upgrades never drift physics.
   - **Headroom, Fog-of-War & Moved-Furniture Invalidation**: `analyze_walkable_headroom` computes standing/crouch/under-furniture/`toy_soldier_under_furniture_area_m2`, corridor widths, and tri-state `OCC_UNKNOWN (-1) | OCC_EMPTY (0) | OCC_SOLID (1)` Fog-of-War Next-Best-View prompts; `check_calibration_gate` triggers on `≥0.20m` or `≥15°` 6DoF movement, evaluates ray-consistency error, and detects punch-through moved clusters (`detect_moved_clusters`) for single-cluster hot-replacement (`replace_single_cluster`).

3. **Qwen QLoRA Flywheel & Offline-Teacher Distillation (`open_models/`)**
   - **Open-Model Registry & Commercial License Guard (`open_models/runners.py`)**: 15 adapters (`map_anything`, `depth_anything_v2`, `unidepth_v2`, `moge`, `mast3r_slam`, `vggt`, `mage_ruler_teacher`, `spatiallm_qwen`, `fire3d_prop_gen`, `qwen_qlora_director`, `qwen2_5_vl`, `florence2_grounding`, `sam2_segmenter`, `sam_segmenter`, `ollama_vlm`) supporting `heuristic_sim`, `http`, `cli`, and `artifact_json` backends. Enforces a hard `PermissionError` refusing non-commercial weights (e.g. `spatiallm_qwen`) whenever `live_serving=True`.
   - **Prompt Library (`open_models/prompts.py`)**: `metric_anchor_detector`, `open_model_inspector`, `digital_twin_blender_agent`, `qwen_qlora_director`, `twin_critic_judge`, plus 11 `AGENT_TOOL_SCHEMAS`.
   - **Auto-Logged Flywheel (`open_models/flywheel_logger.py`)**: every atomic MCP/REST refinement is auto-logged via `@log_trajectory` / `execute_with_trajectory_log` to `data/flywheel_trajectories.jsonl` with `(state_summary -> tool_call -> ray_error_after + user_feedback)` and exports directly to `qlora_sft.jsonl` + `qlora_dpo.jsonl`.
   - **Offline Teacher Distillation CLI (`scripts/run_distill_pipeline.py`)**: runs multi-turn teacher episodes (`MAGE -> MAP scale -> MapAnything -> SpatialLM-Qwen -> ray-consistency -> Fire3D -> LOD self-correction`) and writes validated `sft_trajectories.jsonl`, `dpo_preferences.jsonl`, `dataset_manifest.json`, and QLoRA flywheel sidecars.

4. **Privacy-Safe Async Multiplayer Twin (`export_async_multiplayer_twin`)**
   - Exports simplified walls, 4-archetype compound colliders, Fog-of-War zones, and 11cm toy-soldier spawn points with **strictly zero camera frames or personal imagery**.

---

## 2-Minute Quickstart (Windows / Linux + Blender 5.2 + Pixel 8a)

### 1. Start the Local Server

```powershell
cd DOOM_SCAN
python server.py --live-blender
```

### 2. PC Level-Designer & Toy-Soldier Preview (`/preview`)

Open `http://localhost:8000/preview`:
- Click **Load 2.5D Sample** to inspect the color-banded heightmap + staged `L0 Walls` / `L1 Fog-of-War` / `L2 Compound Colliders`.
- Switch to **2D Top-Down + Carve Station** to use **2-Pt Doorframe Origin**, **Accidental Ruler Quick-Tag**, or click any cluster to **Approve / Rescan Under (NBV) / Detail It (Visual)** or override its archetype.
- Toggle **Drop 11cm Toy-Soldier NPC** to test wall-bounce physics, under-chair/under-couch traversal, and Fog-of-War blocking, or click **Export Async Multiplayer Twin (No Camera Frames)**.
- Switch to **Side-by-Side AR Debug** to compare the live Pixel 8a CPU Depth Heatmap + Kalman-smoothed 6DoF pose (left pane) against the 3D Digital Twin + live camera frustum cone (right pane, with **Lock 3D Camera to Phone POV**).
- In **Blender 5.2** (`N` sidebar → **MCP for Blender** → port **`9876`**), click **Build 2.5D Heightmap in Blender 5.2 (:9876)** or click **Run Pass 1 (Qwen → MCP)** with **Push Pass Live to Blender (:9876)** checked.

### 3. Pixel 8a WebXR Scanner (`/`)

1. Enable `chrome://flags/#unsafely-treat-insecure-origin-as-secure` for `http://<YOUR_PC_LAN_IP>:8000`.
2. Open `http://<YOUR_PC_LAN_IP>:8000` → tap **START AR**.
3. Tap **2-PT DOORFRAME** to lock persistent origin + 0.813m scale across reloads; tap **SIDE-BY-SIDE** to open the live heading-up Twin + Depth Heatmap split overlay right in AR (plus a **PASS 1 QWEN** trigger); move ≥20cm or ≥15° to receive live **Fog-of-War NBV Scout** banners; use the Quick Cluster Teaching Bar (`Approve` / `Rescan Under` / `Detail It` + archetype selector) to feed the Qwen QLoRA flywheel.

### 4. Local Qwen (0.5B / 3B) → Blender MCP on GTX 1660 (6GB VRAM)

Install [Ollama](https://ollama.com) on your Windows PC, then pull Qwen models that fit comfortably in 6GB VRAM:

```powershell
# ~400MB VRAM — instant Pass-1 JSON tool-calling test
ollama pull qwen2.5:0.5b

# ~2.2GB VRAM — noticeably sharper apartment layout & clearance deduction on GTX 1660
ollama pull qwen2.5:3b

# Optional (~2.6GB VRAM) — multimodal vision+depth keyframe reasoning
ollama pull qwen2.5vl:3b
```

Verify local Ollama + Blender `:9876` and run a live Pass-1 sculpt (automatically logged to `data/flywheel_trajectories.jsonl`):

```powershell
python qwen_mcp_agent.py --check-local
python qwen_mcp_agent.py --model qwen2.5:0.5b --push-blender
# Or run 2 sequential passes with Qwen 3B:
python qwen_mcp_agent.py --model qwen2.5:3b --passes 2 --push-blender
```

You can also click **Run Pass 1 (Qwen → MCP)** directly inside `http://localhost:8000/preview` or tap **PASS 1 QWEN** inside the phone's **SIDE-BY-SIDE** panel.

---

## Offline Distillation Dataset Generation CLI

```bash
python scripts/run_distill_pipeline.py \
  --variants 6 \
  --target-max-tris 4500 \
  --lod 1 \
  --output-dir data/distillation
```

Generates `sft_trajectories.jsonl`, `dpo_preferences.jsonl`, `dataset_manifest.json`, and QLoRA sidecars (`qlora_sft.jsonl`, `qlora_dpo.jsonl`) ready for cloud GPU (e.g. RTX 4090) Qwen2.5-7B-Instruct / Qwen2.5-VL QLoRA fine-tuning.

---

## MCP Tools (`doom_mcp_server.py`)

Core 2.5D tools (100% backward compatible):
- `ping_blender`, `get_scan_summary`, `solve_heightmap`, `build_doom_blockout`, `ingest_point_cloud`, `load_sample_apartment`, `clear_doom_blockout`

Guided RoomPlan Flywheel, Anchor, Headroom & Digital Twin tools (`*` = auto-logged to `flywheel_trajectories.jsonl`):
- `identify_metric_anchors` — detect geometric anchors & return `ANCHOR_PRIORS` / `INDOOR_RULER_PRIORS`
- `register_accidental_ruler` `*` — register MAGE accidental ruler & run Bayesian MAP scale fusion
- `align_doorframe_origin` `*` — 2-point doorframe persistent Manhattan origin & 0.813m scale check
- `calibrate_open_model_depth` `*` — RANSAC/Huber-IRLS depth calibration + optional point-cloud ingest
- `inspect_open_models` — inspect configured open models with arbitration & commercial license guard
- `analyze_walkable_and_headroom` — standing/crouch/11cm toy-soldier clearances, overhangs, Fog-of-War NBV prompts, corridors
- `fit_compound_collider` `*` — fit `wall_plane` | `box_solid` | `slab_with_legs` | `under_clearance_cut` + optional single-cluster Blender hot-replace
- `carve_under` `*` / `snap_wall` `*` — convenience atomic shortcuts logged to the flywheel
- `evaluate_calibration_gate` `*` — 20cm/15° movement gate, ray-consistency error, Fog-of-War NBV prompts, moved-furniture invalidation, MAP scale status
- `clamp_visual_shell` `*` — bounds-lock an on-demand L3 visual prop strictly inside its compound collider AABB
- `build_digital_twin` `*` — pure-Python LOD plan (`dry_run=True`), live Blender `:9876` (`push_digital_twin`), or headless `--background` (`run_headless_digital_twin`)
- `record_flywheel_feedback` — record `approved` | `edited` | `rejected` human feedback & optional QLoRA SFT/DPO export
- `export_multiplayer_twin` — privacy-safe simplified 11cm toy-soldier twin JSON (zero camera frames)
- `get_agent_prompts` — list/render prompt templates & `AGENT_TOOL_SCHEMAS`
- `generate_distillation_dataset` — run distillation episode or build full SFT + DPO dataset

---

## HTTP REST Endpoints (`server.py`)

- Core: `GET /`, `GET /preview`, `GET /api/health`, `GET/POST /api/scan`, `GET /api/preview`, `POST /api/scan/delta`, `POST /api/pointcloud`, `POST /api/load-sample`, `POST /api/push-blender`, `POST /api/client-log`
- Flywheel & Twin:
  - `GET/POST /api/headroom` — walkable, headroom, 11cm toy-soldier clearance & Fog-of-War report
  - `GET /api/prompts` — prompt templates (`?template=<name>`) & `AGENT_TOOL_SCHEMAS`
  - `GET /api/multiplayer-twin` — privacy-safe simplified 11cm toy-soldier twin JSON
  - `GET /api/flywheel` — logged flywheel trajectory stats & recent records
  - `POST /api/doorframe-align` — 2-point doorframe persistent origin lock
  - `POST /api/accidental-ruler` — MAGE accidental-ruler registration & MAP scale solve
  - `POST /api/anchors/calibrate` — RANSAC/IRLS anchor calibration & optional point-cloud ingest
  - `POST /api/models/inspect` — open-model inspection & arbitration (returns `403` if non-commercial weights requested with `live_serving: true`)
  - `POST /api/calibration-gate` — 20cm/15° keyframe gate, ray error, NBV prompts & moved-cluster invalidation
  - `POST /api/compound-collider` — fit compound-collider archetype + optional Blender hot-replace
  - `POST /api/flywheel/feedback` — log human `approved`/`edited`/`rejected` teaching taps
  - `POST /api/digital-twin` — LOD0–LOD2 digital twin plan (`dry_run: true`) or live `:9876` Blender build
  - `POST /api/distill` — run distillation episode or dataset build
  - `GET/POST /api/debug/frame` — live Pixel 8a CPU depth heatmap, optional keyframe save & Kalman-smoothed 6DoF pose + drift spike detection
  - `GET /api/agent/status` — check local Ollama Qwen models & Blender `:9876` reachability
  - `POST /api/agent/run-pass` — run local Qwen (0.5B / 3B / VLM / heuristic fallback) Pass-1 room deduction → atomic MCP sculpting tools → Blender + flywheel JSONL

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
