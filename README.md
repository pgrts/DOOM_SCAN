# DOOM_SCAN 2.5D

Clean 1:1 **Pixel 8a WebXR Depth Scanner** + **0.10m 2.5D Heightmap Solver (`WALKABLE` + `OOB_HEIGHT`)** + **Blender 5.2 LTS / 4.x MCP** — zero cloud dependencies, zero pip installs, zero fake procedural furniture props.

## How the 2.5D Model Works (2.5 Labels)

1. **`WALKABLE` (`z = 0`)** — Carved automatically on a crisp **`0.10m`** grid from your Pixel 8a's ARCore 6DoF walk trail.
2. **`OOB_HEIGHT` (`(x, y) -> 90th-percentile z_max`)** — Real 3D depth samples captured live via Pixel 8a **WebXR `depth-sensing` (`cpu-optimized`)** (with automatic hit-test fallback) or dropped in from an offline GTX 1660 point cloud (`/api/pointcloud`).
   - Walls automatically extrude to `~2.5m`, bookshelves to `~1.8m`, couches to `~0.85m`, desks to `~0.75m`, beds to `~0.60m`, and floor clutter to `~0.25m` — **zero manual tagging**.
   - A 3×3 edge-preserving median filter kills ARCore depth speckle, then height-grouped greedy rectangle merging collapses flat tops (couches, desks, walls) into minimal clean prisms.
3. **Optional Post-Pass Stations** — Optionally drag 2–3 simple named bounding boxes on top of your solid 1:1 heightmap in the 2D tab if you want semantic labels later.

---

## 2-Minute Windows Quickstart (Blender 5.2 LTS + Pixel 8a)

### 1. Pull & Start the Local Server

```powershell
cd DOOM_SCAN
git pull
python server.py --live-blender
```

### 2. Preview 1:1 Multi-Height 2.5D Geometry Immediately

1. Open `http://localhost:8000/preview` on your PC.
2. Click **Load 2.5D Sample** to orbit the color-banded 3D heightmap (gold = low clutter `<=0.55m`, orange = mid furniture `0.55–1.35m`, cyan = tall walls `>1.35m`).
3. In **Blender 5.2** (`N` sidebar → **MCP for Blender** → port **`9876`**), click **Build 2.5D Heightmap in Blender 5.2 (:9876)**.
   - Blender's default startup `Cube` is hidden automatically, and `DOOM_OOB_Heightmap` vs `DOOM_OOB_Border` are separate objects so you can hide unmeasured borders in 1 click.

### 3. Scan Your Room on Pixel 8a (Same Wi-Fi)

1. In Pixel 8a Chrome, ensure `chrome://flags/#unsafely-treat-insecure-origin-as-secure` has `http://<YOUR_PC_LAN_IP>:8000` enabled.
2. Open `http://<YOUR_PC_LAN_IP>:8000` → tap **START AR**.
3. Check the top HUD line (`DEPTH: CPU 160x120 • N pts`):
   - Aim at the floor for 1 second so `floor_y` locks (or tap **SET FLOOR**).
   - Walk your open space while panning gently over furniture, clutter, and walls — height-colored depth dots stick live in AR as real Z-heights stream to your PC and Blender 5.2!

---

## Offline Video / GTX 1660 Point-Cloud Hook

If you run an offline depth / SfM pass (e.g. Depth Anything, MASt3R, VGGT) on your GTX 1660, POST the resulting `[[x, y, z], ...]` array straight into the exact same `(X, Y) -> OOB_HEIGHT` grid:

```powershell
# POST {"points": [[x, y, z], ...], "coord_system": "blender_z_up", "floor_z": 0.0}
# to http://localhost:8000/api/pointcloud
```

Or call the MCP tool `ingest_point_cloud` in `doom_mcp_server.py`.

---

## Using With `mcp-for-blender.exe` or `doom_mcp_server.py`

Direct `execute_blender_code` snippet for `mcp-for-blender.exe`:

```python
import sys
sys.path.insert(0, r"C:\path\to\DOOM_SCAN")
from blender_scripts.doom_blockout import build_doom_blockout

# 1:1 0.10m heightmap (measured depth + perimeter border)
build_doom_blockout(cell_size=0.10, unmeasured_oob_mode="perimeter", doom_palette="heightmap")

# 100% pure depth-measured OOB only (no unmeasured border walls)
build_doom_blockout(cell_size=0.10, unmeasured_oob_mode="none", export_glb_path=r"C:\path\to\DOOM_SCAN\data\room.glb")
```

Dedicated MCP server (`doom_mcp_server.py`) tools:
- `ping_blender` — verify Blender 5.2 `:9876` connection
- `get_scan_summary` — walkable area, depth point count, Z-levels, max/mean measured height
- `solve_heightmap` — pure-Python 2.5D heightmap dry run
- `build_doom_blockout` — build/update Blender `DOOM_SCAN` collection (`cell_size`, `height_quantize_m`, `height_percentile`, `unmeasured_oob_mode`, `smooth_heights`, `doom_palette`, `export_glb_path`)
- `ingest_point_cloud` — feed offline 3D points straight into the heightmap
- `load_sample_apartment` — load realistic multi-height 2.5D sample apartment
- `clear_doom_blockout` — remove only `DOOM_SCAN` without disturbing `:9876`

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
