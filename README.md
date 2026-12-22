# DOOM_SCAN

Local **Pixel 8a WebXR 6DoF Scanner** + **Blender 5.2 LTS / 4.x Parameterized DOOM Procedural Blockout** + **MCP Server** (zero cloud dependencies, zero pip installs, runs straight on your Windows PC over home Wi-Fi).

## How the 3-Label Iceblock Model Works

Instead of wasting compute meshing clutter, drywall, shoes, or cables:

- **`walkable`** — Carved automatically from your Pixel 8a's ARCore 6DoF phone trail (swept capsule + footprint radius) as you walk.
- **`oob` (Iceblock)** — Everything unwalked (including anything >= 4" / `0.1016m` off the ground) stays as greedy-merged monolithic **OOB Iceblocks** (~50–75x fewer polygons than raw voxel cubes).
- **`station`** — Optional tap-to-tag furniture (`chair`, `couch`, `bed`). Can be spawned as procedural blockouts (`station_mode="separate"`) or absorbed straight into the OOB iceblock (`station_mode="merge_into_oob"`) to minimize visual noise and compute.

Three built-in LOD tiers scale the same scan from instant live capture up to richer digital twin geometry:

| LOD | Mode | What Blender Builds |
|---|---|---|
| `0` | **Raw Iceblock** | Monolithic merged OOB iceblocks + walkable floor slab + simple station boxes |
| `1` | **DOOM Sector** *(default)* | Merged iceblocks + **4" OOB curb & upper DOOM trim** + procedural chair/couch/bed silhouettes |
| `2` | **Digital Twin+** | Everything in LOD 1 + DOOM corner pillars + overhead sector light strips + metadata tags for `.glb` export |

---

## 3-Minute Windows Quickstart (Blender 5.2 LTS + Pixel 8a)

### 1. Clone & Start the Local Server on Your PC

```powershell
git clone https://github.com/pgrts/DOOM_SCAN.git
cd DOOM_SCAN
python server.py --live-blender
```

It prints your PC's LAN URL (e.g. `http://192.168.1.42:8000`) and your PC preview dashboard (`http://localhost:8000/preview`).

> **Windows Firewall tip:** If your Pixel 8a can't reach port `8000` over Wi-Fi, allow inbound TCP 8000 on Private networks once (PowerShell as Admin):
> ```powershell
> New-NetFirewallRule -DisplayName "DOOM_SCAN WebXR" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
> ```

### 2. Verify Blender 5.2 Connection Immediately (No Phone Needed Yet)

1. Open **Blender 5.2** (or 4.x).
2. Press `N` in the 3D Viewport -> **MCP for Blender** tab -> make sure the server is running on port **`9876`**.
3. Open `http://localhost:8000/preview` on your PC.
4. Click **Load Sample Apt** -> click **Build Blockout in Blender 5.2 (:9876)**.
5. Your Blender viewport immediately populates the `DOOM_SCAN` collection (try toggling **LOD 0 / 1 / 2**, **OOB Mode**, and **Stations Handling**).

### 3. Scan Your Apartment on Pixel 8a (Chrome Android, Same Wi-Fi)

WebXR requires a secure origin in Chrome. Skip SSL cert headaches with Chrome's built-in LAN dev flag:

1. On your Pixel 8a, open Chrome and go to:
   `chrome://flags/#unsafely-treat-insecure-origin-as-secure`
2. Switch to **Enabled**, paste the exact `http://<YOUR_PC_LAN_IP>:8000` printed by `server.py`, and tap **Relaunch**.
3. Navigate to `http://<YOUR_PC_LAN_IP>:8000` -> tap **START AR**.
4. Walk your room for 15–30 seconds:
   - Green floor discs mark your carved `walkable` corridor.
   - Aim at the floor and tap **SET FLOOR** to calibrate the 4" (`0.1016m`) OOB height readout.
   - Optionally select **CHAIR / COUCH / BED / OOB** and tap where the reticle locks.
5. Every 3 seconds, your phone POSTs to `data/apartment_scan.json` and (with `--live-blender`) Blender 5.2 rebuilds the DOOM blockout live!

*(Prefer HTTPS instead? Run `python server.py --https` if `openssl` is installed, or pass `--cert` / `--key` from `mkcert`.)*

---

## Using With MCP (Two Ways)

### Option A — Use Your Existing `mcp-for-blender.exe` Directly

With your existing `C:\Users\mitch\AppData\Local\Python\pythoncore-3.14-64\Scripts\mcp-for-blender.exe` connected to Blender 5.2, call `execute_blender_code` with:

```python
import sys
sys.path.insert(0, r"C:\path\to\DOOM_SCAN")
from blender_scripts.doom_blockout import build_doom_blockout

# Fast OOB iceblock (LOD 0, stations merged into OOB)
build_doom_blockout(lod=0, station_mode="merge_into_oob")

# DOOM sectors + 4" curb + stylized stations (LOD 1)
build_doom_blockout(lod=1, cell_size=0.25, oob_height=2.6, doom_palette="iceblock")

# Digital Twin+ upgrade + export game-ready GLB (LOD 2)
build_doom_blockout(lod=2, include_ceiling=True, export_glb_path=r"C:\path\to\DOOM_SCAN\data\apartment.glb")
```

### Option B — Register the Dedicated Parameterized DOOM MCP Server

Add `doom_mcp_server.py` (zero external dependencies, Python 3.14 native) to your MCP client config (Cursor / Claude Desktop / Codex / Antigravity):

```json
{
  "mcpServers": {
    "doom-scan": {
      "command": "python",
      "args": ["C:\\path\\to\\DOOM_SCAN\\doom_mcp_server.py"],
      "env": {
        "BLENDER_HOST": "127.0.0.1",
        "BLENDER_PORT": "9876"
      }
    }
  }
}
```

Exposed parameterized MCP tools:
- `ping_blender` — verify Blender 5.2 addon connection (`:9876`)
- `get_scan_summary` — inspect latest `apartment_scan.json` area, bounds, and OOB compression ratio
- `solve_doom_grid` — dry-run pure-Python occupancy grid & greedy OOB iceblocks
- `build_doom_blockout` — rebuild Blender `DOOM_SCAN` collection with full parameter controls (`lod`, `cell_size`, `walkable_radius`, `oob_height`, `oob_mode`, `station_mode`, `doom_palette`, `include_ceiling`, `export_glb_path`)
- `load_sample_apartment` — load sample apartment JSON and optionally push straight to Blender
- `clear_doom_blockout` — remove only the `DOOM_SCAN` collection without breaking the `:9876` socket

---

## Repo Layout

- [`server.py`](server.py) — Local multi-threaded HTTP/HTTPS WebXR server, scan receiver (`/api/scan` & `/scan`), live automap API, and `--live-blender` auto-push
- [`web/index.html`](web/index.html) — Pixel 8a Three.js WebXR AR scanner with DOM overlay HUD, minimap, 4" height badge, and station/OOB tools
- [`web/preview.html`](web/preview.html) — PC live 2D DOOM automap, mouse walk simulator, and parameterized Blender 5.2 push console
- [`doom_core.py`](doom_core.py) — 3-label schema normalizer, WebXR->Blender rigid transform, capsule carving, and greedy maximal-rectangle OOB iceblock solver
- [`blender_scripts/doom_blockout.py`](blender_scripts/doom_blockout.py) — Fast `bmesh` DOOM procedural blockout generator (Blender 5.2 LTS & 4.x)
- [`blender_bridge.py`](blender_bridge.py) — TCP socket client for `mcp-for-blender` (`:9876`, tolerates both plain JSON and NUL-terminated framing) + headless CLI fallback
- [`doom_mcp_server.py`](doom_mcp_server.py) — Zero-dependency stdio JSON-RPC 2.0 MCP server

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
