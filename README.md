# DOOM_SCAN

Local **Pixel 8a Speed-Run WebXR Scanner** + **Live AR DOOM Wireframe Feedback** + **Parametric Compound Colliders & DOOM 2.5D Height Sectors** + **3D Ferret & Grapple Physics Sandbox** + **Blender 5.2 LTS / 4.x MCP** (zero cloud dependencies, zero pip installs).

## What's Inside (Drop 1)

- **Speed-Run Pixel 8a AR UX (`web/index.html`)** — Minimal 4-button HUD (`AR WALLS`, `HEADROOM`, collapsible `TAG ▸` drawer, `EXIT`). Walk through every open area as fast as you like; phone sends tiny delta packets (`POST /api/scan/delta`, ~150–400B) and renders glowing **live DOOM boundary walls + 4" curb lines + ghost compound colliders** right back inside AR every ~1.8s.
- **Parametric Compound Colliders (`doom_core.py`)** — Replaces naive AABBs with multi-box physics templates so ferrets and grappling hooks never clip invisible air:
  - `bed` → mattress slab + headboard + 4 legs → real under-bed crawlspace (`under_bed` hide pocket)
  - `chair` → seat slab + backrest + 4 legs → open air above seat so grapple hooks fly cleanly past
  - `couch` → seat + backrest + armrests + legs
  - `table` / `desk` → tabletop + 4 legs → clean under-desk tunnel (`under_desk` hide pocket)
  - `shelf` → side panels + back + `N` horizontal slats → open cubbies
  - `dresser` → solid block
- **DOOM 2.5D Height Sectors (`sectors[]`)** — Variable headroom zones (`closet`, `doorway`, `alcove`, `low_ceiling`) with dropped ceiling lintel (`ceiling_z`), optional closet shelf (`shelf_z`), and grappleable clothes rod (`rod_z`), plus auto-detected `closet_alcove` hide pockets.
- **3D Ferret & Grapple Hook Sandbox (`web/preview.html`)** — Interactive Three.js 3D playground using the exact oriented compound OBB colliders, with a **1-click `Physics: COMPOUND` vs `Physics: NAIVE AABB`** toggle, `Space` to launch bouncy mini-ferrets (with hide-pocket detection), left-click to fire grappling hooks, and a 2D 1-tap furniture/sector inspector (Rotate 90°, Under Clearance, Height, Delete).
- **Blender 5.2 LTS / 4.x + MCP (`blender_scripts/doom_blockout.py`, `doom_mcp_server.py`)** — Fast pure-`bmesh` generator emitting matching compound geometry, 2.5D sectors, wireframe `DOOM_Compound_Colliders`, optional `DOOM_Hide_Zones`, `.glb` export, and physics `colliders.json` export.

---

## 3-Minute Windows Quickstart (Blender 5.2 LTS + Pixel 8a)

### 1. Pull & Start the Local Server on Your PC

```powershell
git clone https://github.com/pgrts/DOOM_SCAN.git
cd DOOM_SCAN
python server.py --live-blender
```

*(Already cloned? Just run `git pull`!)*

> **Windows Firewall tip:** If your Pixel 8a can't reach port `8000` over Wi-Fi, allow inbound TCP 8000 on Private networks once (PowerShell as Admin):
> ```powershell
> New-NetFirewallRule -DisplayName "DOOM_SCAN WebXR" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
> ```

### 2. Try the 3D Ferret & Grapple Sandbox + Blender 5.2 Immediately

1. Open `http://localhost:8000/preview` on your PC.
2. Click **Load Sample Apt** → switch to **3D Ferret & Grapple Physics**.
3. Press **Space** (or click **Ferret Swarm x5**) to watch mini-ferrets bounce off DOOM walls, hop onto the chair, dart under the bed (`HIDING IN: under_bed`), and explore the closet.
4. Left-click above the chair seat to fire a **Grapple Hook** — then toggle **`Physics: NAIVE AABB`** vs **`Physics: COMPOUND`** to see the exact difference!
5. In Blender 5.2 (`N` sidebar → **MCP for Blender** → port **`9876`**), click **Build Blockout in Blender 5.2 (:9876)** to spawn the identical compound colliders, 2.5D sectors, and hide zones.

### 3. Speed-Run Scan on Your Pixel 8a (Chrome Android, Same Wi-Fi)

1. In Pixel 8a Chrome, enable `chrome://flags/#unsafely-treat-insecure-origin-as-secure` with `http://<YOUR_PC_LAN_IP>:8000` and tap **Relaunch**.
2. Open `http://<YOUR_PC_LAN_IP>:8000` → tap **START AR**.
3. Speed-walk every open walkable spot — neon DOOM walls carve away live in AR as you move!
4. Point up at a ceiling or doorway lintel and tap **HEADROOM** once to stamp room/lintel height. Tap **TAG ▸** only if you want to drop optional furniture (`CHAIR`, `BED`, `TABLE`, `SHELF`, `CLOSET`, `OOB`).

---

## Using With MCP (Two Ways)

### Option A — Use Your Existing `mcp-for-blender.exe` Directly

Call `execute_blender_code` with:

```python
import sys
sys.path.insert(0, r"C:\path\to\DOOM_SCAN")
from blender_scripts.doom_blockout import build_doom_blockout

# Fast OOB iceblock (LOD 0)
build_doom_blockout(lod=0, station_mode="merge_into_oob")

# Compound furniture + 2.5D sectors + wireframe colliders + hide zones (LOD 1)
build_doom_blockout(lod=1, include_colliders=True, include_hide_zones=True)

# Digital Twin+ upgrade + export GLB & physics colliders JSON (LOD 2)
build_doom_blockout(
    lod=2,
    include_ceiling=True,
    export_glb_path=r"C:\path\to\DOOM_SCAN\data\apartment.glb",
    export_colliders_json_path=r"C:\path\to\DOOM_SCAN\data\colliders.json",
)
```

### Option B — Register the Dedicated Parameterized DOOM MCP Server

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

Exposed parameterized MCP tools (9 total):
- `ping_blender` — verify Blender 5.2 `:9876` connection
- `get_scan_summary` — inspect latest scan area, OOB compression, compound colliders, sectors, hide pockets
- `solve_doom_grid` — dry-run pure-Python grid & compound collider solver
- `get_physics_colliders` — return world-space compound OBBs + hide pockets + optional 3D grapple raycast test
- `add_furniture_item` — drop parameterized compound `bed`, `chair`, `couch`, `table`, `desk`, `shelf`, or `dresser`
- `add_height_sector` — stamp a DOOM 2.5D headroom sector (`closet`, `doorway`, `alcove`, `low_ceiling`)
- `build_doom_blockout` — build/update Blender `DOOM_SCAN` collection + colliders + hide zones + `.glb` / `colliders.json`
- `load_sample_apartment` — load Drop 1 sample apartment (with compound furniture + doorway/closet sectors)
- `clear_doom_blockout` — remove only `DOOM_SCAN` without breaking the `:9876` socket

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
