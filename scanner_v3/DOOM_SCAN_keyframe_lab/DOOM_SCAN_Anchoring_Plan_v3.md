# DOOM_SCAN Anchoring Plan v3

Replaces v2. Device: Pixel 8a, ARCore, no dedicated depth sensor assumed.

## 1. Verdict

The v2 architecture is right: ARCore handles every frame, and slow corrections line it up with the twin. v3 fixes the parts that would have broken it:

1. Attach the twin to **ARCore anchors, one per room**, not to ARCore's world coordinates.
2. Treat phone depth as a **narrow, patchy hint**, not a 2D lidar.
3. Use **the player's own path** to tell similar places apart.
4. **Choose anchors by testing them** across scans, not by a fixed ranking.
5. **Recheck depth calibration with a better test.** Done December 23: the center-crop fix holds (see the update in section 8). The bigger problem in the first scan was ARCore moving its map mid-scan.

## 2. What changed from v2, and why

Evidence labels: **[Doc]** Google documentation, **[Paper]** published result, **[Sim]** simulation run for this plan (section 9), **[Math]** arithmetic.

| # | v2 said | Problem | v3 |
|---|---|---|---|
| 1 | One `T_twin<-arcore` for the session | [Doc] ARCore says each frame should be treated as its own world coordinate space, and coordinates shouldn't be reused outside that frame. A stored world-space `T` can break when ARCore adjusts its map. | Store the twin relative to an ARCore `Anchor` in each room. |
| 2 | Gravity test "settled" depth-RGB calibration | [Sim] For an upright phone, the 1.33x stretch is horizontal. Floors and walls stay perfectly level and plumb (0° tilt) while 90° corners are off by a median of 14°. Also, [Math] the remaining 2.6° is 18 cm over 4 m. | Test corner angles, opposite-wall distances and RGB edge overlay (section 8, step 0). The center-crop fix is still probably right. |
| 3 | A depth band "is a cheap 2D lidar", 2-5 cm | [Sim] Held upright, depth sees about 42°. From a single frame, one direction was unmeasurable in 50% of poses. A 360° lidar: 0%. | Combine several seconds of depth while the player moves and turns. |
| 4 | Upper walls are the best anchor | [Doc] Untextured surfaces usually get zero raw-depth confidence. Bare upper walls are uncluttered, but they're also where this sensor is weakest. | Walls count only where depth confidence is high. |
| 5 | Drift is "millimeters per second" | [Paper] A 2022 benchmark reported about 2 cm/s relative error for the best system tested (ARKit). | Measure it on the 8a before setting correction limits. |
| 6 | Reject anything beyond 3 sigma | After a real jump, or a wrong lock, the filter rejects every correct measurement forever. | Keep 2 or more hypotheses. Repeated, consistent rejections reopen the search. |
| 7 | ARCore replay is deterministic | [Doc] Results can differ from the recording and between playbacks. | Use logged poses for repeatable tests. Run MP4 replays several times and compare the spread. |
| 8 | Scale error of 1-2% is fine at runtime | [Math] That's 10-20 cm across 10 m, which contradicts a 2-5 cm target. | Per-room anchors hide most of it. Scale is a tracked value, not optional. |
| 9 | 80 in door height is the strongest scale prior | 80 in is the nominal slab, not the opening the depth sees. A 1 in error is 1.25%, no better than ARCore's assumed scale. | Use doors as a check. One measured wall beats every prior. |
| 10 | Signed distance field of walls | Interior walls are thin, so a point can match the wrong side. | Store distance, wall ID and facing direction. Match only the visible side. |
| 11 | Live depth means errors "never show" | Depth is 160x90 and patchy, so edges will shimmer. | Occlude with twin geometry first and use live depth for people and moved objects. |
| 12 | Pose is predicted ahead to display time | [Doc] ARCore documents the pose as belonging to the latest frame. | Draw each effect on the camera frame its pose came from. |

## 3. Runtime design

```
Every frame:  room_anchor.pose (ARCore)  x  twin_offset[room]  ->  draw effects + physics
2-5 Hz:       depth vs baked twin, accumulated over the last few seconds  ->  small nudge
Every step:   did the path cross a wall?  ->  weaken or remove that hypothesis
On demand:    one RGB frame vs the few photo anchors that should be visible  ->  strong fix
```

**States**

| State | Meaning | What the player sees |
|---|---|---|
| LOCKED | One hypothesis fits | Normal play |
| COASTING | No fresh evidence, ARCore still tracking | Normal play, larger safety margin |
| UNDECIDED | Two or more places fit | Keep playing, no corrections applied |
| LOST | ARCore reset, or nothing fits | Effects fade, "point at the poster" |

**Rules**

- A jump to a new place needs two agreeing anchors, or one anchor that also fits the recent path.
- Correct the twin offset, never the camera.
- Make corrections while the affected object is off screen or the player is moving.
- Physics runs in twin coordinates, so collisions never change during a correction.

## 4. Engine-style shortcuts

| Shortcut | Game equivalent | Why it's worth it |
|---|---|---|
| **No-clip localization** | Collision detection, run backwards | A guess that walks through a wall is wrong. No camera work needed. [Sim] After starting at one of two doors with no visual clue, the wrong door was ruled out after a median of 4.5-5.6 m of walking. |
| **Per-room origin** | Floating origin | [Math] A 1.5% scale error is 12 cm at 8 m but 1.5 cm at 1 m. |
| **Baked wall-distance table** | Lightmap | [Sim] 500 lookups took under 1 microsecond on a server CPU. The phone will be slower, but this won't be the bottleneck. |
| **Baked visibility per floor cell** | Quake PVS | Check only the anchors that should be visible from here. |
| **Portal events** | Trigger volumes | Crossing a doorway fixes which room you're in and one position axis. |
| **Hidden corrections** | Off-screen level-of-detail swaps | Players don't see the nudge. |
| **Baked sun and lamp lighting** | Lightmap with a time slider | Convincing light without live lighting analysis. |

No-clip is the first one to build. It needs only the twin and the path you already record. It tells *places* apart; it doesn't provide centimeter alignment.

## 5. Anchors, ranked by job

| Rank | Anchor | What it gives | Main weakness |
|---|---|---|---|
| 1 | **Fixed textured patches on walls**, used in groups: framed prints, posters, vents, detailed trim | Full position and direction | Glare; people redecorate |
| 2 | **Doorway crossings + walked path** | Which place you're in | Needs a few meters of walking |
| 3 | **Room corners and door jambs** with visible edges | x, y and direction | Many look alike |
| 4 | **Floor** | Height and level | Nothing about x or y |
| 5 | **Walls with confident depth** | Distance and direction, in 90° steps | Slides along the wall |
| 6 | **Windows and lamps** | Rough direction, tie-breaks | Changes with weather and time |
| Never | Movable furniture, mirrors, glass, screens, sun patches | | They move or lie |

Built-in cabinets and fixed bookcases count as walls. Their contents don't.

## 6. Finding anchors in any floor plan

The rule: **an anchor earns its place by being found again.** Object type is only the first guess.

1. **Scan three times:** daytime, night with lamps on, and once walking the route in reverse.
2. **Propose** candidates from two scans: patches, corners, jambs, windows.
3. **Audition** each one on the third scan. Rotate which scan is held out. Record:
   - how often it was found when it should have been visible
   - how much its position varied, in cm
   - how often it matched the wrong thing
4. **Reject** any candidate with a confident wrong match. False matches cost more than misses.
5. **Check for twins inside the home.** Compare each anchor with every other. Look-alikes may be used only with path evidence.
6. **Pick for coverage.** For each floor cell and heading, choose a small set that fixes x, y and direction. Aim for two independent anchors.
7. **Fix weak spots by asking.** In order: rescan this corner, confirm "are these the same doorway?", or put up a poster here.

A bare white rental may have too few natural anchors. The app should say so and ask for 1-2 posters.

**To claim it generalizes:** test at least 5 homes that weren't used to tune anything.

## 7. Natural light

**Verdict: useful for choosing and rejecting anchors, and for rendering. Not for precise position.**

The sun's direction is predictable from date, time and city-level location. The light *in the room* isn't: clouds, blinds, trees, nearby buildings and auto-exposure all change it.

It also moves. At 40° N on December 21, the edge of a floor patch lit through a window top 2 m high moves about **9 cm in 5 minutes and 1.1 m in an hour** [Math].

| Use | Worth building? |
|---|---|
| **Reject false anchors.** Predict where sun patches and shadow edges can fall, and don't place anchors on them. | **Yes, best use** |
| **Choose the right photo set.** Store day and night versions of each anchor and load the closest one. | **Yes** |
| **Light the effects.** Aim virtual shadows using the sun and window positions. | **Yes, high visual payoff** |
| **Find true north for the twin.** One clear sun patch, its time and the window geometry are enough. | Nice extra, once per home |
| **Window direction as a tie-break.** | Optional, daytime only |
| **Learn light patterns as a position signal.** | No |

## 8. Build order and gates

**Update, December 23, 2026.** In the first real scan, comparing depth between overlapping photos put the best vertical scale at 0.25, which is the center-crop fix. That settles the crop question in step 0; taped distances are still unchecked. The same scan had two sudden position jumps of about 0.7 m and 0.9 m, so its poses don't fit together. The DOOM Anchors app stores every pose relative to a nearby ARCore anchor to handle this. Steps 1 (without the MP4), 3 and 5 are now built as that app and the `keyframe_lab` tool, which stores whole scan photos (keyframes) instead of separate anchors and treats the twin as fixed. While the phone knows where it is, only keyframes reachable from that spot are compared, so look-alikes in other rooms are never considered.

On three unseen walks in a synthetic apartment, checking about 11 photos a minute gave 3 cm typical error and 21 cm in the worst 5% of moments. A fixed timer gave 5.8 cm at the same rate and needed about 28 a minute for 3.6 cm. An LSTM for deciding when to look did about as well as a simple model with no memory. None of this has been tested on real scans yet.

Targets are starting points, not published standards.

| Step | Build | Pass |
|---|---|---|
| 0 | **Calibration check** on the existing scan: corner angles, opposite walls, depth edges over RGB edges | Median corner error under 2°, taped distances within 3 cm, edges within 2 depth pixels |
| 1 | **Recorder v3:** pose at 30 Hz, raw depth + confidence, texture intrinsics per frame, separate timestamps, ARCore anchor poses, jump events, MP4 | A 5-minute walk has no gaps |
| 2 | **Twin v1:** rooms, walls, doors, heights, unknown areas, baked tables | 10 taped distances within 5 cm |
| 3 | **Blue-dot replay** with no-clip, on the PC | Correct room 100% of the time after the first 10 m; no wall crossings |
| 4 | **Fault injection:** drift, jumps, 5 s dropouts, wrong-door starts | No wrong locks in 50 trials; recovers in all |
| 5 | **Anchor audition** across the three scans | Two independent anchors for 90% of floor cells |
| 6 | **Photo matching on the 8a** (XFeat or similar) | Under 100 ms per check, no visible frame drops |
| 7 | **One effect in one room**, then the whole apartment | Under 5 cm apparent slip at 2 m after 3 minutes |

**Stop rule:** if step 7 fails in one well-lit room with a poster, drop free roaming and build the seated chair game.

## 9. Simulation notes

These are simplified tests, not results from the real scan.

**Setup:** 200 random 10 x 8 m rectangular floor plans per run, no furniture. Depth noise of 3 cm plus 2% of range, 5 m limit.

**Depth, single frame** (share of poses where one direction was effectively unmeasurable)

| View | All depth valid | Half valid |
|---|---|---|
| Phone upright, 42° | 50% | 65% |
| Phone sideways, 69° | 24% | 35% |
| 360° lidar | 0% | 0% |
| Phone upright, turned through about ±45° | 1-3% | 3-5% |

The last row assumes good depth during the turn. Real phone depth needs the phone to move as well as rotate, so expect worse.

**No-clip, two-door test** (4,000 trials per run)

| Floor plan | Map error | Median walk to rule out wrong door | Resolved in 10 m | Still undecided at 40 m |
|---|---|---|---|---|
| About 8.5 rooms | 5 cm | 4.5 m | 89% | 1.6% |
| About 8.6 rooms | 10 cm | 4.5 m | 89% | 1.3% |
| About 4.6 rooms | 5 cm | 5.6 m | 73% | 7.4% |

The correct door was never ruled out in these runs. Real homes add furniture, open plans, repeated layouts and bigger tracking faults. Open-plan homes will resolve more slowly because there are fewer walls to hit.

## 10. Sources

- ARCore world coordinates: https://developers.google.cn/ar/reference/c/group/concepts
- ARCore anchors, including the 8 m guideline: https://developers.google.com/ar/develop/anchors
- Raw depth and textureless surfaces: https://developers.google.com/ar/develop/unity-arf/depth/raw-depth
- Replay differences: https://developers.google.com/ar/develop/java/recording-and-playback/developer-guide
- Camera pose reference: https://developers.google.com/ar/reference/java/com/google/ar/core/Camera
- Tracking benchmark: https://pmc.ncbi.nlm.nih.gov/articles/PMC9785098
- XFeat: https://arxiv.org/abs/2404.19174
