# Keyframe lab

Question: **which photos from my scan should be stored to locate the phone, and how rarely can it look?**

- **DOOM Anchors** (phone) records a 2.5D map with photos, depth and position in sync, then shows the scanned twin over the live camera.
- **keyframe_lab** (PC) chooses the photos worth storing, learns when a new photo is worth checking, and tests both on a walk it has never seen.

Everything in the twin is treated as fixed.

## 1. Install

1. Copy these files over your repo. If you added the earlier version, delete `anchor_lab/`, `ANCHOR_LAB.md` and `tests/test_anchor_lab.py`.
2. Open `android_capture` in Android Studio and press Run. Open the **DOOM Anchors** icon. The original app is unchanged.
3. On the PC: `pip install numpy opencv-python`
4. Start the receiver with `python -m viewer.server`, then type the address it prints into the app.

## 2. Record four scans of the same rooms

Tap the grey button to set the label before you press Record.

| # | Label | How | Used for |
|---|---|---|---|
| 1 | Day | Slow, about 3 minutes, cover everything | The map |
| 2 | Night | Same route, lamps on | Learning |
| 3 | Reverse | Same route backwards | Learning |
| 4 | Test | Wander like you're playing | Testing only |

While recording:

- Walk slowly with the phone at chest height. This marks the floor as walkable.
- Every couple of steps, turn around slowly while shifting your feet. The ring on the map fills in: outer is level, middle is down, inner is up.
- Hold the orange button while you peer over tables, beds and counters.
- Watch *breaks* in the status line. More than one or two means the phone lost its place: scan again with more light and slower turns.

Tap **Export**. The twin then appears over the camera picture, and **Twin** shows or hides it. It stays until you close the app or start a new recording.

## 3. Run it

```
python -m keyframe_lab captures/DAY.zip captures/NIGHT.zip captures/REVERSE.zip captures/TEST.zip
```

The order matters: map first, test last. Allow 5 to 10 minutes. Then open `captures/keyframe_report/report.html`.

## 4. Read it

- **How few photos are enough:** each line is a way of deciding when to look. Lower and further left is better.
- **Stored keyframes:** the photos worth keeping, on your map. The white line is where the phone believed it was, red where it was over 20 cm off.
- **Does memory help:** compares the LSTM with a simple model that has none.

Ready for a live version when *Smart timing* reaches 5 cm at 15 photos a minute or fewer, with 0 seconds over 50 cm off.

## How it works

1. **ARCore** gives the position every frame. It drifts slowly.
2. **The twin** says which stored photos were taken near here, facing this way, with no wall in between. Only the best two are compared, so a look-alike in another room is never considered.
3. **The look model** guesses the chance that a photo taken now would work. It uses movement and what the twin expects to be in view, and never sees the photo.
4. It looks when *chance of success x likely drift* is high enough.
5. The whole home is searched only at startup, after ARCore jumps, or after many expected views in a row fail to match.

## Limits

- The phone does not use the keyframes live yet. `keyframes.npz` and `look_simple.npz` are what that version would load.
- The live twin works in the same session as the scan. Reopening the app needs the live keyframe version.
- Errors measure agreement between scans, not accuracy against a tape measure.

Test: `python -m unittest tests.test_keyframe_lab` (synthetic apartment, needs gcc, takes several minutes).
