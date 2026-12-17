# Decision log

What I built, what I measured and what I decided, step by step.
The short story is in [APPROACH.md](APPROACH.md). Back to the [README](../README.md).

Order: **Part 1 Face** (modules 0-8) → **Part 2 Drone** (D1-D7) → **Part 3 Web app**.

---

## Part 1: Face tracker

### Module 0: setup
- Python venv on an M2 Mac, so PyTorch runs on MPS, not CUDA.
- All settings live in `config.yaml`. Versions are pinned in `requirements.txt`.

### Module 1: capture (`capture.py`)
- One script reads the webcam or a video file, so any bug can be replayed from a clip.
- FPS is measured, not assumed, so I can see what each new model costs.
- Record mode saves the clean frame (no text on it) and never overwrites a clip.
- The picture is not mirrored, so clicks and boxes use the same coordinates.

### Module 2: face detector (`proposer.py`)
- The target is a **face**, not a whole body.
- YuNet (OpenCV) finds faces. YOLO for people is kept as a backup, switched in `config.yaml`.
- Full 1080p took ~100 ms a frame. Shrinking to 640 px first: ~12 ms.
- `face_conf 0.8`: real faces scored 0.90-0.94, a phone or a hand 0.30-0.55. At 0.95 every face was lost.

### Module 3: ID tracker (`tracker.py`)
- BoxMOT's ByteTrack gives each face an ID (a Kalman filter guesses where each box goes next).
- **Finding:** when I walked out and came back, I always got a new ID.
- **Why:** the lost box keeps sliding in its last direction and ends far off-screen
  (x = 5000-8000 on a 1920 px frame), so nothing matches it when I return.
- Raising `track_buffer` from 30 to 300 changed nothing.
  **Position alone cannot re-find a person.** That is why modules 5-7 exist.
- Bug fixed: BoxMOT ignored my `track_iou` setting; it is now passed in the form ByteTrack expects.

### Module 4: click to pick (`select_target.py`)
- Click a face to make it the target (green box). Press SPACE to freeze first for an easy click.
- A miss shows "NO FACE THERE". `c` clears the target.
- The target is just an ID here, so it is lost when the person leaves.

### Module 5: face fingerprint (`embedder.py`)
- SFace (pretrained, OpenCV) turns a face into **128 numbers**. Two faces are compared with
  cosine similarity: near 1 = same person, near 0 = different.
- Measured on my clip vs a stock office clip:

| | same person (median) | different people (max) |
|---|---|---|
| SFace (trained) | 0.79 | 0.34 |
| Eigenfaces (my own simple baseline) | 0.95 | **0.94** |

- Eigenfaces mixes people up (0.94 for two different people), so a trained model is needed.
- One reference photo is fragile: my first frame scored only 0.30-0.41 against me later.
  So I keep **many** photos (module 6).

### Module 6: memory / gallery (`gallery.py`)
- Keeps up to 30 fingerprints of the target and up to 20 of **other** people ("not him").
- Only clean crops go in: sharp, big enough, not overlapping another face, not at the edge.
  One entry every 5 frames at most.
- Bad entries are thrown out if they don't look like the rest (this removed my bad first frame).
- Score = target memory − 0.5 × "not him" memory. On a two-person clip this fully separated them.
- Bug fixed: after I came back with a new ID, the memory stored ME as "other people".

### Module 7: re-find the target (`state.py`, `verifier.py`, `pipeline.py`)
- States: TRACKING → LOST → SEARCHING → CONFIRMING → TRACKING.
- While the target is gone, every face is scored. To be **RE-LOCKED** a face must score ≥ 0.50,
  beat the next face by 0.10, and win 3 of the last 5 checks.
- While tracking, a checker watches for ID swaps: RISKY when two faces overlap,
  SUSPECT when the face stops matching. On SUSPECT the target is dropped and recent memory is undone.
- On my clip: re-locked in 3 frames, returning score 0.84. Strangers in a crowd clip peaked at 0.45,
  so the line is 0.50.

### Module 8: overlay and logs (`render.py`)
- Coloured banner (green / orange / yellow / red), a score next to each face,
  one CSV row per frame, a snapshot on every LOST / RE-LOCKED / SUSPECT.
- **Finding:** LOST starts ~0.5 s too early: a turning, blurred face drops below `face_conf 0.8`.
  Fix to try later: lower `face_conf`.

### Look-alike guard (2026-12-17)
- New own clip: me and my brother; he is the target.
- Automatic run: he was re-locked when he came back, my brother was never taken.
- Live run with a **late click** (only 9 photos in memory): my brother was taken.
  Brothers score 0.40-0.55 against each other.
- Fix: **no re-lock until the memory holds 15 photos** (~2.5 s of clear face). Until then the
  screen says `MEMORY TOO SMALL - click again`.
- 9 failed, 20-30 always worked, 15 is my choice for the demo. 10-19 still needs testing on more clips.

---

## Part 2: Drone tracker

### D1: data check
- DUT Anti-UAV dataset, one class. Drones are tiny: median 31 px, half under 32 px.
- Plan: test untrained models, fine-tune, **choose on validation**, test once at the end.

### D2: label conversion (`convert_voc.py`)
- XML boxes → YOLO format. Edge boxes clamped, one empty box dropped. Raw data never changed.

### D2b: dataset check (`dataset_report.py`)
- **Leak found:** 85% of validation and 67% of test images have a near-copy in training
  (the official split cuts through videos).
- Decision: keep the official split, but also report a **clean** subset with no near-copies,
  and add outside test sets (Anti-UAV300, Halmstad) that were never trained on.

### Fine-tuning (stage 1 and 2)
- **Stage 1:** 4 models fine-tuned on DUT: YOLO nano @640, small @640, small @1280, RT-DETR.
  Chosen on validation: **YOLO small @1280** (best for tiny drones, 17 FPS on the Mac vs 10 for RT-DETR).
- **Stage 2:** the winner retrained on DUT + Anti-UAV300 + Halmstad (11,431 images), because
  stage 1 still called birds and planes drones.

### Drone results (final test, run once, 2026-12-12)

| | untrained | stage 1 (DUT only) | **stage 2 (final)** | RT-DETR (DUT only) |
|---|---|---|---|---|
| DUT test AP50 | .18 | .97 | .97 | .98 |
| DUT **clean** test AP50 | .32 | .95 | .94 | .96 |
| Anti-UAV test AP50 / recall / precision | .49 / .36 / .68 | .90 / .85 / .95 | **.95 / .90 / .98** | .86 / .85 / .86 |
| Halmstad drones found, medium / distant | .65 / .00 | .93 / .04 | **.99** / .12 | .96 / **.49** |
| Birds / planes / helicopters called "drone" (% frames) | 54 / 50 / 62 | 36 / 50 / 67 | **0 / 0 / 1.5** | 93 / 79 / 96 |
| Speed, MacBook M2 | 17 FPS | 17 FPS | 17 FPS | 10 FPS |

- Test sets were used **once** (the script refuses a second run).
- Limits: distant drones (13-22 px) only 12%; Halmstad boxes are loose.

### D6: drone tracking (`drone_live.py`)
- ByteTrack + my own rules: a search circle that grows while the drone is lost, zoom-in for tiny
  drones, a size check, and "if only one drone is visible, it's ours".
- 96.4% of frames right on unseen DUT videos (detector alone: 97.2%).

### D6.6: click window
Three bugs found by using it:
1. macOS sent fake clicks while the mouse moved → a click is now press + release.
2. Tiny drones flicker → the click is checked against the last 10 frames.
3. Clicks arrived late → the detector runs in its own thread. 14 of 14 clicks then locked at once.

### D7: replay tuning (`drone_replay.py`)
- Replay = re-run only the rules on saved boxes (fast, same result as a real run).
- `single_max_lost` 10 → 60: a drone coming back after 37 lost frames was being ignored.
  On 16 tuning clips: 93.3% → 94.1%.

### D6 review fixes (2026-12-15)
- The zoom scan with no target never locked anything (ByteTrack drops one-frame boxes) → switched off.
- Other drones now always count as rivals.

---

## Part 3: Web app (2026-12-16)

- FastAPI + plain HTML/JS (no React): the tracker is Python, the page only needs video, clicks and numbers.
- The video loop runs in one thread; the browser gets an MJPEG stream and sends clicks back.
- Safety: files only from fixed lists, uploads checked (video only, 500 MB max), and only
  `localhost` requests are accepted, so other websites can't control it.
- Pages: Drone Live (with an untrained / final model switch), Face Live, Results.
