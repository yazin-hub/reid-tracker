# Live Re-ID Tracker

Locks onto one person, draws a green box, and re-acquires them after they leave
and re-enter the frame. Built in small modules, one at a time.

## Run

```
.venv/bin/python capture.py                          # webcam (source in config.yaml)
.venv/bin/python capture.py --source clips/x.mp4     # a video file
.venv/bin/python capture.py --record --name crossing # save a clip to clips/crossing.mp4
```

```
.venv/bin/python proposer.py                         # draw detector boxes live (see `proposer:` in config.yaml)
.venv/bin/python tracker.py                          # boxes with persistent IDs (webcam, or --source clips/x.mp4)
.venv/bin/python select_target.py                    # click a face to make it the green target (SPACE = freeze first, C = clear)
.venv/bin/python embedder.py --same clips/leave_return.mp4 --other clips/office.mp4   # SFace same/different scores
.venv/bin/python embedder.py --show clips/leave_return.mp4                            # live score vs the first face
.venv/bin/python baseline_eigenfaces.py --train clips/two_people_mixkit.mp4 --same clips/leave_return.mp4 --other clips/office.mp4
.venv/bin/python gallery.py --source clips/leave_return.mp4                           # watch the target gallery grow
.venv/bin/python gallery.py --source clips/leave_return.mp4 --no-window --accept-all  # experiment: store every frame
.venv/bin/python pipeline.py --source clips/leave_return.mp4 --no-window              # modules 1-7: events LOST / RE-LOCKED
.venv/bin/python pipeline.py --source clips/x.mp4 --click                             # click / SPACE freeze / C clear / Q quit
.venv/bin/python pipeline.py --source clips/x.mp4 --click --every 2 --min-face-px 40  # 60 fps clip with small faces
.venv/bin/python pipeline.py --source clips/leave_return.mp4 --log runs/lr.csv --snapshots runs/lr  # module 8: CSV + event pictures
```

Web app (drone part; `pip install -r requirements-web.txt`), only on this computer:

```
.venv/bin/python web_app.py                          # then open http://127.0.0.1:8000
```

Pages: Home, Drone Live (stream, click to lock, pause, drag-and-drop upload), Run report,
Results. Test clips, uploads and the results file (`web-results.json`) live outside the repo.

Checks (dev tools: `pip install -r requirements-dev.txt`):

```
.venv/bin/python -m pytest                           # all tests, incl. real-clip tests (~2 min, need clips + models)
.venv/bin/python -m pytest -m "not integration"      # fast tests only (what GitHub CI runs)
.venv/bin/ruff check .
.venv/bin/mypy tracker.py tests/test_tracker.py select_target.py tests/test_select_target.py embedder.py tests/test_embedder.py baseline_eigenfaces.py tests/test_baseline_eigenfaces.py gallery.py tests/test_gallery.py state.py verifier.py pipeline.py tests/test_state.py tests/test_verifier.py tests/test_pipeline.py tests/test_pipeline_real.py render.py tests/test_render.py
```

Press `q` in the video window to quit.

## Drone extra (DUT Anti-UAV)

Fine-tune a detector for drones in the sky seen from the ground, then reuse the tracker.
Data: [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV) (Apache-2.0; Zhao et al.,
"Vision-based Anti-UAV Detection and Tracking", IEEE T-ITS 2022), kept outside git in
`~/Desktop/omokai/drone/data/dut-dataset/{train,val,test}/{img,xml}` (5200 / 2600 / 2200 images).

```
.venv/bin/python convert_voc.py      # D2: VOC XML -> YOLO labels in ~/Desktop/omokai/drone/data/dut-yolo (+ data.yaml)
.venv/bin/python dataset_report.py   # D2b: whole-dataset report -> ~/Desktop/omokai/drone/experiments/dut-report
.venv/bin/python -m pytest tests/test_convert_voc.py tests/test_dataset_report.py
```

- **D1 (data check):** one class `UAV`; drones are tiny (median 31 px on mostly 1920x1080,
  52% under 32 px in train/val); the **test split has bigger drones** (median 41 px, 38% under
  32 px), so small-drone recall is reported separately. Plan: untrained YOLO nano / small /
  RT-DETR on test (any box on the drone counts), fine-tune on train, choose on val, report
  test once; 640 vs 1280 input; GPU on Modal.
- **D2 (convert_voc.py):** XML pixel corners -> YOLO `class xc yc w h` as fractions, so the
  labels stay right at any input size. Boxes 1 px past the edge are clamped (train 16, val 7,
  test 9), one zero-size box is dropped (val/00991), images without a drone get an empty
  label file. Raw data is never changed: images are hard links (0 extra disk), labels ~50 MB.
  Checks: 10 tests (hand-calculated lines from real files, clamping, empty, unknown class,
  hard links, raw data untouched, re-run safe), ruff + mypy clean; boxes drawn back from the
  YOLO files land on the drones (incl. 5 drones in one image and a drone in front of trees).
  Found: label noise (train/00155: a drone cut off at the top edge is not labelled), so false
  alarms are checked by eye before counting them.
- **D2b (dataset_report.py):** code looks at all 10,000 images, eyes check what it flags.
  dHash fingerprints (64 bits: 9x8 grey, "brighter than the right neighbour?") find each
  val/test image's closest train image. **Leakage: 85% of val and 67% of test have a
  near-identical train frame (<= 5 of 64 bits), and 64% of test match a val frame**: the
  official split cuts through videos (seven consecutive test frames matched train frames of
  the same scene). Checked by eye: <= 5 bits = same scene; around 6 bits plain-sky pictures
  start to fool the fingerprint. Decision: keep the official split (comparable with papers)
  and ALSO report a **clean** subset (> 10 bits from every train image: val 296, test 539),
  choose models on val + clean val, and add an external test (Anti-UAV300 RGB videos, split
  by video, never trained on). Also: drones sit mostly in the frame centre (camera followed
  them; YOLO's mosaic augmentation helps), brightness is similar in all splits, 7 boxes
  thinner than 1:5. Checks: 7 tests (fingerprint stable / brightness-proof / mirror is far,
  nearest match, counting, box table maths, odd shapes); runs in ~30 s on the Mac.

### Drone results (final test, run once, 2026-12-12)

| | untrained | stage 1 (DUT only) | **stage 2 (final)** | RT-DETR (DUT only) |
|---|---|---|---|---|
| DUT test AP50 | .18 | .97 | .97 | .98 |
| DUT **clean** test AP50 (no train twins) | .32 | .95 | .94 | .96 |
| Anti-UAV test AP50 / recall / precision | .49 / .36 / .68 | .90 / .85 / .95 | **.95 / .90 / .98** | .86 / .85 / .86 |
| Halmstad drones found, medium / distant (IoU 0.1) | .65 / .00 | .93 / .04 | **.99** / .12 | .96 / **.49** |
| Birds / planes / helicopters called "drone" (% frames) | 54 / 50 / 62 | 36 / 50 / 67 | **0 / 0 / 1.5** | 93 / 79 / 96 |
| Speed, MacBook M2 (PyTorch, end-to-end) | 17 FPS | 17 FPS | 17 FPS | 10 FPS |

All rows: YOLO26 small @1280 except RT-DETR-L @640. Ruler (`drone_eval.py`): class-agnostic,
IoU 0.5, conf 0.25, small = under 32 px. **Stage 1** = 4 candidates (nano/small @640, small @1280,
RT-DETR) fine-tuned on DUT train, chosen on validation only (small @1280: best tiny-drone recall
and Anti-UAV AP, still live on a laptop). **Stage 2** = the winner retrained fresh from COCO on
DUT + Anti-UAV300 RGB train + Halmstad train (11,431 images), same 60 epochs, no validation.
Test sets touched once (`modal_drone.py::final_test --confirm once`, refuses a second run).

Honest limits: distant drones (13-22 px) only 12%; Halmstad labels are loose (~4x the drone's
area), stage 2 learned that box style (-1 pt on DUT clean); Halmstad test shares recording sites
with its train part; DUT test has train twins (use the clean row).

Extra data: [Anti-UAV300](https://github.com/ZhaoJ9014/Anti-UAV) (MIT repo, colour videos only,
official split), [Halmstad drone dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset)
(CC0, Svanstrom et al. 2021; split by video, last 20% of every class x distance group = test,
frame lists in `recipes/`). Some Halmstad airplane/helicopter clips come from a YouTube channel.

Code map: `convert_voc.py` / `convert_antiuav.py` / `convert_halmstad.py` (labels -> YOLO),
`dataset_report.py` + `make_clean_lists.py` (leakage, clean lists), `drone_eval.py` (scoring),
`drone_baseline.py`, `drone_train.py`, `drone_leakage.py`, `drone_halmstad_eval.py`,
`drone_final.py`, `drone_viz.py`, `drone_config.yaml`; `modal_drone.py` = all GPU jobs on
Modal (L4). Data, weights and results stay outside git in `~/Desktop/omokai/drone/`.
Known follow-up: `modal_drone.py` is ~1,300 lines (over the 800-line rule): split into
data / train / eval job files.

## Decision log

- **Module 0 (setup):** Python venv, Apple Silicon so PyTorch uses MPS instead of CUDA.
  All settings live in `config.yaml`; dependencies pinned in `requirements.txt`.
- **Module 1 (capture.py):** one script handles webcam and video files, so any failure
  can be replayed from a recorded clip. FPS is measured and smoothed (not set), so the
  slowdown from later models is visible. Record mode saves the raw frame before the FPS
  text is drawn, so clips stay clean. Clip names are validated and never overwrite an
  existing clip. The display is not mirrored: the tracker and later mouse clicks must
  use the same raw frame coordinates.
- **Module 2 (proposer.py):** the target is a **face** (the interview demo box), not a
  body. The detector sits behind a swappable `detect(frame)` interface with two
  implementations chosen by `proposer:` in config.yaml: OpenCV YuNet for faces
  (default) and Ultralytics YOLO for people (kept as a fallback, e.g. when the face is
  hidden). Measured: at full 1080p YuNet took ~100 ms/frame (5-6 FPS live), so frames
  are shrunk to 640 px wide before detecting and boxes scaled back (~12 ms; ~15-23 FPS
  live, with window drawing the largest remaining cost). `face_conf` set to 0.8: real
  faces score ~0.90-0.94 on this camera, while a phone's camera lenses and a hand scored
  ~0.30-0.55; 0.95 hid every face. One room and one phone only, so recheck in dim light.
  Licences: Ultralytics is AGPL-3.0; InsightFace weights (SCRFD/ArcFace) are
  research-only and would be fine for this non-commercial project if added later.
- **Module 3 (tracker.py):** BoxMOT's ByteTrack behind an `update(detections, frame)`
  interface (a Kalman filter predicts each box, matching is by box overlap, no face
  appearance yet). Settings in config.yaml: `track_buffer: 30` frames, `track_iou: 0.1`.
  Measured on my own `leave_return` clip: IDs are stable while a face is visible, but
  every return after an exit got a new ID. Cause, printed from BoxMOT's internals: a lost
  track's predicted box keeps sliding along its last speed and ended off-screen (x of
  5000-8000 on a 1920-wide frame), so a face back at IoU 0.55-0.77 with its last seen box
  still matched nothing. Raising `track_buffer` to 300 changed nothing for that reason.
  Position alone cannot re-find someone, which is the case for the embedder (module 5) and
  the verifier (module 7). A new track is only reported on its second consecutive frame,
  and a track seen in just one frame is dropped on a single missed detection, so ID numbers
  skip (e.g. 1 then 3). Bug found by review and fixed: BoxMOT ignored my `track_iou` option
  (tested: 0.05, 0.3 and 0.9 behaved identically); it now maps to ByteTrack's real
  `match_thresh = 1 - track_iou`. Checks: 18 pytest tests pass, ruff clean, mypy clean for
  these two files, coverage 60% for tracker.py. The uncovered part is the live loop, the
  command-line setup and the `__main__` block, tested by hand on the webcam and clips.
  **Not yet tested: two people crossing (ID swap); needs an own clip with a second person.**
  Test-only exception to "own clips": `clips/two_people_mixkit.mp4`, a free Mixkit stock
  clip (Mixkit License, not checked beyond the download page) of two seated people. Both kept
  IDs 0 and 1 for all 280 frames. It is not used for any evaluation numbers and is not in git.
- **Module 4 (select_target.py):** the target is chosen by clicking a face. A mouse callback
  only stores the click; the main loop then runs `pick_track(tracks, x, y)`, which returns the
  ID of the box containing the point (closest box center wins if boxes overlap, `None` if no
  box contains it). Two ways to click: directly on the playing video (judged against the next
  frame's boxes) or `space` to freeze first (click and boxes are the same pixels, safer for a
  fast-moving face). A miss shows "NO FACE THERE" in the window, not only in the terminal. The
  chosen box is green; others keep their ID colors. `c` clears the target. The target is only
  a track ID: when the person leaves and returns, the new ID loses the green box. Fixing that
  is what the embedder, gallery and verifier (modules 5-7) are for. File is named
  `select_target.py` because `select.py` would shadow Python's built-in `select` module.
  Checks: 7 pytest tests for the pure logic, ruff clean, mypy clean for the new files.
  Tested by hand in the window on a two-person stock clip: live click, freeze click, miss
  banner and `c` all worked. **Not tested: a fast-moving face (live click may miss), and
  the leave-and-return case on `leave_return.mp4`.**
  Test-only clip: a Mixkit stock clip of two friends in a coffee shop
  (`~/Downloads/mixkit-two-friends-looking-at-the-cell-phone-in-a-coffee-43266-hd-ready.mp4`),
  not in git, license not checked beyond the download page, not used for any evaluation numbers.
- **Module 5 (embedder.py):** a face becomes 128 numbers (an embedding) with OpenCV's
  pretrained **SFace** (`face_recognition_sface_2021dec.onnx`, 38,696,353 bytes; I did not
  train it). `Detection` gained an optional `landmarks` field: YuNet's 5 points (eyes, nose,
  mouth corners), scaled back to the full frame like the box, so SFace can align each face to
  112x112 first. YOLO boxes have no landmarks, so the embedder needs `proposer: face`.
  Embeddings are scaled to length 1 and compared with cosine similarity (1 = same direction).
  Measured on every 15th frame: my own `leave_return` clip (26 faces of me) against
  `clips/office.mp4` (64 faces of other people):

  | | pairs | min | p5 | median | p95 | max |
  |---|---|---|---|---|---|---|
  | SFace, same person | 325 | 0.30 | 0.36 | 0.79 | 0.90 | 0.95 |
  | SFace, different people | 1664 | -0.32 | -0.01 | 0.13 | 0.23 | 0.34 |
  | Eigenfaces, same person | 325 | 0.38 | 0.76 | 0.95 | 1.00 | 1.00 |
  | Eigenfaces, different people | 1664 | -0.75 | -0.43 | 0.08 | 0.60 | 0.94 |

  **Eigenfaces** (`baseline_eigenfaces.py`) is a from-scratch baseline in NumPy (PCA, 20
  patterns on 32x32 grey faces), trained on a separate clip (`two_people_mixkit.mp4`, 94 faces
  of 2 people, never used for scoring). It is unsupervised, so it learns light and pose as much
  as identity: different people reached 0.94. That is the evidence for using a trained
  embedder. **First-frame finding:** scoring against the first face seen gave only 0.30-0.41
  for me; a reference from 1.0 s later gave 0.89-0.90 while visible and 0.72-0.85 after I left
  and returned. One reference frame is fragile, so the gallery (module 6) must keep several
  good crops and check new ones against them; a detector-confidence rule alone would not have
  caught that first frame (0.88). Limits: same-person pairs come from one clip, one camera and
  one light (optimistic); different people come from one stock clip; the worst same pair (0.30)
  is below the best different pair (0.34). SFace's documented line 0.363 only colours the
  `--show` window; the real threshold is calibrated in module 7 from
  `calibration/scores_sface.json` (not in git). Checks: 16 new pytest tests (10 embedder,
  6 Eigenfaces, maths on fake data only), ruff clean, mypy clean for the new files.
  Test-only clip: `clips/office.mp4`, a free Mixkit stock clip of people in an office (Mixkit
  License, not checked beyond the download page), not in git, used only for these test numbers,
  not for the module 10 evaluation.
- **Module 6 (gallery.py):** a memory of the target: up to 30 SFace embeddings, each with its
  frame number (no images, RAM only), plus a negative gallery (max 20) of other people. The
  Gallery is immutable; every change returns a new one. Clean-crop rules (`clean_reason` names
  the rule broken): conf >= 0.85, IoU with every other face < 0.1, height >= 80 px, height/width
  1.0-1.6, not at the frame edge, has landmarks. Sizes were measured first on `leave_return.mp4`
  (faces 323-464 px, h/w 1.14-1.36, never at the edge). At most one entry every 5 frames.
  **First-frame fix:** the bad first frame passed every clean rule (conf 0.88, normal size), so
  the fix compares entries with each other: when 3 are stored, any entry averaging < 0.4 against
  the others is dropped; after that a new entry must score >= 0.4 (mean of its best 3 matches).
  Result: frame 0 was dropped, and after returning I scored 0.76-0.89 against the gallery vs
  0.30-0.41 against the first face. `purge_since(frame)` is ready for module 7's rollback.
  Bug found in my own demo and fixed: after a return the tracker gives a new ID, so the demo
  stored ME as 20 "other people" negatives; negatives are now stored only while the target is
  visible in the same frame (re-run: 0). Experiment (score vs gallery after returning): every
  frame with no rules avg 0.81 / min 0.60; every 5: 0.81 / 0.50; every 15: 0.79 / 0.45; every 30:
  0.77 / 0.44. On a clean one-person clip storage barely matters and store-everything was not
  worse, because nothing polluted it; the rules must be re-tested on a two-person crossing clip.
  The gallery stops growing after the first exit (new track ID); re-linking is module 7.
  Checks: 15 new pytest tests (fake 3-number vectors), 60 collected in total, ruff and mypy clean
  for the new files, coverage 55% for gallery.py (the demo loop is tested by hand). **Not tested:
  a stranger kept out, the overlap rule and negatives on real faces, the video window, a long
  clip that fills the gallery to 30.** Rejected: IndoorCrowd dataset (faces blurred, and its
  license forbids re-identification).
  Quick test on the stock clip `clips/office.mp4` (2 people, test-only): the gallery filled to 30
  and dropped the oldest; rules fired (low conf 15, at edge 13, odd shape 2). Scoring every face
  every 15th frame: target vs gallery median 0.88 (min 0.11), other person median 0.18 (max 0.29),
  so the gallery alone overlaps at the extremes; gallery minus negatives gave target >= +0.03 and
  other <= -0.44, fully separated. Optimistic: the negatives came from the same person seconds
  earlier. The overlap rule never fired (they never crossed). `--click` picks the target with the
  module 4 click code (C clears); tested by hand: click A, clear, click B (A scored 0.20 against
  B's gallery), click A again (0.94-0.97). A new click always starts an empty gallery; keeping the
  old gallery when the same person is re-clicked is future work, not needed for the demo.
  Planned after module 10: a simple Streamlit/Gradio page (pick clip or webcam, settings, results).
- **D6.6 drone live window (drone_window.py, `drone_live.py --window`):** click a drone to follow
  it, space = pause, q = quit; a camera number instead of a file = live feed. Three bugs found by
  using it and fixed with evidence: (1) macOS OpenCV repeats "button down" while the mouse moves,
  so drones locked with no click -> a click = press + release within 10 px; (2) small drones
  vanish for a frame or get a new ByteTrack number, so clicks missed -> the click is judged on the
  picture the user SAW, kept up to 10 frames, nearest drone wins, any detected box counts (the
  click is the confirmation), margin 20 -> 40 px; (3) clicks arrived seconds late while playing:
  measured max 1 mouse event per frame (OpenCV handles ~1 event per waitKey call) -> the detector
  runs in a worker thread and the window loops on the main thread (LiveLink = lock-protected
  mailbox); after: 787 events handled (was 168), 14 of 14 clicks locked on the next frame, same
  FPS. Runs without a window are unchanged, so all D6 accuracy numbers stand. Tested on
  multi-drones.mp4 (small drones) and a watermarked Getty preview of 5 hexacopters (private
  test only, never published).
- **D7 replay tuning (drone_replay.py), single_max_lost 10 -> 60:** "62-70%" on DUT video09/07 was
  counted over ALL frames; per drone frame they were 99.9% / 94.9%. video09's "wrong" frames = the
  drone half out at the top edge, labelled "no drone" (labelling rule, not tracking). video07 missed
  93 frames because a drone returning at a new spot after 37 lost frames was ignored until the
  60-frame give-up. Replay (re-run only the rules on saved boxes; identical to real runs on
  4980/4980 frames) compared settings on 16 tuning clips (Anti-UAV val + odd DUT): give-up 30 hurt
  the bird clip; single_max_lost 30 = +0.4 pt, never worse; 60 = 93.3% -> 94.1%, 139 fewer missed,
  +8 bad frames on one night clip, bird unchanged. Chosen: 60. Tested once on 10 unseen even DUT
  clips: 96.4% -> 96.4% (no change, the case never occurs there). Real run on video07 = replay
  prediction (97.1%). Limit: a different drone entering alone while ours is lost is taken as ours
  (no appearance check; next step = drone re-ID embedding, like the face part).
- **D6 review findings F + D (2026-12-15):** (F) the no-target 2x2 zoom scan looked every 5th
  frame, but ByteTrack drops a new box not seen again on the next frame, so a drone only the scan
  found could never be locked (test through the real ByteTrack: every frame -> lock at frame 4;
  every 2nd or 5th -> never). 12 clips scan ON vs OFF: identical correct/wrong on every clip, OFF
  faster only where there is long no-target time (17.8 -> 18.6 FPS). Switched off
  (`zoom_scan: false`); the lost-target zoom and the magnifier are unchanged. (D) other confirmed
  drones on the lock and re-acquire frames are now rivals too (they were only recorded on the
  frames in between); unconfirmed boxes still never count (ByteTrack can give our own drone a 2nd
  ID). Replay on 17 saved runs: 0 frames changed, a guard for a rare case. The bird returning with
  a new, unconfirmed ID stays a known limitation.
- **Web app (2026-12-16):** one FastAPI app with plain HTML/CSS/JS pages (no React, no build
  step), because the tracker is Python and the page only needs a live picture, clicks and a few
  numbers. The video loop runs in one worker thread and talks to the browser through the same
  lock-protected mailbox as the OpenCV window (MJPEG stream out, clicks in as 0..1 fractions, so
  a click lands on the same spot at any page size). Files are reached only by names from fixed
  lists, never by paths. Uploads: video types only, 500 MB cap, OpenCV must read a picture,
  each upload has its own temp file and is placed with `os.link` so nothing is overwritten.
  A code review found that any website open in the same browser could send Stop/upload to
  127.0.0.1 and DNS rebinding could read the webcam stream: the app now accepts only the
  127.0.0.1/localhost host name and refuses state-changing requests from other origins.
  Results shown on the page are read from a file outside git, never typed into the HTML.
- **Module 7 (state.py, verifier.py, pipeline.py):** re-link after leaving, and ID-switch checks.
  `state.py` is a state machine (IDLE → TRACKING → LOST → SEARCHING → CONFIRMING → TRACKING).
  While the target's ID is gone, every face is scored: gallery similarity − 0.5 × similarity to
  the negative gallery. A face gets a vote only if it scores ≥ `lock_sim` and beats the runner-up
  by 0.10; the same track ID must win 3 of the last 5 checks to be RE-LOCKED. Search starts as
  soon as the ID disappears, not after `track_buffer`, because ByteTrack gives a new ID even
  within 30 frames when a face comes back at a different spot. If the old ID comes back on its
  own it is RECOVERED (no face check). `verifier.py` (ported from `reference/`, made immutable)
  checks the target while tracking: RISKY while it overlaps another face (no judging, no
  storing: the crop holds two faces), a forced check right after the overlap ends (rival
  matching better by 0.05 → SUSPECT), and otherwise SUSPECT after 3 low checks in a row. Fix
  over the reference: the forced check waits for a readable face instead of being dropped. On
  SUSPECT the ID is dropped and `gallery.purge_since` now removes target entries **and
  negatives** stored since the crossing (after an unnoticed swap the real target may have been
  stored as a negative). The gallery only grows while TRACKING with verdict OK.
  Thresholds (temporary until own crossing/lookalike clips): calibration said strangers ≤ 0.336.
  Own `leave_return`: RE-LOCKED twice (new IDs), returning score 0.84-0.85, 3 frames to re-lock.
  Stranger checks with my gallery: `office.mp4` max 0.333. A crowd clip with 40-60 px faces
  pushed the best stranger to 0.449 (0.322 after the negative penalty; target never below 0.759),
  so `lock_sim` = **0.50** (first re-lock 2 frames later than at 0.45). `drift_thresh` 0.40 is lower
  on purpose (harder to become the target than to stay it).
  Crowd clip findings: 31 faces/frame, median 37 px, only 7 of 22,042 faces ≥ 80 px, so the
  gallery stayed empty: the overlay now says UNVERIFIED instead of OK. SFace on 30 faces costs
  ~470 ms, so the timeline only scores the target; `--every N` skips frames; the window fits the
  screen; clicks within 30 px of a small face count; SPACE freeze (module 4) is wired in.
  Checks: 95 tests: fake-number unit tests (state 18, verifier 9, pipeline 6, +1 gallery purge;
  state and verifier 100% covered) and 5 **real** tests (`tests/test_pipeline_real.py`: full pipeline on
  real clips, marked `integration`, skipped on CI because face clips and models are never put
  in git; run locally before merging). pipeline.py 73% (window/keys hand-tested).
  **Not tested: two people crossing on real video (RISKY → SUSPECT → re-lock), two_people
  return demo, lookalike, lighting change, threshold sweep, live webcam with `pipeline.py`.**
  Test-only stock clip: `clips/street.mp4` (vertical 1080×1920, 60 fps crowd), source and
  licence not confirmed (file name suggests Pexels), not in git, not used for evaluation numbers.
- **Module 8 (render.py, 2026-12-06):** debug overlay, per-frame CSV log, event snapshots.
  Coloured banner (green TRACKING, orange LOST/SEARCHING, yellow CONFIRMING or RISKY, red
  SUSPECT, grey IDLE; the verdict beats the state so a swap is never missed), a gallery score
  next to each face (all faces when ≤ 4, else only the target, because SFace costs ~15 ms a face),
  `--log` writes one row per frame (mode, verdict, target score, best other face, gallery,
  negatives, event), `--snapshots` saves a full-size picture on LOST / RE-LOCKED / SUSPECT.
  One `FrameRecord` per frame feeds window, CSV and pictures, so they can never disagree.
  Pure functions: `draw_overlay` returns a new image. What it showed on leave_return: the
  re-lock votes frame by frame (0.475, 0.462 below the line, then 0.566 / 0.677 / 0.667 → lock),
  and that LOST starts ~0.5 s **before** the person leaves (face blurred and turned while walking
  out, YuNet < `face_conf` 0.8; module 7 did the same at frame 127, its white status text hid it).
  Possible fixes (later, measured): `face_conf` ~0.5 so ByteTrack's weak-box pass bridges the
  gap, draw ByteTrack's predicted box dashed, body embedder (OSNet). No grace period: it would
  only hide the truth. Checks: 9 render tests (black test image), 2 real tests (one CSV row per
  frame, one snapshot per event), 106 tests total, ruff and mypy clean for the new files.
  **Not tested: the red SUSPECT banner on real video (needs the crossing clip). pipeline.py is
  436 lines: split it later.**
