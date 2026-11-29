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
```

Checks (dev tools: `pip install -r requirements-dev.txt`):

```
.venv/bin/python -m pytest test_tracker.py test_select_target.py --cov=tracker --cov=select_target --cov-report=term-missing
.venv/bin/ruff check tracker.py test_tracker.py select_target.py test_select_target.py
.venv/bin/mypy tracker.py test_tracker.py select_target.py test_select_target.py
```

Press `q` in the video window to quit.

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
