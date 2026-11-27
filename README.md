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
