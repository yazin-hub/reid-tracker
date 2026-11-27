# Live Re-ID Tracker

Locks onto one person, draws a green box, and re-acquires them after they leave
and re-enter the frame. Built in small modules, one at a time.

## Run

```
.venv/bin/python capture.py                          # webcam (source in config.yaml)
.venv/bin/python capture.py --source clips/x.mp4     # a video file
.venv/bin/python capture.py --record --name crossing # save a clip to clips/crossing.mp4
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
