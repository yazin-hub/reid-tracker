# Live Re-ID Tracker

**Click one target in a live video, and the tracker keeps it, even when it disappears and comes back.**

[![tests](https://github.com/yazin-hub/reid-tracker/actions/workflows/tests.yml/badge.svg)](https://github.com/yazin-hub/reid-tracker/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11-blue)
![tests](https://img.shields.io/badge/tests-700%2B-brightgreen)
![platform](https://img.shields.io/badge/runs%20on-MacBook%20M2-lightgrey)
![license](https://img.shields.io/badge/license-AGPL--3.0-blue)

Two trackers built on the same idea:

| | **Drone tracker** | **Face tracker** (preview) |
|---|---|---|
| Finds | drones in the sky, seen from the ground | faces in a room or street |
| Detector | YOLO26-small @1280, **fine-tuned by me** | YuNet (OpenCV) |
| Re-finds a lost target by | **motion**: where it was going | **looks**: a 128-number face embedding (SFace) |
| Status | finished and measured | works on my own clips, incl. two people (my brother, a look-alike); crowds not yet tested |

> **How I got here:** [docs/APPROACH.md](docs/APPROACH.md) explains the approach and everything I tried
> before the current solution, including what failed.

---

## Results

**Drone detector**, final test (run once, never used for choices):

| | untrained YOLO | **final model** |
|---|---|---|
| New flights it never saw (Anti-UAV test) AP50 | 0.49 | **0.95** |
| DUT clean test AP50 (no near-copies of training images) | 0.32 | **0.94** |
| Birds / planes / helicopters called "drone" (% of frames) | 54 / 50 / 62 | **0 / 0 / 1.5** |
| Speed, MacBook M2 (PyTorch, end-to-end) | | **~17 FPS** |

**Drone tracking**, every frame checked against hand-made labels, on 10 videos never used for tuning:

- the red target box is on the right drone in **96.4%** of drone frames (10,732 of 11,132)
- **never** on a wrong object while a drone was there
- the detector alone finds the drone in 97.2%, so the tracking keeps ~99% of what the detector sees

**Face tracker**, on my own clips: re-locked after each return (match score 0.84-0.85 on the first
one-person clip); the closest stranger ever seen scored 0.449, below the 0.50 lock line. On a
two-person clip with my brother (a look-alike), the target was re-locked when he came back and the
brother was never taken while the target was away.

Full tables, per-video numbers and honest caveats: [docs/DECISION-LOG.md](docs/DECISION-LOG.md).

---

## How it works

```mermaid
flowchart LR
    V[Video / webcam] --> D[Detector<br/>YOLO or YuNet]
    D --> B[ByteTrack<br/>Kalman filter + IDs]
    B --> T{My target layer}
    T -->|drone| M[Motion guess<br/>+ growing search circle]
    T -->|face| E[Face embedding<br/>gallery + 3-of-5 vote]
    M --> O[Target box<br/>LOCKED · LOST · RE-ACQUIRED]
    E --> O
```

1. **Detect.** Every frame, a detector finds all objects of the class.
2. **Link.** ByteTrack gives each box an ID from frame to frame; a Kalman filter predicts where each one moves.
3. **Decide.** My own layer decides which ID is the target, and **takes it back when ByteTrack gives it a new ID**.
   ByteTrack alone forgets a lost object after ~1 s and only knows positions, so it cannot re-find
   something that left and came back.

| Drone: re-find by motion | Face: re-find by looks |
|---|---|
| Lock after 3 of 5 frames | Gallery of up to 30 views of the target + 20 of other people |
| While lost: guess where it went (average speed, slowing down) and search a circle that grows | While lost: compare every face to the gallery |
| Take back only a confirmed drone of similar size, never one seen next to ours | Re-lock only if score ≥ 0.50, beats the runner-up by 0.10, and wins 3 of 5 checks |
| Zoom into the circle for tiny drones; give up after ~2 s | Stop learning while two faces overlap; undo if a swap is suspected |

---

## Quick start

```bash
git clone https://github.com/yazin-hub/reid-tracker.git && cd reid-tracker
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-web.txt
```

Models (not in git):

- **Face:** put `face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx`
  from [OpenCV Zoo](https://github.com/opencv/opencv_zoo) in `models/`.
- **Drone:** download the final weights from the
  [`drone-v1.0` release](https://github.com/yazin-hub/reid-tracker/releases/tag/drone-v1.0) and set
  `track: weights:` in `drone_config.yaml` to that file.

Run the web app (local only, http://127.0.0.1:8000):

```bash
.venv/bin/python web_app.py
```

| Page | What you can do |
|---|---|
| **Drone Live** | play a clip or camera, click a drone to lock it, pause, upload a video; switch between the final and the untrained model |
| **Run report** | per-frame states and numbers of the last run |
| **Results** | the measured numbers and before/after videos of every fix |
| **Face** (preview) | click a face, watch it get LOST and RE-LOCKED |

Or run a tracker straight from the terminal:

```bash
.venv/bin/python pipeline.py --source clips/x.mp4 --click   # face: click / SPACE freeze / C clear / Q quit
.venv/bin/python drone_live.py path/to/video.mp4 --window   # drone: click to follow, SPACE pause, Q quit
```

All other commands: [docs/USAGE.md](docs/USAGE.md).

---

## Testing

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -m "not integration"   # fast tests, what GitHub CI runs on every PR
.venv/bin/python -m pytest                        # + real-video tests (need local clips and models)
.venv/bin/ruff check .
```

Built test-first: 700+ tests. Unit tests use small fake numbers; integration tests run the
full pipeline on real clips locally (clips are never put in git).

---

## Project structure

```
tracker.py, proposer.py, capture.py      shared: ByteTrack wrapper, detectors, video input
embedder.py, gallery.py, state.py,       face: embeddings, target memory, LOST/SEARCHING/RE-LOCKED
  verifier.py, pipeline.py, render.py      state machine, ID-swap checks, main loop, overlay
drone_track.py, drone_zoom.py,           drone: lock / lost / re-acquire rules, zoom, overlay,
  drone_render.py, drone_live.py           main loop
drone_eval.py, drone_track_eval.py,      measuring: detector scores, per-frame tracking score,
  drone_replay.py, dataset_report.py       fast replay of tracking settings, leakage check
drone_train.py, modal_drone.py           training and evaluation jobs on a cloud GPU (Modal, L4)
web_*.py, web/                           FastAPI web app (plain HTML/CSS/JS)
tests/                                   pytest suite
docs/                                    approach, decision log, all commands
```

---

## Limitations and next steps

- **Face:** look-alikes are close: my brother scored 0.40-0.55 against my target's memory. With a
  late click (only 9 views learned) he was taken, so a re-lock now needs at least 15 views; chosen
  on one clip, to be checked on more. Crossing in a crowd and lighting changes are not tested yet.
- **Drone:** re-finds by motion only, so a drone returning on the far side while other drones are
  visible is not taken back. Next: an appearance check, like the face tracker has.
- **Moving camera:** the guess is in screen pixels. Next: camera motion compensation.
- **Distant drones** (13-22 px) are still mostly missed by the detector (12%).
- **Speed:** ~17 FPS in PyTorch on a laptop. Next: CoreML / TensorRT export.

---

## Data and licences

| Data | Use | Licence |
|---|---|---|
| [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV) (Zhao et al., IEEE T-ITS 2022) | drone train / val / test | Apache-2.0 |
| [Anti-UAV300](https://github.com/ZhaoJ9014/Anti-UAV), colour videos | extra training + outside test | MIT (repo) |
| [Halmstad drone dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset) (Svanström et al. 2021) | training + bird/plane test | CC0 |
| Mixkit stock clips (`office.mp4`, `two_people_mixkit.mp4`, a coffee-shop clip) | face tests only, never for evaluation numbers | Mixkit License |
| `street.mp4` crowd clip | face tests only | source and licence not confirmed |
| My own recordings | face evaluation | mine |

Datasets, clips and weights are **not** in this repository.

Models: YOLO26 and RT-DETR via [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0),
ByteTrack via [BoxMOT](https://github.com/mikel-brostrom/boxmot), YuNet and SFace from
[OpenCV Zoo](https://github.com/opencv/opencv_zoo).

---

## License

[AGPL-3.0](LICENSE). The drone detector is built with Ultralytics YOLO, which is AGPL-3.0, so this
project uses the same licence.
