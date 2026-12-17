# Usage: all commands

Every script can also be run on its own. Back to the [README](../README.md).

## Face tracker and tools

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
