"""modal_track_clips.py - pick HARD tracking clips from Anti-UAV VAL on Modal (CPU only, no GPU).

WHY ON MODAL
    The Anti-UAV videos exist only as one 6 GB zip on the Volume; the Mac has ~3.4 GB free.
    So the zip is read on Modal and only the chosen clips (~10-60 MB each) come to the Mac.

WHAT IT DOES
    For every VAL clip: read its labels (visible.json) and the video's brightness (10 sampled
    frames), compute clip_pick.ClipStats, pick 2 clips per category (night, camera_jump,
    tiny, leaves_returns), copy those clips' visible.mp4 + visible.json to the Volume at
    /data/track-clips/val/<clip>/, and save all stats to /data/track-clips/val_stats.json.
    VAL only: the TEST split was already used once for the final detector test.

TINY DRONES (halmstad): Anti-UAV has no drone under ~39 px, so the smallest drones come from
    Halmstad DISTANT drone videos. Only TRAIN videos (Halmstad has no val; its test was used once
    for the final detector test). Caveat: the detector trained on 1 frame per second of them.

USAGE
    .venv/bin/modal run modal_track_clips.py            (prints the call id, waits ~5-10 min)
    .venv/bin/modal run modal_track_clips.py::halmstad  (tiny drones, ~2-5 min)
    .venv/bin/modal run modal_track_clips.py::dut_tracking  (download + LOOK only, ~5 min)

DUT TRACKING SET: 20 labelled videos, never used for training (we trained on the DUT DETECTION
    images) -> a fresh, fair check for the tracking fixes.
    .venv/bin/modal volume get dut /track-clips ~/Desktop/omokai/drone/data/

WHAT TO CHECK IF IT BREAKS
    - Timeout (30 min hard stop, so a stuck job cannot run up a bill): rerun; nothing is
      half-copied because the Volume is committed only at the end.
    - "no clips": the zip layout changed; zip names must look like val/<clip>/visible.mp4.
"""

from __future__ import annotations

from pathlib import Path

import modal

VOLUME_ROOT = "/data"
ANTIUAV_ZIP = Path(VOLUME_ROOT) / "raw" / "Anti-UAV-RGBT.zip"
OUT = Path(VOLUME_ROOT) / "track-clips"
SPLIT = "val"
PER_CATEGORY = 2
BRIGHTNESS_SAMPLES = 10
TIMEOUT_S = 30 * 60

app = modal.App("drone-track-clips")
volume = modal.Volume.from_name("dut")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("opencv-python-headless==4.10.0.84", "numpy<2.3")
    .add_local_python_source("clip_pick")
)


def _brightness(video: Path) -> float:
    """Mean grey value (0-255) of evenly spaced frames."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    values = []
    for index in np.linspace(0, max(total - 1, 0), BRIGHTNESS_SAMPLES).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            values.append(float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()))
    cap.release()
    return float(np.mean(values)) if values else 255.0


@app.function(image=image, volumes={VOLUME_ROOT: volume}, cpu=4, memory=4096, timeout=TIMEOUT_S)
def pick_clips_remote() -> dict:
    import json
    import shutil
    import zipfile
    from dataclasses import asdict

    import clip_pick

    tmp = Path("/tmp/clips")
    stats = []
    with zipfile.ZipFile(ANTIUAV_ZIP) as zf:
        clips = sorted({n.split("/")[1] for n in zf.namelist()
                        if n.startswith(f"{SPLIT}/") and n.endswith("/visible.json")})
        if not clips:
            raise RuntimeError(f"no clips: expected {SPLIT}/<clip>/visible.json in the zip")
        for clip in clips:
            label = json.loads(zf.read(f"{SPLIT}/{clip}/visible.json"))
            video = Path(zf.extract(f"{SPLIT}/{clip}/visible.mp4", tmp))
            stats.append(clip_pick.clip_stats(clip, label, _brightness(video)))
            video.unlink()  # keep the container disk small
        picked = clip_pick.pick(stats, PER_CATEGORY)
        for clip in {c for names in picked.values() for c in names}:
            target = OUT / SPLIT / clip
            target.mkdir(parents=True, exist_ok=True)
            for kind in ("visible.mp4", "visible.json"):
                with zf.open(f"{SPLIT}/{clip}/{kind}") as src, open(target / kind, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    summary = {"split": SPLIT, "clips_scanned": len(stats), "picked": picked,
               "stats": [asdict(s) for s in stats]}
    (OUT / f"{SPLIT}_stats.json").write_text(json.dumps(summary, indent=1))
    volume.commit()
    return {"clips_scanned": len(stats), "picked": picked}


HALMSTAD_ZIP = Path(VOLUME_ROOT) / "raw" / "halmstad.zip"
HALMSTAD_PICKS = 4
halmstad_image = (  # installs first, our own files last (Modal rule)
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("opencv-python-headless==4.10.0.84", "numpy<2.3", "mcos-decoder")
    .add_local_python_source("clip_pick")
)


@app.function(image=halmstad_image, volumes={VOLUME_ROOT: volume}, cpu=2, memory=4096,
              timeout=TIMEOUT_S)
def tiny_clips_remote(candidates: list[str], picks: int = HALMSTAD_PICKS,
                      folder: str = "halmstad") -> dict:
    """Median drone box per candidate video, copy the smallest few + Anti-UAV style labels."""
    import json
    import zipfile

    from mcos_decoder import load_groundtruth  # type: ignore[import-not-found]  # Modal only

    import clip_pick

    tmp, out = Path("/tmp/h"), OUT / folder
    labels, areas = {}, {}
    with zipfile.ZipFile(HALMSTAD_ZIP) as zf:
        names = zf.namelist()
        for video in candidates:
            mat = next(n for n in names if n.endswith(f"/Video_V/{video}_LABELS.mat"))
            labels[video] = clip_pick.label_from_boxes(load_groundtruth(zf.extract(mat, tmp)))
            areas[video] = clip_pick.median_area(labels[video])
        picked = clip_pick.smallest(areas, picks)
        for video in picked:
            target = out / video
            target.mkdir(parents=True, exist_ok=True)
            mp4 = next(n for n in names if n.endswith(f"/Video_V/{video}.mp4"))
            (target / "visible.mp4").write_bytes(zf.read(mp4))
            (target / "visible.json").write_text(json.dumps(labels[video]))
    (out / "areas.json").write_text(json.dumps(areas, indent=1))
    volume.commit()
    return {"areas": areas, "picked": picked}


@app.local_entrypoint()
def halmstad() -> None:
    """Candidates = DISTANT DRONE videos of the TRAIN split, read from the recipe in git."""
    import csv

    recipe = Path(__file__).with_name("recipes") / "halmstad_frames.csv"
    with open(recipe, newline="") as f:
        candidates = sorted({r["video"] for r in csv.DictReader(f) if r["split"] == "train"
                             and r["class"] == "DRONE" and r["distance"] == "DISTANT"})
    call = tiny_clips_remote.spawn(candidates)
    print(f"call id: {call.object_id}  ({len(candidates)} candidates)")
    print(call.get())


DUT_TRACK_DRIVE = {"img": "1dlSPDggg6TRFMcC1jlYIJxxzUQS1mIh9",
                   "gt": "16PE3tBhT0lUGZLA8-zIRYvNUvxfhFZJq"}
gdown_image = modal.Image.debian_slim(python_version="3.11").pip_install("gdown==5.2.0")


@app.function(image=gdown_image, volumes={VOLUME_ROOT: volume}, cpu=2, timeout=TIMEOUT_S)
def dut_tracking_remote() -> dict:
    """Download the DUT tracking zips to the Volume (once) and list what is inside."""
    import zipfile
    from collections import Counter

    import gdown  # type: ignore[import-untyped]

    report = {}
    for part, drive_id in DUT_TRACK_DRIVE.items():
        target = Path(VOLUME_ROOT) / "raw" / f"dut-tracking-{part}.zip"
        if not target.exists():
            if gdown.download(id=drive_id, output=str(target), quiet=True) is None:
                raise RuntimeError(f"Google Drive refused {part} (quota?). Try later.")
            volume.commit()
        with zipfile.ZipFile(target) as zf:
            names = zf.namelist()
        folders = Counter(n.split("/")[1] if n.count("/") > 1 else n.split("/")[0] for n in names)
        report[part] = {"mb": round(target.stat().st_size / 1e6), "files": len(names),
                        "first": names[:15], "per_folder": dict(list(folders.items())[:25])}
    return report


@app.local_entrypoint()
def dut_tracking() -> None:
    call = dut_tracking_remote.spawn()
    print(f"call id: {call.object_id}")
    print(call.get())


@app.local_entrypoint()
def clip7_labels() -> None:
    """Labels for 7-drone-distant (= Halmstad V_DRONE_111) to score the zoom fix honestly."""
    call = tiny_clips_remote.spawn(["V_DRONE_111"], 1, "clip7")
    print(f"call id: {call.object_id}")
    print(call.get())


DUT_FPS = 25.0  # the jpg frames carry no rate; only changes the "LOST 1.2s" text
dut_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("opencv-python-headless==4.10.0.84", "numpy<2.3")
    .add_local_python_source("clip_pick")
)


@app.function(image=dut_image, volumes={VOLUME_ROOT: volume}, cpu=4, memory=8192,
              timeout=TIMEOUT_S)
def dut_to_videos_remote() -> dict:
    """DUT tracking jpg frames -> one small mp4 (max 1280 px wide) + visible.json per video."""
    import json
    import shutil
    import zipfile

    import cv2

    import clip_pick

    raw = Path(VOLUME_ROOT) / "raw"
    tmp, out = Path("/tmp/dut"), OUT / "dut"
    with zipfile.ZipFile(raw / "dut-tracking-img.zip") as zf:
        zf.extractall(tmp)
    with zipfile.ZipFile(raw / "dut-tracking-gt.zip") as zf:
        gts = {Path(n).name.split("_gt")[0]: zf.read(n).decode()
               for n in zf.namelist() if n.endswith("_gt.txt")}
    report = {}
    for folder in sorted(p for p in tmp.rglob("video*") if p.is_dir()):
        frames = sorted(folder.glob("*.jpg"), key=lambda p: clip_pick.frame_order(p.name))
        first = cv2.imread(str(frames[0]))
        scale = min(1.0, 1280 / first.shape[1])
        size = (round(first.shape[1] * scale), round(first.shape[0] * scale))
        label = clip_pick.label_from_dut(gts[folder.name])
        label["gt_rect"] = [[v * scale for v in r] for r in label["gt_rect"]]
        target = out / folder.name
        target.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(target / "visible.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
                                 DUT_FPS, size)
        for f in frames:
            writer.write(cv2.resize(cv2.imread(str(f)), size, interpolation=cv2.INTER_AREA))
        writer.release()
        (target / "visible.json").write_text(json.dumps(label))
        report[folder.name] = {"frames": len(frames), "labels": len(label["exist"]),
                               "size_in": [first.shape[1], first.shape[0]], "scale": scale}
    shutil.rmtree(tmp)
    volume.commit()
    return report


@app.local_entrypoint()
def dut_videos() -> None:
    call = dut_to_videos_remote.spawn()
    print(f"call id: {call.object_id}")
    print(call.get())


@app.local_entrypoint()
def main() -> None:
    call = pick_clips_remote.spawn()
    print(f"call id: {call.object_id}")
    result = call.get()
    print(result)
