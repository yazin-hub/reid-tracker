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

USAGE
    .venv/bin/modal run modal_track_clips.py            (prints the call id, waits ~5-10 min)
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


@app.local_entrypoint()
def main() -> None:
    call = pick_clips_remote.spawn()
    print(f"call id: {call.object_id}")
    result = call.get()
    print(result)
