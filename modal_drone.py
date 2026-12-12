"""modal_drone.py - drone steps that need the cloud (Modal). Kept THIN on purpose: the logic
lives in tested Mac modules (convert_voc.py, drone_data.py, drone_eval.py); this file only
wires them up.

prepare_dut (CPU only, no GPU)
    Downloads the official DUT Anti-UAV detection zips from Google Drive straight to Modal,
    rebuilds the YOLO dataset with OUR convert_voc.py, adds the clean lists sent from the Mac,
    and saves it on the Volume "dut" at /data/dut-yolo. Then the Mac compares counts and the
    label fingerprint with its own copy: equal fingerprint = identical dataset.
    Why not upload from the Mac: the home connection dropped twice during 1.4 GB uploads.

baseline (GPU L4)
    The "BEFORE" numbers: the untrained COCO models from drone_config.yaml predict once on DUT
    val + test; drone_eval.py scores val, val_clean, test, test_clean class-agnostically.
    Scores -> ~/Desktop/omokai/drone/experiments/drone-results/ (outside git); raw boxes stay
    on the Volume (/data/results/baseline/) for failure analysis later.

USAGE
    .venv/bin/modal run --detach modal_drone.py::prepare_dut
    .venv/bin/modal run --detach modal_drone.py::baseline
    .venv/bin/modal run --detach modal_drone.py::quickcheck
    .venv/bin/modal run --detach modal_drone.py::inspect_antiuav
    .venv/bin/modal run --detach modal_drone.py::prepare_antiuav
    .venv/bin/modal run --detach modal_drone.py::baseline_antiuav
    .venv/bin/modal run modal_drone.py::antiuav_baseline_report
    .venv/bin/modal run --detach modal_drone.py::train_step1
"""

from __future__ import annotations

from pathlib import Path

import modal

from drone_data import SPLITS

APP_NAME = "drone-detector"
VOLUME_ROOT = "/data"
DATASET_ON_VOLUME = Path(VOLUME_ROOT) / "dut-yolo"
LOCAL_DATASET = Path("~/Desktop/omokai/drone/data/dut-yolo").expanduser()
PREPARE_TIMEOUT_S = 30 * 60  # hard stop: a stuck download can never run up a bill
CONFIG_PATH = Path(__file__).with_name("drone_config.yaml")
RESULTS_DIR = Path("~/Desktop/omokai/drone/experiments/drone-results").expanduser()
BASELINE_GPU = "L4"  # 24 GB, cheapest modern NVIDIA on Modal; inference only
BASELINE_TIMEOUT_S = 45 * 60  # hard stop for all 3 models together

# Official DUT-Anti-UAV detection zips (github.com/wangdongdut/DUT-Anti-UAV, Apache-2.0).
DUT_DRIVE_IDS = {
    "train": "1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj",  # train.zip 710 MB
    "val": "1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n",  # val.zip 372 MB
    "test": "1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0",  # test.zip 271 MB
}
CLEAN_LISTS = ("val_clean.txt", "test_clean.txt")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("dut")
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("gdown==5.2.0")
    .add_local_python_source("convert_voc", "drone_data")
)
ULTRALYTICS_VERSION = "8.4.220"  # must match drone_config.yaml (checked in baseline())
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")  # OpenCV needs these on Debian
    .pip_install(f"ultralytics=={ULTRALYTICS_VERSION}")
    .add_local_python_source("convert_voc", "drone_data", "drone_eval", "drone_baseline",
                             "drone_train", "drone_viz", "drone_halmstad_eval", "drone_final")
)


@app.function(image=cpu_image, volumes={VOLUME_ROOT: volume}, cpu=2, timeout=PREPARE_TIMEOUT_S)
def build_dut_on_volume(clean_lists: dict[str, str]) -> dict:
    """Download + convert on the container's own disk, then copy the result to the Volume."""
    import shutil
    import zipfile

    import gdown  # type: ignore[import-untyped]  # no type info shipped; only used on Modal

    from convert_voc import convert_split, data_yaml
    from drone_data import count_files, find_voc_split, label_fingerprint

    work = Path("/tmp/dut")
    raw, built = work / "raw", work / "dut-yolo"
    src = work / "voc"  # convert_voc expects src/<split>/{img,xml}
    for split, drive_id in DUT_DRIVE_IDS.items():
        zip_path = work / f"{split}.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        if gdown.download(id=drive_id, output=str(zip_path), quiet=False) is None:
            raise RuntimeError(f"Google Drive refused {split}.zip (quota?). Try again later.")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(raw / split)
        zip_path.unlink()
        (src / split).parent.mkdir(parents=True, exist_ok=True)
        find_voc_split(raw / split, split).rename(src / split)

    reports = [convert_split(src, built, split) for split in SPLITS]
    (built / "data.yaml").write_text(data_yaml(DATASET_ON_VOLUME))
    for name, text in clean_lists.items():
        (built / name).write_text(text)

    if DATASET_ON_VOLUME.exists():
        shutil.rmtree(DATASET_ON_VOLUME)
    shutil.copytree(built, DATASET_ON_VOLUME)  # hard links become real files here
    volume.commit()
    return {
        "reports": [str(r) for r in reports],
        "counts": count_files(DATASET_ON_VOLUME),
        "fingerprint": label_fingerprint(DATASET_ON_VOLUME),
        "data_yaml": (DATASET_ON_VOLUME / "data.yaml").read_text(),
    }


@app.local_entrypoint()
def prepare_dut() -> None:
    """Runs on the Mac: send clean lists, start the cloud job, compare with the local copy."""
    from drone_data import count_files, label_fingerprint

    lists = {name: (LOCAL_DATASET / name).read_text() for name in CLEAN_LISTS}
    result = build_dut_on_volume.remote(lists)
    for line in result["reports"]:
        print(line)
    print(result["data_yaml"])

    local_counts, local_fp = count_files(LOCAL_DATASET), label_fingerprint(LOCAL_DATASET)
    remote_counts = {k: tuple(v) for k, v in result["counts"].items()}
    print(f"counts  Mac {local_counts}\n        Modal {remote_counts}")
    print(f"labels  Mac   {local_fp}\n        Modal {result['fingerprint']}")
    same = remote_counts == local_counts and result["fingerprint"] == local_fp
    print("IDENTICAL to the Mac dataset" if same else "DIFFERENT from the Mac dataset - check!")
    if not same:
        raise SystemExit(1)


@app.function(image=gpu_image, gpu=BASELINE_GPU, cpu=4, volumes={VOLUME_ROOT: volume},
              timeout=BASELINE_TIMEOUT_S)
def run_baseline(cfg: dict) -> dict:
    """Each untrained model predicts ONCE on val + test; all four sets are scored from that."""
    import time

    from drone_baseline import run_models
    from drone_data import copy_parallel

    # Volume reads one file at a time are ~4 images/s (measured 2026-12-11): stage the needed
    # files on the container's local disk first, 64 reads in parallel, then predict from there.
    b, local = cfg["baseline"], Path("/tmp/dut-yolo")
    parts = [f"{kind}/{s}" for s in b["splits"] for kind in ("images", "labels")]
    start = time.perf_counter()
    n = copy_parallel(DATASET_ON_VOLUME, local, parts + list(b["subsets"].values()))
    print(f"staged {n} files on local disk in {time.perf_counter() - start:.0f} s", flush=True)
    results = run_models(b, local, Path(VOLUME_ROOT) / "results" / "baseline")
    volume.commit()
    return results


@app.local_entrypoint()
def baseline() -> None:
    """Runs on the Mac: read the LOCKED settings, run on Modal, save the table outside git."""
    import json
    from datetime import date

    import yaml  # type: ignore[import-untyped]

    from drone_eval import scores_table

    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    if cfg["ultralytics"] != ULTRALYTICS_VERSION:
        raise SystemExit(f"drone_config.yaml says {cfg['ultralytics']}, image has "
                         f"{ULTRALYTICS_VERSION}: make them equal first")
    results = run_baseline.remote(cfg)
    speeds = {m: r.pop("_speed") for m, r in results.items()}
    table = scores_table(results)
    run_dir = RESULTS_DIR / f"baseline-{date.today().isoformat()}"  # one folder per run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scores.json").write_text(json.dumps(
        {"config": cfg, "results": results, "speed_on_modal_l4": speeds}, indent=2))
    (run_dir / "table.md").write_text(
        f"# Baseline (untrained, class-agnostic), {date.today()}\n\n{table}\n"
        f"Speed on Modal L4 (NOT the Mac): {speeds}\n")
    print(table)
    print(f"saved {run_dir}/table.md and scores.json (boxes stay on the Volume; "
          f"download into {run_dir}/boxes for drone_viz.py)")


QUICKCHECK_TIMEOUT_S = 40 * 60  # hard stop for all 3 models together
DOLLARS_PER_HOUR_L4 = 1.0  # L4 $0.74/h + 8 CPUs + memory, approx. (modal.com/pricing, 2026-12-11)


@app.function(image=gpu_image, gpu=BASELINE_GPU, cpu=8, memory=16384,
              volumes={VOLUME_ROOT: volume}, timeout=QUICKCHECK_TIMEOUT_S)
def run_quickcheck(cfg_t: dict) -> dict:
    """Stage the dataset on local disk, then 1 epoch on a fraction of train per model."""
    import time

    from drone_data import copy_parallel
    from drone_train import quick_check, write_data_yaml

    local = Path("/tmp/dut-yolo")
    parts = [f"{kind}/{s}" for s in SPLITS for kind in ("images", "labels")]
    start = time.perf_counter()
    n = copy_parallel(DATASET_ON_VOLUME, local, parts)
    print(f"staged {n} files on local disk in {time.perf_counter() - start:.0f} s", flush=True)
    return quick_check(cfg_t, write_data_yaml(local), Path("/tmp/runs"))


@app.local_entrypoint()
def quickcheck() -> None:
    """Runs on the Mac: quick check on Modal, then the full-run cost table, saved outside git."""
    import json
    from datetime import date

    import yaml  # type: ignore[import-untyped]

    from drone_train import estimate_run

    cfg_t = yaml.safe_load(CONFIG_PATH.read_text())["train"]
    results = run_quickcheck.remote(cfg_t)
    rows = ["| model | 1/4 epoch train s | val s | GPU GB | AP50 after 1/4 epoch | "
            + " | ".join(f"{e} epochs (h, $)" for e in cfg_t["planned_epochs"]) + " |",
            "|---|---|---|---|---|" + "---|" * len(cfg_t["planned_epochs"])]
    for model, r in results.items():
        cost = [estimate_run(r["train_s"], cfg_t["quick_fraction"], r["val_s"], e,
                             DOLLARS_PER_HOUR_L4) for e in cfg_t["planned_epochs"]]
        rows.append(f"| {model} | {r['train_s']} | {r['val_s']} | {r['gpu_gb']} | "
                    f"{r['ap50_after_quick']} | "
                    + " | ".join(f"{h:.1f} h, ${d:.2f}" for h, d in cost) + " |")
    table = "\n".join(rows) + "\n"
    run_dir = RESULTS_DIR / f"02-quickcheck-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps({"config": cfg_t, "results": results,
                                                      "dollars_per_hour": DOLLARS_PER_HOUR_L4},
                                                     indent=2))
    (run_dir / "table.md").write_text(
        f"# Quick check: 1 epoch on {cfg_t['quick_fraction']:.0%} of train, L4, "
        f"{date.today()}\n\nEstimates assume validation every epoch and "
        f"${DOLLARS_PER_HOUR_L4}/h.\n\n{table}")
    print(table)
    print(f"saved {run_dir}")


ANTIUAV_DRIVE_ID = "1NPYaop35ocVTYWHOYQQHn8YHsM9jmLGr"  # Anti-UAV-RGBT.zip 5.6 GB (MIT repo)
ANTIUAV_ZIP = Path(VOLUME_ROOT) / "raw" / "Anti-UAV-RGBT.zip"  # kept for the converter
INSPECT_TIMEOUT_S = 30 * 60
inspect_image = (  # installs first, our own files LAST (Modal rule: no build step after add_local)
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("gdown==5.2.0", "opencv-python-headless==4.10.0.84")
    .add_local_python_source("convert_voc", "drone_data", "convert_antiuav")
)


@app.function(image=inspect_image, volumes={VOLUME_ROOT: volume}, cpu=2, memory=4096,
              timeout=INSPECT_TIMEOUT_S)
def inspect_antiuav_remote() -> dict:
    """Download Anti-UAV300 once to the Volume, then LOOK at it: folders, counts, one label
    file, one RGB video's size/fps/frames. Converts nothing, trains nothing."""
    import json
    import zipfile

    import cv2
    import gdown  # type: ignore[import-untyped]

    from drone_data import summarize_names

    if not ANTIUAV_ZIP.exists():
        ANTIUAV_ZIP.parent.mkdir(parents=True, exist_ok=True)
        if gdown.download(id=ANTIUAV_DRIVE_ID, output=str(ANTIUAV_ZIP), quiet=False) is None:
            raise RuntimeError("Google Drive refused Anti-UAV-RGBT.zip (quota?). Try later.")
        volume.commit()
    with zipfile.ZipFile(ANTIUAV_ZIP) as zf:
        names = zf.namelist()
        jsons = [n for n in names if n.lower().endswith(".json")]
        label_name = next((n for n in jsons if "visible" in n.lower()), jsons[0] if jsons else None)
        label: dict = {}
        if label_name:
            raw = json.loads(zf.read(label_name))
            label = {"file": label_name, "keys": sorted(raw) if isinstance(raw, dict) else None,
                     "lengths": {k: len(v) for k, v in raw.items() if isinstance(v, list)}
                     if isinstance(raw, dict) else None,
                     "start": {k: v[:5] for k, v in raw.items() if isinstance(v, list)}
                     if isinstance(raw, dict) else str(raw)[:500]}
        videos = [n for n in names if n.lower().endswith((".mp4", ".avi"))]
        video_name = next((v for v in videos if label_name and v.rsplit("/", 1)[0]
                           == label_name.rsplit("/", 1)[0] and "visible" in v.lower()),
                          videos[0] if videos else None)
        video: dict = {}
        if video_name:
            zf.extract(video_name, "/tmp/inspect")
            cap = cv2.VideoCapture(f"/tmp/inspect/{video_name}")
            video = {"file": video_name, "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     "fps": cap.get(cv2.CAP_PROP_FPS),
                     "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
            cap.release()
        total_gb = sum(i.file_size for i in zf.infolist()) / 1e9
    return {"zip_gb": round(ANTIUAV_ZIP.stat().st_size / 1e9, 2),
            "unzipped_gb": round(total_gb, 2), "summary": summarize_names(names),
            "first_names": names[:40], "label": label, "video": video}


@app.local_entrypoint()
def inspect_antiuav() -> None:
    """Runs on the Mac: start the look-inside job, save what it found outside git."""
    import json
    from datetime import date

    result = inspect_antiuav_remote.remote()
    run_dir = RESULTS_DIR / f"03-antiuav-inspect-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "inspect.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2)[:6000])
    print(f"saved {run_dir / 'inspect.json'}")


@app.function(image=inspect_image, volumes={VOLUME_ROOT: volume}, cpu=1, timeout=10 * 60)
def antiuav_details_remote() -> dict:
    """Second look: all file names, framecut.py, and the structure of label_new/*.json."""
    import json
    import zipfile

    with zipfile.ZipFile(ANTIUAV_ZIP) as zf:
        names = zf.namelist()
        info: dict = {"names": names, "framecut_py": zf.read("framecut.py").decode()[:4000]}
        for split in ("train", "val", "test"):
            raw = json.loads(zf.read(f"label_new/{split}.json"))
            if isinstance(raw, dict):
                first_key = next(iter(raw))
                info[f"label_new_{split}"] = {"type": "dict", "n": len(raw),
                                              "first_key": first_key,
                                              "first_value": str(raw[first_key])[:800]}
            else:
                info[f"label_new_{split}"] = {"type": type(raw).__name__, "n": len(raw),
                                              "first": str(raw[0])[:800] if raw else None}
    return info


@app.local_entrypoint()
def antiuav_details() -> None:
    import json
    from datetime import date

    run_dir = RESULTS_DIR / f"03-antiuav-inspect-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "details.json").write_text(json.dumps(antiuav_details_remote.remote(), indent=2))
    print(f"saved {run_dir / 'details.json'}")


ANTIUAV_ON_VOLUME = Path(VOLUME_ROOT) / "antiuav-yolo"
ANTIUAV_SPLITS = ("val", "test")  # evaluation only (experiment 1 trains on DUT only)
RECIPE_PATH = Path(__file__).with_name("recipes") / "antiuav_frames.csv"


@app.function(image=inspect_image, volumes={VOLUME_ROOT: volume}, cpu=4, memory=8192,
              timeout=30 * 60)
def build_antiuav_on_volume(step: int, splits: tuple[str, ...] = ANTIUAV_SPLITS) -> dict:
    """Unzip only the RGB files of `splits`, keep every `step`-th frame, save to the Volume.
    Only those splits' folders are replaced; other splits on the Volume stay untouched."""
    import shutil
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict

    from convert_antiuav import convert_clip
    from drone_data import count_files

    raw, built = Path("/tmp/antiuav-raw"), Path("/tmp/antiuav-yolo")
    with zipfile.ZipFile(ANTIUAV_ZIP) as zf:
        wanted = [n for n in zf.namelist() if n.split("/")[0] in splits
                  and n.rsplit("/", 1)[-1] in ("visible.mp4", "visible.json")]
        for name in wanted:
            zf.extract(name, raw)
    clips = sorted({(n.split("/")[0], n.split("/")[1]) for n in wanted})
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(lambda c: (c[0], convert_clip(raw / c[0] / c[1], built, c[0],
                                                              step)), clips))
    for split in splits:
        for kind in ("images", "labels"):
            target = ANTIUAV_ON_VOLUME / kind / split
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(built / kind / split, target)
    volume.commit()
    return {"clips": len(clips), "counts": count_files(ANTIUAV_ON_VOLUME, splits),
            "reports": [{"split": s, **asdict(r)} for s, r in reports]}


@app.local_entrypoint()
def prepare_antiuav() -> None:
    """Runs on the Mac: convert on Modal, write the frame recipe into git, report outside git."""
    import json
    from datetime import date

    from convert_antiuav import STEP

    result = build_antiuav_on_volume.remote(STEP)
    reports = result["reports"]
    RECIPE_PATH.parent.mkdir(exist_ok=True)
    RECIPE_PATH.write_text("split,clip,frame\n" + "".join(
        f"{r['split']},{r['clip']},{f}\n" for r in reports for f in r["frames"]))
    totals = {s: {k: sum(r[k] for r in reports if r["split"] == s)
                  for k in ("boxes", "empty", "dropped_zero_size")} for s in ANTIUAV_SPLITS}
    mismatches = [(r["clip"], r["length_mismatch"]) for r in reports if r["length_mismatch"]]
    run_dir = RESULTS_DIR / f"04-antiuav-convert-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(json.dumps(
        {"step": STEP, "clips": result["clips"], "counts": result["counts"], "totals": totals,
         "length_mismatches": mismatches, "reports": reports}, indent=2))
    print(f"clips {result['clips']}  counts (images, labels) {result['counts']}")
    print(f"totals {totals}")
    print(f"length mismatches: {len(mismatches)} {mismatches[:5]}")
    print(f"recipe -> {RECIPE_PATH}   report -> {run_dir}")


@app.local_entrypoint()
def prepare_antiuav_train() -> None:
    """Runs on the Mac: convert Anti-UAV OFFICIAL TRAIN (RGB) for step 2; val/test untouched.
    Train rows are added to the frame recipe (old train rows replaced)."""
    import json
    from datetime import date

    from convert_antiuav import STEP

    result = build_antiuav_on_volume.remote(STEP, ("train",))
    reports = result["reports"]
    kept = [line for line in RECIPE_PATH.read_text().splitlines()[1:]
            if not line.startswith("train,")]
    RECIPE_PATH.write_text("split,clip,frame\n" + "".join(f"{line}\n" for line in kept) + "".join(
        f"train,{r['clip']},{f}\n" for r in reports for f in r["frames"]))
    totals = {k: sum(r[k] for r in reports) for k in ("boxes", "empty", "dropped_zero_size")}
    run_dir = RESULTS_DIR / f"12-antiuav-train-convert-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(json.dumps({"step": STEP, **result, "totals": totals},
                                                    indent=2))
    print(f"train clips {result['clips']}  counts (images, labels) {result['counts']}")
    print(f"totals {totals}")
    print(f"recipe -> {RECIPE_PATH}   report -> {run_dir}")


BASELINE_DIR = RESULTS_DIR / "01-baseline-2026-12-11"  # Anti-UAV columns join the DUT baseline


@app.function(image=gpu_image, gpu=BASELINE_GPU, cpu=4, volumes={VOLUME_ROOT: volume},
              timeout=BASELINE_TIMEOUT_S)
def run_baseline_antiuav(cfg: dict) -> dict:
    """SAME locked baseline settings as DUT, on Anti-UAV val + test (no clean lists there)."""
    import time

    from drone_baseline import run_models
    from drone_data import copy_parallel

    b = {**cfg["baseline"], "splits": list(ANTIUAV_SPLITS), "subsets": {}}
    local = Path("/tmp/antiuav-yolo")
    parts = [f"{kind}/{s}" for s in ANTIUAV_SPLITS for kind in ("images", "labels")]
    start = time.perf_counter()
    n = copy_parallel(ANTIUAV_ON_VOLUME, local, parts)
    print(f"staged {n} files on local disk in {time.perf_counter() - start:.0f} s", flush=True)
    results = run_models(b, local, Path(VOLUME_ROOT) / "results" / "baseline-antiuav")
    volume.commit()
    return results


@app.local_entrypoint()
def baseline_antiuav() -> None:
    """Runs on the Mac: Anti-UAV columns of the baseline, saved next to the DUT baseline."""
    import json

    import yaml  # type: ignore[import-untyped]

    from drone_eval import scores_table

    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    if cfg["ultralytics"] != ULTRALYTICS_VERSION:
        raise SystemExit("drone_config.yaml and the image disagree on the Ultralytics version")
    results = run_baseline_antiuav.remote(cfg)
    speeds = {m: r.pop("_speed") for m, r in results.items()}
    renamed = {m: {f"antiuav_{s}": v for s, v in r.items()} for m, r in results.items()}
    out = BASELINE_DIR / "antiuav"
    out.mkdir(parents=True, exist_ok=True)
    table = scores_table(renamed)
    (out / "scores.json").write_text(json.dumps(
        {"config": cfg, "results": renamed, "speed_on_modal_l4": speeds}, indent=2))
    (out / "table.md").write_text(f"# Baseline on Anti-UAV300 RGB (official val/test, 1 frame "
                                  f"per 2 s), same locked settings as DUT\n\n{table}\n")
    print(table)
    print(f"saved {out}")


@app.function(image=gpu_image, cpu=4, memory=8192, volumes={VOLUME_ROOT: volume},
              timeout=20 * 60)
def score_and_draw_antiuav(conf: float, iou_hit: float, boxes_name: str = "baseline-antiuav",
                          report_name: str = "baseline-antiuav-report",
                          label: str = "Anti-UAV val, untrained") -> dict:
    """CPU only: score the saved Anti-UAV baseline boxes and draw the example pages on Modal
    (images stay in the cloud; only the table numbers and small jpg/png pages come back)."""
    from dataclasses import asdict

    from drone_data import copy_parallel
    from drone_eval import score_sets
    from drone_viz import load_gts, load_preds, make_visuals

    local, out = Path("/tmp/antiuav-yolo"), Path("/tmp/visuals")
    copy_parallel(ANTIUAV_ON_VOLUME, local,
                  [f"{k}/{s}" for s in ANTIUAV_SPLITS for k in ("images", "labels")])
    boxes = Path(VOLUME_ROOT) / "results" / boxes_name
    models = {p.stem: load_preds(p) for p in sorted(boxes.glob("*.json"))}
    keys = sorted(next(iter(models.values())))
    gts = load_gts(local, keys)
    sets = {f"antiuav_{s}": {k for k in keys if k.startswith(f"{s}/")} for s in ANTIUAV_SPLITS
            if any(k.startswith(f"{s}/") for k in keys)}
    scores = {m: {n: asdict(s) for n, s in score_sets(gts, preds, sets, conf, iou_hit).items()}
              for m, preds in models.items()}
    by_size = make_visuals(local, models, out, label, split="val", clean_list=None,
                           conf=conf)
    import json
    import shutil

    report = Path(VOLUME_ROOT) / "results" / report_name  # survives a dropped link
    if report.exists():
        shutil.rmtree(report)
    shutil.copytree(out, report / "visuals")
    (report / "scores.json").write_text(json.dumps({"results": scores,
                                                    "recall_by_size_val": by_size}, indent=2))
    volume.commit()
    return {"scores": scores, "by_size": by_size}


@app.local_entrypoint()
def antiuav_baseline_report() -> None:
    """Runs on the Mac: start the CPU job; results land on the Volume (download separately:
    modal volume get dut /results/baseline-antiuav-report <BASELINE_DIR>/antiuav)."""
    import yaml  # type: ignore[import-untyped]

    b = yaml.safe_load(CONFIG_PATH.read_text())["baseline"]
    score_and_draw_antiuav.remote(b["score_conf"], b["iou_hit"])
    print("done: results on Volume /results/baseline-antiuav-report")


check_image = (  # installs first, our own files last
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("opencv-python-headless==4.10.0.84", "numpy==2.1.3", "pandas==2.2.3",
                 "matplotlib==3.9.2", "pillow==11.0.0")
    .add_local_python_source("convert_voc", "dataset_report", "drone_data", "drone_eval",
                             "drone_viz", "drone_datacheck")
)
DATACHECK_ON_VOLUME = Path(VOLUME_ROOT) / "results" / "antiuav-datacheck"


def _twin_pairs_page(rows: list[tuple], local_au: Path, local_dut: Path, out: Path) -> None:
    """Closest Anti-UAV / DUT-train pairs side by side for an eye check."""
    import cv2
    import numpy as np

    tiles = []
    for split, stem, dist, train_stem in rows:
        left = cv2.imread(str(local_au / "images" / split / f"{stem}.jpg"))
        right = cv2.imread(str(local_dut / "images" / "train" / f"{train_stem}.jpg"))
        pair = np.hstack([cv2.resize(left, (400, 225)), cv2.resize(right, (400, 225))])
        cv2.putText(pair, f"antiuav {split}/{stem[-14:]} vs DUT train/{train_stem} diff {dist}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        tiles.append(pair)
    cv2.imwrite(str(out), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


@app.function(image=check_image, cpu=4, memory=8192, volumes={VOLUME_ROOT: volume},
              timeout=20 * 60)
def antiuav_datacheck_remote() -> dict:
    """Twins vs DUT train + label checks; results saved on the Volume (not returned big)."""
    import json
    import shutil
    import zipfile

    from dataset_report import LIMITS, leakage_counts, nearest
    from drone_data import copy_parallel
    from drone_datacheck import hash_folder, label_jumps, models_disagree_with_label
    from drone_viz import Example, load_gts, load_preds, size_bucket, write_page

    local_au, local_dut, out = Path("/tmp/au"), Path("/tmp/dut"), Path("/tmp/check")
    copy_parallel(ANTIUAV_ON_VOLUME, local_au,
                  [f"{k}/{s}" for s in ANTIUAV_SPLITS for k in ("images", "labels")])
    copy_parallel(DATASET_ON_VOLUME, local_dut, ["images/train"])
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    # 1. twins: every Anti-UAV val/test frame vs every DUT train image
    train_stems, train_hash = hash_folder(local_dut / "images" / "train")
    closest = []
    for split in ANTIUAV_SPLITS:
        stems, hashes = hash_folder(local_au / "images" / split)
        dist, idx = nearest(hashes, train_hash)
        summary[f"twins_{split}"] = {"images": len(stems), **{
            f"<= {k} bits": v for k, v in leakage_counts(dist, LIMITS).items()},
            "median_dist": float(sorted(dist)[len(dist) // 2])}
        closest += [(split, s, int(d), train_stems[i]) for s, d, i in zip(stems, dist, idx)]
    closest.sort(key=lambda r: r[2])
    _twin_pairs_page(closest[:12], local_au, local_dut, out / "twins_closest12.jpg")

    # 2a. label jumps over EVERY frame of every val/test clip (full json from the zip)
    jumps: dict[str, list[int]] = {}
    frames = 0
    with zipfile.ZipFile(ANTIUAV_ZIP) as zf:
        for name in zf.namelist():
            parts = name.split("/")
            if len(parts) == 3 and parts[0] in ANTIUAV_SPLITS and parts[2] == "visible.json":
                lab = json.loads(zf.read(name))
                frames += len(lab["exist"])
                found = label_jumps(lab["gt_rect"], lab["exist"])
                if found:
                    jumps[f"{parts[0]}/{parts[1]}"] = found
    summary["label_jumps"] = {"frames_checked": frames, "clips_with_jumps": len(jumps),
                              "jump_frames": sum(len(v) for v in jumps.values())}

    # 2b. all 3 models agree confidently on a box that does not touch the label
    boxes = Path(VOLUME_ROOT) / "results" / "baseline-antiuav"
    models = {p.stem: load_preds(p) for p in sorted(boxes.glob("*.json"))}
    keys = sorted(next(iter(models.values())))
    gts = load_gts(local_au, keys)
    odd = [k for k in keys
           if models_disagree_with_label(gts[k], {m: p.get(k, []) for m, p in models.items()})]
    summary["models_vs_label"] = {split: sum(k.startswith(f"{split}/") for k in odd)
                                  for split in ANTIUAV_SPLITS}
    shown = odd[:: max(1, len(odd) // 24)][:24]
    ref = models["yolo26s"]
    examples = [Example(k, "false_alarm", max(ref[k], key=lambda p: p.conf).box,
                        max(p.conf for p in ref[k]), size_bucket(gts[k][0]) if gts[k] else "-")
                for k in shown if ref.get(k)]
    write_page(local_au, examples, gts, ref, out / "labels_models_disagree.jpg", 0.5)

    (out / "summary.json").write_text(json.dumps(
        {**summary, "odd_keys": odd, "jumps": jumps, "closest_pairs": closest[:50]}, indent=2))
    if DATACHECK_ON_VOLUME.exists():
        shutil.rmtree(DATACHECK_ON_VOLUME)
    shutil.copytree(out, DATACHECK_ON_VOLUME)
    volume.commit()
    return summary


@app.local_entrypoint()
def antiuav_datacheck() -> None:
    """Runs on the Mac: start the checks; download results with `modal volume get`."""
    import json

    print(json.dumps(antiuav_datacheck_remote.remote(), indent=2))


STEP1_RUNS = Path(VOLUME_ROOT) / "runs" / "step1"  # weights + results.csv, saved every epoch


@app.function(image=gpu_image, gpu=BASELINE_GPU, cpu=8, memory=32768,
              volumes={VOLUME_ROOT: volume}, timeout=8 * 3600)
def run_train_step1(cfg_t: dict, weights: str, overrides: dict | None = None) -> dict:
    """Step 1: one model on DUT train; stop signal = DUT clean val + spread Anti-UAV val.
    Data staged on local disk; the run folder lives on the Volume and is committed after
    every epoch, so a timeout or crash loses at most one epoch."""
    import time

    from drone_data import copy_parallel
    from drone_train import stop_val_paths, train_full, write_train_yaml

    root = Path("/tmp/data")
    dut, au = root / "dut-yolo", root / "antiuav-yolo"
    start = time.perf_counter()
    n = copy_parallel(DATASET_ON_VOLUME, dut, ["images/train", "labels/train", "images/val",
                                               "labels/val", "val_clean.txt"])
    n += copy_parallel(ANTIUAV_ON_VOLUME, au, ["images/val", "labels/val"])
    print(f"{weights}: staged {n} files in {time.perf_counter() - start:.0f} s", flush=True)
    stems = [p.stem for p in (au / "images" / "val").glob("*.jpg")]
    val = stop_val_paths(dut, (dut / "val_clean.txt").read_text(), au, stems,
                         cfg_t["stop_val_per_clip"])
    print(f"{weights}: stop-signal val = {len(val)} images", flush=True)
    data = write_train_yaml(root, dut / "images" / "train", val)
    STEP1_RUNS.mkdir(parents=True, exist_ok=True)
    from drone_train import check_stop_file, train_args

    name = train_args(cfg_t, weights, overrides)["name"]
    stop_file = STEP1_RUNS / f"STOP_{name}"  # `modal volume put` an empty file to stop cleanly

    def after_epoch() -> None:
        volume.commit()
        try:
            volume.reload()  # see a STOP file written from the Mac
        except Exception as error:  # noqa: BLE001  reload refuses while files are open: retry next epoch
            print(f"volume reload skipped: {error!r}", flush=True)
        check_stop_file(stop_file)

    summary = train_full(cfg_t, data, weights, STEP1_RUNS, device="0",
                         on_epoch_end=after_epoch, overrides=overrides)
    volume.commit()
    return {"weights": weights, "name": name, "stop_val_images": len(val), **summary}


@app.local_entrypoint()
def train_step1() -> None:
    """Runs on the Mac: all 3 models IN PARALLEL (one L4 each), each with its own hard stop."""
    import json
    from datetime import date

    import yaml  # type: ignore[import-untyped]

    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    if cfg["ultralytics"] != ULTRALYTICS_VERSION:
        raise SystemExit("drone_config.yaml and the image disagree on the Ultralytics version")
    cfg_t = cfg["train"]
    calls = [run_train_step1.with_options(timeout=int(cfg_t["max_hours"][w] * 3600))
             .spawn(cfg_t, w) for w in cfg_t["models"]]
    results = []
    for w, call in zip(cfg_t["models"], calls):
        try:
            results.append(call.get())
        except Exception as error:  # noqa: BLE001  recorded + printed; one timeout or
            # crash (any remote error type) must not lose the other models' results
            results.append({"weights": w, "error": repr(error)})
        print(json.dumps(results[-1]), flush=True)
    run_dir = RESULTS_DIR / f"06-train-step1-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps({"config": cfg_t, "results": results},
                                                     indent=2))
    print(f"saved {run_dir} (weights + curves on Volume {STEP1_RUNS})")


HALMSTAD_URL = ("https://zenodo.org/records/5500576/files/DroneDetectionThesis/"
                "Drone-detection-dataset-v1.0.0.zip?download=1")  # CC0, Svanstrom et al. 2021
HALMSTAD_ZIP = Path(VOLUME_ROOT) / "raw" / "halmstad.zip"
halmstad_image = (  # installs first, our own files last
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("opencv-python-headless==4.10.0.84", "mcos-decoder", "openpyxl==3.1.5",
                 "numpy==2.1.3", "pandas==2.2.3", "matplotlib==3.9.2", "pillow==11.0.0")
    .add_local_python_source("drone_data", "convert_antiuav", "convert_halmstad", "convert_voc",
                             "dataset_report", "drone_eval", "drone_datacheck")
)


@app.function(image=halmstad_image, volumes={VOLUME_ROOT: volume}, cpu=2, memory=4096,
              timeout=30 * 60)
def inspect_halmstad_remote() -> dict:
    """Download once, then LOOK: folders, counts, one visible label decoded, one video."""
    import urllib.request
    import zipfile

    import cv2

    from drone_data import summarize_names

    if not HALMSTAD_ZIP.exists():
        HALMSTAD_ZIP.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HALMSTAD_URL, HALMSTAD_ZIP)
        volume.commit()
    with zipfile.ZipFile(HALMSTAD_ZIP) as zf:
        names = zf.namelist()
        mats = [n for n in names if n.lower().endswith(".mat")]
        videos = [n for n in names if n.lower().endswith((".mp4", ".avi"))]
        vis_mat = next((n for n in mats if "/V_" in n or "Video_V" in n), None)
        label: dict = {"file": vis_mat}
        if vis_mat:
            zf.extract(vis_mat, "/tmp/h")
            try:
                from mcos_decoder import load_groundtruth  # type: ignore[import-not-found]  # Modal only

                boxes = load_groundtruth(f"/tmp/h/{vis_mat}")
                label.update(frames=len(boxes), present=sum(b is not None for b in boxes),
                             first=[b for b in boxes if b is not None][:3])
            except Exception as error:  # noqa: BLE001  report, don't hide: decoder untested on RGB
                label["error"] = repr(error)
        stem = Path(vis_mat).stem.replace("_LABELS", "") if vis_mat else ""
        video_name = next((v for v in videos if stem and stem in v), videos[0] if videos else None)
        video: dict = {"file": video_name}
        if video_name:
            zf.extract(video_name, "/tmp/h")
            cap = cv2.VideoCapture(f"/tmp/h/{video_name}")
            video.update(width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         fps=cap.get(cv2.CAP_PROP_FPS),
                         frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            cap.release()
    return {"zip_gb": round(HALMSTAD_ZIP.stat().st_size / 1e9, 3), "summary":
            summarize_names(names), "videos": len(videos), "mats": len(mats),
            "video_names_sample": sorted(videos)[:12] + sorted(videos)[-12:],
            "other_files": [n for n in names if not n.lower().endswith((".mp4", ".avi", ".mat",
                                                                        ".wav", "/"))][:30],
            "label": label, "video": video}


@app.local_entrypoint()
def inspect_halmstad() -> None:
    import json
    from datetime import date

    result = inspect_halmstad_remote.remote()
    run_dir = RESULTS_DIR / f"07-halmstad-inspect-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "inspect.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str)[:5000])


@app.local_entrypoint()
def train_experiment(name: str) -> None:
    """Runs on the Mac: ONE experiment from drone_config.yaml `experiments:` (same data and stop
    signal as step 1). Prints the call id so it can be cancelled cleanly."""
    import json
    from datetime import date

    import yaml  # type: ignore[import-untyped]

    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    exp = cfg["experiments"][name]
    call = run_train_step1.with_options(timeout=int(exp["max_hours"] * 3600)).spawn(
        cfg["train"], exp["weights"], exp)
    print(f"{name}: call id {call.object_id} (stop cleanly: put an empty file at "
          f"/runs/step1/STOP_{exp['name']} on the Volume)", flush=True)
    try:
        result = call.get()
    except Exception as error:  # noqa: BLE001  recorded + printed, not hidden
        result = {"name": name, "error": repr(error)}
    run_dir = RESULTS_DIR / f"08-experiment-{name}-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps({"experiment": exp, "result": result},
                                                     indent=2))
    print(json.dumps(result), flush=True)


@app.function(image=gpu_image, gpu=BASELINE_GPU, cpu=4, volumes={VOLUME_ROOT: volume},
              timeout=BASELINE_TIMEOUT_S)
def run_baseline_variant(cfg: dict, overrides: dict, tag: str) -> dict:
    """The LOCKED baseline with one change (e.g. imgsz 1280), on DUT and Anti-UAV val/test.
    Saved as an extra row; the locked 640 baseline is untouched."""
    from drone_baseline import run_models
    from drone_data import copy_parallel

    b = {**cfg["baseline"], **overrides}
    out: dict = {}
    dut, au = Path("/tmp/dut-yolo"), Path("/tmp/antiuav-yolo")
    copy_parallel(DATASET_ON_VOLUME, dut, [f"{k}/{s}" for s in b["splits"]
                                           for k in ("images", "labels")]
                  + list(b["subsets"].values()))
    out["dut"] = run_models(b, dut, Path(VOLUME_ROOT) / "results" / f"baseline-{tag}-dut")
    au_splits = [s for s in b["splits"] if s in ANTIUAV_SPLITS]
    b_au = {**b, "splits": au_splits, "subsets": {}}
    copy_parallel(ANTIUAV_ON_VOLUME, au, [f"{k}/{s}" for s in au_splits
                                          for k in ("images", "labels")])
    out["antiuav"] = run_models(b_au, au, Path(VOLUME_ROOT) / "results" / f"baseline-{tag}-au")
    volume.commit()
    return out


@app.local_entrypoint()
def baseline_small_1280() -> None:
    """Runs on the Mac: untrained YOLO small at 1280 = 'what does resolution alone give?'"""
    import json

    import yaml  # type: ignore[import-untyped]

    from drone_eval import scores_table

    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    overrides = {"imgsz": 1280, "models": ["yolo26s.pt"]}
    r = run_baseline_variant.remote(cfg, overrides, "small-1280")
    speeds = {d: {m: s.pop("_speed") for m, s in res.items()} for d, res in r.items()}
    merged = {m: {**r["dut"][m], **{f"antiuav_{k}": v for k, v in r["antiuav"][m].items()}}
              for m in r["dut"]}
    out = BASELINE_DIR / "small-1280"
    out.mkdir(parents=True, exist_ok=True)
    table = scores_table(merged)
    (out / "scores.json").write_text(json.dumps({"overrides": overrides, "results": merged,
                                                 "speed_on_modal_l4": speeds}, indent=2))
    (out / "table.md").write_text("# Extra baseline: untrained YOLO small at imgsz 1280 (all "
                                  f"other settings locked)\n\n{table}\nSpeed: {speeds}\n")
    print(table)
    print(f"saved {out}")


@app.local_entrypoint()
def eval_trained_val(name: str) -> None:
    """Runs on the Mac: a trained model's best.pt, scored with the SAME ruler as the baseline
    (drone_eval, locked settings), on VAL ONLY (DUT val + clean val + Anti-UAV val).
    Test stays untouched until the final measurement."""
    import json

    import yaml  # type: ignore[import-untyped]

    from drone_eval import scores_table

    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    weights = str(STEP1_RUNS / name / "weights" / "best.pt")
    imgsz = next((e["imgsz"] for e in cfg.get("experiments", {}).values()
                  if e.get("name") == name and "imgsz" in e), cfg["baseline"]["imgsz"])
    overrides = {"models": [weights], "splits": ["val"], "subsets": {"val_clean": "val_clean.txt"},
                 "imgsz": imgsz}
    r = run_baseline_variant.remote(cfg, overrides, f"trained-{name}")
    speeds = {d: {m: s.pop("_speed") for m, s in res.items()} for d, res in r.items()}
    merged = {name: {**r["dut"][weights], **{f"antiuav_{k}": v
                                             for k, v in r["antiuav"][weights].items()}}}
    out = RESULTS_DIR / "09-eval-val" / name
    out.mkdir(parents=True, exist_ok=True)
    table = scores_table(merged)
    (out / "scores.json").write_text(json.dumps({"weights": weights, "imgsz": imgsz,
                                                 "results": merged, "speed": speeds}, indent=2))
    (out / "table.md").write_text(f"# {name} best.pt on VAL (same ruler as the baseline)\n\n"
                                  f"{table}\n")
    print(table)
    print(f"saved {out}")


@app.local_entrypoint()
def draw_trained_antiuav(name: str) -> None:
    """Runs on the Mac: Anti-UAV val picture pages for a trained model (drawn on Modal, CPU);
    download: modal volume get dut /results/trained-<name>-au-report <09-eval-val>/<name>/"""
    import yaml  # type: ignore[import-untyped]

    b = yaml.safe_load(CONFIG_PATH.read_text())["baseline"]
    score_and_draw_antiuav.remote(b["score_conf"], b["iou_hit"], f"baseline-trained-{name}-au",
                                  f"trained-{name}-au-report", f"Anti-UAV val, trained {name}")
    print(f"done: /results/trained-{name}-au-report on the Volume")


@app.function(image=halmstad_image, volumes={VOLUME_ROOT: volume},
              cpu=1, timeout=10 * 60)
def halmstad_description_remote() -> dict:
    """Read Video_dataset_description.xlsx (sessions, distances) before splitting by video."""
    import io
    import zipfile

    import openpyxl  # type: ignore[import-untyped]  # Modal only

    with zipfile.ZipFile(HALMSTAD_ZIP) as zf:
        name = next(n for n in zf.namelist() if n.endswith("Video_dataset_description.xlsx"))
        book = openpyxl.load_workbook(io.BytesIO(zf.read(name)), read_only=True, data_only=True)
    return {ws.title: [[None if c is None else str(c) for c in row]
                       for row in ws.iter_rows(values_only=True)] for ws in book.worksheets}


@app.local_entrypoint()
def halmstad_description() -> None:
    import json
    from datetime import date

    sheets = halmstad_description_remote.remote()
    run_dir = RESULTS_DIR / f"07-halmstad-inspect-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "description.json").write_text(json.dumps(sheets, indent=1))
    for title, rows in sheets.items():
        print(f"== {title}: {len(rows)} rows")
        for row in rows[:8]:
            print(row)


HALMSTAD_ON_VOLUME = Path(VOLUME_ROOT) / "halmstad-yolo"
HALMSTAD_RECIPE = Path(__file__).with_name("recipes") / "halmstad_frames.csv"


def _colour_mad(a: Path, b: Path) -> float:
    """Mean absolute difference of 48x27 colour thumbnails (second opinion on dHash twins)."""
    import cv2
    import numpy as np

    small = [cv2.resize(cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_4), (48, 27),
                        interpolation=cv2.INTER_AREA).astype(np.int16) for p in (a, b)]
    return float(np.abs(small[0] - small[1]).mean())


@app.function(image=halmstad_image, volumes={VOLUME_ROOT: volume}, cpu=4, memory=8192,
              timeout=30 * 60)
def build_halmstad_on_volume(step: int) -> dict:
    """Visible videos -> YOLO train/test (block split by video), twin check test vs train."""
    import io
    import shutil
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict

    import openpyxl  # type: ignore[import-untyped]  # Modal only
    from mcos_decoder import load_groundtruth  # type: ignore[import-not-found]  # Modal only

    from convert_halmstad import convert_video, group_tail_split, parse_video_name
    from dataset_report import nearest
    from drone_data import count_files
    from drone_datacheck import hash_folder

    raw, built = Path("/tmp/h-raw"), Path("/tmp/halmstad-yolo")
    with zipfile.ZipFile(HALMSTAD_ZIP) as zf:
        wanted = [n for n in zf.namelist() if "/Data/Video_V/" in n
                  and n.lower().endswith((".mp4", ".mat"))]
        for n in wanted:
            zf.extract(n, raw)
        sheet = next(n for n in zf.namelist() if n.endswith("Video_dataset_description.xlsx"))
        rows = list(openpyxl.load_workbook(io.BytesIO(zf.read(sheet)), read_only=True)
                    .worksheets[0].iter_rows(values_only=True))
    distance = {(str(r[1]), int(r[2])): str(r[3]) for r in rows[1:]
                if r[0] and str(r[0]).upper() == "V"}
    videos = sorted(p for p in raw.rglob("V_*.mp4"))
    by_class: dict[str, list[int]] = {}
    for v in videos:
        cls, num = parse_video_name(v.stem)
        by_class.setdefault(cls, []).append(num)
    test = group_tail_split({(c, n): distance.get((c, n), "?")
                             for c, nums in by_class.items() for n in nums})

    def one(v: Path) -> dict:
        cls, num = parse_video_name(v.stem)
        split = "test" if (cls, num) in test else "train"
        boxes = load_groundtruth(str(v.with_name(f"{v.stem}_LABELS.mat")))
        r = convert_video(v, boxes, cls, built, split, step)
        return {"split": split, "distance": distance.get((cls, num), "?"), **asdict(r)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(one, videos))

    # twin check: every test frame vs every train frame (dHash), colour as second opinion
    tr_stems, tr_hash = hash_folder(built / "images" / "train")
    te_stems, te_hash = hash_folder(built / "images" / "test")
    dist, idx = nearest(te_hash, tr_hash)
    close = [(te_stems[i], tr_stems[j], int(d)) for i, (d, j) in enumerate(zip(dist, idx))
             if d <= 5]
    confirmed = [(a, b, d) for a, b, d in close
                 if _colour_mad(built / "images" / "test" / f"{a}.jpg",
                                built / "images" / "train" / f"{b}.jpg") < 15]
    if HALMSTAD_ON_VOLUME.exists():
        shutil.rmtree(HALMSTAD_ON_VOLUME)
    shutil.copytree(built, HALMSTAD_ON_VOLUME)
    volume.commit()
    return {"videos": len(videos), "counts": count_files(HALMSTAD_ON_VOLUME, ("train", "test")),
            "twins_dhash_le5": len(close), "twins_confirmed_by_colour": len(confirmed),
            "twin_examples": confirmed[:20], "reports": reports}


@app.local_entrypoint()
def prepare_halmstad() -> None:
    """Runs on the Mac: convert on Modal; frame recipe into git; report outside git."""
    import json
    from collections import Counter
    from datetime import date

    from convert_halmstad import STEP

    r = build_halmstad_on_volume.remote(STEP)
    reps = r["reports"]
    HALMSTAD_RECIPE.parent.mkdir(exist_ok=True)
    HALMSTAD_RECIPE.write_text("split,video,class,distance,frame\n" + "".join(
        f"{x['split']},{x['video']},{x['cls']},{x['distance']},{f}\n"
        for x in reps for f in x["frames"]))
    table = Counter((x["split"], x["cls"], x["distance"]) for x in reps)
    run_dir = RESULTS_DIR / f"10-halmstad-convert-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(json.dumps(r, indent=2, default=str))
    print(f"videos {r['videos']}  counts (images, labels) {r['counts']}")
    for split in ("train", "test"):
        print(split, sorted((c, d, n) for (s, c, d), n in table.items() if s == split))
    print("drone boxes:", {s: sum(x["boxes"] for x in reps if x["split"] == s)
                           for s in ("train", "test")})
    print("length mismatches:", [(x["video"], x["length_mismatch"]) for x in reps
                                 if x["length_mismatch"]][:10])
    print(f"twins test->train: dHash<=5 {r['twins_dhash_le5']}, "
          f"confirmed by colour {r['twins_confirmed_by_colour']}: {r['twin_examples'][:5]}")
    print(f"recipe -> {HALMSTAD_RECIPE}   report -> {run_dir}")


STEP2_RUNS = Path(VOLUME_ROOT) / "runs" / "step2"


@app.function(image=gpu_image, gpu=BASELINE_GPU, cpu=8, memory=32768,
              volumes={VOLUME_ROOT: volume}, timeout=12 * 3600)
def run_train_step2(cfg_t: dict, s2: dict) -> dict:
    """Step 2: DUT train + Anti-UAV train + Halmstad train, fixed epochs, no val per epoch
    (only the final epoch is validated, on DUT clean val, as a sanity check)."""
    import time

    from drone_data import copy_parallel
    from drone_train import (
        check_stop_file,
        thin_per_clip,
        train_full,
        train_list_paths,
        write_train_yaml,
    )

    root = Path("/tmp/data")
    sources = {"dut-yolo": DATASET_ON_VOLUME, "antiuav-yolo": ANTIUAV_ON_VOLUME,
               "halmstad-yolo": HALMSTAD_ON_VOLUME}
    start, n = time.perf_counter(), 0
    for name, src in sources.items():
        extra = ["images/val", "labels/val", "val_clean.txt"] if name == "dut-yolo" else []
        n += copy_parallel(src, root / name, ["images/train", "labels/train", *extra])
    print(f"staged {n} files in {time.perf_counter() - start:.0f} s", flush=True)
    parts = []
    for name in sources:
        stems = sorted(p.stem for p in (root / name / "images" / "train").glob("*.jpg"))
        kept = stems if name == "dut-yolo" else thin_per_clip(stems, s2["thin_every"])
        print(f"{name}: {len(kept)} of {len(stems)} train images", flush=True)
        parts.append((root / name, kept))
    train_list = root / "train_all.txt"
    paths = train_list_paths(parts)
    train_list.write_text("".join(f"{p}\n" for p in paths))
    dut = root / "dut-yolo"
    val = [f"{dut}/{line.strip().removeprefix('./')}"
           for line in (dut / "val_clean.txt").read_text().splitlines() if line.strip()]
    data = write_train_yaml(root, train_list, val)
    STEP2_RUNS.mkdir(parents=True, exist_ok=True)
    stop_file = STEP2_RUNS / f"STOP_{s2['name']}"

    def after_epoch() -> None:
        volume.commit()
        try:
            volume.reload()
        except Exception as error:  # noqa: BLE001  reload refuses while files are open: retry next epoch
            print(f"volume reload skipped: {error!r}", flush=True)
        check_stop_file(stop_file)

    cfg = {**cfg_t, "max_epochs": s2["epochs"]}
    overrides = {k: s2[k] for k in ("imgsz", "batch", "name")} | {"val": False, "patience": 1000}
    summary = train_full(cfg, data, s2["weights"], STEP2_RUNS, device="0",
                         on_epoch_end=after_epoch, overrides=overrides)
    volume.commit()
    return {"name": s2["name"], "train_images": len(paths), **summary}


@app.local_entrypoint()
def train_step2() -> None:
    """Runs on the Mac: spawn step 2 (detached-safe), print the call id, save a summary."""
    import json
    from datetime import date

    import yaml  # type: ignore[import-untyped]

    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    s2 = cfg["step2"]
    call = run_train_step2.with_options(timeout=int(s2["max_hours"] * 3600)).spawn(cfg["train"], s2)
    print(f"step 2: call id {call.object_id} (stop cleanly: empty file "
          f"/runs/step2/STOP_{s2['name']} on the Volume)", flush=True)
    try:
        result = call.get()
    except Exception as error:  # noqa: BLE001  recorded + printed, not hidden
        result = {"error": repr(error)}
    run_dir = RESULTS_DIR / f"13-step2-{date.today().isoformat()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps({"step2": s2, "result": result}, indent=2))
    print(json.dumps(result), flush=True)


@app.function(image=inspect_image, volumes={VOLUME_ROOT: volume}, cpu=1, timeout=10 * 60)
def pack_run_plots(runs: str) -> str:
    """Zip every NON-weight file of a runs folder (csv, png, jpg, yaml) into /results, so the
    Mac downloads one file instead of hundreds (weights stay on the Volume)."""
    import zipfile

    src = Path(VOLUME_ROOT) / runs
    out = Path(VOLUME_ROOT) / "results" / f"{runs.replace('/', '-')}-plots.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
        for path in sorted(src.rglob("*")):
            if path.is_file() and path.suffix != ".pt":
                zf.write(path, path.relative_to(src))
    volume.commit()
    return f"/results/{out.name} ({out.stat().st_size / 1e6:.1f} MB)"


@app.local_entrypoint()
def pack_plots(runs: str = "runs/step1") -> None:
    """Runs on the Mac: `modal run modal_drone.py::pack_plots --runs runs/step1`."""
    print(pack_run_plots.remote(runs))


@app.function(image=gpu_image, gpu=BASELINE_GPU, cpu=4, volumes={VOLUME_ROOT: volume},
              timeout=BASELINE_TIMEOUT_S)
def run_halmstad_test(cfg_b: dict, models: dict[str, int], recipe_csv: str, tag: str) -> dict:
    """FINAL TEST on Halmstad test: each model (weights -> imgsz) predicts once; scored by
    distance + bird/plane/heli alarms; boxes, scores and picture pages saved to the Volume."""
    import json
    import shutil
    from dataclasses import asdict

    import cv2

    from drone_baseline import predict_boxes
    from drone_data import copy_parallel
    from drone_eval import Box, image_key
    from drone_final import run_name
    from drone_halmstad_eval import (
        LOOSE_IOU,
        distractor_alarms,
        drone_scores_by_distance,
        other_line_to_box,
        read_meta,
    )
    from drone_viz import make_visuals

    local, out = Path("/tmp/halmstad-yolo"), Path("/tmp/halmstad-report")
    copy_parallel(HALMSTAD_ON_VOLUME, local, ["images/test", "labels/test", "labels_other/test"])
    paths = sorted((local / "images" / "test").glob("*.jpg"))
    height, width = cv2.imread(str(paths[0])).shape[:2]  # all Halmstad visible videos: 640x512
    others: dict[str, list[tuple[str, Box]]] = {}
    for f in (local / "labels_other" / "test").glob("*.txt"):
        others[f"test/{f.stem}"] = [other_line_to_box(line, width, height)
                                    for line in f.read_text().splitlines() if line.strip()]
    meta = read_meta(recipe_csv)
    report = Path(VOLUME_ROOT) / "results" / f"halmstad-test-{tag}"
    if report.exists():
        shutil.rmtree(report)
    (report / "boxes").mkdir(parents=True)
    gts: dict = {}
    keys = [image_key(str(p)) for p in paths]
    results, all_preds = {}, {}
    for weights, imgsz in models.items():
        name = run_name(weights)  # runs/<run>/weights/best.pt -> <run>
        preds = predict_boxes(weights, paths, {**cfg_b, "imgsz": imgsz}, local, gts)
        all_preds[name] = preds
        (report / "boxes" / f"{name}.json").write_text(json.dumps(
            {k: [[p.box.x1, p.box.y1, p.box.x2, p.box.y2, p.conf] for p in v]
             for k, v in preds.items()}))
        results[name] = {
            "drones_by_distance": {g: asdict(s) for g, s in drone_scores_by_distance(
                gts, preds, meta, cfg_b["score_conf"], cfg_b["iou_hit"]).items()},
            "drones_by_distance_iou01": {g: asdict(s) for g, s in drone_scores_by_distance(
                gts, preds, meta, cfg_b["score_conf"], LOOSE_IOU).items()},
            "lookalike_alarms": distractor_alarms(keys, preds, others, meta, cfg_b["score_conf"]),
        }
    by_size = make_visuals(local, all_preds, out, f"Halmstad test ({tag})", split="test",
                           clean_list=None, conf=cfg_b["score_conf"])
    shutil.copytree(out, report / "visuals")
    (report / "scores.json").write_text(json.dumps({"models": models, "results": results,
                                                    "recall_by_size": by_size}, indent=2))
    volume.commit()
    return results


@app.local_entrypoint()
def halmstad_test(models: str, tag: str) -> None:
    """Runs on the Mac. FINAL TEST ONLY (once, after all choices are made):
    `modal run modal_drone.py::halmstad_test --tag final --models yolo26s.pt:1280,/data/...:1280`
    Download: modal volume get dut /results/halmstad-test-<tag> <results folder>."""
    import json

    import yaml  # type: ignore[import-untyped]

    cfg_b = yaml.safe_load(CONFIG_PATH.read_text())["baseline"]
    pairs = dict(item.rsplit(":", 1) for item in models.split(","))
    r = run_halmstad_test.remote(cfg_b, {w: int(s) for w, s in pairs.items()},
                                 HALMSTAD_RECIPE.read_text(), tag)
    print(json.dumps(r, indent=2))


FINAL_DIR = RESULTS_DIR / "16-final-test"  # no date: the guard must hold on any day


@app.local_entrypoint()
def final_test(confirm: str = "") -> None:
    """Runs on the Mac. THE FINAL TEST, ONCE: untrained / step-1 / step-2 small 1280 on DUT test,
    DUT clean test, Anti-UAV test (one GPU) and Halmstad test (a second GPU, in parallel).
    Refuses without `--confirm once`, if step 2 has not logged all its epochs, or if the final
    folder already exists (a second run would turn test into val)."""
    import json

    import yaml  # type: ignore[import-untyped]

    from drone_final import combine_runs, final_chart, final_table, merge_final

    if confirm != "once":
        raise SystemExit("FINAL TEST runs once. Start it with: --confirm once")
    if FINAL_DIR.exists():
        raise SystemExit(f"{FINAL_DIR} exists: the final test was already run. Not repeating.")
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    s2 = cfg["step2"]
    csv = b"".join(volume.read_file(f"runs/step2/{s2['name']}/results.csv")).decode()
    done = len(csv.strip().splitlines()) - 1
    if done < s2["epochs"]:
        raise SystemExit(f"step 2 has {done} of {s2['epochs']} epochs: wait until it finishes")
    labels = {"yolo26s.pt": "untrained",
              str(STEP1_RUNS / "yolo26s-1280" / "weights" / "best.pt"): "step 1 (DUT only)",
              str(STEP2_RUNS / s2["name"] / "weights" / "last.pt"): "step 2 (all data)",
              str(STEP1_RUNS / "rtdetr-l-adamw" / "weights" / "best.pt"): "RT-DETR (DUT only)"}
    sizes = {w: (cfg["baseline"]["imgsz"] if "rtdetr" in w else s2["imgsz"]) for w in labels}
    calls = [run_baseline_variant.spawn(
        cfg, {"models": [w for w in labels if sizes[w] == size], "splits": ["test"],
              "subsets": {"test_clean": "test_clean.txt"}, "imgsz": size}, f"final-{size}")
        for size in sorted(set(sizes.values()))]
    c_h = run_halmstad_test.spawn(cfg["baseline"], sizes, HALMSTAD_RECIPE.read_text(), "final")
    print(f"final test: DUT+Anti-UAV calls {[c.object_id for c in calls]}, Halmstad call "
          f"{c_h.object_id}", flush=True)
    dut_au, halm = combine_runs(*[c.get() for c in calls]), c_h.get()
    imgsz = sizes
    speeds = {d: {m: s.pop("_speed", None) for m, s in res.items()} for d, res in dut_au.items()}
    rows = merge_final(dut_au, halm, labels)
    FINAL_DIR.mkdir(parents=True)
    (FINAL_DIR / "scores.json").write_text(json.dumps(
        {"labels": labels, "imgsz": imgsz, "rows": rows, "dut_antiuav": dut_au,
         "halmstad": halm, "speed_modal_l4": speeds}, indent=2))
    table = final_table(rows)
    (FINAL_DIR / "table.md").write_text(
        f"# FINAL TEST (run once): small 1280 before -> after, + RT-DETR\n\n{table}\n")
    final_chart(rows, FINAL_DIR / "chart_final.png")
    print(table)
    print(f"saved {FINAL_DIR}; boxes + Halmstad pictures on the Volume: /results/"
          "baseline-final-<imgsz>-dut/-au, halmstad-test-final")
