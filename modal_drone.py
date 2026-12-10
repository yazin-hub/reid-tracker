"""modal_drone.py - drone steps that need the cloud (Modal). Kept THIN on purpose: the logic
lives in tested Mac modules (convert_voc.py, drone_data.py); this file only wires them up.

prepare_dut (CPU only, no GPU)
    Downloads the official DUT Anti-UAV detection zips from Google Drive straight to Modal,
    rebuilds the YOLO dataset with OUR convert_voc.py, adds the clean lists sent from the Mac,
    and saves it on the Volume "dut" at /data/dut-yolo. Then the Mac compares counts and the
    label fingerprint with its own copy: equal fingerprint = identical dataset.
    Why not upload from the Mac: the home connection dropped twice during 1.4 GB uploads.

USAGE
    .venv/bin/modal run modal_drone.py::prepare_dut
"""

from __future__ import annotations

from pathlib import Path

import modal

from drone_data import SPLITS

APP_NAME = "drone-detector"
VOLUME_ROOT = "/data"
DATASET_ON_VOLUME = Path(VOLUME_ROOT) / "dut-yolo"
LOCAL_DATASET = Path("~/Desktop/omokai/dut-yolo").expanduser()
PREPARE_TIMEOUT_S = 30 * 60  # hard stop: a stuck download can never run up a bill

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
