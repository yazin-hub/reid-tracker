"""web_report.py - turn one run's frames.csv into a report a person can read.

WHAT IT DOES
    frames.csv has one row per page the tracker LOOKED AT (with Real time on, pages are
    skipped: a row covers its page up to the next row's page). From it:
      timeline  coloured blocks: which state, from which page to which page
      summary   share of time per state, times lost / found again, longest loss, ...
      events    the story in plain words with times ("0:04.0 lost the target")
      verdict   one sentence for the top of the page

WHAT TO CHECK IF IT BREAKS
    - Times wrong: fps comes from the saved video (tracked.mp4); 30 if it cannot be read.
    - No report: frames.csv is written when the run ENDS (also on Stop / a crash).
"""

import csv
from pathlib import Path
from typing import Any

import cv2

Row = dict[str, str]
FOLLOWED = ("LOCKED", "RE-ACQUIRED")  # states where the target is being followed
DEFAULT_FPS = 30.0
CONFIRM_TEXT = "Drone seen: checking it is real (must show in 3 of 5 pages)"


def page(r: Row) -> int:
    return int(r["frame"])


def target(r: Row) -> int | None:
    return int(r["target_id"]) if r.get("target_id") else None


def clock(pages: float, fps: float) -> str:
    minutes, seconds = divmod(pages / fps, 60)
    return f"{int(minutes)}:{seconds:04.1f}"


def timeline(rows: list[Row], last_page: int) -> list[dict[str, Any]]:
    """Blocks of one state; each row lasts until the next row's page (end = not included)."""
    blocks: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        end = page(rows[i + 1]) if i + 1 < len(rows) else last_page + 1
        if blocks and blocks[-1]["state"] == r["state"]:
            blocks[-1] = {**blocks[-1], "end": end}
        else:
            blocks.append({"state": r["state"], "start": page(r), "end": end})
    return blocks


def summary(rows: list[Row], fps: float) -> dict[str, Any]:
    if not rows:
        return {"pages": 0, "seconds": 0.0, "pages_looked_at": 0, "share": {},
                "followed_share": 0.0, "times_lost": 0, "times_found_again": 0,
                "longest_lost_s": 0.0, "target_numbers": [], "end_state": None}
    pages = page(rows[-1]) + 1
    blocks = timeline(rows, pages - 1)
    covered: dict[str, int] = {}
    for b in blocks:
        covered[b["state"]] = covered.get(b["state"], 0) + b["end"] - b["start"]
    share = {state: round(100 * n / pages, 1) for state, n in covered.items()}
    lost = [b["end"] - b["start"] for b in blocks if b["state"] == "LOST"]
    return {
        "pages": pages,
        "seconds": round(pages / fps, 1),
        "pages_looked_at": len(rows),
        "share": share,
        "followed_share": round(sum(share.get(s, 0.0) for s in FOLLOWED), 1),
        "times_lost": len(lost),
        "times_found_again": sum(b["state"] == "RE-ACQUIRED" for b in blocks),
        "longest_lost_s": round(max(lost, default=0) / fps, 1),
        "target_numbers": sorted({t for r in rows if (t := target(r)) is not None}),
        "end_state": rows[-1]["state"],
    }


def found_again_text(r: Row, before: Row, lost_since: int | None, fps: float) -> str:
    text = "Found it again"
    if lost_since is not None:
        seconds = (page(r) - lost_since) / fps
        text += f" after {seconds:.1f} s" if seconds >= 0.1 else " after a moment"
    if target(r) != target(before):
        text += f", under a new number #{target(r)}"
    return text


def event_text(r: Row, before: Row | None, lost_since: int | None, fps: float) -> str | None:
    """What changed on this row, in plain words (None = nothing worth telling)."""
    state, old = r["state"], None if before is None else before["state"]
    if state == old:
        if state == "LOCKED" and before is not None and target(r) != target(before):
            # a click, a renumbering or the single-drone rule: the CSV cannot tell which
            return (f"Target number changed #{target(before)} → #{target(r)} "
                    "(renumbered, a click, or another object taken; check the video)")
        return None
    if state == "CONFIRMING":
        return CONFIRM_TEXT
    if state == "SEARCHING":
        if old == "CONFIRMING":
            return "Not confirmed (seen in fewer than 3 of 5 pages): searching again"
        return "No drone in view: searching"
    if state == "LOST":
        return f"Lost the target (drone #{target(r)}): looking where it should be"
    if state == "RE-ACQUIRED" or (state == "LOCKED" and old == "LOST"):
        return found_again_text(r, before or r, lost_since, fps)
    if state == "LOCKED" and old != "RE-ACQUIRED":
        return f"Locked on drone #{target(r)}"
    return None


def events(rows: list[Row], fps: float) -> list[dict[str, Any]]:
    out, before, lost_since = [], None, None
    for r in rows:
        text = event_text(r, before, lost_since, fps)
        if text is not None:
            out.append({"time": clock(page(r), fps), "page": page(r),
                        "state": r["state"], "text": text})
        if r["state"] == "LOST" and (before is None or before["state"] != "LOST"):
            lost_since = page(r)
        elif r["state"] != "LOST":
            lost_since = None
        before = r
    return out


def times(n: int) -> str:
    return f"{n} time" if n == 1 else f"{n} times"


def verdict(s: dict[str, Any]) -> str:
    if not s["pages"]:
        return "Nothing was tracked in this run."
    return (f"Followed the target for {s['followed_share']:.0f}% of the clip; "
            f"lost it {times(s['times_lost'])}, found it again "
            f"{times(s['times_found_again'])}. At the end: {s['end_state']}.")


def video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    cap.release()
    return fps if fps and fps > 0 else DEFAULT_FPS


def build(folder: Path, video_name: str) -> dict[str, Any] | None:
    """The whole report for one run folder, or None when there is no frames.csv."""
    frames = folder / "frames.csv"
    if not frames.is_file():
        return None
    with open(frames, newline="") as f:
        rows = list(csv.DictReader(f))
    fps = video_fps(folder / video_name)
    s = summary(rows, fps)
    return {"fps": fps, "video": video_name, "summary": s, "verdict": verdict(s),
            "timeline": timeline(rows, s["pages"] - 1), "events": events(rows, fps)}
