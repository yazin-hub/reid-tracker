"""web_report.py - turn one run's frames.csv into a report a person can read.

WHAT IT DOES
    clicks.csv (if there) lists the user's clicks: they become events, and a number
    change just after a click is called "your click" instead of a guess.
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
CLICK_WINDOW = 15  # pages after a click in which a new target counts as "your click"
                   # (drone_live keeps a click alive for click_hold_frames = 10 + slack)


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


def summary(rows: list[Row], fps: float, clicks: list[Row] | None = None) -> dict[str, Any]:
    if not rows:
        return {"pages": 0, "seconds": 0.0, "pages_looked_at": 0, "share": {},
                "followed_share": 0.0, "times_lost": 0, "times_found_again": 0,
                "longest_lost_s": 0.0, "target_numbers": [], "end_state": None,
                "clicks": len(clicks or [])}
    pages = page(rows[-1]) + 1
    blocks = timeline(rows, pages - 1)
    covered: dict[str, int] = {}
    for b in blocks:
        covered[b["state"]] = covered.get(b["state"], 0) + b["end"] - b["start"]
    counted = pages - page(rows[0])  # pages before the first CSV row were never looked at
    share = {state: round(100 * n / counted, 1) for state, n in covered.items()}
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
        "clicks": len(clicks or []),
    }


def found_again_text(r: Row, before: Row, lost_since: int | None, fps: float) -> str:
    text = "Found it again"
    if lost_since is not None:
        seconds = (page(r) - lost_since) / fps
        text += f" after {seconds:.1f} s" if seconds >= 0.1 else " after a moment"
    if target(r) != target(before):
        text += f", under a new number #{target(r)}"
    return text


def after_click(clicks: list[Row], at: int) -> bool:
    """Was there a click on a drone in the CLICK_WINDOW pages before page `at`?"""
    return any(c.get("aimed_id") and page(c) <= at <= page(c) + CLICK_WINDOW for c in clicks)


def click_text(c: Row) -> str:
    if c.get("aimed_id"):
        return f"You clicked on drone #{c['aimed_id']}"
    return "You clicked on empty sky: nothing changed"


def event_text(r: Row, before: Row | None, lost_since: int | None, fps: float,
               clicks: list[Row]) -> str | None:
    """What changed on this row, in plain words (None = nothing worth telling)."""
    state, old = r["state"], None if before is None else before["state"]
    clicked = after_click(clicks, page(r))
    if state == old:
        if state == "LOCKED" and before is not None and target(r) != target(before):
            if clicked:
                return f"Now following drone #{target(r)} (your click)"
            # a renumbering or the single-drone rule: the CSV cannot tell which
            return (f"Target number changed #{target(before)} → #{target(r)} "
                    "(renumbered, or another object taken; check the video)")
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
        return f"Locked on drone #{target(r)}" + (" (your click)" if clicked else "")
    return None


class EventFeed:
    """Rows in one at a time -> events out. Used for the report AND live on the web page,
    so both tell the same story. Remembers the row before and when the loss started."""

    def __init__(self, fps: float, clicks: list[Row] | None = None) -> None:
        self.fps = fps
        self.clicks = clicks or []
        self._before: Row | None = None
        self._lost_since: int | None = None

    def add(self, r: Row) -> list[dict[str, Any]]:
        before = self._before
        text = event_text(r, before, self._lost_since, self.fps, self.clicks)
        if r["state"] == "LOST" and (before is None or before["state"] != "LOST"):
            self._lost_since = page(r)
        elif r["state"] != "LOST":
            self._lost_since = None
        self._before = r
        if text is None:
            return []
        return [{"time": clock(page(r), self.fps), "page": page(r),
                 "state": r["state"], "text": text}]


def events(rows: list[Row], fps: float, clicks: list[Row] | None = None) -> list[dict[str, Any]]:
    """State changes and clicks, in page order (a click before what it caused)."""
    clicks = clicks or []
    out = [{"time": clock(page(c), fps), "page": page(c), "state": "CLICK",
            "text": click_text(c)} for c in clicks]
    feed = EventFeed(fps, clicks)
    for r in rows:
        out += feed.add(r)
    return sorted(out, key=lambda e: (e["page"], e["state"] != "CLICK"))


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


class ReportError(Exception):
    """frames.csv or clicks.csv cannot be read (cut short, wrong columns, not numbers)."""


def build(folder: Path, video_name: str) -> dict[str, Any] | None:
    """The whole report for one run folder, or None when there is no frames.csv."""
    frames = folder / "frames.csv"
    if not frames.is_file():
        return None
    rows = read_rows(frames)
    clicks = read_rows(folder / "clicks.csv") if (folder / "clicks.csv").is_file() else []
    fps = video_fps(folder / video_name)
    try:
        s = summary(rows, fps, clicks)
        return {"fps": fps, "video": video_name, "summary": s, "verdict": verdict(s),
                "timeline": timeline(rows, s["pages"] - 1), "events": events(rows, fps, clicks)}
    except (ValueError, KeyError, TypeError) as error:  # e.g. a run killed mid-write
        raise ReportError(f"frames.csv or clicks.csv is damaged ({type(error).__name__}: "
                          f"{error}) - open the raw file to check it") from error


def read_rows(path: Path) -> list[Row]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
