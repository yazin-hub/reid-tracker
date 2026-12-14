"""drone_zoom.py - fix 3: a zoomed SECOND LOOK for tiny drones the full picture misses.

WHY
    On 7-drone-distant the detector saw the tiny drone in the full picture in 0 of 12 checked
    frames, but in a zoomed quarter of the picture in 6 of 12 (probe 2026-12-14). Zooming makes
    the drone bigger in pixels, which is what the detector needs.

WHERE TO LOOK (plan_windows), so it only costs time when needed
    LOCKED              -> nowhere extra
    target LOST         -> one window around the predicted spot, every frame
    no target at all    -> a rows x cols scan of the whole picture, every `scan_every` frames
                           (only if `scan` is on; finding F 2026-12-15: ByteTrack drops a new
                           box not seen again on the NEXT frame, so a drone only the scan sees
                           never becomes a track -> the scan costs time and cannot lock)

INPUTS / OUTPUTS
    plan_windows -> list of Window (pixel rectangles). The caller crops each window, runs the
    detector on it, moves the boxes back with shift_back and adds them with merge.

WHAT TO CHECK IF IT BREAKS
    - Boxes in the wrong place: shift_back must add the window's x1/y1.
    - The same drone twice (two tracks): raise dup_iou less / check merge.
    - Too slow: raise scan_every or use a smaller scan (rows/cols).
"""

from dataclasses import dataclass, replace

from drone_track import LostSettings, TargetMemory, predicted_center
from proposer import Detection


@dataclass(frozen=True)
class Window:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class ZoomSettings:
    window: int          # px side of the zoom window around a lost target
    scan_rows: int       # whole-picture scan grid when there is no target
    scan_cols: int
    scan_overlap: float  # share of a tile that overlaps its neighbour (drone on the seam)
    scan_every: int      # scan only every N frames (cost)
    dup_iou: float       # overlap above this = the same drone found twice
    tiny_px: float = 0.0  # zoom only for drones smaller than this (box side, px); 0 = always
    scan: bool = True    # whole-picture scan with no target (finding F: gives no lock -> off)

    def __post_init__(self) -> None:
        if self.scan_every < 1 or self.window < 1 or self.scan_rows < 1 or self.scan_cols < 1:
            raise ValueError("zoom settings: window, scan_rows, scan_cols, scan_every must be >= 1")


def _span(centre: float, size: int, limit: int) -> tuple[int, int]:
    """Start/end of a `size` long piece centred on `centre`, slid to stay inside 0..limit."""
    size = min(size, limit)
    start = round(centre - size / 2)
    start = max(0, min(start, limit - size))
    return start, start + size


def zoom_window(centre: tuple[float, float], size: int, width: int, height: int) -> Window:
    x1, x2 = _span(centre[0], size, width)
    y1, y2 = _span(centre[1], size, height)
    return Window(x1, y1, x2, y2)


def scan_tiles(width: int, height: int, rows: int, cols: int, overlap: float) -> list[Window]:
    """rows x cols tiles covering the picture; each tile a little bigger so neighbours overlap."""
    tile_w = round(width / cols * (1 + overlap))
    tile_h = round(height / rows * (1 + overlap))
    tiles = []
    for r in range(rows):
        for c in range(cols):
            centre = ((c + 0.5) * width / cols, (r + 0.5) * height / rows)
            x1, x2 = _span(centre[0], tile_w, width)
            y1, y2 = _span(centre[1], tile_h, height)
            tiles.append(Window(x1, y1, x2, y2))
    return tiles


def shift_back(found: Detection, window: Window) -> Detection:
    """A box found inside a window -> the same box in picture coordinates."""
    return replace(found, x1=found.x1 + window.x1, y1=found.y1 + window.y1,
                   x2=found.x2 + window.x1, y2=found.y2 + window.y1)


def _iou(a: Detection, b: Detection) -> float:
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter)


def keep_tiny(found: list[Detection], tiny_px: float) -> list[Detection]:
    """Zoom finds bigger than tiny_px are false finds (zoom exists for tiny drones only)."""
    if tiny_px <= 0:
        return list(found)
    return [d for d in found if ((d.x2 - d.x1) * (d.y2 - d.y1)) ** 0.5 < tiny_px]


def merge(full: list[Detection], extra: list[Detection], dup_iou: float) -> list[Detection]:
    """Normal detections + zoom detections that are not the same drone again."""
    kept = list(full)
    for candidate in extra:
        if all(_iou(candidate, k) < dup_iou for k in kept):
            kept.append(candidate)
    return kept


def zoom_needed(memory: TargetMemory) -> bool:
    """The zoom is needed while the target is lost, or when there is no target at all."""
    return memory.target_id is None or memory.frames_lost > 0


def next_hold(left: int, needed: bool, hold: int) -> int:
    """Sticky zoom: frames left to keep zooming. Restarts to `hold` whenever the zoom is
    needed, else counts down, so the zoom does not flick on/off every other frame."""
    return hold if needed else max(0, left - 1)


def plan_windows(memory: TargetMemory, frame_idx: int, width: int, height: int,
                 lost: LostSettings, zoom: ZoomSettings, holding: bool = False) -> list[Window]:
    """Where to take the extra zoomed look this frame (see the module text).

    holding: sticky zoom is on -> keep one window on a LOCKED target too."""
    if memory.target_id is not None:
        if not memory.centers or (memory.frames_lost == 0 and not holding):
            return []
        if zoom.tiny_px > 0 and memory.size is not None and memory.size >= zoom.tiny_px:
            return []  # a normal-size drone: the full picture sees it, zoom only adds noise
        return [zoom_window(predicted_center(memory, lost), zoom.window, width, height)]
    if not zoom.scan or frame_idx % zoom.scan_every:
        return []
    return scan_tiles(width, height, zoom.scan_rows, zoom.scan_cols, zoom.scan_overlap)
