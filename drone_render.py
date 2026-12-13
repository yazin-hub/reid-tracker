"""drone_render.py - D6.4b: draw the drone tracking result (trail, boxes, state).

WHAT IT DOES
    1. update_trail: remembers the target's last positions (the flight path).
    2. plan_shapes: DECIDES what to draw (pure logic, tested):
         target            -> red thick box, label "TARGET"
         other confirmed   -> yellow thin box, no label
         unconfirmed       -> nothing (could be a one-frame false alarm)
         target LOST       -> red dashed circle = the search area at the guess
         short miss (1-2)  -> nothing extra (no flicker)
       Track numbers are hidden unless the debug switch (show_ids) is on.
    3. draw: paints those shapes, the trail and the state text on a COPY of the frame.
    4. hex_to_bgr: colour picker text "#RRGGBB" -> OpenCV's (blue, green, red).

INPUTS
    tracks + confirmed IDs + TargetMemory (from drone_track.py), LostSettings, Style.

OUTPUTS
    plan_shapes -> list of Box / Circle; draw -> a new image (the input is unchanged).

WHAT TO CHECK IF IT BREAKS
    - Colours look swapped (red shows blue): a colour was given as RGB, not BGR.
      Use hex_to_bgr for anything that comes from a colour picker.
    - No red box but state says LOCKED: the target was missed this frame
      (1-2 frame miss is allowed); check that the target ID is in `tracks`.
    - Circle in the wrong place: print predicted_center; camera pan breaks the guess.
    - Tiny drone box hard to see: raise BOX_PAD or the thickness in Style.
"""

import re
from dataclasses import dataclass

import cv2
import numpy as np

import drone_track
import tracker

BGR = tuple[int, int, int]
Point = drone_track.Point

BOX_PAD = 4            # px: draw boxes a bit bigger so a 15 px drone stays visible
TRAIL_DOT_RADIUS = 2   # px
DASH_DEGREES = 15      # each dash of the LOST circle covers this much of the circle
TEXT_COLOR = (255, 255, 255)
OUTLINE_COLOR = (0, 0, 0)   # dark edge around every box: visible on bright sky too
OUTLINE_EXTRA = 2           # px: the dark edge is this much thicker than the box line
BAND_COLOR = (0, 0, 0)      # dark band behind the state text
FONT = cv2.FONT_HERSHEY_SIMPLEX
HEX_COLOUR = re.compile(r"#[0-9a-fA-F]{6}")


@dataclass(frozen=True)
class Style:
    """How things look. All from config later; the app can change them live."""

    target_color: BGR
    other_color: BGR
    target_thickness: int
    other_thickness: int
    trail_length: int
    show_ids: bool       # debug switch: show ByteTrack numbers


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    color: BGR
    thickness: int
    label: str | None


@dataclass(frozen=True)
class Circle:
    center: Point
    radius: float
    color: BGR
    dashed: bool
    label: str | None


Shape = Box | Circle


def update_trail(
    trail: tuple[Point, ...], memory: drone_track.TargetMemory, reset: bool, length: int
) -> tuple[Point, ...]:
    """Add the target's newest position. reset=True when a NEW target was just locked."""
    if memory.target_id is None:
        return ()
    start = () if reset else trail
    if memory.frames_lost > 0 or not memory.centers:
        return start  # no new dot while the target is not seen
    return (*start, memory.centers[-1])[-length:]


def plan_shapes(
    tracks: list[tracker.Track],
    confirmed: set[int],
    memory: drone_track.TargetMemory,
    lost_settings: drone_track.LostSettings,
    style: Style,
) -> list[Shape]:
    """Decide what to draw this frame (no pixels touched here)."""
    shapes: list[Shape] = []
    for t in tracks:
        if t.track_id == memory.target_id:
            label = f"TARGET {t.track_id}" if style.show_ids else "TARGET"
            shapes.append(_box(t, style.target_color, style.target_thickness, label))
        elif t.track_id in confirmed:
            id_text = str(t.track_id) if style.show_ids else None
            shapes.append(_box(t, style.other_color, style.other_thickness, id_text))
    if memory.target_id is not None and memory.frames_lost >= lost_settings.grace_frames:
        shapes.append(Circle(
            center=drone_track.predicted_center(memory),
            radius=drone_track.search_radius(memory, lost_settings),
            color=style.target_color, dashed=True, label="LOST",
        ))
    return shapes


def _box(track: tracker.Track, color: BGR, thickness: int, label: str | None) -> Box:
    return Box(track.x1, track.y1, track.x2, track.y2, color, thickness, label)


def hex_to_bgr(text: str) -> BGR:
    """'#FF0000' (red, as colour pickers give it) -> (0, 0, 255) for OpenCV."""
    if not HEX_COLOUR.fullmatch(text):
        raise ValueError(f"bad colour {text!r}: expected '#RRGGBB', e.g. '#FF0000'")
    red, green, blue = (int(text[i:i + 2], 16) for i in (1, 3, 5))
    return (blue, green, red)


def draw(
    frame: np.ndarray,
    shapes: list[Shape],
    trail: tuple[Point, ...],
    state: drone_track.State,
    style: Style,
) -> np.ndarray:
    """Paint trail, shapes and the state text on a COPY of the frame."""
    out = frame.copy()
    for x, y in trail:
        cv2.circle(out, (int(x), int(y)), TRAIL_DOT_RADIUS, style.target_color, -1)
    for shape in shapes:
        if isinstance(shape, Box):
            _draw_box(out, shape)
        else:
            _draw_circle(out, shape)
    _draw_state(out, state.value)
    return out


def _draw_state(image: np.ndarray, text: str) -> None:
    """State text on a dark band, readable on any sky."""
    (width, height), _ = cv2.getTextSize(text, FONT, 0.8, 2)
    cv2.rectangle(image, (0, 0), (width + 20, height + 20), BAND_COLOR, -1)
    cv2.putText(image, text, (10, height + 10), FONT, 0.8, TEXT_COLOR, 2)


def _draw_box(image: np.ndarray, box: Box) -> None:
    top_left = (int(box.x1) - BOX_PAD, int(box.y1) - BOX_PAD)
    bottom_right = (int(box.x2) + BOX_PAD, int(box.y2) + BOX_PAD)
    cv2.rectangle(image, top_left, bottom_right, OUTLINE_COLOR, box.thickness + OUTLINE_EXTRA)
    cv2.rectangle(image, top_left, bottom_right, box.color, box.thickness)
    if box.label:
        _put_label(image, box.label, top_left, box.color)


def _draw_circle(image: np.ndarray, circle: Circle) -> None:
    center = (int(circle.center[0]), int(circle.center[1]))
    radius = int(circle.radius)
    if circle.dashed:
        # Draw every other short arc: dash, gap, dash, gap ... around the circle.
        for start in range(0, 360, 2 * DASH_DEGREES):
            cv2.ellipse(image, center, (radius, radius), 0, start, start + DASH_DEGREES,
                        circle.color, 2)
    else:
        cv2.circle(image, center, radius, circle.color, 2)
    if circle.label:
        corner = (center[0] - radius, center[1] - radius)
        _put_label(image, circle.label, corner, circle.color)


def _put_label(image: np.ndarray, text: str, corner: tuple[int, int], color: BGR) -> None:
    """Text just above a shape (kept inside the image at the top edge)."""
    x, y = corner
    cv2.putText(image, text, (max(x, 0), max(y - 6, 15)), FONT, 0.5, color, 2)
