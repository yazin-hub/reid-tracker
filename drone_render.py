"""drone_render.py - D6.4b: draw the drone tracking result (trail, boxes, state).

WHAT IT DOES
    1. update_trail: remembers the target's last positions (the flight path).
    2. plan_shapes: DECIDES what to draw (pure logic, tested). Targeting-screen look:
         target            -> red corner brackets + tag "TGT  LOCK  0.91" (confidence)
         other confirmed   -> yellow thin brackets, no tag
         unconfirmed       -> nothing (could be a one-frame false alarm)
         target LOST       -> red dashed circle = the search area + "TGT  LOST  0.4s"
         short miss (1-2)  -> nothing extra (no flicker)
       Track numbers are hidden unless the debug switch (show_ids) is on.
    3. hud_text: the top bar, "STATE: LOCKED   TRACK 00:06.0   12 FPS".
    4. draw: paints the fading trail (stopped at the brackets), shapes, optional
       crosshair (switch) and the top bar on a COPY of the frame.
    5. hex_to_bgr: colour picker text "#RRGGBB" -> OpenCV's (blue, green, red).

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
    - Tiny drone hard to see: raise BOX_PAD or target_thickness in Style.
    - Crosshair covers other drones: it is a switch (crosshair: false in config).
"""

import re
from dataclasses import dataclass

import cv2
import numpy as np

import drone_track
import drone_zoom
import tracker

BGR = tuple[int, int, int]
Point = drone_track.Point

BOX_PAD = 6              # px: brackets sit this far outside the drone box
BRACKET_SHARE = 0.3      # each bracket arm = 30% of the box side ...
BRACKET_MIN = 6          # ... but at least this many px (tiny drones)
DASH_DEGREES = 15        # each dash of the LOST circle covers this much of the circle
TEXT_COLOR = (255, 255, 255)
ZONE_GREY = (170, 170, 170)  # debug: where the zoom looked (fix 3)
DARK = (0, 0, 0)         # outline around lines and background behind text
OUTLINE_EXTRA = 2        # px: the dark outline is this much thicker than the line
TRAIL_OPACITY = 0.7      # the trail is slightly see-through
CROSSHAIR_GAP = 20       # px of empty space between the crosshair lines and the brackets
HUD_HEIGHT = 30          # px: the dark top bar
FONT = cv2.FONT_HERSHEY_PLAIN   # thin, technical-looking font
TAG_SCALE = 1.1
TAG_GAP = 12             # px between the brackets and the tag
HUD_SCALE = 1.3
HEX_COLOUR = re.compile(r"#[0-9a-fA-F]{6}")


@dataclass(frozen=True)
class Style:
    """How things look (from config; the app can change them live)."""

    target_color: BGR
    other_color: BGR
    target_thickness: int
    other_thickness: int
    trail_length: int
    show_ids: bool       # debug switch: show ByteTrack numbers
    crosshair: bool      # switch: thin lines across the screen through the target
    show_trail: bool     # switch: the fading flight-path line


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    color: BGR
    thickness: int
    label: str | None
    is_target: bool = False


@dataclass(frozen=True)
class Circle:
    center: Point
    radius: float
    color: BGR
    dashed: bool
    label: str | None


@dataclass(frozen=True)
class Zone:
    """Debug only: a zoom window (fix 3), drawn as a thin grey FULL rectangle so it can never
    be mistaken for a drone's corner brackets."""

    x1: int
    y1: int
    x2: int
    y2: int
    label: str


Shape = Box | Circle | Zone


def zoom_zones(windows: list[drone_zoom.Window]) -> list[Zone]:
    """The windows the zoom looked at this frame -> shapes for the --show-zoom switch."""
    return [Zone(w.x1, w.y1, w.x2, w.y2, "ZOOM") for w in windows]


def update_trail(
    trail: tuple[Point, ...], memory: drone_track.TargetMemory, reset: bool, length: int
) -> tuple[Point, ...]:
    """Add the target's newest position. reset=True when a NEW target was just locked."""
    if memory.target_id is None:
        return ()
    start = () if reset else trail
    if memory.frames_lost > 0 or not memory.centers:
        return start  # no new point while the target is not seen
    return (*start, memory.centers[-1])[-length:]


def plan_shapes(
    tracks: list[tracker.Track],
    confirmed: set[int],
    memory: drone_track.TargetMemory,
    lost_settings: drone_track.LostSettings,
    style: Style,
    video_fps: float,
) -> list[Shape]:
    """Decide what to draw this frame (no pixels touched here)."""
    shapes: list[Shape] = []
    for t in tracks:
        if t.track_id == memory.target_id:
            label = _target_tag(t, memory, lost_settings, style.show_ids)
            shapes.append(_box(t, style.target_color, style.target_thickness, label, True))
        elif t.track_id in confirmed:
            id_text = f"#{t.track_id}" if style.show_ids else None
            shapes.append(_box(t, style.other_color, style.other_thickness, id_text, False))
    if memory.target_id is not None and memory.frames_lost >= lost_settings.grace_frames:
        seconds = memory.frames_lost / video_fps
        shapes.append(Circle(
            center=drone_track.predicted_center(memory, lost_settings),
            radius=drone_track.search_radius(memory, lost_settings),
            color=style.target_color, dashed=True, label=f"TGT  LOST  {seconds:.1f}s",
        ))
    return shapes


def _target_tag(
    track: tracker.Track,
    memory: drone_track.TargetMemory,
    lost_settings: drone_track.LostSettings,
    show_ids: bool,
) -> str:
    """'TGT  LOCK  0.91' (or RE-ACQ just after a real loss; '#7' added in debug)."""
    state = drone_track.track_state(memory, {}, lost_settings)
    word = "RE-ACQ" if state == drone_track.State.REACQUIRED else "LOCK"
    name = f"TGT #{track.track_id}" if show_ids else "TGT"
    return f"{name}  {word}  {track.conf:.2f}"


def _box(
    track: tracker.Track, color: BGR, thickness: int, label: str | None, is_target: bool
) -> Box:
    return Box(track.x1, track.y1, track.x2, track.y2, color, thickness, label, is_target)


def hud_text(
    state: drone_track.State, tracked_frames: int, video_fps: float, measured_fps: float
) -> str:
    """The top bar: state, how long the target has been tracked, processing speed."""
    if tracked_frames > 0:
        minutes, seconds = divmod(tracked_frames / video_fps, 60)
        track = f"{int(minutes):02d}:{seconds:04.1f}"
    else:
        track = "--:--.-"
    return f"STATE: {state.value}   TRACK {track}   {measured_fps:.0f} FPS"


def trail_outside(trail: tuple[Point, ...], box: Box) -> tuple[Point, ...]:
    """Only the trail points outside the brackets, so the line never covers the drone."""
    def inside(point: Point) -> bool:
        x, y = point
        return (box.x1 - BOX_PAD <= x <= box.x2 + BOX_PAD
                and box.y1 - BOX_PAD <= y <= box.y2 + BOX_PAD)
    return tuple(p for p in trail if not inside(p))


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
    hud: str,
    style: Style,
) -> np.ndarray:
    """Paint trail, crosshair, shapes and the top bar on a COPY of the frame."""
    out = frame.copy()
    target = next((s for s in shapes if isinstance(s, Box) and s.is_target), None)
    if style.show_trail:
        visible_trail = trail_outside(trail, target) if target else trail
        _draw_trail(out, visible_trail, style.target_color)
    if style.crosshair and target is not None:
        _draw_crosshair(out, target)
    for shape in shapes:
        if isinstance(shape, Box):
            _draw_brackets(out, shape)
        elif isinstance(shape, Zone):
            _draw_zone(out, shape)
        else:
            _draw_circle(out, shape)
    _draw_hud(out, hud)
    return out


def _line(image: np.ndarray, p: tuple[int, int], q: tuple[int, int], color: BGR,
          thickness: int) -> None:
    """A line with a thin dark outline, so it shows on bright and dark sky."""
    cv2.line(image, p, q, DARK, thickness + OUTLINE_EXTRA, cv2.LINE_AA)
    cv2.line(image, p, q, color, thickness, cv2.LINE_AA)


def _draw_trail(image: np.ndarray, trail: tuple[Point, ...], color: BGR) -> None:
    """Thin see-through line; the newer half is thicker, so it fades into the past."""
    if len(trail) < 2:
        return
    layer = image.copy()
    half = len(trail) // 2
    for i in range(1, len(trail)):
        p = (int(trail[i - 1][0]), int(trail[i - 1][1]))
        q = (int(trail[i][0]), int(trail[i][1]))
        cv2.line(layer, p, q, color, 2 if i > half else 1, cv2.LINE_AA)
    cv2.addWeighted(layer, TRAIL_OPACITY, image, 1 - TRAIL_OPACITY, 0, dst=image)


def _draw_crosshair(image: np.ndarray, box: Box) -> None:
    """Thin lines from the screen edges towards the target, with a gap around it."""
    cx, cy = int((box.x1 + box.x2) / 2), int((box.y1 + box.y2) / 2)
    gap_x = int((box.x2 - box.x1) / 2) + BOX_PAD + CROSSHAIR_GAP
    gap_y = int((box.y2 - box.y1) / 2) + BOX_PAD + CROSSHAIR_GAP
    height, width = image.shape[:2]
    for p, q in (((0, cy), (cx - gap_x, cy)), ((cx + gap_x, cy), (width, cy)),
                 ((cx, HUD_HEIGHT), (cx, cy - gap_y)), ((cx, cy + gap_y), (cx, height))):
        cv2.line(image, p, q, box.color, 1, cv2.LINE_AA)


def _draw_brackets(image: np.ndarray, box: Box) -> None:
    """Four corner brackets around the drone instead of a full rectangle."""
    x1, y1 = int(box.x1) - BOX_PAD, int(box.y1) - BOX_PAD
    x2, y2 = int(box.x2) + BOX_PAD, int(box.y2) + BOX_PAD
    arm = max(BRACKET_MIN, int(BRACKET_SHARE * min(x2 - x1, y2 - y1)))
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        _line(image, (cx, cy), (cx + dx * arm, cy), box.color, box.thickness)
        _line(image, (cx, cy), (cx, cy + dy * arm), box.color, box.thickness)
    if box.label:
        _put_tag(image, box.label, (x2 + TAG_GAP, y1 + 10), box.color)


def _draw_zone(image: np.ndarray, zone: Zone) -> None:
    cv2.rectangle(image, (zone.x1, zone.y1), (zone.x2 - 1, zone.y2 - 1), ZONE_GREY, 1)
    cv2.putText(image, zone.label, (zone.x1 + 3, zone.y1 + 12), cv2.FONT_HERSHEY_PLAIN, 0.8,
                ZONE_GREY, 1, cv2.LINE_AA)


def _draw_circle(image: np.ndarray, circle: Circle) -> None:
    center = (int(circle.center[0]), int(circle.center[1]))
    radius = int(circle.radius)
    if circle.dashed:
        # Draw every other short arc: dash, gap, dash, gap ... around the circle.
        for start in range(0, 360, 2 * DASH_DEGREES):
            cv2.ellipse(image, center, (radius, radius), 0, start, start + DASH_DEGREES,
                        circle.color, 2, cv2.LINE_AA)
    else:
        cv2.circle(image, center, radius, circle.color, 2, cv2.LINE_AA)
    if circle.label:
        _put_tag(image, circle.label, (center[0] + radius + 6, center[1]), circle.color)


def _put_tag(image: np.ndarray, text: str, corner: tuple[int, int], color: BGR) -> None:
    """Small text on a dark background, moved left if it would leave the image."""
    (width, height), _ = cv2.getTextSize(text, FONT, TAG_SCALE, 1)
    x = min(max(corner[0], 0), image.shape[1] - width - 4)
    y = max(corner[1], HUD_HEIGHT + height + 4)
    cv2.rectangle(image, (x - 3, y - height - 4), (x + width + 3, y + 4), DARK, -1)
    cv2.putText(image, text, (x, y), FONT, TAG_SCALE, color, 1, cv2.LINE_AA)


def _draw_hud(image: np.ndarray, text: str) -> None:
    """The dark top bar with the state line, readable on any sky."""
    cv2.rectangle(image, (0, 0), (image.shape[1], HUD_HEIGHT), DARK, -1)
    cv2.putText(image, text, (10, HUD_HEIGHT - 9), FONT, HUD_SCALE, TEXT_COLOR, 1, cv2.LINE_AA)


MAGNIFIER_GAP = 10  # px between the magnifier and the frame edge / top bar


XYXY = tuple[float, float, float, float]


def magnifier_view(memory: drone_track.TargetMemory, tracks: list[tracker.Track],
                   lost: drone_track.LostSettings, tiny_px: float) -> tuple[Point, XYXY | None] | None:
    """Where the magnifier looks, and the target box to draw in it, or None = no magnifier.

    Shown the WHOLE time the target is tiny (seen: on its box; lost: on the guess), so it is
    steady on screen instead of flicking on and off with the zoom."""
    if memory.target_id is None or not memory.centers or memory.size is None:
        return None
    if memory.size >= tiny_px:
        return None  # a normal-size drone is easy to see without a close-up
    seen = next((t for t in tracks if t.track_id == memory.target_id), None)
    if memory.frames_lost == 0 and seen is not None:
        return drone_track.center_of(seen), (seen.x1, seen.y1, seen.x2, seen.y2)
    return drone_track.predicted_center(memory, lost), None


def add_magnifier(drawn: np.ndarray, clean: np.ndarray, center: Point | None, side: int,
                  factor: int, box: XYXY | None = None) -> np.ndarray:
    """Demo switch: the piece around `center`, taken from the clean camera frame (no
    drawings), enlarged `factor` times to `side` px, pasted in the top-right corner of a copy
    of `drawn`; the target box (if given) is drawn inside it. None = unchanged copy."""
    out = drawn.copy()
    if center is None:
        return out
    half = side / factor / 2
    x1, y1 = max(0, round(center[0] - half)), max(0, round(center[1] - half))
    piece = clean[y1:round(center[1] + half), x1:round(center[0] + half)]
    top = HUD_HEIGHT + MAGNIFIER_GAP
    left = out.shape[1] - side - MAGNIFIER_GAP
    if piece.size == 0 or left < 0 or top + side > out.shape[0]:
        return out  # nothing to show, or picture too small: skip rather than crash
    sx, sy = side / piece.shape[1], side / piece.shape[0]
    inset = cv2.resize(piece, (side, side), interpolation=cv2.INTER_CUBIC)
    if box is not None:
        p1 = (round((box[0] - x1) * sx), round((box[1] - y1) * sy))
        p2 = (round((box[2] - x1) * sx), round((box[3] - y1) * sy))
        cv2.rectangle(inset, p1, p2, (0, 0, 255), 2)
    out[top:top + side, left:left + side] = inset
    cv2.rectangle(out, (left - 1, top - 1), (left + side, top + side), ZONE_GREY, 1)
    cv2.putText(out, f"ZOOM x{factor}", (left + 4, top + side - 6), cv2.FONT_HERSHEY_PLAIN,
                1.0, ZONE_GREY, 1, cv2.LINE_AA)
    return out
