"""drone_track.py - D6: drone tracking logic on top of the detector + ByteTrack.

WHAT IT DOES (built step by step, test-first)
    D6.1 CONFIRM rule ("M of N"): a drone track counts as CONFIRMED only if the
         tracker saw it in at least M of the last N frames (we use 3 of 5).
         One-frame false alarms (the "48" sign) never reach M, so no alarm.
    D6.2 TARGET LOCK: lock automatically on a confirmed drone (the most confident
         if several appear at once), then STAY on it: a more confident drone does
         not steal the lock. Only a click on another drone switches (any detected box:
         the click is the confirmation).
    D6.3 LOST + RE-ACQUIRE (motion only, no appearance): when the target is
         missing, guess where it moved (average speed over the last frames, trusted
         LESS the longer it is lost, so the guess slows down and stops instead of
         running away) and search a circle around the guess. The circle grows with time lost and
         the drone's speed, up to a cap. The CONFIRMED drone closest to the guess
         inside the circle becomes the target again (ByteTrack may have given it
         a new ID). Lost longer than max_lost_frames -> give up (no target).
    D6.4 STATES for the screen: SEARCHING (nothing seen), CONFIRMING (seen, not
         yet M of N), LOCKED (following; a 1-2 frame miss still counts, so the
         box does not flicker), LOST (missing grace_frames or more), REACQUIRED
         (back after a real loss; shown ~1 s, then LOCKED again).
    D6.5 STEP: one video frame through everything, in order: confirm -> follow
         (lost / re-acquire) -> auto-lock or click. Returns a new Tracking.
    Drawing lives in drone_render.py; the video loop in drone_live.py.

INPUTS
    update_history(history, seen_ids, window): the track IDs ByteTrack returned
    in THIS frame, plus the history so far.
    choose_target / click_target: the current target ID (None = no target),
    this frame's tracks (tracker.Track boxes) and the confirmed IDs.
    follow(memory, tracks, confirmed, settings): the TargetMemory from the last
    frame (target ID, its recent centers, frames lost) + this frame's tracks.

OUTPUTS
    update_history -> a NEW history dict {track_id: (seen?, seen?, ...)}, the
    newest frame last, at most `window` entries per ID. The old dict is unchanged.
    confirmed_ids -> the set of IDs seen in at least `need` of those frames.
    choose_target / click_target -> the target ID to follow now, or None.
    follow -> a NEW TargetMemory (seen: center added; missing: frames_lost + 1;
    found again: new ID; lost too long: empty memory = no target).
    track_state -> the State to show on screen this frame.

WHAT TO CHECK IF IT BREAKS
    - A real drone is never confirmed: the detector misses it too often (fewer
      than M hits in N frames). Print the history for that ID; lower M or raise N.
    - False alarms get confirmed: they last 3+ frames. Raise M (e.g. 4 of 5).
    - Confirmation feels late: M frames is the minimum delay (3 frames ~ 0.1 s at 30 FPS).
    - Target jumps to another drone by itself: choose_target got current=None,
      so the lock was lost somewhere upstream. Print the target ID per frame.
    - Click does nothing: the detector found no box there in that frame, or the
      click is farther than click_margin from its box (drone_live prints each click).
    - Lost target never comes back: print predicted_center and search_radius
      each lost frame next to the new boxes. Guess going the wrong way = camera
      moved (pan) or shaky speed; circle too small = raise min_growth/max_radius.
    - Lock jumps to ANOTHER drone that flew near the guess: known limit of
      motion-only re-acquire. Smaller max_radius makes it rarer.
"""

import math
import statistics
from dataclasses import dataclass, field, replace
from enum import Enum

import tracker  # module 3: the Track box type
from select_target import pick_track  # module 4: which box contains a click

History = dict[int, tuple[bool, ...]]
Point = tuple[float, float]


@dataclass(frozen=True)
class LostSettings:
    """How hard to search for a lost target. All in pixels / frames (from config later)."""

    base_radius: float      # circle size right after the drone vanishes
    min_growth: float       # circle growth per lost frame, at least this much
    max_radius: float       # the circle never gets bigger than this
    max_lost_frames: int    # give up after this many frames missing
    speed_window: int       # how many recent centers are used to average the speed
    speed_decay_frames: float  # the guess slows down: it never moves more than speed x this
    grace_frames: int       # missing fewer frames than this still counts as LOCKED
    reacquired_show_frames: int  # how long "RE-ACQUIRED" stays on screen
    size_ratio: float = 0.0  # fix 4: take back only between size/ratio and size*ratio (0 = off)
    single_max_lost: int = 0  # fix 5: until this many lost frames, ONE fitting drone anywhere
    #                           on screen is taken back (camera jump); 0 = off

    def __post_init__(self) -> None:
        if self.size_ratio != 0 and self.size_ratio < 1:
            raise ValueError(f"size_ratio must be 0 (off) or at least 1, got {self.size_ratio}")
        if self.speed_decay_frames <= 0:
            raise ValueError(f"speed_decay_frames must be above 0, got {self.speed_decay_frames}")
        if self.max_lost_frames < 0:
            raise ValueError(f"max_lost_frames must be 0 or more, got {self.max_lost_frames}")


class State(Enum):
    """What the screen says about the target. The value is the text shown."""

    SEARCHING = "SEARCHING"
    CONFIRMING = "CONFIRMING"
    LOCKED = "LOCKED"
    LOST = "LOST"
    REACQUIRED = "RE-ACQUIRED"


@dataclass(frozen=True)
class TargetMemory:
    """What we remember about the target. Frozen: every update makes a new one."""

    target_id: int | None = None          # None = no target
    centers: tuple[Point, ...] = ()       # recent box centers, oldest first
    frames_lost: int = 0                  # 0 = seen in the last frame
    frames_since_return: int | None = None  # None = no real loss since the lock
    size: float | None = None             # fix 4: MIDDLE box side of the recent sightings
    sizes: tuple[float, ...] = ()         # recent box sides (one glitchy box cannot fool size)
    rivals: frozenset[int] = frozenset()  # IDs seen TOGETHER with the target = other objects


def update_history(history: History, seen_ids: set[int], window: int) -> History:
    """Add one frame: True for every ID seen now, False for known IDs not seen.

    IDs whose whole window is False are dropped, so the dict does not grow forever.
    """
    all_ids = set(history) | seen_ids
    new_history: History = {}
    for track_id in all_ids:
        old_flags = history.get(track_id, ())
        flags = (*old_flags, track_id in seen_ids)[-window:]  # keep only the last `window`
        if any(flags):
            new_history[track_id] = flags
    return new_history


def confirmed_ids(history: History, need: int) -> set[int]:
    """IDs seen in at least `need` of the frames kept in their window."""
    return {track_id for track_id, flags in history.items() if sum(flags) >= need}


def choose_target(
    current: int | None, tracks: list[tracker.Track], confirmed: set[int]
) -> int | None:
    """Keep the current target; if there is none, lock the most confident confirmed drone."""
    if current is not None:
        return current  # stay locked: never jump to a "better" drone by ourselves
    candidates = [t for t in tracks if t.track_id in confirmed]
    if not candidates:
        return None
    best = max(candidates, key=lambda t: t.conf)
    return best.track_id


def click_target(
    current: int | None,
    tracks: list[tracker.Track],
    click: tuple[float, float],
    margin: float,
) -> int | None:
    """Switch to the drone under the click; a click on nothing keeps the target.

    Any detected box counts, confirmed or not: the user's click IS the confirmation
    (decided 2026-12-14, waiting for 3 of 5 made small drones slow to select).

    Each box is grown by `margin` pixels on every side first, because a distant
    drone can be only ~15 px wide and is hard to hit exactly.
    """
    clicked = pick_track([_grow(t, margin) for t in tracks], click[0], click[1])
    return clicked if clicked is not None else current


@dataclass(frozen=True)
class PendingClick:
    """A click waiting to be applied: the drone the user SAW under it, and where it was.

    Why wait: a small drone can vanish for a frame or get a new ByteTrack number right
    after the click (seen on multi-drones.mp4, 2026-12-14). The click stays alive for a
    few frames instead of being lost.
    """

    track_id: int        # the drone drawn under the click
    point: Point         # where that drone was (video pixels)
    frames_left: int     # give up when this reaches 0


def aim_click(
    shown: list[tracker.Track], click: tuple[float, float], margin: float, hold: int,
) -> PendingClick | None:
    """Judge the click on the picture the user saw: which detected drone is under it
    (closest wins; confirmed or not, the click is the confirmation).

    None = the click was on empty sky (nothing changes).
    """
    clicked = pick_track([_grow(t, margin) for t in shown], click[0], click[1])
    if clicked is None:
        return None
    return PendingClick(clicked, (float(click[0]), float(click[1])), hold)


def settle_click(
    pending: PendingClick | None, tracks: list[tracker.Track], margin: float,
) -> tuple[Point | None, PendingClick | None]:
    """On a new frame: find the clicked drone again -> (point to give step(), still waiting).

    1. The same ByteTrack number is there -> its center.
    2. Renamed: the drone nearest the click spot -> its center.
    3. No drone detected there -> wait one more frame (until frames_left runs out).
    """
    if pending is None:
        return None, None
    same = next((t for t in tracks if t.track_id == pending.track_id), None)
    if same is None:
        # The NEAREST drone to the click spot (a farther one was picked by mistake once).
        near = pick_track([_grow(t, margin) for t in tracks], pending.point[0], pending.point[1])
        same = next((t for t in tracks if t.track_id == near), None)
    if same is not None:
        return center_of(same), None
    left = pending.frames_left - 1
    return None, (replace(pending, frames_left=left) if left > 0 else None)


def _grow(track: tracker.Track, margin: float) -> tracker.Track:
    """A NEW box, `margin` pixels bigger on every side (the original is unchanged)."""
    return replace(
        track,
        x1=track.x1 - margin, y1=track.y1 - margin,
        x2=track.x2 + margin, y2=track.y2 + margin,
    )


def center_of(track: tracker.Track) -> Point:
    """The middle point of a box."""
    return ((track.x1 + track.x2) / 2, (track.y1 + track.y2) / 2)


def average_velocity(centers: tuple[Point, ...]) -> Point:
    """Average movement per frame: (last - first) / number of steps.

    Averaging over several frames calms the shake of a tiny box. With fewer
    than 2 centers we cannot know the speed, so we assume it stands still.
    """
    if len(centers) < 2:
        return (0.0, 0.0)
    steps = len(centers) - 1
    (first_x, first_y), (last_x, last_y) = centers[0], centers[-1]
    return ((last_x - first_x) / steps, (last_y - first_y) / steps)


def predicted_center(memory: TargetMemory, settings: LostSettings) -> Point:
    """Where the target should be now: last center + a SLOWING move along its speed.

    Full speed for t lost frames would move speed x t, which runs away when the
    speed estimate is a little wrong (a hovering drone's box wobbles). Instead the
    move is speed x tau x (1 - e^(-t / tau)), tau = speed_decay_frames: at first
    almost full speed, then slower, never more than speed x tau in total.
    """
    if not memory.centers:
        raise ValueError("predicted_center needs at least one seen center")
    last_x, last_y = memory.centers[-1]
    speed_x, speed_y = average_velocity(memory.centers)
    tau = settings.speed_decay_frames
    travelled = tau * (1 - math.exp(-memory.frames_lost / tau))  # "effective frames" moved
    return (last_x + speed_x * travelled, last_y + speed_y * travelled)


def search_radius(memory: TargetMemory, settings: LostSettings) -> float:
    """Circle size: grows by the drone's speed (at least min_growth) per lost frame, capped."""
    speed = math.hypot(*average_velocity(memory.centers))
    growth = max(settings.min_growth, speed)
    return min(settings.max_radius, settings.base_radius + growth * memory.frames_lost)


def follow(
    memory: TargetMemory,
    tracks: list[tracker.Track],
    confirmed: set[int],
    settings: LostSettings,
) -> TargetMemory:
    """One frame of following the target: seen, still lost, found again, or given up."""
    if memory.target_id is None:
        return memory  # nothing to follow; choose_target picks a new one
    seen = next((t for t in tracks if t.track_id == memory.target_id), None)
    if seen is not None and not _size_fits(seen, memory, settings):
        seen = None  # our number jumped onto a much bigger/smaller thing: not our drone
    if seen is not None:
        recent = (*memory.centers, center_of(seen))[-settings.speed_window:]
        together = _seen_with(seen, tracks, confirmed)
        sizes = (*memory.sizes, size_of(seen))[-settings.speed_window:]
        return replace(
            memory, centers=recent, frames_lost=0,
            frames_since_return=_since_return(memory, settings),
            size=statistics.median(sizes), sizes=sizes, rivals=memory.rivals | together,
        )

    lost = replace(memory, frames_lost=memory.frames_lost + 1, frames_since_return=None)
    if lost.frames_lost > settings.max_lost_frames:
        return TargetMemory()  # give up honestly: no target
    fitting = [t for t in tracks if _could_be_target(t, lost, confirmed, settings)]
    found = _closest_in_circle(lost, fitting, settings) or _only_one(lost, fitting, settings)
    if found is None:
        return lost
    # Found again (maybe with a new ID). Start the speed fresh: the old centers
    # are from before the gap, so they would give a wrong per-frame speed.
    # This frame is also a "seen together" frame: record the other confirmed drones (finding D).
    return TargetMemory(
        found.track_id, (center_of(found),), 0, _since_return(lost, settings),
        size=size_of(found), sizes=(size_of(found),),
        rivals=lost.rivals | _seen_with(found, tracks, confirmed),
    )


def _seen_with(target: tracker.Track, tracks: list[tracker.Track],
               confirmed: set[int]) -> frozenset[int]:
    """Other CONFIRMED drones in this frame = different objects (rivals). Unconfirmed boxes
    are not counted: ByteTrack sometimes gives our own drone a 2nd ID for a moment (the
    "any box is a rival" change was reverted 2026-12-14 for that reason)."""
    return frozenset(t.track_id for t in tracks if t.track_id in confirmed) - {target.track_id}


def size_of(track: tracker.Track) -> float:
    """Box side in pixels (square root of the area), so wide and tall boxes compare fairly."""
    return math.sqrt(max(track.x2 - track.x1, 0.0) * max(track.y2 - track.y1, 0.0))


def _could_be_target(track: tracker.Track, memory: TargetMemory, confirmed: set[int],
                     settings: LostSettings) -> bool:
    """Confirmed, not a rival (seen together with our drone = a different object), and
    (fix 4) of similar size."""
    if track.track_id not in confirmed or track.track_id in memory.rivals:
        return False
    return _size_fits(track, memory, settings)


def _size_fits(track: tracker.Track, memory: TargetMemory, settings: LostSettings) -> bool:
    """Fix 4: between size/ratio and size*ratio of the remembered (middle) size."""
    if settings.size_ratio <= 0 or memory.size is None or memory.size <= 0:
        return True
    ratio = size_of(track) / memory.size
    return 1 / settings.size_ratio <= ratio <= settings.size_ratio


def _only_one(memory: TargetMemory, fitting: list[tracker.Track],
              settings: LostSettings) -> tracker.Track | None:
    """Fix 5: right after the loss, exactly ONE fitting drone anywhere = ours (camera jump)."""
    if memory.frames_lost > settings.single_max_lost or len(fitting) != 1:
        return None
    return fitting[0]


def _since_return(before: TargetMemory, settings: LostSettings) -> int | None:
    """Count frames since the target came back from a REAL loss (None = no such return).

    A miss shorter than grace_frames is a detector blink, not a real loss.
    """
    if before.frames_lost >= settings.grace_frames:
        return 0  # just came back from a real loss
    if before.frames_since_return is None:
        return None
    return before.frames_since_return + 1


def track_state(memory: TargetMemory, history: History, settings: LostSettings) -> State:
    """The state to show on screen this frame."""
    if memory.target_id is None:
        return State.CONFIRMING if history else State.SEARCHING
    if memory.frames_lost >= settings.grace_frames:
        return State.LOST
    since = memory.frames_since_return
    if since is not None and since < settings.reacquired_show_frames:
        return State.REACQUIRED
    return State.LOCKED


def _closest_in_circle(
    memory: TargetMemory,
    tracks: list[tracker.Track],
    settings: LostSettings,
) -> tracker.Track | None:
    """The (already filtered) drone closest to the guess, if it is inside the search circle."""
    guess = predicted_center(memory, settings)
    radius = search_radius(memory, settings)
    best: tracker.Track | None = None
    best_distance = radius
    for t in tracks:
        distance = math.dist(center_of(t), guess)
        if distance <= best_distance:
            best, best_distance = t, distance
    return best


@dataclass(frozen=True)
class ConfirmSettings:
    """The M-of-N confirm rule and the click margin (from config)."""

    need: int            # M: sightings needed ...
    window: int          # N: ... in this many recent frames
    click_margin: float  # px around a drone box that still counts as a click on it

    def __post_init__(self) -> None:
        if not 1 <= self.need <= self.window:
            raise ValueError(
                f"confirm_need must be 1..confirm_window, got {self.need} of {self.window}")


@dataclass(frozen=True)
class Tracking:
    """Everything the logic remembers between frames. Frozen: step() makes a new one."""

    history: History = field(default_factory=dict)
    confirmed: frozenset[int] = frozenset()
    memory: TargetMemory = TargetMemory()
    new_lock: bool = False   # True on the frame a NEW target was locked (trail restarts)


def step(
    tracking: Tracking,
    tracks: list[tracker.Track],
    click: tuple[float, float] | None,
    confirm: ConfirmSettings,
    lost: LostSettings,
) -> Tracking:
    """One frame: confirm -> follow the target -> auto-lock or click."""
    history = update_history(tracking.history, {t.track_id for t in tracks}, confirm.window)
    confirmed = confirmed_ids(history, confirm.need)
    memory = follow(tracking.memory, tracks, confirmed, lost)
    if click is not None:
        wanted = click_target(memory.target_id, tracks, click, confirm.click_margin)
    else:
        wanted = choose_target(memory.target_id, tracks, confirmed)
    new_lock = wanted != memory.target_id
    if new_lock:
        memory = _start_memory(wanted, tracks, confirmed)
    return Tracking(history, frozenset(confirmed), memory, new_lock)


def _start_memory(target_id: int | None, tracks: list[tracker.Track],
                  confirmed: set[int]) -> TargetMemory:
    """Fresh memory for a newly locked target: its current center, and the other confirmed
    drones seen with it on this lock frame as rivals (finding D)."""
    seen = next((t for t in tracks if t.track_id == target_id), None)
    if target_id is None or seen is None:
        return TargetMemory()
    return TargetMemory(target_id, (center_of(seen),), size=size_of(seen),
                        sizes=(size_of(seen),), rivals=_seen_with(seen, tracks, confirmed))
