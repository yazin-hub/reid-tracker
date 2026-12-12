"""drone_halmstad_eval.py - score a model on the Halmstad TEST split (our ruler, drone_eval).

Two questions the other test sets cannot answer:
1. DISTANCE: drone recall/precision on DRONE videos, per CLOSE / MEDIUM / DISTANT (description
   sheet, via recipes/halmstad_frames.csv).
2. LOOK-ALIKES: on BIRD / AIRPLANE / HELICOPTER videos the label is empty ("no drone"), so every
   box >= conf is a false alarm. Per class: share of frames with an alarm, and how many alarms
   sit ON the bird/plane/heli (its box from labels_other/, IoU >= ON_OBJECT_IOU) = the model
   mistook that object for a drone, vs a random alarm elsewhere.
Caveat: Halmstad test shares recording sites with train ("same places, new flights").
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from drone_eval import (
    DEFAULT_CONF,
    IOU_HIT,
    Box,
    Pred,
    Scores,
    evaluate,
    iou,
    yolo_line_to_box,
)

LOOSE_IOU = 0.1  # Halmstad labels are loose (~3.8x the drone area): also report "on the drone"
ON_OBJECT_IOU = 0.1  # a "drone" box overlapping the bird/plane this much = it boxed that object
Meta = Mapping[str, tuple[str, str]]  # video -> (class, distance)


def video_of(key: str) -> str:
    """'test/V_DRONE_017_0030' -> 'V_DRONE_017'."""
    return key.split("/", 1)[1].rsplit("_", 1)[0]


def read_meta(recipe_csv: str, split: str = "test") -> dict[str, tuple[str, str]]:
    """video -> (class, distance) for one split of recipes/halmstad_frames.csv."""
    out = {}
    for line in recipe_csv.splitlines()[1:]:
        s, video, cls, distance, _ = line.split(",")
        if s == split:
            out[video] = (cls, distance)
    return out


def other_line_to_box(line: str, width: int, height: int) -> tuple[str, Box]:
    """'BIRD xc yc w h' (labels_other/) -> ('BIRD', pixel box)."""
    cls, rest = line.split(" ", 1)
    return cls, yolo_line_to_box(f"0 {rest}", width, height)


def drone_scores_by_distance(gts: Mapping[str, Sequence[Box]],
                             preds: Mapping[str, Sequence[Pred]], meta: Meta,
                             conf: float = DEFAULT_CONF, iou_hit: float = IOU_HIT
                             ) -> dict[str, Scores]:
    """Scores on DRONE videos only, per distance and 'all'."""
    groups: dict[str, list[str]] = {}
    for key in sorted(gts):
        cls, distance = meta[video_of(key)]
        if cls == "DRONE":
            groups.setdefault(distance, []).append(key)
            groups.setdefault("all", []).append(key)
    return {g: evaluate([(gts[k], preds.get(k, [])) for k in keys], conf, iou_hit)
            for g, keys in groups.items()}


def distractor_alarms(keys: Sequence[str], preds: Mapping[str, Sequence[Pred]],
                      others: Mapping[str, Sequence[tuple[str, Box]]], meta: Meta,
                      conf: float = DEFAULT_CONF) -> dict[str, dict[str, float | int]]:
    """Per non-drone class: frames, frames with >= 1 alarm, share, alarms, alarms on the object."""
    out: dict[str, dict[str, float | int]] = {}
    for key in keys:
        cls = meta[video_of(key)][0]
        if cls == "DRONE":
            continue
        row = out.setdefault(cls, {"frames": 0, "frames_with_alarm": 0, "share": 0.0,
                                   "alarms": 0, "on_object": 0})
        kept = [p for p in preds.get(key, []) if p.conf >= conf]
        objects = [box for _, box in others.get(key, [])]
        row["frames"] += 1
        row["frames_with_alarm"] += bool(kept)
        row["alarms"] += len(kept)
        row["on_object"] += sum(any(iou(p.box, o) >= ON_OBJECT_IOU for o in objects) for p in kept)
    for row in out.values():
        row["share"] = round(row["frames_with_alarm"] / row["frames"], 3)
    return out
