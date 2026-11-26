"""
verifier.py - checks that the box we call "the target" is still the target.

WHAT IT DOES
    While the state machine is TRACKING, the tracker's ID can silently switch
    to another person (usually when two people cross). This module watches for
    that and returns one of three verdicts each frame:
        "OK"      - looks like the target, safe to add crops to the gallery
        "RISKY"   - target overlaps someone; freeze the gallery, don't judge yet
        "SUSPECT" - probably an ID switch; caller should go to SEARCHING

INPUTS  (per frame, from the main loop)
    frame_idx    : int
    target_box   : (x1, y1, x2, y2) of the tracked target
    other_boxes  : list of (track_id, box) for every OTHER person
    embed_fn     : function(box) -> L2-normalised embedding (only called when needed)
    gallery_sim  : function(embedding) -> float similarity to the target gallery

OUTPUT
    verdict string + a debug dict (show it in the overlay / CSV log)

IF IT BREAKS, CHECK
    - Always SUSPECT: drift_thresh too high for your embedder -> print sims, recalibrate.
    - Never SUSPECT on a real switch: gallery already polluted (was it frozen during
      the crossing?), or check_every too large.
    - Boxes in xyxy? IoU is meaningless on xywh.
"""

from dataclasses import dataclass, field


def iou(box_a, box_b):
    """Intersection-over-union of two xyxy boxes. 0 = no overlap, 1 = identical."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class TargetVerifier:
    check_every: int = 5          # run an appearance check every N frames (cost control)
    drift_thresh: float = 0.55    # below this, the crop "doesn't look like" the target
    strikes_to_suspect: int = 3   # consecutive low checks before we call it a switch
    overlap_iou: float = 0.10     # above this, the target is "crossing" someone
    rival_margin: float = 0.05    # another person beating the target by this much = switch

    strikes: int = 0
    in_crossing: bool = False
    crossing_started_at: int = -1
    last_sim: float = float("nan")
    _force_check: bool = field(default=False, repr=False)

    def update(self, frame_idx, target_box, other_boxes, embed_fn, gallery_sim):
        debug = {"strikes": self.strikes, "sim": self.last_sim, "crossing": self.in_crossing}

        # 1) Crossing detection. ID switches happen almost only while boxes overlap,
        #    and crops during overlap contain two people, so we neither judge nor store.
        max_overlap = max((iou(target_box, b) for _, b in other_boxes), default=0.0)
        if max_overlap > self.overlap_iou:
            if not self.in_crossing:
                self.in_crossing = True
                self.crossing_started_at = frame_idx
            debug["crossing"] = True
            return "RISKY", debug

        # 2) Just left a crossing -> this is the most likely moment of a switch,
        #    so check immediately instead of waiting for the next N-th frame.
        if self.in_crossing:
            self.in_crossing = False
            self._force_check = True

        if not self._force_check and frame_idx % self.check_every != 0:
            return "OK", debug
        forced = self._force_check
        self._force_check = False

        # 3) Absolute check: does the current crop still match the gallery?
        sim = gallery_sim(embed_fn(target_box))
        self.last_sim = sim
        debug["sim"] = sim

        # 4) Relative check (only after a crossing, to keep it cheap):
        #    if a person we are NOT tracking matches the gallery better, the IDs swapped.
        if forced:
            for track_id, box in other_boxes:
                rival_sim = gallery_sim(embed_fn(box))
                if rival_sim > sim + self.rival_margin:
                    debug["rival"] = (track_id, rival_sim)
                    self.strikes = 0
                    return "SUSPECT", debug

        # 5) Strike counter: one bad frame (blur, turning around) is not a switch.
        if sim < self.drift_thresh:
            self.strikes += 1
        else:
            self.strikes = 0
        debug["strikes"] = self.strikes

        if self.strikes >= self.strikes_to_suspect:
            self.strikes = 0
            return "SUSPECT", debug
        return "OK", debug
