"""Camera-free tests for verifier.py. Run: pytest -q test_verifier.py
Fake embeddings: we pretend embed_fn returns a person's name, and gallery_sim
looks up a fixed score per person. That isolates the verifier's logic."""

from verifier import TargetVerifier

TARGET_BOX = (100, 100, 200, 300)
FAR_BOX = (400, 100, 500, 300)       # no overlap with target
OVERLAP_BOX = (150, 100, 250, 300)   # overlaps target -> crossing


def make_fns(who_is_in_target_box, scores):
    """embed_fn returns the identity in a box; gallery_sim scores that identity."""
    def embed_fn(box):
        return who_is_in_target_box if box == TARGET_BOX else "bob"
    def gallery_sim(identity):
        return scores[identity]
    return embed_fn, gallery_sim


def test_stays_ok_when_target_matches():
    v = TargetVerifier(check_every=1)
    embed, sim = make_fns("alice", {"alice": 0.8, "bob": 0.3})
    for f in range(20):
        verdict, _ = v.update(f, TARGET_BOX, [(2, FAR_BOX)], embed, sim)
        assert verdict == "OK"


def test_single_bad_frame_is_not_a_switch():
    v = TargetVerifier(check_every=1, strikes_to_suspect=3)
    scores = {"alice": 0.8, "bob": 0.3}
    embed, sim = make_fns("alice", scores)
    v.update(0, TARGET_BOX, [], embed, sim)
    scores["alice"] = 0.4                      # one blurry frame
    assert v.update(1, TARGET_BOX, [], embed, sim)[0] == "OK"
    scores["alice"] = 0.8
    assert v.update(2, TARGET_BOX, [], embed, sim)[0] == "OK"


def test_sustained_drift_becomes_suspect():
    v = TargetVerifier(check_every=1, strikes_to_suspect=3)
    embed, sim = make_fns("bob", {"alice": 0.8, "bob": 0.3})  # tracker now on bob
    verdicts = [v.update(f, TARGET_BOX, [], embed, sim)[0] for f in range(3)]
    assert verdicts == ["OK", "OK", "SUSPECT"]


def test_crossing_is_risky_then_switch_caught_immediately():
    v = TargetVerifier(check_every=100)   # huge N: only the forced check can catch it
    # During the crossing, the IDs swap: the target box now holds bob,
    # and alice (true target) is the "other" person.
    scores = {"alice": 0.8, "bob": 0.3}
    def embed_fn(box):
        return "bob" if box == TARGET_BOX else "alice"
    def gallery_sim(identity):
        return scores[identity]

    assert v.update(1, TARGET_BOX, [(2, OVERLAP_BOX)], embed_fn, gallery_sim)[0] == "RISKY"
    assert v.update(2, TARGET_BOX, [(2, OVERLAP_BOX)], embed_fn, gallery_sim)[0] == "RISKY"
    verdict, debug = v.update(3, TARGET_BOX, [(2, FAR_BOX)], embed_fn, gallery_sim)
    assert verdict == "SUSPECT"
    assert debug["rival"][0] == 2
