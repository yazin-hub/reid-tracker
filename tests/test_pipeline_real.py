"""REAL tests: the whole pipeline (YuNet + ByteTrack + SFace) on real clips.

No fakes: these run the same code as `python pipeline.py --no-window` and check what
happened. Clips and model files are not in git, so each test SKIPS when they are
missing (e.g. on GitHub CI). Slow (~1-2 min): skip with  pytest -m "not integration".
"""

import csv
from dataclasses import replace
from pathlib import Path

import pytest

import pipeline
import proposer
import render
from state import Mode, TargetState

LEAVE_RETURN = "clips/leave_return.mp4"  # own clip (2026-12-17, 30 fps): target + brother;
#   target alone 0-2 s, both, target away ~9.4-17 s (brother alone), back, brother leaves/returns
OFFICE = "clips/office.mp4"              # stock, test-only: 2 strangers
STREET = "clips/street.mp4"              # stock, test-only: crowd, small faces
MODELS = ["models/face_detection_yunet_2023mar.onnx",
          "models/face_recognition_sface_2021dec.onnx"]

pytestmark = pytest.mark.integration


def needs(*paths: str) -> pytest.MarkDecorator:
    missing = [p for p in (*paths, *MODELS) if not Path(p).exists()]
    return pytest.mark.skipif(bool(missing), reason=f"not on this machine: {missing}")


def names(report: pipeline.Report) -> list[str]:
    return [e.name for e in report.events]


def run_clip(path: str, config: dict | None = None, every: int = 1,
             wanted: int | None = None, start: pipeline.World | None = None,
             log_path: Path | None = None,
             snapshot_dir: Path | None = None) -> pipeline.Report:
    settings = config if config is not None else proposer.load_config()
    return pipeline.run(path, settings, wanted, show=False, click=False,
                        every=every, start=start, log_path=log_path,
                        snapshot_dir=snapshot_dir)


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("leave_return")


@pytest.fixture(scope="module")
def leave_return(out_dir: Path) -> pipeline.Report:
    """Run once, shared by the tests below (it takes a while). Also writes the
    module 8 CSV log and snapshots into a temporary folder."""
    return run_clip(LEAVE_RETURN, log_path=out_dir / "log.csv",
                    snapshot_dir=out_dir / "snapshots")


@needs(LEAVE_RETURN)
def test_log_has_one_row_per_frame_and_the_relock_rows(
        leave_return: pipeline.Report, out_dir: Path) -> None:
    with (out_dir / "log.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == leave_return.frames  # every frame of the clip is logged
    relocks = [r for r in rows if r["event"] == "RE-LOCKED"]
    assert [int(r["frame"]) for r in relocks] == \
        [e.frame_idx for e in leave_return.events if e.name == "RE-LOCKED"]
    assert all(float(r["target_score"]) >= 0.5 for r in relocks)  # lock_sim


@needs(LEAVE_RETURN)
def test_a_snapshot_is_saved_for_every_key_event(
        leave_return: pipeline.Report, out_dir: Path) -> None:
    key_events = [e for e in leave_return.events if render.should_snapshot(e.name)]
    saved = sorted(p.name for p in (out_dir / "snapshots").glob("*.jpg"))
    assert saved == sorted(render.snapshot_name(e.frame_idx, e.name) for e in key_events)


@needs(LEAVE_RETURN)
def test_target_is_relocked_once_when_he_returns(leave_return: pipeline.Report) -> None:
    relocks = [e for e in leave_return.events if e.name == "RE-LOCKED"]
    assert len(relocks) == 1                  # he leaves once
    first_id = leave_return.events[0].target_id
    assert relocks[0].target_id != first_id   # a NEW track ID, re-linked by face


@needs(LEAVE_RETURN)
def test_the_brother_is_never_taken_while_the_target_is_away(
        leave_return: pipeline.Report) -> None:
    # The brother is alone in the picture until ~17 s: a re-lock before that is HIM.
    relock = next(e for e in leave_return.events if e.name == "RE-LOCKED")
    assert relock.frame_idx / 29.9 > 16.5


@needs(LEAVE_RETURN)
def test_every_relock_comes_after_a_loss(leave_return: pipeline.Report) -> None:
    events = names(leave_return)
    for i, name in enumerate(events):
        if name == "RE-LOCKED":
            assert "LOST" in events[:i]


@needs(LEAVE_RETURN)
def test_gallery_fills_and_learns_the_brother_as_not_the_target(
        leave_return: pipeline.Report) -> None:
    world = leave_return.world
    assert len(world.store.positives) == 30   # gallery_max_size
    assert len(world.store.negatives) > 0     # the brother, stored as "not him"
    assert world.target.target_id is not None  # still following him at the end


@needs(LEAVE_RETURN, OFFICE)
def test_strangers_never_take_the_target(leave_return: pipeline.Report) -> None:
    # My gallery from leave_return, then search a clip with only OTHER people.
    searching = replace(leave_return.world,
                        target=TargetState(mode=Mode.SEARCHING, lost_since=0))
    report = run_clip(OFFICE, start=searching)
    assert "RE-LOCKED" not in names(report)
    assert report.world.target.target_id is None


@needs(STREET)
def test_crowd_target_is_held_without_switching() -> None:
    # 31 faces per frame, faces 40-60 px: same settings as the hand run.
    config = {**proposer.load_config(), "gallery_min_face_px": 40}
    report = run_clip(STREET, config=config, every=2, wanted=0)
    assert "RE-LOCKED" not in names(report)          # never moved to someone else
    assert not any(n.startswith("SUSPECT") for n in names(report))
    assert report.world.target.target_id == 0
    assert report.world.target.mode is Mode.TRACKING
    assert len(report.world.store.positives) == 30


class RecordingLink:
    """Stands in for the browser: records what the loop publishes, stops after `limit`."""

    def __init__(self, limit: int) -> None:
        import drone_window
        self.link = drone_window.LiveLink()
        self.limit = limit
        self.pictures: list = []
        self.statuses: list[dict] = []
        original = self.link.publish

        def publish(picture: object, info: object | None = None,
                    status: dict | None = None) -> None:
            original(picture, info, status)
            self.pictures.append(picture)
            self.statuses.append(status or {})
            if len(self.pictures) >= limit:
                self.link.stop()

        self.link.publish = publish  # type: ignore[method-assign]


@needs(LEAVE_RETURN)
def test_web_link_gets_every_picture_and_status_and_stop_ends_the_run() -> None:
    rec = RecordingLink(limit=40)
    report = pipeline.run(LEAVE_RETURN, proposer.load_config(), None, show=False,
                          click=False, every=1, link=rec.link, realtime=False)
    assert len(rec.pictures) == 40          # stopped by the link, not the end of the clip
    assert report.frames < 60
    assert rec.pictures[0].shape[0] <= proposer.load_config()["display_height"]
    assert rec.statuses[-1]["state"] == "TRACKING"  # auto-picked the only person
    assert rec.statuses[-1]["faces"] >= 1


@needs(LEAVE_RETURN)
def test_web_click_mode_runs_in_a_worker_thread_without_a_window() -> None:
    """The web app runs the loop in a thread with click=True and no window. macOS OpenCV
    cannot open a window off the main thread (it crashed: 'Unknown C++ exception')."""
    import threading
    rec = RecordingLink(limit=10)
    errors: list[BaseException] = []

    def work() -> None:
        try:
            pipeline.run(LEAVE_RETURN, proposer.load_config(), None, show=False,
                         click=True, every=1, link=rec.link, realtime=False)
        except BaseException as error:  # noqa: BLE001 - checked below
            errors.append(error)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join(60)
    assert errors == []
    assert len(rec.pictures) == 10
    assert rec.statuses[-1]["state"] == "IDLE"  # click mode: waits for the user's click
