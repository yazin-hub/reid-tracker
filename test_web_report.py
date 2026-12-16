"""Run report: frames.csv rows -> summary, timeline and events in plain words."""
import cv2
import numpy as np
import pytest

import web_report


def row(frame, state, target="", lost=0):
    return {"frame": str(frame), "state": state, "target_id": str(target),
            "tracks": "1", "confirmed": "1", "frames_lost": str(lost)}


# 10 fps clip of 100 pages: lock at 2, lost 40-59, found again 60 under a new number
ROWS = [
    row(0, "CONFIRMING"), row(2, "LOCKED", 0), row(40, "LOST", 0, 3),
    row(60, "RE-ACQUIRED", 1), row(70, "LOCKED", 1), row(99, "LOCKED", 1),
]


def test_timeline_joins_pages_of_the_same_state_with_skipped_pages_counted():
    assert web_report.timeline(ROWS, last_page=99) == [
        {"state": "CONFIRMING", "start": 0, "end": 2},
        {"state": "LOCKED", "start": 2, "end": 40},
        {"state": "LOST", "start": 40, "end": 60},
        {"state": "RE-ACQUIRED", "start": 60, "end": 70},
        {"state": "LOCKED", "start": 70, "end": 100},
    ]


def test_summary_counts_time_locks_losses_and_finds():
    s = web_report.summary(ROWS, fps=10.0)
    assert s["seconds"] == 10.0
    assert s["pages"] == 100
    assert s["pages_looked_at"] == 6
    assert s["share"] == {"CONFIRMING": 2.0, "LOCKED": 68.0, "LOST": 20.0,
                          "RE-ACQUIRED": 10.0}
    assert s["followed_share"] == 78.0       # LOCKED + RE-ACQUIRED
    assert s["times_lost"] == 1
    assert s["times_found_again"] == 1
    assert s["longest_lost_s"] == 2.0
    assert s["target_numbers"] == [0, 1]
    assert s["end_state"] == "LOCKED"


def test_events_tell_the_story_in_plain_words():
    events = web_report.events(ROWS, fps=10.0)
    assert [e["time"] for e in events] == ["0:00.0", "0:00.2", "0:04.0", "0:06.0"]
    texts = [e["text"] for e in events]
    assert "checking" in texts[0].lower()
    assert "locked on drone #0" in texts[1].lower()
    assert "lost" in texts[2].lower()
    assert "found it again after 2.0 s" in texts[3].lower()
    assert "new number #1" in texts[3].lower()


def test_events_report_a_number_change_without_claiming_why():
    rows = [row(0, "LOCKED", 0), row(5, "LOCKED", 3)]
    [_, change] = web_report.events(rows, fps=10.0)
    assert "#0 → #3" in change["text"]
    assert "check the video" in change["text"]
    assert "switched" not in change["text"].lower()


def test_found_again_never_claims_it_is_the_same_drone():
    texts = " ".join(e["text"] for e in web_report.events(ROWS, fps=10.0))
    assert "same drone" not in texts


def test_a_one_page_loss_says_a_moment_not_zero_seconds():
    rows = [row(0, "LOCKED", 0), row(10, "LOST", 0), row(11, "RE-ACQUIRED", 0)]
    text = web_report.events(rows, fps=30.0)[-1]["text"]
    assert "after a moment" in text
    assert "0.0 s" not in text


def test_a_check_that_fails_says_not_confirmed():
    rows = [row(0, "SEARCHING"), row(5, "CONFIRMING"), row(7, "SEARCHING")]
    assert "not confirmed" in web_report.events(rows, fps=10.0)[-1]["text"].lower()


def test_events_say_when_nothing_is_in_view():
    rows = [row(0, "LOCKED", 0), row(5, "SEARCHING")]
    assert "no drone" in web_report.events(rows, fps=10.0)[-1]["text"].lower()


def test_empty_run_gives_an_empty_report():
    assert web_report.summary([], fps=30.0)["pages"] == 0
    assert web_report.events([], fps=30.0) == []
    assert web_report.timeline([], last_page=-1) == []


def test_verdict_is_one_plain_sentence():
    text = web_report.verdict(web_report.summary(ROWS, fps=10.0))
    assert "78%" in text
    assert "lost it 1 time" in text


def test_report_reads_the_run_folder(tmp_path):
    writer = cv2.VideoWriter(str(tmp_path / "tracked.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
    for _ in range(3):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()
    header = "frame,state,target_id,tracks,confirmed,frames_lost\n"
    (tmp_path / "frames.csv").write_text(header + "0,CONFIRMING,,1,0,0\n2,LOCKED,0,1,1,0\n")
    report = web_report.build(tmp_path, "tracked.mp4")
    assert report["fps"] == pytest.approx(10.0)
    assert report["summary"]["pages"] == 3
    assert report["events"][1]["time"] == "0:00.2"
    assert report["timeline"][-1]["state"] == "LOCKED"
    assert isinstance(report["verdict"], str)


def test_report_without_frames_csv_is_none(tmp_path):
    assert web_report.build(tmp_path, "tracked.mp4") is None


# --- clicks (clicks.csv) ---------------------------------------------------------


def click(frame, aimed=""):
    return {"frame": str(frame), "x": "1.0", "y": "2.0", "aimed_id": str(aimed)}


def test_a_click_is_an_event():
    rows = [row(0, "LOCKED", 0), row(9, "LOCKED", 0)]
    events = web_report.events(rows, fps=10.0, clicks=[click(5, 3)])
    assert [e["time"] for e in events] == ["0:00.0", "0:00.5"]
    assert "you clicked on drone #3" in events[1]["text"].lower()
    assert events[1]["state"] == "CLICK"


def test_a_click_on_empty_sky_says_nothing_changed():
    events = web_report.events([row(0, "LOCKED", 0)], fps=10.0, clicks=[click(0)])
    assert events[0]["state"] == "CLICK"   # a click is listed before what it caused
    assert "empty sky" in events[0]["text"].lower()


def test_a_number_change_right_after_a_click_is_called_your_click():
    rows = [row(0, "LOCKED", 0), row(6, "LOCKED", 3)]
    events = web_report.events(rows, fps=10.0, clicks=[click(5, 3)])
    change = events[-1]["text"]
    assert "now following drone #3 (your click)" in change.lower()
    assert "check the video" not in change


def test_a_number_change_long_after_a_click_is_not_called_your_click():
    rows = [row(0, "LOCKED", 0), row(60, "LOCKED", 3)]
    events = web_report.events(rows, fps=10.0, clicks=[click(5, 3)])
    assert "check the video" in events[-1]["text"]


def test_a_first_lock_right_after_a_click_is_called_your_click():
    rows = [row(0, "SEARCHING"), row(4, "LOCKED", 2)]
    events = web_report.events(rows, fps=10.0, clicks=[click(3, 2)])
    assert "locked on drone #2 (your click)" in events[-1]["text"].lower()


def test_summary_counts_clicks_and_build_reads_clicks_csv(tmp_path):
    header = "frame,state,target_id,tracks,confirmed,frames_lost\n"
    (tmp_path / "frames.csv").write_text(header + "0,LOCKED,0,1,1,0\n5,LOCKED,3,1,1,0\n")
    (tmp_path / "clicks.csv").write_text("frame,x,y,aimed_id\n4,1.0,2.0,3\n")
    report = web_report.build(tmp_path, "tracked.mp4")
    assert report["summary"]["clicks"] == 1
    assert any("(your click)" in e["text"] for e in report["events"])


def test_old_runs_without_clicks_csv_still_work(tmp_path):
    header = "frame,state,target_id,tracks,confirmed,frames_lost\n"
    (tmp_path / "frames.csv").write_text(header + "0,LOCKED,0,1,1,0\n")
    assert web_report.build(tmp_path, "tracked.mp4")["summary"]["clicks"] == 0


# --- the live event feed (W2c): same story, one row at a time ----------------------


def test_event_feed_tells_the_same_story_as_the_report():
    feed = web_report.EventFeed(fps=10.0)
    live = [e for r in ROWS for e in feed.add(r)]
    assert live == web_report.events(ROWS, fps=10.0)


# --- review findings 5 + 6 -------------------------------------------------------------

def test_shares_add_up_to_100_when_the_csv_does_not_start_at_page_0():
    rows = [row(10, "LOCKED", 0), row(20, "LOST", 0, 1), row(40, "LOCKED", 0)]
    s = web_report.summary(rows, fps=10)
    assert s["share"] == {"LOCKED": 35.5, "LOST": 64.5}  # 11 + 20 of the 31 pages counted
    assert sum(s["share"].values()) == 100.0
    assert s["followed_share"] == 35.5


@pytest.mark.parametrize("csv_text", [
    "frame,state,target_id\n0,LOCKED,1\nhalf-written",               # a row cut short
    "frame,state,target_id\nzero,LOCKED,1\n",                          # not a number
    "page,what\n0,LOCKED\n",                                           # wrong columns
])
def test_broken_frames_csv_gives_a_clear_error(tmp_path, csv_text):
    (tmp_path / "frames.csv").write_text(csv_text)
    with pytest.raises(web_report.ReportError, match="frames.csv"):
        web_report.build(tmp_path, "tracked.mp4")
