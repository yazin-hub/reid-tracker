"""W1: the web app skeleton + Home page."""
from pathlib import Path

from fastapi.testclient import TestClient

import web_app
from web_app import app

client = TestClient(app, base_url="http://127.0.0.1:8000")  # the guard refuses other hosts


def test_home_page_loads():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_home_has_drone_card_linking_to_drone_page():
    html = client.get("/").text
    assert "Drone" in html
    assert 'href="/drone"' in html


def test_home_links_face_as_a_preview():
    html = client.get("/").text
    assert 'href="/face"' in html
    assert "PREVIEW" in html
    assert "coming soon" not in html.lower()


def test_face_page_says_honestly_what_is_tested():
    r = client.get("/face")
    assert r.status_code == 200
    html = r.text
    assert "/static/hud.css" in html
    assert "PREVIEW" in html
    assert "Not tested yet" in html and "crossing" in html
    for route in ("/face/start", "/face/stream", "/face/click", "/face/state", "/face/stop"):
        assert route in html


def test_face_and_drone_never_run_at_the_same_time():
    assert web_app.drone_busy() is None and web_app.face_busy() is None


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_unknown_page_is_404():
    assert client.get("/nope").status_code == 404


def test_drone_routes_are_part_of_the_app():
    state = client.get("/drone/state").json()
    assert state["running"] is False
    assert "clips" in client.get("/drone/clips").json()


def test_real_worker_passes_the_source_and_link_to_drone_live(monkeypatch):
    import web_app as wa

    seen = {}

    def fake_run(video, cfg, switches, max_frames, weights=None, name=None, link=None,
                 realtime=False):
        seen.update(video=str(video), link=link, max_frames=max_frames, realtime=realtime)

    monkeypatch.setattr(wa.drone_live, "run", fake_run)
    wa.run_drone(0, "LINK", wa.web_drone.Options())
    assert seen == {"video": "0", "link": "LINK", "max_frames": None, "realtime": False}


def test_real_worker_passes_the_realtime_switch(monkeypatch):
    import web_app as wa

    seen = {}

    def fake_run(video, cfg, switches, max_frames, weights=None, name=None, link=None,
                 realtime=False):
        seen["realtime"] = realtime

    monkeypatch.setattr(wa.drone_live, "run", fake_run)
    wa.run_drone(0, "LINK", wa.web_drone.Options(realtime=True))
    assert seen == {"realtime": True}


def test_drone_page_has_the_realtime_switch():
    assert 'id="opt-realtime"' in client.get("/drone").text


def test_real_worker_turns_options_into_switches_and_magnifier(monkeypatch):
    import web_app as wa

    seen = {}

    def fake_run(video, cfg, switches, max_frames, weights=None, name=None, link=None,
                 realtime=False):
        seen.update(switches=switches, magnifier=cfg["magnifier"])

    monkeypatch.setattr(wa.drone_live, "run", fake_run)
    opts = wa.web_drone.Options(trail=False, crosshair=True, magnifier=False, show_ids=True)
    wa.run_drone(0, "LINK", opts)
    assert seen == {"switches": {"show_ids": True, "crosshair": True, "show_trail": False},
                    "magnifier": False}


def test_drone_page_loads_with_stream_and_controls():
    r = client.get("/drone")
    assert r.status_code == 200
    html = r.text
    for part in ('id="stream"', "/drone/start", "/drone/click", "/drone/pause",
                 "/drone/stop", "/drone/state", 'href="/"'):
        assert part in html, part


def test_drone_page_has_the_last_run_card():
    html = client.get("/drone").text
    assert 'id="lastRun"' in html
    assert "/drone/open-folder" in html
    assert "/drone/files/" in html


def test_show_in_finder_uses_macos_open(monkeypatch):
    import web_app as wa

    calls = []
    monkeypatch.setattr(wa.subprocess, "run", lambda args, check: calls.append((args, check)))
    wa.show_in_finder(wa.Path("/some/folder"))
    assert calls == [(["open", "/some/folder"], True)]  # check=True: a failure is reported


def test_report_page_loads_and_reads_the_report_data():
    r = client.get("/drone/report")
    assert r.status_code == 200
    assert "/drone/report/data" in r.text
    assert 'href="/drone"' in r.text


def test_last_run_card_links_to_the_report():
    assert 'href="/drone/report"' in client.get("/drone").text


def test_drone_page_has_the_live_panels():
    html = client.get("/drone").text
    for part in ('id="trackState"', 'id="speed"', 'id="dronesSeen"', 'id="lostPages"',
                 'id="map"', 'id="events"'):
        assert part in html, part


def test_results_page_loads_and_links_back():
    html = client.get("/drone/results").text
    assert "Results" in html
    assert 'href="/drone"' in html and 'href="/"' in html


def test_live_and_report_pages_link_to_results():
    assert 'href="/drone/results"' in client.get("/drone").text
    assert 'href="/drone/results"' in client.get("/drone/report").text


def test_upload_route_is_part_of_the_app_and_uploads_live_outside_git():
    import web_app as wa

    repo = Path(wa.__file__).resolve().parent
    assert repo not in wa.UPLOADS_DIR.resolve().parents
    assert client.post("/drone/upload", files={"file": ("x.txt", b"x")}).status_code == 415


def test_live_page_has_the_upload_drop_zone():
    html = client.get("/drone").text
    assert 'id="drop"' in html and "/drone/upload" in html


def test_shared_hud_style_is_served():
    r = client.get("/static/hud.css")
    assert r.status_code == 200
    assert "text/css" in r.headers["content-type"]


def test_home_and_live_use_the_shared_hud_style():
    for url in ("/", "/drone"):
        assert '/static/hud.css' in client.get(url).text


def test_home_reads_its_proof_numbers_from_the_results_file():
    html = client.get("/").text
    assert "/drone/results/data" in html
    assert "AP50 0.95" not in html  # no result typed into the page


def test_live_page_shows_clip_previews():
    assert "/drone/thumb" in client.get("/drone").text


def test_live_page_reconnects_to_a_running_video_after_reload():
    html = client.get("/drone").text
    assert "if (s.running && $(\"stream\").style.display !== \"block\") showStream();" in html


def test_report_and_results_use_the_shared_hud_style():
    for url in ("/drone/report", "/drone/results"):
        html = client.get(url).text
        assert "/static/hud.css" in html
        assert 'class="hud-header"' in html


# --- review notes: clean Ctrl+C -----------------------------------------------------------

def test_main_starts_uvicorn_locally_with_a_shutdown_time_limit(monkeypatch):
    import web_app as wa

    seen = {}
    monkeypatch.setattr(wa.uvicorn, "run", lambda app, **kw: seen.update(kw, app=app))
    wa.main([])
    assert seen["app"] is wa.app
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8000
    assert 0 < seen["timeout_graceful_shutdown"] <= 5  # open streams cannot block Ctrl+C


def test_main_takes_another_port(monkeypatch):
    import web_app as wa

    seen = {}
    monkeypatch.setattr(wa.uvicorn, "run", lambda app, **kw: seen.update(kw))
    wa.main(["--port", "8011"])
    assert seen["port"] == 8011


def test_live_page_puts_status_and_map_first_while_running():
    html = client.get("/drone").text
    assert 'id="sourcePanel"' in html and 'class="when-idle"' in html
    assert "body.running #sourcePanel { order:" in html
    assert 'document.body.classList.toggle("running", s.running)' in html


def test_face_page_lists_only_the_two_demo_clips():
    assert web_app.FACE_DEMO_CLIPS == ("office.mp4", "two_people_mixkit.mp4")


# --- model switch: base (untrained) / stage 1 / final, to show what training changed ---

def _weights_seen(monkeypatch, model):
    import web_app as wa

    seen = {}

    def fake_run(video, cfg, switches, max_frames, weights=None, name=None, link=None,
                 realtime=False):
        seen["weights"] = weights

    monkeypatch.setattr(wa.drone_live, "run", fake_run)
    wa.run_drone(0, "LINK", wa.web_drone.Options(model=model))
    return seen["weights"]


def test_final_model_uses_the_config_weights(monkeypatch):
    assert _weights_seen(monkeypatch, "final") is None


def test_base_and_stage1_models_use_their_own_weights(monkeypatch):
    import web_app as wa

    assert _weights_seen(monkeypatch, "base") == wa.MODEL_WEIGHTS["base"]
    assert _weights_seen(monkeypatch, "stage1") == wa.MODEL_WEIGHTS["stage1"]
    assert wa.MODEL_WEIGHTS["base"].name == "yolo26s.pt"
    assert wa.MODEL_WEIGHTS["stage1"].name == "small-1280.pt"


def test_drone_page_has_the_model_dropdown_with_final_first():
    page = client.get("/drone").text
    assert 'id="opt-model"' in page
    assert page.index('value="final"') < page.index('value="stage1"') < page.index('value="base"')
