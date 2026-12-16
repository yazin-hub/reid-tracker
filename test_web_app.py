"""W1: the web app skeleton + Home page."""
from fastapi.testclient import TestClient

from web_app import app

client = TestClient(app)


def test_home_page_loads():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_home_has_drone_card_linking_to_drone_page():
    html = client.get("/").text
    assert "Drone" in html
    assert 'href="/drone"' in html


def test_home_shows_face_as_coming_soon_without_link():
    html = client.get("/").text
    assert "Face" in html
    assert "coming soon" in html.lower()
    assert 'href="/face"' not in html


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_unknown_page_is_404():
    assert client.get("/nope").status_code == 404
