"""Review finding 1: only this Mac's own pages may use the app (Host + Origin checks)."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import web_guard


def make_client(host: str = "127.0.0.1:8000") -> TestClient:
    app = FastAPI()

    @app.get("/ping")
    def ping() -> dict[str, str]:
        return {"ok": "yes"}

    @app.post("/act")
    def act() -> dict[str, str]:
        return {"done": "yes"}

    web_guard.install(app)
    return TestClient(app, base_url=f"http://{host}")


@pytest.mark.parametrize("origin, allowed", [
    ("http://127.0.0.1:8000", True),
    ("http://localhost:8000", True),
    ("http://127.0.0.1:8011", True),
    ("https://evil.example", False),
    ("http://127.0.0.1.evil.example", False),
    ("http://localhost.evil.example:8000", False),
    ("null", False),           # sandboxed iframe / file:// page
    ("", False),
])
def test_origin_allowed(origin, allowed):
    assert web_guard.origin_allowed(origin) is allowed


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost:8000"])
def test_own_pages_work(host):
    client = make_client(host)
    assert client.get("/ping").status_code == 200
    assert client.post("/act", headers={"Origin": f"http://{host}"}).status_code == 200
    assert client.post("/act").status_code == 200  # no Origin = curl / tests, not a browser page


def test_post_from_another_website_is_refused():
    r = make_client().post("/act", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert "other website" in r.json()["detail"]


def test_foreign_host_name_is_refused_even_for_get():
    """DNS rebinding: evil.example pointed at 127.0.0.1 must not read the stream."""
    assert make_client("evil.example").get("/ping").status_code == 400


def test_real_app_is_guarded():
    from web_app import app

    client = TestClient(app, base_url="http://127.0.0.1:8000")
    assert client.post("/drone/stop", headers={"Origin": "https://evil.example"}).status_code == 403
    assert TestClient(app, base_url="http://evil.example").get("/health").status_code == 400
    assert client.get("/health").status_code == 200
