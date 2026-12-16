"""Web app (W1): FastAPI skeleton + Home page.

Run:  .venv/bin/uvicorn web_app:app --reload   then open http://127.0.0.1:8000
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="Live Re-ID Tracker")


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (WEB_DIR / "home.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
