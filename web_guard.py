"""web_guard.py - only this Mac's own pages may use the app (review finding 1).

WHY
    Any website open in the same browser can send simple POSTs to 127.0.0.1:8000
    (Stop, Pause, Show in Finder, uploads). With DNS rebinding (evil.example pointed at
    127.0.0.1) a page could even read the webcam stream. Two cheap checks stop both:
      1. Host header must be 127.0.0.1 or localhost (any port)  -> else 400
      2. a POST/PUT/PATCH/DELETE that carries an Origin header must come from
         http://127.0.0.1:<port> or http://localhost:<port>    -> else 403
    Requests without Origin (curl, tests, the page's own GETs) are not browsers sending
    cross-site, so they pass check 2.
"""

import re

from fastapi import FastAPI
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

LOCAL_HOSTS = ["127.0.0.1", "localhost"]
LOCAL_ORIGIN = re.compile(r"^http://(127\.0\.0\.1|localhost)(:\d{1,5})?$")
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def origin_allowed(origin: str) -> bool:
    return bool(LOCAL_ORIGIN.match(origin))


class OriginGuard:
    """Pure ASGI middleware (works with the MJPEG stream; nothing is buffered)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] not in SAFE_METHODS:
            headers = dict(scope["headers"])
            origin = headers.get(b"origin")
            if origin is not None and not origin_allowed(origin.decode("latin-1")):
                refuse = JSONResponse({"detail": "refused: request came from another website"},
                                      status_code=403)
                await refuse(scope, receive, send)
                return
        await self.app(scope, receive, send)


def install(app: FastAPI) -> None:
    app.add_middleware(OriginGuard)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
