"""Public front end for the diarizer, run on a small web host.

Serves the built client and exposes one API route, POST /start. That route
ignores the request body and asks the bot on the GPU machine (over the tailnet) for a
short-lived Daily room, so public callers can't choose room settings. Starts
are rate limited per client IP.
"""

import json
import os
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

BOT_START_URL = os.environ["BOT_START_URL"]  # the bot's /start, e.g. over Tailscale
ROOM_MINUTES = int(os.environ.get("ROOM_MINUTES", "15"))
STARTS_PER_WINDOW = int(os.environ.get("STARTS_PER_WINDOW", "6"))
WINDOW_SECS = int(os.environ.get("WINDOW_SECS", "600"))
STATIC_DIR = os.environ.get("STATIC_DIR", "/app/dist")

_starts: dict[str, deque] = defaultdict(deque)
_lock = Lock()


def allow_start(ip: str) -> bool:
    now = time.time()
    with _lock:
        q = _starts[ip]
        while q and now - q[0] > WINDOW_SECS:
            q.popleft()
        if len(q) >= STARTS_PER_WINDOW:
            return False
        q.append(now)
        return True


class Handler(SimpleHTTPRequestHandler):
    def _json(self, code: int, body: dict):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path.split("?")[0] != "/start":
            return self._json(404, {"error": "not found"})
        ip = self.headers.get("CF-Connecting-IP") or self.client_address[0]
        if not allow_start(ip):
            return self._json(429, {"error": "too many sessions, try again later"})
        payload = {
            "transport": "daily",
            "createDailyRoom": True,
            "dailyRoomProperties": {
                "exp": time.time() + ROOM_MINUTES * 60,
                "eject_at_room_exp": True,
                "max_participants": 2,
            },
        }
        req = urllib.request.Request(
            BOT_START_URL,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                body = json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            self.log_message("bot start failed: %s", e)
            return self._json(503, {"error": "the diarizer is offline"})
        # Only pass through what the browser needs.
        self._json(200, {k: body[k] for k in ("dailyRoom", "dailyToken", "sessionId") if k in body})

    def end_headers(self):
        if self.path.startswith("/assets/"):
            self.send_header("Cache-Control", "public, max-age=31536000, immutable")
        super().end_headers()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), partial(Handler, directory=STATIC_DIR))
    print(f"Serving {STATIC_DIR} on :{port}, bot at {BOT_START_URL}", flush=True)
    server.serve_forever()
