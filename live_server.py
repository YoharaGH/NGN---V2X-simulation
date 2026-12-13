"""
live_server.py - serve the 3D viewer and drive it with the project's real Python simulation.

    python live_server.py            then open  http://localhost:8000

Every time you press Play / Restart or move a slider in the browser, the viewer asks this server for a new
run. The server calls live_trace.run_trace(), i.e. your vehicle.py, messaging.py, comms.py and
technologies.py, and sends the result back. The browser replays that run in 3D, and this terminal prints
the same console lines in step with what you see (pause the viewer and the console pauses too).

Only the Python standard library is used for the server (no Flask needed).
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import live_trace as lt

HERE = os.path.dirname(os.path.abspath(__file__))
VIEWER = next((p for p in (os.path.join(HERE, "demo_3d.html"), os.path.join(HERE, "demo3d", "demo_3d.html"))
               if os.path.exists(p)), None)

_lock = threading.Lock()
_state = {"run": 0, "events": [], "printed": 0, "trace": None, "summary_done": False}


def _print_new(upto):
    """Print every console line whose simulated time is <= upto (called as the viewer plays)."""
    with _lock:
        ev = _state["events"]
        while _state["printed"] < len(ev) and ev[_state["printed"]]["t"] <= upto + 1e-9:
            print(lt.format_line(ev[_state["printed"]]), flush=True)
            _state["printed"] += 1
        if _state["printed"] >= len(ev) and not _state["summary_done"] and _state["trace"] is not None:
            _state["summary_done"] = True
            lt.print_summary(_state["trace"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):          # keep the terminal for the simulation console
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html", "/demo_3d.html"):
            if VIEWER is None:
                return self._send(404, b"demo_3d.html not found next to live_server.py", "text/plain")
            with open(VIEWER, "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if path == "/ping":
            return self._send(200, {"ok": True, "source": "python", "links": lt.LINKS, "defaults": lt.DEFAULT_CFG})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length", 0) or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._send(400, {"error": "bad json"})
        if path == "/run":
            try:
                tr = lt.run_trace(body)
            except Exception as e:                      # show the problem in the terminal AND the browser
                import traceback; traceback.print_exc()
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            with _lock:
                _state.update(run=_state["run"] + 1, events=tr["events"], printed=0, trace=tr, summary_done=False)
                tr["run"] = _state["run"]
                print(f"\n>>> run #{tr['run']}", flush=True)
                lt.print_header(tr)
            return self._send(200, tr)
        if path == "/progress":
            if body.get("run") == _state["run"]:
                _print_new(float(body.get("t", 0)))
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    if VIEWER is None:
        print("WARNING: demo_3d.html not found - put it in the same folder as live_server.py")
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Live V2V viewer: http://localhost:{port}   (Ctrl+C to stop)")
    print("Console lines below appear in step with the 3D playback.\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()