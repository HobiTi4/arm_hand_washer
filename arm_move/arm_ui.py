"""The commands of arm_move.py as a page with buttons on http://localhost:8080. Start it with `arm_move/move.sh ui`.

The same checks as at the prompt: a motion is planned, checked and shown, and runs after a second click ("at once" for small
steps is a choice on the page). The arm also stops when no page has asked for its state for GONE seconds during a motion.
"""
import copy
import json
import os
import re
import secrets
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from arm_move import MAX_SPEED, _text, connection, explain, save_pose

PORT = 8080
GONE = 2.0               # [s]; a page in a hidden tab still asks once a second
MOVED = 0.004            # [rad] the arm may be this far from the start of a plan


class Ui:
    """What the page can do. Every method is called from its own thread of the server."""

    def __init__(self, arm, planner, collision, poses_file):
        self.arm, self.planner, self.collision, self.poses_file = arm, planner, collision, poses_file
        self.busy = threading.Lock()                           # held while planning and while moving
        # its own model for the pose on the page: the one of the planner may be in use in another thread
        self.view, self.viewing = copy.copy(planner), threading.Lock()
        self.view.model = copy.copy(planner.model)
        self.view.model.d = copy.copy(planner.model.d)
        self.steps, self.number, self.current, self.message = [], 0, None, ""
        self.seen = time.monotonic()
        threading.Thread(target=self._watch, daemon=True).start()

    def state(self, _=None):
        self.seen = time.monotonic()
        try:
            q, problem = self.arm.current_q(), ""
        except RuntimeError as e:
            q, problem = None, str(e)
        with self.viewing:
            flange = None if q is None else self.view.flange(q).round(1).tolist()
        return {"joints": None if q is None else np.degrees(q).round(1).tolist(),
                "flange": flange,
                "stopped": self.arm._stopped, "problem": problem, "message": self.message, "poses": sorted(self.planner.poses),
                "plan": self.number if self.steps else None, "current": self.current,
                "steps": [{"text": text, "time": round(float(t[-1]), 1), "goal": "" if q is None else _text(np.degrees(q[-1]))}
                          for text, t, q in self.steps]}

    def plan(self, request):
        """Plan and check the command lines; the arm does not move."""
        if not self.busy.acquire(blocking=False):
            raise ValueError("the arm is moving or planning")
        try:
            self.steps, self.message = [], ""
            self.planner.speed = float(request["speed"])
            if not 1 <= self.planner.speed <= MAX_SPEED:
                raise ValueError(f"the speed must be 1 to {MAX_SPEED:g} mm/s")
            steps = self.planner.plan([str(line) for line in request["lines"]], self.arm.current_q())
            for text, _, q in steps:
                if q is not None and (why := self.collision(q)):
                    raise ValueError(f"{text}: {why}")
            if not steps:
                raise ValueError("there is no motion in it")
            self.steps, self.number = steps, self.number + 1
        finally:
            self.busy.release()
        return self.state()

    def move(self, request):
        """Run the plan with this number, the one the page has shown."""
        if not self.busy.acquire(blocking=False):
            raise ValueError("the arm is moving or planning")
        try:
            if not self.steps or request["plan"] != self.number:
                raise ValueError("this plan is not the current one any more")
            if self.arm._stopped is not None:
                raise ValueError("the arm was stopped: reset first")
            first = next((q[0] for _, _, q in self.steps if q is not None), None)
            if first is not None and np.abs(self.arm.current_q() - first).max() > MOVED:
                raise ValueError("the arm has moved since this plan: plan again")
            self.seen = time.monotonic()
            self.current, self.message = 0, ""                 # before the answer: the page sees a motion from now on
            threading.Thread(target=self._run, args=(self.steps,), daemon=True).start()
        except BaseException:
            self.busy.release()
            raise
        return self.state()

    def _run(self, steps):
        try:
            for self.current, (text, t, q) in enumerate(steps):
                if q is not None:
                    self.arm.run_path(t, q, text)
                    continue
                end = time.monotonic() + t[-1]
                while time.monotonic() < end and self.arm._stopped is None:
                    time.sleep(0.02)
            if self.arm._stopped is None:
                self.message = "done"
        except Exception as e:                                 # the executor has stopped the arm
            self.message = explain(e)
        finally:
            self.steps, self.current = [], None
            self.busy.release()

    def _watch(self):
        while True:
            time.sleep(0.1)
            if self.current is not None and self.arm._stopped is None and time.monotonic() - self.seen > GONE:
                self.arm.stop(f"no page has been open for {GONE:g} s")

    def stop(self, _=None):
        self.arm.stop("STOP on the page")
        return self.state()

    def reset(self, _=None):
        self.arm.reset()
        self.message = ""
        return self.state()

    def save(self, request):
        name = str(request["name"])
        if not re.fullmatch(r"[\w-]{1,40}", name):
            raise ValueError("a name of letters, digits, - and _ without spaces is needed")
        save_pose(self.planner.poses, name, self.arm.current_q(), self.poses_file)
        return self.state()


def server(ui, port=PORT):
    """The web server, for this computer only: docker/run.sh opens the port on 127.0.0.1. Any other web page in the same browser
    could still send requests to it, so each needs the token that only our page has, and our own address as Host."""
    token = secrets.token_urlsafe(16)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.html"), encoding="utf-8") as f:
        page = f.read().replace("%TOKEN%", token).encode()
    actions = {"/state": ui.state, "/plan": ui.plan, "/move": ui.move, "/stop": ui.stop, "/reset": ui.reset, "/save": ui.save}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def answer(self, code, body, kind="application/json"):
            self.send_response(code)
            for name, value in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(body))),
                                ("Cache-Control", "no-store"), ("X-Frame-Options", "DENY")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def own_host(self):
            return self.headers.get("Host") in (f"localhost:{port}", f"127.0.0.1:{port}")

        def do_GET(self):
            if self.path == "/" and self.own_host():
                self.answer(200, page, "text/html")
            else:
                self.answer(404, b"{}")

        def do_POST(self):
            body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 1 << 20))
            if not self.own_host() or not secrets.compare_digest(self.headers.get("X-Token", ""), token):
                return self.answer(403, json.dumps({"error": "reload the page"}).encode())
            if self.path not in actions:
                return self.answer(404, b"{}")
            try:
                code, answer = 200, actions[self.path](json.loads(body or b"{}"))
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as e:      # ArmError is a RuntimeError
                code, answer = 400, {"error": str(e) or type(e).__name__}
            self.answer(code, json.dumps(answer).encode())

        def log_message(self, *_):
            pass

    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)    # of the container; docker/run.sh publishes it on 127.0.0.1 only
    httpd.daemon_threads = True
    return httpd


def main():
    with connection() as connected:
        ui = Ui(*connected)
        httpd = server(ui)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        print(f"\nReady: open http://localhost:{PORT} in the browser.\nCtrl-C here stops the arm and ends the program.", flush=True)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            if ui.current is not None:
                ui.arm.stop("the program was ended")
                ui.busy.acquire(timeout=3.0)                   # until the motion has ended
        httpd.shutdown()


if __name__ == "__main__":
    main()
