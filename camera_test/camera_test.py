"""What the vision sees, live on http://localhost:8081, with the camera alone: no arm, nothing moves. Start it with camera_test.sh.

The model of the robot labels the colour picture, and the robot's own code (surface_detector.py) fits the plane: a window's from the
opaque frame around the glass, a board's from its surface. The camera is taken to stand level, so tilt and turn count from it.
"""
import argparse
import collections
import io
import json
import os
import shutil
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import window_washer.cv_path  # noqa: F401  (classes)
from classes import BOARD_SURFACE, WINDOW_FRAME, WINDOW_GLASS, overlay
from PIL import Image, ImageDraw
from window_washer.surface_detector import SURFACE, NotFound, Plane, SurfaceDetector, View, fit_plane, load_segmentation

PORT = 8081
MARK = 4                 # [px] of the small picture around a click whose depth is used
LEVEL = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])        # optical frame (right, down, ahead) in ahead, left, up
FOLDER = "/data/camera"
RESULT = FOLDER + "/result.jpg"      # of arm_move/arm_search.py
RECORD_PERIOD = 0.7      # [s] between two pictures of a recording ...
RECORD_CHANGE = 4.0      # ... which are only kept if the view has changed by this much (mean difference of the grey values, 0-255)
MIN_DISK = 5e9           # [bytes] that stay free
LOG = "/data/log/camera.log"          # of the camera's driver, written by camera_test.sh


class AnyPlane(Plane):
    """A Plane that need not be upright: the camera may be turned on the arm."""

    def __post_init__(self):
        if self.offset > 0:
            self.normal, self.offset = -self.normal, -self.offset
        up = np.eye(3)[2] if abs(self.normal[2]) < 0.8 else np.eye(3)[0]
        y = up - self.normal * self.normal @ up
        y /= np.linalg.norm(y)
        self.axes, self.origin = np.column_stack([np.cross(y, self.normal), y, self.normal]), self.normal * self.offset


def plane_numbers(plane):
    """(distance [m] straight from the camera to the plane, turn, tilt [deg]): 0, 0 = the camera looks straight at it, turn > 0 = the
    left edge is closer, tilt > 0 = the top edge is closer (as manual_yaw_deg and manual_tilt_deg)."""
    n = plane.normal
    return -plane.offset, float(np.degrees(np.arctan2(-n[1], -n[0]))), float(np.degrees(np.arcsin(np.clip(-n[2], -1, 1))))


def centre_plane(depth, K):
    """The plane in the middle of the picture, whatever it is: shows whether the depth camera itself works."""
    label = np.zeros(depth.shape, np.uint8)
    h, w = label.shape
    label[h // 3:2 * h // 3, w // 3:2 * w // 3] = BOARD_SURFACE
    points = View(label, depth, K, LEVEL, np.zeros(3)).points[BOARD_SURFACE]
    return fit_plane(points[:, :3], points[:, 3], "middle of the picture")


def look(label, depth, K, frame_lip):
    """{kind, plane, sides, text} of the surface in one picture. NotFound if there is none; sides None if its edges are not certain."""
    view = View(label, depth, K, LEVEL, np.zeros(3))
    pixels = {kind: int((label == c).sum()) for kind, c in SURFACE.items()}
    kind = max(pixels, key=pixels.get)
    if pixels[kind] < 0.01 * label.size:
        raise NotFound("no window or board in the picture")
    points = view.points["frame" if kind == "window" else SURFACE[kind]]
    xyz, sigma = points[:, :3], points[:, 3]
    detector = SurfaceDetector(frame_lip)
    detector.views = [view]
    lip = frame_lip if kind == "window" else 0.0
    face = fit_plane(xyz, sigma, "frame" if kind == "window" else "board")
    sides, text = None, ""
    try:
        use = detector._surroundings(face, xyz, kind, lip)[3]
        face = fit_plane(xyz[use], sigma[use], "frame next to the glass" if kind == "window" else "board")
        sides = detector._surroundings(face, xyz, kind, lip)[0]
        detector._check_depth(face.shifted(-lip), kind, sides)
    except NotFound as e:
        text = str(e)
    flat = np.abs(xyz @ face.normal - face.offset)
    return {"kind": kind, "plane": face.shifted(-lip), "sides": sides, "text": text, "points": len(xyz),
            "flat": float(np.median(flat) * 1000)}


def marked_plane(marks, depth, K, frame_lip):
    """The glass plane from places on the frame that a person clicked (pixels of the small picture), without the model. NotFound with
    the reason if they are too few or not on one plane. Also returns how far each mark is off the plane [m], NaN without depth."""
    points, h, w = [], *depth.shape
    for u, v in marks:
        rows, cols = np.mgrid[max(0, v - MARK):min(h, v + MARK + 1), max(0, u - MARK):min(w, u + MARK + 1)]
        z = depth[rows, cols]
        z = np.where(z > 0, z, np.nan)
        if np.isfinite(z).sum() < 20:
            points.append(None)
            continue
        near = np.abs(z - np.nanmedian(z)) < 0.03              # not what is behind the frame
        points.append(np.column_stack([(cols[near] - K[2]) / K[0] * z[near], (rows[near] - K[3]) / K[1] * z[near], z[near]]) @ LEVEL.T)
    good = [p for p in points if p is not None]
    if len(good) < 3:
        raise NotFound(f"{len(good)} places on the frame have depth, 3 are needed, better 6 or more")
    centres = np.array([np.median(p, axis=0) for p in good])
    spread = np.linalg.svd(centres - centres.mean(0))[1]
    if len(good) < 3 or spread[1] < 0.1:
        raise NotFound("the places are on one line: click also on another side of the frame")
    use = np.ones(len(good), bool)
    for _ in range(3):                                         # one wrong click must not turn the plane
        normal = np.linalg.svd(centres[use] - centres[use].mean(0))[2][2]
        off = np.abs((centres - centres[use].mean(0)) @ normal)
        use = off <= max(0.015, 2.5 * np.median(off))
        if use.sum() < 3:
            raise NotFound("the places are not on one plane")
    face = AnyPlane(normal, float(normal @ centres[use].mean(0)))
    off = iter((centres @ face.normal - face.offset).tolist())
    glass = AnyPlane(face.normal, face.offset - frame_lip)
    return {"kind": "window", "plane": glass, "sides": None, "text": "", "points": sum(map(len, good)),
            "flat": float(1000 * np.median(np.abs(centres[use] @ face.normal - face.offset)))}, [float("nan") if p is None else next(off) for p in points]


def draw(rgb, label, K, found):
    """The picture with the classes, and a 10 cm grid on the plane found: it must lie on the surface like a net."""
    h, w = label.shape
    image = Image.fromarray(overlay(np.asarray(Image.fromarray(rgb).resize((w, h))), label)).resize((2 * w, 2 * h))
    if found is not None:
        plane, pen = found["plane"], ImageDraw.Draw(image)
        if found["sides"] is not None:
            left, right, bottom, top = found["sides"]
        else:                                                  # around the point the camera looks at
            u, v, _ = plane.coordinates(np.array([[plane.offset / plane.normal[0], 0.0, 0.0]]))[0]
            left, right, bottom, top = u - 0.3, u + 0.3, v - 0.3, v + 0.3

        def line(a, b, **style):
            uv = np.linspace(a, b, 20)
            p = plane.origin + uv @ plane.axes[:, :2].T
            x, y, z = (p @ LEVEL).T
            if (z > 0.05).all():
                pen.line([(2 * (K[0] * i / k + K[2]), 2 * (K[1] * j / k + K[3])) for i, j, k in zip(x, y, z, strict=True)], **style)
        for u in np.arange(left, right, 0.1):
            line((u, bottom), (u, top), fill=(255, 255, 0), width=1)
        for v in np.arange(bottom, top, 0.1):
            line((left, v), (right, v), fill=(255, 255, 0), width=1)
        if found["sides"] is not None:
            for a, b in (((left, bottom), (right, bottom)), ((right, bottom), (right, top)), ((right, top), (left, top)), ((left, top), (left, bottom))):
                line(a, b, fill=(255, 0, 0), width=5)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85)
    return out.getvalue()


class Test:
    def __init__(self, segment, frame_lip):
        self.segment, self.frame_lip = segment, frame_lip
        self.marks = []                                        # clicks on the frame, pixels of the small picture
        self.depths = collections.deque(maxlen=10)             # small depth pictures since the last click, for their median
        self.latest = None                                     # newest picture, for the recording
        self.new, self.last, self.arrived = None, None, None   # (rgb, depth [m], K) newest, last one looked at, time
        self.jpeg, self.state, self.history = b"", {"problem": "waiting for the first picture"}, collections.deque(maxlen=15)
        self.recording, self.count, self.record_problem = None, 0, ""            # folder or None, pictures in it
        threading.Thread(target=self.work, daemon=True).start()
        threading.Thread(target=self.record, daemon=True).start()

    def toggle_recording(self):
        if self.recording is None:
            folder = f"{FOLDER}/record_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
            os.makedirs(folder)
            self.count, self.record_problem, self.recording = 0, "", folder
        else:
            self.recording = None

    def record(self):
        """Saves the newest picture again and again while recording is on."""
        before, folder = None, None
        while True:
            time.sleep(RECORD_PERIOD)
            if self.recording is None or self.latest is None:
                before = None
                continue
            rgb, depth, K = self.latest
            grey = rgb[::16, ::16].mean(axis=2)
            if before is not None and folder == self.recording and np.abs(grey - before).mean() < RECORD_CHANGE:
                continue
            folder = self.recording
            if folder is None:
                continue
            if shutil.disk_usage(FOLDER).free < MIN_DISK:
                self.recording, self.record_problem = None, "the disk is nearly full, recording ended"
                continue
            try:
                np.savez_compressed(f"{folder}/{self.count:04d}.npz", rgb=rgb, depth=(depth * 1000).astype(np.uint16), K=np.array(K))
                before, self.count = grey, self.count + 1
            except OSError as e:
                self.recording, self.record_problem = None, str(e)

    def picture(self, rgb, depth, K):
        self.new = self.latest = rgb, depth, K
        self.arrived = time.monotonic()

    def work(self):
        while True:
            if self.new is None:
                if self.arrived is None or time.monotonic() - self.arrived > 3:
                    self.state = {"problem": "no pictures from the camera. " + driver_message()}
                time.sleep(0.02)
                continue
            (rgb, depth, K), self.new, start = self.new, None, time.monotonic()
            label = self.segment(rgb, LEVEL)
            rows, cols = label.shape
            h, w = depth.shape
            s = cols / w
            small = depth[((np.arange(rows) + 0.5) / s).astype(int)][:, ((np.arange(cols) + 0.5) / s).astype(int)]
            k = (K[0] * s, K[1] * s, (K[2] + 0.5) * s - 0.5, (K[3] + 0.5) * s - 0.5)
            state, found = {"problem": "", "depth": round(100 * float((small > 0).mean())),
                            "shares": {n: round(100 * float((label == c).mean())) for n, c in (("frame", WINDOW_FRAME), ("glass", WINDOW_GLASS), ("board", BOARD_SURFACE))}}, None
            try:
                state["centre"] = [round(x, 3) for x in plane_numbers(centre_plane(small, k))]
            except NotFound as e:
                state["centre_problem"] = str(e)
            marks = list(self.marks)
            try:
                if marks:
                    self.depths.append(np.where(small > 0, small, np.nan))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)          # places that never have depth
                        steady = np.nan_to_num(np.nanmedian(np.stack(self.depths), axis=0))
                    found, off = marked_plane(marks, steady, k, self.frame_lip)
                    state["pictures"] = len(self.depths)
                    state["marks"] = [[u, v, None if np.isnan(x) else round(1000 * x, 1)] for (u, v), x in zip(marks, off, strict=True)]
                else:
                    found = look(label, small, k, self.frame_lip)
                numbers = plane_numbers(found["plane"])
                if self.history and self.history[-1][0] != found["kind"]:
                    self.history.clear()
                self.history.append((found["kind"], *numbers))
                recent = np.array([x[1:] for x in self.history])
                state.update(kind=found["kind"], plane=np.median(recent, axis=0).round(3).tolist(), count=len(recent),
                             scatter=[round(1000 * float(np.ptp(recent[:, 0])), 1), round(float(np.ptp(recent[:, 1:], axis=0).max()), 2)],
                             points=found["points"], flat=round(found["flat"], 1), edges=found["text"])
                if found["sides"] is not None:
                    left, right, bottom, top = found["sides"]
                    state["size"] = [round(float(right - left), 3), round(float(top - bottom), 3)]
            except NotFound as e:
                self.history.clear()
                state["nothing"] = str(e)
                state["marks"] = [[u, v, None] for u, v in marks]
            self.jpeg, self.last = draw(rgb, label, k, found), (rgb, depth, K, label)
            state["time"] = round(time.monotonic() - start, 2)
            self.state = state

    def capture(self, pictures=6, timeout=8.0):
        """npz bytes of the newest colour picture and the median depth of the next `pictures`: for a camera that stands still."""
        depths, last, end = [], self.latest, time.monotonic() + timeout
        while len(depths) < pictures:
            if time.monotonic() > end:
                raise ValueError(f"only {len(depths)} pictures within {timeout:g} s")
            if self.latest is not last and self.latest is not None:
                last = self.latest
                depths.append(np.where(last[1] > 0, last[1], np.nan))
            time.sleep(0.01)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            depth = np.nan_to_num(np.nanmedian(np.stack(depths), axis=0))
        out = io.BytesIO()
        np.savez(out, rgb=last[0], depth=(depth * 1000).astype(np.uint16), K=np.array(last[2]))
        return out.getvalue()

    def save(self):
        """The last picture as a file, to look at it later or to train with it."""
        if self.last is None:
            raise ValueError("no picture yet")
        os.makedirs(FOLDER, exist_ok=True)
        name = time.strftime("%Y-%m-%d_%H-%M-%S")
        rgb, depth, K, label = self.last
        np.savez_compressed(f"{FOLDER}/{name}.npz", rgb=rgb, depth=(depth * 1000).astype(np.uint16), K=np.array(K), label=label)
        with open(f"{FOLDER}/{name}.jpg", "wb") as f:
            f.write(self.jpeg)
        with open(f"{FOLDER}/{name}.json", "w") as f:
            json.dump(self.state, f)
        return f"~/arm_wipe/camera/{name}"


def driver_message():
    """The last warning or error of the camera's driver."""
    try:
        with open(LOG, errors="replace") as f:
            lines = [line.strip() for line in f if "ERROR" in line or "WARN" in line or "No RealSense" in line]
        return lines[-1][-300:] if lines else ""
    except OSError:
        return ""


def serve(test, port=PORT):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html"), encoding="utf-8") as f:
        page = f.read().encode()

    class Handler(BaseHTTPRequestHandler):
        def answer(self, body, kind, code=200):
            self.send_response(code)
            for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self.answer(page, "text/html; charset=utf-8")
            elif path in ("/board", "/charuco.png"):
                name, kind = ("board.html", "text/html; charset=utf-8") if path == "/board" else ("charuco.png", "image/png")
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "rb") as f:
                    self.answer(f.read(), kind)
            elif path == "/picture.jpg" and test.jpeg:
                self.answer(test.jpeg, "image/jpeg")
            elif path == "/capture":
                try:
                    self.answer(test.capture(), "application/octet-stream")
                except ValueError as e:
                    self.answer(str(e).encode(), "text/plain", 503)
            elif path == "/result.jpg" and os.path.exists(RESULT):
                with open(RESULT, "rb") as f:
                    self.answer(f.read(), "image/jpeg")
            elif path == "/state":
                recording = {"recording": test.recording is not None, "count": test.count, "record_problem": test.record_problem,
                             "result": os.path.getmtime(RESULT) if os.path.exists(RESULT) else None}
                self.answer(json.dumps({**test.state, **recording}).encode(), "application/json")
            else:
                self.answer(b"", "text/plain", 404)

        def do_POST(self):
            try:
                body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 100000))
                if self.path == "/marks":
                    test.marks = [(int(u), int(v)) for u, v in json.loads(body)][:40]
                    test.history.clear()
                    test.depths.clear()
                    self.answer(b"{}", "application/json")
                elif self.path == "/record":
                    test.toggle_recording()
                    self.answer(b"{}", "application/json")
                else:
                    self.answer(json.dumps({"saved": test.save()}).encode(), "application/json")
            except (ValueError, TypeError, OSError) as e:
                self.answer(json.dumps({"error": str(e)}).encode(), "application/json", 400)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()


def replay(test, path):
    """Saved pictures instead of the camera."""
    with np.load(path) as f:
        rgb, depth, K = f["rgb"], f["depth"].astype(np.float32) / 1000, tuple(f["K"])
    while True:
        test.picture(rgb, depth, K)
        time.sleep(0.3)


def camera(test):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo
    from sensor_msgs.msg import Image as ImageMsg
    from window_washer.image_msg import from_msg
    from window_washer.topics import CAMERA_INFO_TOPIC, COLOR_TOPIC, DEPTH_TOPIC
    rclpy.init()
    node, newest = rclpy.create_node("camera_test"), QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    recent, info = {"color": collections.deque(maxlen=8), "depth": collections.deque(maxlen=8)}, []

    def on(name, msg):
        if name == "info":
            info[:] = [msg.k]
            return
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        recent[name].append((stamp, msg))
        other = min(recent["depth" if name == "color" else "color"], key=lambda x: abs(x[0] - stamp), default=None)
        # of the same moment; a camera that never delivers that is still better than no picture
        limit = 0.035 if test.arrived is not None and time.monotonic() - test.arrived < 2 else 0.2
        if not info or test.new is not None or other is None or abs(other[0] - stamp) > limit:
            return
        color, depth = (from_msg(m) for m in ((msg, other[1]) if name == "color" else (other[1], msg)))
        if color.shape[:2] == depth.shape:
            k = info[0]
            test.picture(color, depth.astype(np.float32) / 1000, (k[0], k[4], k[2], k[5]))
    for name, kind, topic in (("color", ImageMsg, COLOR_TOPIC), ("depth", ImageMsg, DEPTH_TOPIC), ("info", CameraInfo, CAMERA_INFO_TOPIC)):
        node.create_subscription(kind, topic, lambda msg, name=name: on(name, msg), newest)
    rclpy.spin(node)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", help="an .npz saved with the button on the page, instead of the camera")
    parser.add_argument("--frame-lip", type=float, default=0.015, help="[m] by which the window's frame sticks out in front of the glass")
    args = parser.parse_args()
    from ament_index_python.packages import get_package_share_directory
    test = Test(load_segmentation(os.path.join(get_package_share_directory("window_washer"), "models", "surface_seg.onnx")), args.frame_lip)
    serve(test)
    print(f"\nReady: open http://localhost:{PORT} in the browser. Ctrl-C ends it.", flush=True)
    try:
        replay(test, args.replay) if args.replay else camera(test)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
