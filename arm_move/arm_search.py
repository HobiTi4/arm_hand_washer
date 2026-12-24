"""arm_move with the camera on the arm (move.sh search). All commands of arm_move.py, and:

  calib     finds where the camera sits on the arm and how the arm really is built. Before it: the ChArUco board (charuco.pdf) stands
            still, about 45 cm in front of the camera, large in the picture. The arm looks at it from 13 poses around the present
            one, some with the elbow turned to the side. Run it once more from another place: every run adds to the earlier ones.
            `calib 20` waits 20 s after Enter: to show the board on this computer's screen (http://localhost:8081/board)
            and to step back. `calib new` forgets the earlier runs: after the camera was taken off
  board     COLUMNS ROWS SQUARE MARKER DICTIONARY, e.g. board 14 9 20 15 5X5_100: which ChArUco board you have, squares and sizes
            in mm as on its label. Without numbers: what the camera sees now. Remembered
  search    looks for the window or board from 9 poses, up to 15 cm around the present one, and shows it on http://localhost:8081
  look      takes one picture with the pose of the arm

The camera runs in a process of its own (camera_test.py), the arm must not wait for pictures.
"""
import glob
import io
import json
import os
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import yaml
from arm_move import DATA, Prompt, connection
from hand_eye import MIN_CORNERS, OWN, Board, Calibration, Kinematics, calibrate_arm, joints_of, markers_in

CAMERA = "http://localhost:8081"
MOUNT = DATA + "/camera_mount.yaml"
BOARD = DATA + "/charuco.yaml"
FOLDER = DATA + "/camera"
PIVOT = 0.45             # [m] in front of the flange: the board, around which the arm looks
SETTLE = 1.0             # [s] standing before a picture
HELP = __doc__.split("\n\n")[1]

# Turns about the flange's x, y, z [deg], a step along z [m], and how far the elbow (J3) goes to the side [deg]: the camera looks at the
# board from the same place, but every joint stands elsewhere. Without that the joints cannot be told apart
CALIB = [(0, 0, 0, 0, 0), (14, 0, 0, 0, 35), (0, 14, 0, 0, 35), (-14, -12, 15, 0, 35), (0, 0, 25, -0.05, 35), (12, 12, -15, 0, -35),
         (-12, 12, 0, 0, -35), (0, -14, 0, -0.05, -35), (-10, -10, -25, 0, -35)]
CORNERS = [(9, 17, 0), (-9, 17, 0), (-9, -17, 0), (9, -17, 0)]    # turns in place [deg]: the board in a corner of the picture, for the lens
OUTSIDE = np.radians(10)                                       # joint angles this far outside the calibrated ones: say so
SEARCH = [(x, y) for i, y in enumerate((-0.12, 0.0, 0.12)) for x in ((-0.15, 0.0, 0.15) if i % 2 == 0 else (0.15, 0.0, -0.15))]


def turned(R, p, degrees, along=0.0, pivot=PIVOT):
    """Flange pose that looks at the same point `pivot` ahead from another side."""
    dR = cv2.Rodrigues(np.radians(np.array(degrees, float)))[0]
    return R @ dR, p + R @ (np.array([0, 0, pivot]) + dR @ np.array([0, 0, along - pivot]))


def smaller(depth, K, shape):
    """(depth [m], (fx, fy, cx, cy)) of a depth picture [mm] sampled at the size of the labels."""
    f = shape[1] / depth.shape[1]
    rows, cols = (((np.arange(n) + 0.5) / f).astype(int) for n in shape)
    return depth[rows][:, cols] / 1000, (K[0] * f, K[1] * f, (K[2] + 0.5) * f - 0.5, (K[3] + 0.5) * f - 0.5)


class Search(Prompt):
    def __init__(self, arm, planner, collision, poses_file):
        super().__init__(arm, planner, collision, poses_file)
        self.segment, self.target, self.nominal, self.mount, self.old = None, Board(*OWN), joints_of(planner.model), None, ""
        if os.path.exists(MOUNT):
            with open(MOUNT) as f:
                try:
                    self.mount = Calibration.load(self.nominal, yaml.safe_load(f))
                except ValueError as e:
                    self.old = str(e)
                    print(f"  {MOUNT.replace(DATA, '~/arm_wipe')}: {e}")
        if os.path.exists(BOARD):
            with open(BOARD) as f:
                self.target = Board(*yaml.safe_load(f))

    def flange(self, q=None):
        """(R, p) of the flange at q, or now: of the real arm if it is calibrated, else of the model."""
        arm = self.mount.arm if self.mount is not None else Kinematics(self.nominal)
        R, p = arm.flange(self.arm.current_q() if q is None else q)
        return R[0], p[0]

    def command(self, words):
        name = words[0].lower()
        if name == "calib":
            rest = [w for w in words[1:] if w != "new"]
            if len(rest) > 1 or (rest and not rest[0].isdigit()):
                raise ValueError("calib, calib SECONDS, calib new or calib new SECONDS")
            self.calib(int(rest[0]) if rest else 0, "new" in words[1:])
        elif name == "board":
            self.board(words[1:])
        elif name == "search":
            self.search()
        elif name == "look":
            self.keep(f"{FOLDER}/look_{time.strftime('%H-%M-%S')}", [self.shoot()])
        else:
            super().command(words)
            if name == "help":
                print(HELP)

    # --- pictures

    def shoot(self):
        """A picture and the pose it was taken from; the arm has to stand."""
        time.sleep(SETTLE)
        before = self.arm.current_q()
        try:
            with urllib.request.urlopen(CAMERA + "/capture", timeout=15) as answer, np.load(io.BytesIO(answer.read())) as f:
                shot = {k: f[k] for k in f.files}
        except urllib.error.HTTPError as e:
            raise ValueError(f"camera: {e.read().decode()}") from e
        except OSError as e:
            raise ValueError(f"the camera program does not answer ({e}), see ~/arm_wipe/log/camera_page.log and camera.log") from e
        if np.abs(self.arm.current_q() - before).max() > 0.002:
            raise ValueError("the arm moved during the picture")
        R, p = self.flange()
        return {**shot, "q": before, "R": R, "p": p}

    def keep(self, folder, shots):
        os.makedirs(folder, exist_ok=True)
        for i, shot in enumerate(shots):
            np.savez_compressed(f"{folder}/{i:02d}.npz", **shot)
        print(f"  {len(shots)} pictures in ~/arm_wipe{folder.removeprefix(DATA)}")

    def tour(self, goals, look, wait=0, elbow=None):
        """Wait, then drive to the flange poses goals [(R, p)] and call look() at each, then back. All ways are checked before the first one.
        elbow: for every goal, how far [rad] J3 should be from where it is now; the nearest that passes the checks is taken."""
        from window_washer.simple_paths import joint_line
        start = q = self.arm.current_q()
        kin, ways, left_out = self.planner.kin, [], []
        R0, p0 = self.flange(q)
        (tcp,), (Rt,) = kin.fk(q[None])                        # the kinematics are those of the squeegee's TCP, fixed to the flange
        seeds = start + np.vstack([np.zeros(7), np.random.default_rng(0).uniform(-0.7, 0.7, (40, 7))])
        for i, (R, p) in enumerate(goals, 1):
            turn, why, side = R @ R0.T, "out of reach from here", 0.0 if elbow is None else elbow[i - 1]
            found, ok = kin.ik(seeds + side * (np.arange(7) == 2), p + turn @ (tcp - p0), turn @ Rt)
            ok &= ((found > kin.lower + 0.1) & (found < kin.upper - 0.1)).all(1) & (np.abs(found - start).max(1) < 1.3)
            found = found[ok]
            far = np.abs(found - q).max(1) + np.abs(found - start).max(1)                                    # the nearest ones
            if elbow is not None:
                far = 10 * np.abs(found[:, 2] - start[2] - side).round(1) + far                              # the elbow first
            for goal in found[np.argsort(far)][:4 if elbow is None else 12]:
                if np.abs(goal - q).max() < 1e-3:
                    ways.append(None)
                    break
                try:
                    t, path = self.planner._checked(*joint_line(q, goal, self.planner.model, self.planner.speed / 1000, 0.35))
                    if why := self.collision(path):
                        continue
                except ValueError as e:
                    why = str(e)
                    continue
                ways.append((t, path))
                q = goal
                break
            else:
                left_out.append(f"pose {i}: {why}")
        if len(ways) < 3:
            raise ValueError(f"only {len(ways)} of {len(goals)} poses are possible here; {'; '.join(left_out)}")
        back = None
        if np.abs(q - start).max() > 1e-3:
            back = self.planner._checked(*joint_line(q, start, self.planner.model, self.planner.speed / 1000, 0.35))
            if why := self.collision(back[1]):
                raise ValueError(f"the way back: {why}")
        for line in left_out:
            print(f"  left out, {line}")
        seconds = sum(w[0][-1] for w in [*ways, back] if w) + 2 * len(ways)
        rest = self.planner.model.fk(start)[2]
        swing = max(np.linalg.norm(self.planner.model.path(w[1][::10])[2] - rest, axis=2).max() for w in ways if w)
        print(f"  {len(ways)} poses, up to {1000 * max(np.linalg.norm(p - p0) for _, p in goals):.0f} mm from here, then back: about {seconds:.0f} s\n"
              f"  parts of the arm, also its ELBOW, move up to {100 * swing:.0f} cm to the side: is there room?")
        if input("No collision found. Enter = MOVE, n = no: ").strip():
            print("not moved")
            return None
        shots = []
        try:
            for left in range(wait, 0, -1):
                print(f"\r  the arm moves in {left} s ... Ctrl-C ends it  ", end="", flush=True)
                time.sleep(1)
            for i, way in enumerate(ways, 1):
                print(f"  {i}/{len(ways)}", end=" ", flush=True)
                if way:
                    self.arm.run_path(*way, f"pose {i}")
                shots.append(look())
            print()
            if back:
                self.arm.run_path(*back, "way back")
        except KeyboardInterrupt:
            print("\nSTOPPED by Ctrl-C. `reset` allows motions again")
            self.arm.stop("Ctrl-C")
            return None
        return shots

    # --- calibration

    def board(self, words):
        if words:
            try:
                columns, rows, square, marker, dictionary = words
                self.target = Board(int(columns), int(rows), float(square), float(marker), dictionary.upper().removeprefix("DICT_"))
            except ValueError as e:
                raise ValueError(f"board COLUMNS ROWS SQUARE_mm MARKER_mm DICTIONARY, e.g. board 14 9 20 15 5X5_100 ({e})") from None
            with open(BOARD, "w") as f:
                yaml.safe_dump(list(self.target.spec), f)
        print("  the board is {} x {} squares of {:g} mm, markers of {:g} mm, dictionary {}".format(*self.target.spec))
        rgb = self.shoot()["rgb"]
        found, seen = self.target.find(rgb), markers_in(rgb)
        print("  the camera sees " + ("; ".join(f"{n} markers of {name} (numbers {low} to {high})" for n, name, low, high in seen[:3]) or "no markers"))
        print(f"  {len(found[0])} of {len(self.target.corners)} corners found: ready for `calib`" if found else "  this board is NOT found: check its numbers")

    def calib(self, wait, new=False):
        missing = f"the camera does not see {MIN_CORNERS} corners of the ChArUco board, look at {CAMERA}, or is it another board? See `board`"
        if not wait and self.target.find(self.shoot()["rgb"]) is None:
            raise ValueError(missing)
        found, shot_first = [], []

        def look():
            shot = self.shoot()
            points = self.target.find(shot["rgb"])
            print(f"{len(points[0])} corners" if points is not None else "no board", end=", ", flush=True)
            if points is None and not shot_first:
                raise ValueError(missing)                      # before the first motion: pose 1 is where the arm stands
            shot_first.append(True)
            if points is not None:
                found.append((shot["q"], points))
            return shot

        R, p = self.flange(self.arm.current_q())
        goals = [turned(R, p, c[:3], c[3]) for c in CALIB] + [turned(R, p, c, pivot=0.0) for c in CORNERS]
        shots = self.tour(goals, look, wait, np.radians([c[4] for c in CALIB] + [0] * len(CORNERS)))
        if shots is None:
            return
        folder = f"{FOLDER}/calib_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
        self.keep(folder, shots)
        with open(folder + "/set.yaml", "w") as f:             # new: the camera was mounted anew, older sets do not count from here on
            yaml.safe_dump({"board": list(self.target.spec), "new_mount": new}, f)
        k = shots[0]["K"]
        names, sets = self.earlier(folder, k)
        self.mount = calibrate_arm([found, *sets], np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.0]]), self.target, self.nominal)
        self.old, report = "", self.mount.report
        with open(MOUNT, "w") as f:
            yaml.safe_dump({**self.mount.save(), "board": list(self.target.spec), "date": time.strftime("%Y-%m-%d %H:%M")}, f)
        pc = 1000 * self.mount.p
        for i in report["left_out"]:
            print(f"  {names[i - 1]} does not fit to this one and is left out: was the camera or the board moved? After a new mount: `calib new`")
        print(f"  camera on the flange [mm]: x {pc[0]:.1f}  y {pc[1]:.1f}  z {pc[2]:.1f}\n  {report['views']} pictures from {report['poses']} different poses "
              f"in {report['sets']} run{'s' * (report['sets'] > 1)} agree within {report['pixels']:.2f} px\n  {'a whole run' if report['tested_on'] == 'sets' else 'a pose'} that was not used is "
              f"predicted to {report['predicted']:.2f} px, about {650 * report['predicted'] / k[0]:.1f} mm at the board\n  "
              + ("Good." if report["good"] else f"NOT good enough yet: {report['why']}.") + " It holds for joint angles like these: "
              + ", ".join(f"J{i + 1} {a:.0f} to {b:.0f}" for i, (a, b) in enumerate(np.degrees([self.mount.low, self.mount.high]).T) if i))

    def earlier(self, now, K):
        """(names, sets for calibrate_arm) of the runs before the folder `now` with the same board and the same camera on the same mount."""
        names, sets = [], []
        folders = sorted(glob.glob(FOLDER + "/calib_*"), reverse=True)
        for folder in [now, *(f for f in folders if f < now)]:
            about = {}
            if os.path.exists(folder + "/set.yaml"):
                with open(folder + "/set.yaml") as f:
                    about = yaml.safe_load(f)
            if folder != now and about.get("board", list(self.target.spec)) == list(self.target.spec):
                views = []
                for name in sorted(glob.glob(folder + "/*.npz")):
                    with np.load(name) as f:
                        if np.allclose(f["K"], K, atol=0.5) and (points := self.target.find(f["rgb"])) is not None:
                            views.append((f["q"], points))
                if views:
                    names.append(os.path.basename(folder))
                    sets.append(views)
            if about.get("new_mount"):
                break
        return names, sets

    # --- search

    def search(self):
        from ament_index_python.packages import get_package_share_directory
        from window_washer import surface_detector
        from window_washer.surface_detector import SurfaceDetector, View, load_segmentation
        if self.mount is None:
            raise ValueError(self.old or "first `calib`: nobody knows yet where the camera sits on the arm")
        R, p = self.flange(self.arm.current_q())
        shots = self.tour([(R, p + R @ np.array([x, y, 0.0])) for x, y in SEARCH], lambda: self.shoot())
        if shots is None:
            return
        folder = f"{FOLDER}/search_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
        self.keep(folder, shots)
        self.segment = self.segment or load_segmentation(os.path.join(get_package_share_directory("window_washer"), "models", "surface_seg.onnx"))
        detector = SurfaceDetector()
        for s in shots:
            Rv, pv = self.mount.camera(s["q"])
            s["rgb"] = self.mount.lens.straighten(s["rgb"], s["K"])        # the aligned depth has no distortion
            label = self.segment(s["rgb"], Rv)
            detector.add(View(label, *smaller(s["depth"], s["K"], label.shape), Rv, pv))
        window, text = detector.detect()
        rough = ""
        if window is None:                                     # the same with loose limits: to look at, never to touch
            strict, surface_detector.MAX_VIEW_SPREAD = surface_detector.MAX_VIEW_SPREAD, 0.025
            window, loose = detector.detect()
            surface_detector.MAX_VIEW_SPREAD = strict
            if window is not None:
                rough, text = f"ONLY ROUGHLY, not good enough to touch it ({text})", loose
        doubts = [] if self.mount.report["good"] else [f"the calibration is not good enough yet ({self.mount.report['why']})"]
        if over := [f"J{i} {np.degrees(x):.0f} deg" for i, x in self.mount.outside([s["q"] for s in shots]) if x > OUTSIDE]:
            doubts.append(f"the arm stood outside of the calibrated joint angles ({', '.join(over)}): calibrate here as well")
        if doubts:
            rough = "; ".join([rough or "ONLY ROUGHLY, not good enough to touch it", *doubts])
            print("  " + "\n  ".join(doubts))
        result = {"found": window is not None, "rough": rough, "text": text, "views": len(detector.views),
                  "seen": {name: round(100 * float(np.mean([(v.label == c).mean() for v in detector.views])), 1)
                           for name, c in (("frame", 1), ("glass", 2), ("board", 4))}}
        if window is not None:
            result.update(kind=window.kind, width=window.width, height=window.height, corners=window.corners().tolist(),
                          centre=window.position.tolist(), normal=window.normal.tolist())
            left, right = window.position - window.width / 2 * window.rotation[:, 0], window.position + window.width / 2 * window.rotation[:, 0]
            print(f"  FOUND {rough}, {text}\n  its left edge is at x {1000 * left[0]:.0f} y {1000 * left[1]:.0f} mm, its right edge at x {1000 * right[0]:.0f} y {1000 * right[1]:.0f} mm")
        else:
            print(f"  not found: {text}\n  frame {result['seen']['frame']} %, glass {result['seen']['glass']} %, board {result['seen']['board']} % of the pictures")
        with open(folder + "/result.json", "w") as f:
            json.dump(result, f)
        self.picture(shots, detector.views, window)

    @staticmethod
    def picture(shots, views, window):
        """All pictures with the classes and, in red, the window found, projected into each: it must lie on the real edges."""
        from classes import overlay
        tiles = []
        for s, v in zip(shots, views, strict=False):
            tile = overlay(cv2.resize(s["rgb"], (640, 360), interpolation=cv2.INTER_AREA), v.label, 0.25)
            if window is not None:
                c = (window.corners() - v.p) @ v.R
                if (c[:, 2] > 0.1).all():
                    px = np.column_stack([v.K[0] * c[:, 0] / c[:, 2] + v.K[2], v.K[1] * c[:, 1] / c[:, 2] + v.K[3]])
                    tile = cv2.polylines(tile.copy(), [np.round(px).astype(np.int32).clip(-5000, 5000)], True, (255, 0, 0), 3, cv2.LINE_AA)
            tiles.append(tile)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
        page = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        os.makedirs(FOLDER, exist_ok=True)
        cv2.imwrite(FOLDER + "/result.new.jpg", page[..., ::-1])
        os.replace(FOLDER + "/result.new.jpg", FOLDER + "/result.jpg")


if __name__ == "__main__":
    print(f"The camera's picture: {CAMERA}")
    with connection() as connected:
        print(HELP)
        Search(*connected).run()
