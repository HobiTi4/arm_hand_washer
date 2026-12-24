"""`calib` of arm_search.py with an arm that is not built as the model says: every joint a little off, a lens with distortion. Here because
it needs OpenCV (any version)."""
import numpy as np
import pytest
import simlib
import yaml
from arm_guard import Shapes
from arm_move import Planner
from window_washer.kinematics import ArmKinematics
from window_washer.safety import SafetyModel

cv2 = pytest.importorskip("cv2")
import arm_search  # noqa: E402
from hand_eye import Board, Calibration, Kinematics, Lens, calibrate_arm, different_poses, joints_of, turn, turn_vector  # noqa: E402

K = np.array([919.0, 919.0, 641.0, 362.0])
BOARD = [6, 6, 46.67, 34.0, "4X4_50"]
START = np.radians([-21.4, -15.6, 0.9, 96.5, -3.3, 111.6, 71.8])       # where the real arm was calibrated on 24 Dec 2026
THERE = np.radians([-95.0, -45.0, -16.0, 55.0, 16.0, 13.0, 65.0])       # where it then looked at the window
BETWEEN = np.radians([-60.0, -35.0, -10.0, 70.0, 10.0, 60.0, 70.0])


@pytest.fixture(scope="module")
def model():
    return SafetyModel(simlib.TOOL_XML)


@pytest.fixture(scope="module")
def nominal(model):
    return joints_of(model)


class RealArm:
    """The arm and camera as they really are, and the board in front of them."""

    def __init__(self, nominal, seed=0, size=1.0):
        rng = np.random.default_rng(seed)
        change = size * np.column_stack([rng.normal(0, 0.0015, (7, 3)), np.radians(rng.normal(0, 0.35, (7, 3)))])
        self.kinematics, self.lens, self.q, self.rng = Kinematics(nominal, change), Lens(0.05, 0.3), START.copy(), rng
        self.mount, self.target, self.seconds = (turn([0.03, -0.06, 0.05]), np.array([-0.04, -0.10, -0.01])), Board(*BOARD), 0.0

    def camera(self, q):
        R, p = (x[0] for x in self.kinematics.flange(q))
        return R @ self.mount[0], R @ self.mount[1] + p

    def put_board(self, distance=0.6):
        """In front of the camera as it stands now, a little turned."""
        R, p = self.camera(self.q)
        tilt = turn([0.15, -0.1, 0.2])
        self.place = R @ tilt, R @ (np.array([0, 0, distance]) - tilt @ self.target.corners.mean(0)) + p

    def seen(self, q):
        """What Board.find would return."""
        R, p = self.camera(q)
        c = (self.target.corners @ self.place[0].T + self.place[1] - p) @ R
        pixels = self.lens.bend(c[:, :2] / c[:, 2:]) * K[:2] + K[2:]
        ids = np.flatnonzero((c[:, 2] > 0.2) & (pixels > 8).all(1) & (pixels < [1272, 712]).all(1))
        return (ids, pixels[ids] + self.rng.normal(0, 0.12, (len(ids), 2))) if len(ids) >= 10 else None

    # what arm_search needs of an arm
    def current_q(self):
        return self.q.copy()

    def run_path(self, t, q, _):
        self.seconds, self.q = self.seconds + t[-1], q[-1].copy()


@pytest.fixture
def search(model, nominal, tmp_path, monkeypatch):
    """arm_search.Search on a RealArm; the picture is only the number of the shot, `find` looks up what the camera saw."""
    monkeypatch.setattr(arm_search, "DATA", str(tmp_path))
    monkeypatch.setattr(arm_search, "FOLDER", str(tmp_path / "camera"))
    monkeypatch.setattr(arm_search, "MOUNT", str(tmp_path / "camera_mount.yaml"))
    monkeypatch.setattr(arm_search, "BOARD", str(tmp_path / "charuco.yaml"))
    monkeypatch.setattr("builtins.input", lambda _: "")
    (tmp_path / "charuco.yaml").write_text(yaml.safe_dump(BOARD))
    times = iter(range(100))
    monkeypatch.setattr(arm_search.time, "strftime", lambda f: f"run_{next(times):02d}")
    arm, shots = RealArm(nominal), []

    def make():
        planner = Planner(ArmKinematics(simlib.TOOL_XML), model, {}, Shapes(model, "gripper"))
        s = arm_search.Search(arm, planner, lambda q: "", None)

        def shoot():
            shots.append(arm.seen(arm.q))
            R, p = s.flange()
            return {"rgb": np.array([len(shots) - 1]), "K": K, "q": arm.current_q(), "R": R, "p": p}
        monkeypatch.setattr(s, "shoot", shoot)
        monkeypatch.setattr(s.target, "find", lambda rgb: shots[int(rgb[0])])
        return s
    return arm, make


def error(calibration, arm, a, b):
    """(mm, deg) of the camera's motion between the joint angles a and b."""
    out = []
    for camera in (calibration.camera, arm.camera):
        (Ra, pa), (Rb, pb) = camera(a), camera(b)
        out.append((Ra.T @ Rb, Ra.T @ (pb - pa)))
    return 1000 * np.linalg.norm(out[0][1] - out[1][1]), np.degrees(np.linalg.norm(turn_vector(out[0][0].T @ out[1][0])))


def test_two_runs_from_different_places(search, nominal, tmp_path, capsys):
    arm, make = search
    arm.put_board()
    s = make()
    s.calib(0)
    first = capsys.readouterr().out
    assert "one set only" in first and "NOT good enough yet" in first and not s.mount.report["good"]
    assert "ELBOW" in first
    turned = np.degrees(s.mount.high - s.mount.low)
    assert turned[2] > 45 and turned[4] > 30                   # J3 and J5: by the elbow
    assert s.mount.lens.radius > 0.4                           # the board was in the corners of the picture
    assert np.allclose(arm.q, START) and arm.seconds < 200

    arm.q = THERE.copy()
    arm.put_board(0.7)
    s.calib(0)
    second = capsys.readouterr().out
    report = s.mount.report
    assert report["tested_on"] == "sets" and report["predicted"] < 1.0 and report["good"], second
    assert "a whole run that was not used is predicted" in second and " Good." in second
    # between the two places, where no picture was taken: the model of the arm alone is much worse
    mm, deg = error(s.mount, arm, START, BETWEEN)
    plain = Calibration(nominal, np.zeros((7, 6)), (s.mount.R, s.mount.p), Lens(), START, START, {})
    assert mm < 2.0 and deg < 0.15 and error(plain, arm, START, BETWEEN)[1] > 3 * deg
    # what was written is what is used after the next start
    again = make()
    for a, b in zip(again.mount.camera(BETWEEN), s.mount.camera(BETWEEN), strict=True):
        assert np.allclose(a, b)
    assert np.allclose(again.flange(BETWEEN)[1], s.mount.arm.flange(BETWEEN)[1][0])


def shots_at(arm, middle, n, seed, spread=0.35):
    rng, out = np.random.default_rng(seed), []
    arm.q = middle.copy()
    arm.put_board()
    while len(out) < n:
        q = middle + rng.uniform(-spread, spread, 7) * [0.4, 0.4, 1, 0.4, 1, 0.4, 1]
        if (view := arm.seen(q)) is not None:
            out.append((q, view))
    return out


KM = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]])


def test_the_same_poses_twice_prove_nothing(nominal):
    arm = RealArm(nominal, 1)
    first = shots_at(arm, START, 11, 5)
    arm.place = arm.place[0] @ turn([0, 0, 1.0]), arm.place[1] + [0.03, 0.02, 0.0]
    second = [(q + 1e-4, view) for q, _ in first if (view := arm.seen(q)) is not None]
    report = calibrate_arm([second, first], KM, arm.target, nominal).report
    assert report["poses"] == 11 and report["tested_on"] == "poses" and not report["good"] and "repeat the same joint angles" in report["why"]
    assert len(np.unique(different_poses([q for q, _ in first + second]))) == 11


def test_an_older_run_with_another_mount_is_left_out(nominal):
    arm = RealArm(nominal, 2)
    old = shots_at(arm, THERE, 12, 6)
    arm.mount = arm.mount[0] @ turn([0.0, 0.05, 0.0]), arm.mount[1] + [0.01, 0.0, 0.0]
    new = shots_at(arm, START, 12, 7)
    calibration = calibrate_arm([new, old], KM, arm.target, nominal)
    assert calibration.report["left_out"] == [1] and calibration.report["sets"] == 1
    assert error(calibration, arm, *(new[i][0] for i in (0, 5)))[0] < 1.0


def test_a_calibration_of_the_old_kind_is_refused(search, tmp_path, capsys):
    (tmp_path / "camera_mount.yaml").write_text(yaml.safe_dump({"R": np.eye(3).tolist(), "p": [0, 0, 0], "joint_offsets": [0] * 7, "report": {}}))
    s = search[1]()
    assert s.mount is None and "calibrate again" in capsys.readouterr().out
    with pytest.raises(ValueError, match="calibrate again"):
        s.search()


def test_too_few_different_poses(nominal):
    arm = RealArm(nominal, 3)
    shots = shots_at(arm, START, 5, 8)
    with pytest.raises(ValueError, match="are needed"):
        calibrate_arm([shots * 3], KM, arm.target, nominal)


def test_lens_beyond_what_was_seen_does_not_grow():
    lens = Lens(0.05, 0.3, 0.3)
    factor = lens.bend(np.array([[0.3, 0.0], [0.8, 0.0]]))[:, 0] / [0.3, 0.8]
    assert factor[0] == pytest.approx(factor[1]) and factor[0] == pytest.approx(1 + 0.05 * 0.09 + 0.3 * 0.0081)
