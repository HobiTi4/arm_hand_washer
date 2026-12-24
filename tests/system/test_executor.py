"""ArmExecutor on fake hardware with MoveIt, scene_objects and window_source: a plan of two lanes runs as commanded, the
transfers stay off the glass and within the speed limit, a stop ends any motion at once, nothing is planned from the
glass or in a scene that is not the current window."""
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import simlib
import yaml
from helpers import start, stop
from lanes import make_lane
from window_washer.contact_force import ArmModel
from window_washer.safety import blade_depth, check_transfer
from window_washer.topics import STOP_TOPIC, format_state
from window_washer.window import Window
from window_washer.window_error import apply_error
from window_washer.wipe_plan import LanePath, WipePlan

POC = Path(__file__).resolve().parents[2] / "ros_ws" / "src" / "window_washer" / "config" / "poc.yaml"
WINDOW = Window.from_yaml(simlib.WINDOW_SIM)
# start configurations of the test lanes, found by random search (make_lane without `near`)
NEAR = {0.085: [-2.01, 0.59, 1.83, 0.37, -0.34, -1.36, -1.98], 0.255: [-2.13, 0.92, 1.51, 0.70, -0.95, -0.97, -1.77]}


class Recorder:
    """Every joint state with its time of arrival (monotonic: the wall clock of a WSL machine jumps)."""

    def __init__(self, node):
        from sensor_msgs.msg import JointState
        self.t, self.q = [], []
        node.create_subscription(JointState, "/joint_states", self.on_joint_states, 50)

    def on_joint_states(self, msg):
        position = dict(zip(msg.name, msg.position, strict=True))
        self.q.append([position[f"joint{i}"] for i in range(1, 8)])
        self.t.append(time.monotonic())

    def since(self, t0):
        n = min(len(self.t), len(self.q))
        t, q = np.array(self.t[:n]), np.array(self.q[:n])
        return t[t >= t0], q[t >= t0]


class Tcp:
    def __init__(self):
        self.model = ArmModel(str(simlib.TOOL_XML))                    # world = link_base

    def __call__(self, qs):
        out = []
        for q in qs:
            self.model.evaluate(q)
            out.append(self.model.d.site_xpos[self.model.site].copy())
        return np.array(out)


def lane_error(want, got):
    """Largest distance [m] of the measured TCP positions from the commanded path, taken as line segments."""
    a, b = want[:-1], want[1:]
    ab = b - a
    k = np.clip(((got[:, None] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    return np.linalg.norm(a + k[..., None] * ab - got[:, None], axis=-1).min(axis=1).max()


def blade_gap(arm, qs):
    """Smallest distance [m] of the blade in front of the glass over the poses qs."""
    position, direction, _ = arm._kin.path(qs)
    return -blade_depth(WINDOW, position, direction).max()


def commanded_speed(points, trajectory, dt=0.02):
    """Largest speed [m/s] of points(q) in a trajectory with positions and velocities, interpolated as the controller does
    (cubic). Not from the joint states: on a loaded machine the controller stalls and catches up."""
    t = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in trajectory.points])
    q, v = (np.array([getattr(p, name) for p in trajectory.points]) for name in ("positions", "velocities"))
    x = np.arange(0, t[-1], dt)
    i = np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 2)
    h = np.diff(t)[i][:, None]
    s = (x - t[i])[:, None] / h
    path = points((1 + 2 * s) * (1 - s) ** 2 * q[i] + s * (1 - s) ** 2 * h * v[i]
               + s**2 * (3 - 2 * s) * q[i + 1] + s**2 * (s - 1) * h * v[i + 1])
    return np.linalg.norm(np.diff(path, axis=0), axis=-1).max() / dt


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    """(arm, recorder, node): ArmExecutor connected to the fake arm, brought from its zero pose (blade in the stand) to
    the start of a lane."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("window_washer_msgs.msg")
    from window_washer import executor

    # CI machines stand still for more than 0.3 s now and then, and the executor is right to stop then. That it does so is
    # checked in ros_ws/src/window_washer/test/test_executor.py; here it would only end the test.
    patience = pytest.MonkeyPatch()
    patience.setattr(executor, "STALE_AFTER", 3.0)
    log = open(tmp_path_factory.mktemp("executor") / "nodes.log", "w")
    out = dict(stdout=log, stderr=subprocess.STDOUT)
    procs = [start(["ros2", "launch", "window_washer_description", "fake_moveit.launch.py", "show_rviz:=false"], **out),
             start(["ros2", "run", "window_washer", "scene_objects"], **out),
             start(["ros2", "run", "window_washer", "window_source"], **out)]
    rclpy.init()
    node = rclpy.create_node("test_executor", cli_args=["--ros-args", "--params-file", str(POC),
                                                         "-p", "max_lag:=3.0",            # for the same reason
                                                         "-p", "max_arm_speed:=0.5"])     # shorter transfers, quicker test
    arm, recorder = executor.ArmExecutor(node), Recorder(node)
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()
    try:
        arm.wait_ready(120)
        q0, q1 = np.zeros(7), np.array(NEAR[0.085])
        s = (1 - np.cos(np.linspace(0, np.pi, 60))) / 2
        arm.run_lane(LanePath(0, 0, 0, np.linspace(0, 2, 60), q0 + s[:, None] * (q1 - q0), np.zeros(60, bool)))
        yield arm, recorder, node
    finally:
        for p in reversed(procs):
            stop(p)
        rclpy.try_shutdown()
        spinner.join(5)
        patience.undo()
        log.close()


@pytest.fixture
def lane(rig):
    arm, *_ = rig
    return make_lane(arm.are_valid, WINDOW, 0.085, 0.10, 0.04, near=NEAR[0.085])


def refused(motion, *args, reason):
    from window_washer.executor import ArmError
    with pytest.raises(ArmError, match=reason):
        motion(*args)


def test_plan_runs_as_commanded(rig, lane, out_dir, monkeypatch):
    arm, recorder, _ = rig
    lanes = (make_lane(arm.are_valid, WINDOW, 0.255, 0.10, 0.04, near=NEAR[0.255]), lane)
    marks, trajectories, states, tcp, run = [], [], [], Tcp(), arm._run

    def noted(trajectory, what):                                        # when each motion begins and ends
        trajectories.append(trajectory)
        t0 = time.monotonic()
        run(trajectory, what)
        time.sleep(0.3)                                                 # for joint states that arrive late
        marks.append((t0, time.monotonic()))
    monkeypatch.setattr(arm, "_run", noted)
    arm.run_plan(WipePlan(WINDOW, -0.02, lanes, 0.1), lambda state, detail="": states.append(format_state(state, detail)))
    time.sleep(0.1)
    assert states == ["TRANSFER", "LANE: 0", "TRANSFER", "LANE: 1"]
    t, q = recorder.since(marks[0][0])
    parts = [q[(t >= t0) & (t <= t1 + 0.05)] for t0, t1 in marks]
    errors = [lane_error(tcp(l.q), tcp(part)) for l, part in zip(lanes, parts[1::2], strict=True)]
    gaps = [blade_gap(arm, part) for part in parts[0::2]]
    speeds = [commanded_speed(tcp, trajectory) for trajectory in trajectories[0::2]]
    np.savez(out_dir / "executor_run.npz", t=t - t[0], q=q, tcp=tcp(q), marks=np.array(marks) - t[0],
             **{f"lane{i}": tcp(l.q) for i, l in enumerate(lanes)})
    print(f"\nlanes: TCP at most {np.round(np.array(errors) * 1000, 2)} mm from the path; transfers: blade at least "
          f"{np.round(np.array(gaps) * 1000, 1)} mm off the glass, TCP at most {np.round(np.array(speeds) * 1000, 1)} mm/s; "
          f"longest gap between joint states {np.diff(t).max() * 1000:.0f} ms")
    for l, part in zip(lanes, parts[1::2], strict=True):
        assert np.abs(part[0] - l.q[0]).max() < 0.005 and np.abs(part[-1] - l.q[-1]).max() < 1e-3
    assert max(errors) < 0.002
    assert min(gaps) > 0.01
    assert 0.03 < max(speeds) <= 0.04                                   # transfer_speed


def test_no_planned_transfer_goes_through_the_glass(rig, monkeypatch):
    """From home to a lane the straight joint path passes 7 cm behind the glass. MoveIt lets the tool 10 mm into the glass
    (for the lanes), but every single plan for a transfer has to stay in front of it."""
    from window_washer import executor
    arm, *_ = rig
    home = yaml.safe_load(POC.read_text())["/**"]["ros__parameters"]["home_q"]
    gaps = []

    def noted(t, q, *args):
        gaps.append(blade_gap(arm, q))
        return check_transfer(t, q, *args)
    monkeypatch.setattr(executor, "check_transfer", noted)
    trajectory = arm._plan_transfer(np.array(home), np.array(NEAR[0.085]))
    assert commanded_speed(Tcp(), trajectory) <= 0.04                   # stretched ~5 times: velocities scaled as well
    monkeypatch.setattr(arm, "_max_arm_speed", 0.05)                    # the value of poc.yaml, for every part of the arm
    slow = arm._plan_transfer(np.array(home), np.array(NEAR[0.085]))
    parts = commanded_speed(lambda q: arm._kin.path(q)[2], slow)
    print(f"elbow, tool and camera at most {1000 * parts:.1f} mm/s, {executor._duration(slow):.0f} s")
    assert parts <= 0.05
    print(f"\n{len(gaps)} plans, blade off the glass by at least {np.round(np.array(gaps) * 1000, 1)} mm")
    assert len(gaps) >= executor.GOOD_PLANS and min(gaps) > 0.01    


def reaction(recorder, t_stop):
    """Seconds the arm still moves after t_stop, counted in control cycles (150 Hz) whose joint state differs from the one
    before. Not from the arrival times: on a loaded machine the messages come late and several at once."""
    time.sleep(1.0)
    _, q = recorder.since(t_stop)
    return np.count_nonzero(np.abs(np.diff(q, axis=0)).max(axis=1) > 1e-6) / 150


def test_stop_in_the_middle_of_a_lane(rig, lane, out_dir):
    from std_msgs.msg import String
    arm, recorder, node = rig
    pub = node.create_publisher(String, STOP_TOPIC, 10)
    arm.move_to(lane.q[0])
    t0 = time.monotonic()
    t_stop = []
    threading.Timer(2.0, lambda: (t_stop.append(time.monotonic()), pub.publish(String(data="too much force")))).start()
    refused(arm.run_lane, lane, reason="too much force")
    dt = reaction(recorder, t_stop[0])
    t, q = recorder.since(t0)
    np.savez(out_dir / "executor_stop.npz", t=t - t_stop[0], tcp=Tcp()(q))
    print(f"\nthe arm moved for {dt * 1000:.0f} ms after the stop message")
    assert dt < 0.3
    held = arm.current_q()
    assert np.abs(held - lane.q[-1]).max() > 0.05                       # stopped on the way, not at the end
    refused(arm.move_to, lane.q[0], reason="refused: stopped .*too much force")
    refused(arm.run_lane, lane, reason="refused: stopped .*too much force")
    time.sleep(0.5)
    assert np.abs(arm.current_q() - held).max() < 1e-6                  # it holds, nothing moved
    arm.reset()
    arm.move_to(lane.q[0])


def test_stop_ends_the_motion_of_another_node_too(rig, lane):
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionClient
    from rclpy.duration import Duration
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from window_washer.contact_force import JOINTS
    from window_washer.topics import TRAJECTORY_ACTION
    arm, recorder, node = rig
    arm.move_to(lane.q[0])
    end = JointTrajectoryPoint(positions=(lane.q[0] - [0, 0, 0, 0, 0, 0, 0.3]).tolist(),
                               time_from_start=Duration(seconds=3.0).to_msg())
    client = ActionClient(node, FollowJointTrajectory, TRAJECTORY_ACTION)
    assert client.wait_for_server(5.0)
    client.send_goal_async(FollowJointTrajectory.Goal(trajectory=JointTrajectory(joint_names=JOINTS, points=[end])))
    time.sleep(1.0)
    t_stop = time.monotonic()
    arm.stop("operator")
    assert reaction(recorder, t_stop) < 0.3
    assert 0.02 < np.abs(arm.current_q() - lane.q[0]).max() < 0.25
    arm.reset()


def test_transfers_that_must_not_start(rig, lane):
    """From or to a blade on the glass, and to a pose in collision: refused with the reason, the arm stays."""
    arm, *_ = rig
    onto_glass = make_lane(arm.are_valid, WINDOW, 0.085, 0.10, 0.08, depth=0.003, approach=0.02, near=NEAR[0.085])
    arm.move_to(onto_glass.q[0])
    pressed = int(np.flatnonzero(onto_glass.wiping)[-1]) + 1
    refused(arm.move_to, onto_glass.q[pressed - 1], reason="at its end: the blade is [34] mm behind the surface")
    arm.reset()
    refused(arm.move_to, simlib.FOLDED_Q - [np.pi, 0, 0, 0, 0, 0, 0], reason="MoveIt rejects its end pose")
    arm.reset()
    arm.run_lane(LanePath(0.085, 0.10, 0.08, onto_glass.t[:pressed], onto_glass.q[:pressed], onto_glass.wiping[:pressed]))
    refused(arm.move_to, lane.q[0], reason="at its start: the blade is [34] mm behind the surface")
    assert np.abs(arm.current_q() - onto_glass.q[pressed - 1]).max() < 1e-3
    arm.reset()                                                         # leave the glass along the lane
    arm.run_lane(LanePath(0.085, 0.10, 0.08, onto_glass.t[pressed - 1:] - onto_glass.t[pressed - 1],
                          onto_glass.q[pressed - 1:], onto_glass.wiping[pressed - 1:]))
    arm.move_to(lane.q[0])


def test_nothing_is_planned_in_a_wrong_scene(rig, lane, monkeypatch):
    arm, *_ = rig
    refused(arm.run_plan, WipePlan(apply_error(WINDOW, normal_offset=0.01), -0.02, (lane,), 0.1), reason="another window")
    arm.reset()
    monkeypatch.setattr(arm, "_stand_size", [0.30, 0.30, 1.02])
    refused(arm.move_to, lane.q[0], reason="stand is 20 mm off in MoveIt's scene")
    arm.reset()
    monkeypatch.undo()
    monkeypatch.setitem(arm._surroundings["window"], "glass_thickness", 0.012)
    monkeypatch.setattr(arm, "_scene_checked", 0.0)
    refused(arm.is_valid, lane.q[0], reason="window_glass is 6 mm off")
