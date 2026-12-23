"""ArmExecutor on fake hardware with MoveIt, scene_objects and window_source: a plan of two lanes runs as commanded, the
transfers stay off the glass, a stop ends any motion at once, a transfer never starts from the glass."""
import re
import subprocess
import threading
import time

import numpy as np
import pytest
import simlib
from helpers import start, stop
from lanes import make_lane
from window_washer.contact_force import ArmModel
from window_washer.window import Window
from window_washer.wipe_plan import LanePath, WipePlan

WINDOW = Window.from_yaml(simlib.WINDOW_SIM)
# start configurations of the test lanes, found by random search (make_lane without `near`)
NEAR = {-0.085: [2.78, -1.96, -0.65, 0.61, -0.18, -1.65, 2.13], 0.085: [-1.52, 1.58, 2.18, 0.46, 0.19, -1.16, 3.03]}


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


def lane_error(tcp, lane, t, q):
    """Largest distance [m] between the measured TCP and the lane's TCP at the same time; the time at which the
    controller started the lane is not known, so the best one counts."""
    want, got = tcp(lane.q), tcp(q)
    at = lambda t0: np.column_stack([np.interp(t - t0, lane.t, want[:, k]) for k in range(3)])
    return min(np.linalg.norm(got - at(t0), axis=1).max() for t0 in t[0] + np.arange(-0.2, 0.5, 0.005))


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    """(arm, recorder, node): ArmExecutor connected to the fake arm, brought from its zero pose (blade in the stand) to
    the start of a lane."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("window_washer_msgs.msg")
    from rclpy.parameter import Parameter
    from window_washer.executor import ArmExecutor

    log = open(tmp_path_factory.mktemp("executor") / "nodes.log", "w")
    out = dict(stdout=log, stderr=subprocess.STDOUT)
    procs = [start(["ros2", "launch", "window_washer_description", "fake_moveit.launch.py", "show_rviz:=false"], **out),
             start(["ros2", "run", "window_washer", "scene_objects"], **out),
             start(["ros2", "run", "window_washer", "window_source"], **out)]
    rclpy.init()
    # faster transfers than on the arm (0.1), only to keep the test short
    node = rclpy.create_node("test_executor", parameter_overrides=[Parameter("transfer_speed_scale", value=0.5)])
    arm, recorder = ArmExecutor(node), Recorder(node)
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()
    try:
        arm.wait_ready(120)
        q0, q1 = np.zeros(7), np.array(NEAR[0.085])
        s = (1 - np.cos(np.linspace(0, np.pi, 60))) / 2
        arm.run_lane(LanePath(0, 0, 0, np.linspace(0, 4, 60), q0 + s[:, None] * (q1 - q0), np.zeros(60, bool)))
        yield arm, recorder, node
    finally:
        for p in reversed(procs):
            stop(p)
        rclpy.try_shutdown()
        spinner.join(5)
        log.close()


@pytest.fixture
def lane(rig):
    arm, *_ = rig
    return make_lane(arm.are_valid, WINDOW, 0.085, 0.10, -0.05, near=NEAR[0.085])


def refused(motion, *args, reason):
    from window_washer.executor import ArmError
    with pytest.raises(ArmError, match=reason):
        motion(*args)


def test_plan_runs_as_commanded(rig, lane, out_dir):
    arm, recorder, _ = rig
    lanes = (lane, make_lane(arm.are_valid, WINDOW, -0.085, 0.10, -0.05, near=NEAR[-0.085]))
    marks, tcp = [], Tcp()
    run = arm._run                                                      # note when each motion begins and ends

    def noted(trajectory, what):
        t0 = time.monotonic()
        run(trajectory, what)
        marks.append((what, t0, time.monotonic()))
    arm._run = noted
    try:
        arm.run_plan(WipePlan(WINDOW, -0.02, lanes, 0.1))
    finally:
        del arm._run
    time.sleep(0.1)
    assert [re.sub(" .*", "", what) for what, *_ in marks] == ["transfer", "lane"] * 2
    t, q = recorder.since(marks[0][1])
    gaps, errors = [], []
    for i, (what, t0, t1) in enumerate(marks):
        part = (t >= t0) & (t <= t1 + 0.05)
        if what == "transfer":
            gaps.append(arm._blade_gap(q[part]))
        else:
            errors.append(lane_error(tcp, lanes[i // 2], t[part], q[part]))
            assert np.abs(q[part][-1] - lanes[i // 2].q[-1]).max() < 1e-3
    np.savez(out_dir / "executor_run.npz", t=t - t[0], q=q, tcp=tcp(q), marks=[(a - t[0], b - t[0]) for _, a, b in marks],
             **{f"lane{i}": tcp(l.q) for i, l in enumerate(lanes)})
    print(f"\nTCP error along the lanes [mm]: {np.round(np.array(errors) * 1000, 2)}, "
          f"blade in front of the glass during the transfers, at least [mm]: {np.round(np.array(gaps) * 1000, 1)}")
    assert max(errors) < 0.002
    assert min(gaps) > 0.009


def reaction(recorder, t_stop):
    """Seconds from t_stop to the last joint state that still differs from the one before; watches 1 s."""
    time.sleep(1.0)
    t, q = recorder.since(t_stop)
    moving = np.abs(np.diff(q, axis=0)).max(axis=1) > 1e-6
    return t[1:][moving].max() - t_stop if moving.any() else 0.0


def test_stop_in_the_middle_of_a_lane(rig, lane, out_dir):
    from std_msgs.msg import String
    from window_washer.topics import STOP_TOPIC
    arm, recorder, node = rig
    pub = node.create_publisher(String, STOP_TOPIC, 10)
    arm.move_to(lane.q[0])
    t0 = time.monotonic()
    t_stop = []
    threading.Timer(3.5, lambda: (t_stop.append(time.monotonic()), pub.publish(String(data="too much force")))).start()
    refused(arm.run_lane, lane, reason="too much force")
    dt = reaction(recorder, t_stop[0])
    t, q = recorder.since(t0)
    np.savez(out_dir / "executor_stop.npz", t=t - t_stop[0], tcp=Tcp()(q))
    print(f"\nthe arm stood still {dt * 1000:.0f} ms after the stop message")
    assert 0 < dt < 0.3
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
    assert 0 < reaction(recorder, t_stop) < 0.3
    assert 0.02 < np.abs(arm.current_q() - lane.q[0]).max() < 0.25
    arm.reset()


def test_transfers_that_must_not_start(rig, lane):
    """From or to a blade on the glass, and to a pose in collision: refused with the reason, the arm stays."""
    arm, *_ = rig
    onto_glass = make_lane(arm.are_valid, WINDOW, 0.085, 0.10, 0.05, depth=0.003, approach=0.02, near=NEAR[0.085])
    arm.move_to(onto_glass.q[0])
    pressed = int(np.flatnonzero(onto_glass.contact)[-1]) + 1
    refused(arm.move_to, onto_glass.q[pressed - 1], reason="at its end the blade is -[34] mm")
    arm.reset()
    refused(arm.move_to, simlib.FOLDED_Q - [np.pi, 0, 0, 0, 0, 0, 0], reason="MoveIt rejects its end pose")
    arm.reset()
    arm.run_lane(LanePath(0.085, 0.10, 0.05, onto_glass.t[:pressed], onto_glass.q[:pressed], onto_glass.contact[:pressed]))
    refused(arm.move_to, lane.q[0], reason="at its start the blade is -[34] mm")
    assert np.abs(arm.current_q() - onto_glass.q[pressed - 1]).max() < 1e-3
    arm.reset()                                                         # leave the glass along the lane
    arm.run_lane(LanePath(0.085, 0.10, 0.05, onto_glass.t[pressed - 1:] - onto_glass.t[pressed - 1],
                          onto_glass.q[pressed - 1:], onto_glass.contact[pressed - 1:]))
    arm.move_to(lane.q[0])
