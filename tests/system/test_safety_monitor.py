"""safety_monitor node: silent in a clean run, repeats the reason on /wipe/stop after each fault, loud about missing data."""
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from example_lanes import WINDOW, make_lane
from helpers import start, stop
from test_safety import KIN
from window_washer.contact_force import JOINTS
from window_washer.safety import DEPTH_MARGIN, blade_depth
from window_washer.topics import JOINT_STATES_TOPIC, STATE_TOPIC, STOP_TOPIC, WRENCH_TOPIC

POC = Path(__file__).resolve().parents[2] / "ros_ws" / "src" / "window_washer" / "config" / "poc.yaml"
NODE = ["ros2", "run", "window_washer", "safety_monitor"]


@pytest.fixture
def arm(ros):
    """A stand-in for the arm, the scenario and the contact monitor, with the safety_monitor node running."""
    from dataclasses import replace

    from geometry_msgs.msg import WrenchStamped
    from rclpy.duration import Duration
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg

    class Arm:
        def __init__(self):
            self.proc = start(NODE + ["--ros-args", "--params-file", str(POC)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.node, self.stops = ros.create_node("safety_monitor_test"), []
            self.node.create_subscription(String, STOP_TOPIC, lambda msg: self.stops.append((time.monotonic(), msg.data)), 10)
            self.joints = self.node.create_publisher(JointState, JOINT_STATES_TOPIC, 10)
            self.wrench = self.node.create_publisher(WrenchStamped, WRENCH_TOPIC, 10)
            self.states = self.node.create_publisher(String, STATE_TOPIC, WINDOW_QOS)
            self.windows = self.node.create_publisher(type(to_msg(WINDOW)), WINDOW_TOPIC, WINDOW_QOS)
            self.window(0.0)
            end = time.monotonic() + 30.0
            while not (self.joints.get_subscription_count() and self.wrench.get_subscription_count()
                       and self.states.get_subscription_count() and self.node.count_publishers(STOP_TOPIC)):
                assert time.monotonic() < end and self.proc.poll() is None, "safety_monitor did not start"
                self.spin(0.05)
            self.confirm(0.005)

        def spin(self, seconds):
            end = time.monotonic() + seconds
            while (left := end - time.monotonic()) > 0:
                ros.spin_once(self.node, timeout_sec=left)

        def state(self, name):
            self.states.publish(String(data=name))

        def confirm(self, press_depth):
            self.state(f"WAIT_CONFIRM: press_depth={press_depth:.4f} coverage=0.900 notes=")
            self.spin(0.3)

        def window(self, closer):
            self.windows.publish(to_msg(replace(WINDOW, position=WINDOW.position - [closer, 0, 0])))

        def follow(self, lane, seconds, begin=0.0, speed=1.0, force=0.0, until_stop=False, rate=100.0, clock=lambda s: 0.0):
            """Publishes the lane from second `begin` on, as joint states and forces. clock(s): error of the clock of the
            time stamps at second s of the lane. Returns the time of the start."""
            t0 = time.monotonic()
            for k in range(int(seconds * rate)):
                self.spin(max(t0 + k / rate - time.monotonic(), 0))
                # position and time stamp of the same moment, also if this process is held up right here
                while True:
                    before, stamp, now = time.monotonic(), self.node.get_clock().now(), time.monotonic()
                    if now - before < 0.002:
                        break
                s = begin + speed * (now - t0)
                msg = JointState(name=JOINTS, position=[float(np.interp(s, lane.t, x)) for x in lane.q.T])
                msg.header.stamp = (stamp + Duration(seconds=clock(s))).to_msg()
                self.joints.publish(msg)
                if force is not None:
                    wrench = WrenchStamped()
                    wrench.wrench.force.z = force
                    self.wrench.publish(wrench)
                if until_stop and self.stops:
                    break
            return t0

        def log(self):
            stop(self.proc)
            return self.proc.stdout.read()

    arm = Arm()
    yield arm
    arm.node.destroy_node()
    stop(arm.proc)


@pytest.mark.timing
def test_clean_run_then_every_fault(arm):
    lane = make_lane(-0.255, v_bottom=0.2)
    mid = float(lane.t[lane.wiping][0]) + 4.0                  # the blade moves at ~35 mm/s on the glass

    def fault(cause, act, lane=lane, begin=mid):
        """A new run with 0.5 s of clean motion, then act() -> time of the fault. Returns how long the stop took."""
        arm.stops.clear()
        arm.follow(lane, 0.1, begin=begin)                     # forces arrive before the lane begins
        arm.state("LANE: 0")
        arm.follow(lane, 0.5, begin=begin, force=20.0)
        assert arm.stops == [], f"alarm before the fault '{cause}'"
        t0 = act()
        arm.spin(1.0)
        reasons = {reason for _, reason in arm.stops}
        assert len(reasons) == 1 and cause in reasons.pop(), f"{cause}: {arm.stops}"
        assert 0.07 < np.diff([t for t, _ in arm.stops]).mean() < 0.15          # about 10 Hz, until the run has stopped
        arm.state("STOPPED: " + arm.stops[0][1])
        arm.spin(0.2)
        n = len(arm.stops)
        arm.spin(0.3)
        assert len(arm.stops) == n
        return arm.stops[0][0] - t0

    arm.follow(lane, 0.1)
    arm.state("LANE: 0")
    # the clock of the time stamps is set twice: by +3.2 s, then by -0.5 s
    arm.follow(lane, float(lane.t[-1]), force=20.0, clock=lambda s: 3.2 * (s > 5) - 0.5 * (s > 9))
    assert arm.stops == [], "false alarm in a clean lane"
    arm.state("DONE")
    arm.spin(0.2)

    def silence():
        t0 = time.monotonic()
        arm.spin(0.6)
        return t0

    def new_window():
        t0 = time.monotonic()
        arm.window(0.02)
        arm.follow(lane, 0.3, begin=mid + 0.5)
        arm.window(0.0)
        arm.spin(0.1)
        return t0

    deep = make_lane(-0.255, press_depth=0.012, v_bottom=0.2)
    tcp, blade, _ = KIN.path(deep.q)
    too_deep = deep.t[np.argmax(blade_depth(WINDOW, tcp, blade) > 0.005 + DEPTH_MARGIN)]         # confirmed: 5 mm
    took = {"contact force": lambda: arm.follow(lane, 1.0, begin=mid + 0.5, force=60.0, until_stop=True),
            "TCP at": lambda: arm.follow(lane, 1.0, begin=mid + 0.5, speed=2.0, until_stop=True),
            "no new joint states": silence, "/window changed": new_window}
    took = {cause: fault(cause, act) for cause, act in took.items()}
    took["behind the surface"] = fault("behind the surface", lambda: arm.follow(deep, 1.0, begin=too_deep, until_stop=True),
                                       lane=deep, begin=too_deep - 0.6)
    print("reaction [s]:", {cause: round(t, 3) for cause, t in took.items()})
    assert max(took.values()) < 0.5
    log = arm.log()
    assert "does not replace the emergency stop" in log and "CANNOT STOP THE ARM: no action server" in log


@pytest.mark.timing
def test_missing_force_data(arm):
    """Loud in the log; a dry run goes on, a lane with contact is stopped."""
    lane = make_lane(-0.255, press_depth=-0.05, v_bottom=0.35)
    arm.confirm(-0.05)
    arm.state("LANE: 0")
    arm.follow(lane, 6.0, speed=0.5, force=None)
    assert arm.stops == []
    arm.state("DONE")
    arm.confirm(0.005)
    arm.state("LANE: 0")
    arm.follow(lane, 1.0, speed=0.5, force=None, until_stop=True)
    arm.spin(0.1)
    assert "no force data in a lane that presses" in arm.stops[0][1]
    log = arm.log()
    assert "THE ARM STARTS WITHOUT FORCE DATA" in log and "NO FORCE DATA on /contact_wrench_estimate" in log


def test_no_limits_no_monitor(ros):
    proc = start(NODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        out, _ = proc.communicate(timeout=30)
    finally:
        stop(proc)
    assert proc.returncode != 0 and "limits not set: max_press_depth" in out
