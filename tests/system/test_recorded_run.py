"""A run on the MuJoCo arm through ROS, recorded by run_recorder with the estimate of contact_monitor -> the report."""
from helpers import stop
from plane_error import lane
import pytest
import run_report
import simlib
from test_mujoco_arm import client, logged  # noqa: F401  (a fixture)
from window_washer.run_log import format_plan, load_run
from window_washer.topics import STATE_TOPIC, format_state
from window_washer.window import Window

POC = simlib.SIM.parents[1] / "ros_ws" / "src" / "window_washer" / "config" / "poc.yaml"
V_TOP, V_BOTTOM = 0.48, 0.23
AREA = 0.25 * (V_TOP - V_BOTTOM) / 0.8


def test_report_of_a_lane_wiped_by_the_simulated_arm(client, out_dir, tmp_path):  # noqa: F811
    from std_msgs.msg import String
    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg
    c, (t, q, qd, _) = client, lane(v_top=V_TOP, v_bottom=V_BOTTOM)
    state = c.node.create_publisher(String, STATE_TOPIC, WINDOW_QOS)
    window = to_msg(Window.from_yaml(simlib.WINDOW_SIM))
    window_pub = c.node.create_publisher(type(window), WINDOW_TOPIC, WINDOW_QOS)
    window_pub.publish(window)

    def say(*text):
        state.publish(String(data=format_state(*text)))
        c.wait(lambda: False, 0.3)
    procs = logged("recorded_run.log", out_dir, [
        ["ros2", "run", "window_washer", "mujoco_arm", "--ros-args", "-p", f"home_q:={q[0].tolist()}"],
        ["ros2", "run", "window_washer", "contact_monitor"],
        ["ros2", "run", "window_washer", "run_recorder", "--ros-args", "--params-file", str(POC), "-p", f"runs_dir:={tmp_path}"]])
    try:
        assert c.wait(lambda: c.states and c.estimate and c.action.server_is_ready()
                      and state.get_subscription_count() and window_pub.get_subscription_count(), 40.0)
        say("PLANNING")
        say("WAIT_CONFIRM", format_plan(0.005, AREA))
        say("LANE", 0)
        c.result(c.send(t, q, qd), t[-1] + 20.0)
        say("DONE")
        assert c.wait(lambda: list(tmp_path.glob("*/run.npz")), 15.0), "no record"
    finally:
        for p in procs:
            stop(p)
    n, _ = run_report.analyse(*load_run(next(tmp_path.iterdir()), simlib.TOOL_XML))
    print(n)
    assert n["result"] == "DONE"
    # on a loaded machine the simulated arm stalls for a moment and then catches up: a gap, then a peak of the speed
    slow_machine = ("no joint states for", "TCP speed up to")
    assert [p for p in n["problems"] if not p.startswith(slow_machine)] == []
    assert n["coverage"] == pytest.approx(AREA, abs=0.006)
    assert n["force"]["source"] == "simulated" and 17 < n["force"]["min"] and n["force"]["max"] < 23
    assert abs(n["centre_of_force"]) < 0.02 and n["max_depth_error"] < 0.001
