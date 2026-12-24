"""safety_monitor: watches the arm while it may move and stops it when something is wrong.

The rules are in safety.Watchdog, the limits in config/poc.yaml. An alarm is published on /wipe/stop about ten times a
second until the run is no longer in a moving state (STOPPED). With every alarm, and with every stop that another node
publishes, this node cancels all goals of the trajectory controller itself, so that a crashed scenario or executor cannot
keep the arm moving. It does so, too, when the state says that the arm no longer moves: a restarted scenario says IDLE while
the controller may still run the motion of the old one. The arm then holds its position.

This is a program on a normal computer: it does NOT replace the emergency stop, and the last line of defence is the
collision detection of the arm's own controller. A person at the emergency stop is always needed.

    ros2 run window_washer safety_monitor --ros-args --params-file <share>/window_washer/config/poc.yaml

Without that file the node refuses to run rather than guess limits.
"""
from dataclasses import fields
import os
import time

from action_msgs.srv import CancelGoal
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import WrenchStamped
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.contact_force import JOINTS
from window_washer.safety import TICK, Limits, SafetyModel, Watchdog
from window_washer.topics import JOINT_STATES_TOPIC, STATE_TOPIC, STOP_TOPIC, TRAJECTORY_ACTION, WRENCH_TOPIC
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg

REPEAT = 0.1                       # [s] between two messages of the same alarm
STARTUP = 5.0                      # [s] for the other nodes to come up before missing data is reported


def read_limits(node):
    """Limits from the node's parameters (config/poc.yaml); ValueError if one is not set."""
    values = {}
    for name in (f.name for f in fields(Limits)):
        if not node.has_parameter(name):
            node.declare_parameter(name, Parameter.Type.DOUBLE)
        values[name] = node.get_parameter_or(name, Parameter(name)).value
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise ValueError(f"limits not set: {', '.join(missing)}. Start the node with --params-file config/poc.yaml")
    return Limits(**values)


class SafetyMonitor(Node):
    def __init__(self):
        super().__init__("safety_monitor")
        share = get_package_share_directory("window_washer_description")
        model_path = self.declare_parameter("model_path", os.path.join(share, "mjcf", "xarm7_tool.xml")).value
        self.dog = Watchdog(read_limits(self), SafetyModel(model_path))
        self.started, self.sent, self.sent_time = time.monotonic(), None, 0.0
        self.stop_pub = self.create_publisher(String, STOP_TOPIC, 10)
        self.cancel_client = self.create_client(CancelGoal, TRAJECTORY_ACTION + "/_action/cancel_goal")
        self.create_subscription(String, STOP_TOPIC, self.on_stop, 10)
        self.create_subscription(String, STATE_TOPIC, self.on_state, WINDOW_QOS)
        self.create_subscription(WindowMsg, WINDOW_TOPIC, self.on_window, WINDOW_QOS)
        self.create_subscription(JointState, JOINT_STATES_TOPIC, self.on_joint_states, 50)    # 0.3 s: none lost if held up
        self.create_subscription(WrenchStamped, WRENCH_TOPIC, self.on_wrench, 10)
        # Only time.monotonic() and a steady timer in this node: the wall clock may be set by seconds at any moment
        self.create_timer(TICK, self.on_tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"{self.dog.limits}. This node does not replace the emergency stop.")

    def act(self):
        """Publishes a new alarm at once and an old one every REPEAT seconds, and cancels the motion each time."""
        alarm, now = self.dog.alarm, time.monotonic()
        if alarm is None or (alarm == self.sent and now - self.sent_time < REPEAT - TICK / 2):
            return
        self.cancel_motion()
        self.stop_pub.publish(String(data=alarm))
        if alarm != self.sent:
            self.get_logger().error(f"STOP: {alarm}")
        self.sent, self.sent_time = alarm, now

    def cancel_motion(self):
        """Cancels all goals of the trajectory controller, whoever sent them: a request without goal id and time."""
        if self.cancel_client.service_is_ready():
            self.cancel_client.call_async(CancelGoal.Request())
        else:
            self.get_logger().error(f"CANNOT STOP THE ARM: no action server {TRAJECTORY_ACTION}", throttle_duration_sec=1.0)

    def on_stop(self, msg):
        if msg.data != self.sent:                              # not the echo of this node's own alarm
            self.get_logger().error(f"stop from another node: {msg.data}", throttle_duration_sec=1.0)
            self.cancel_motion()

    def on_state(self, msg):
        was_active = self.dog.active
        self.dog.on_state(msg.data)
        if self.dog.active == was_active:
            return
        self.sent = None
        self.get_logger().info(f"{'watching' if self.dog.active else 'not watching'} (state '{msg.data}')")
        if was_active:
            self.cancel_motion()                               # nothing is running now, unless the state is wrong
        if self.dog.active and not self.dog.has_force:
            self.get_logger().error("THE ARM STARTS WITHOUT FORCE DATA: the contact force is NOT limited"
                                    f"{', a lane with contact will be stopped' if self.dog.contact_run else ' (dry run)'}")
        if self.dog.active and self.dog.window is None:
            self.get_logger().error(f"no {WINDOW_TOPIC} yet: the press depth is NOT watched until it comes")

    def on_window(self, msg):
        try:
            self.dog.on_window(from_msg(msg))
        except ValueError as e:                                # impossible data
            self.dog.raise_alarm(str(e))
        self.act()

    def on_wrench(self, msg):
        self.dog.on_force(time.monotonic(), msg.wrench.force.z)
        self.act()

    def on_joint_states(self, msg):
        index = {name: i for i, name in enumerate(msg.name)}
        if not all(j in index for j in JOINTS) or len(msg.position) != len(msg.name):
            return                                             # not the arm's; if nothing else comes, on_tick reports it
        pick = [index[j] for j in JOINTS]
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        velocity = [msg.velocity[i] for i in pick] if len(msg.velocity) == len(msg.name) else None
        self.dog.on_joints(time.monotonic(), stamp or None, [msg.position[i] for i in pick], velocity)
        self.act()

    def on_tick(self):
        self.dog.on_tick()
        self.act()
        if time.monotonic() - self.started < STARTUP:
            return
        if not self.dog.has_force:
            self.get_logger().error(f"NO FORCE DATA on {WRENCH_TOPIC}: the contact force is NOT limited. Is contact_monitor running "
                                    "and zeroed, and does the arm report joint torques (effort in /joint_states)?", throttle_duration_sec=30.0)
        if self.dog.state is None:
            self.get_logger().error(f"nothing on {STATE_TOPIC}: the arm is not being watched", throttle_duration_sec=30.0)


def main():
    rclpy.init()
    node = SafetyMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
