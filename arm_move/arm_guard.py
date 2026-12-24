"""Software collision stop of arm_move: watches the real joints and torques and stops the arm before or at a collision.

It stops a motion when, LOOK_AHEAD seconds from now at the present speed,
- two parts of the arm, or the tool and the arm, would be closer than STOP_GAP,
- a part would leave the room (room:=ahead,behind,left,right,up in metres from the base axis, if it was given),
or when the joint torques differ from the arm's own weight by more than TORQUE since the motion began: it pushes something.
It is a process of its own and cancels the motion itself, so it also works while arm_move.py hangs. It is a normal program on a
normal computer: neither it nor the arm's own collision detection replaces the person at the emergency stop.
"""
import os
import time

import numpy as np
from window_washer.contact_force import JOINTS
from window_washer.safety import SafetyModel

PLAN_GAP = 0.06          # [m] between two parts of the arm in a planned motion ...
STOP_GAP = 0.035         # [m] ... and where the guard stops. On 24 Dec 2026 the arm stopped itself at 0.7 cm (C22)
ROOM_MARGIN = (0.05, 0.02)                                     # [m] to the limits of the room: planned, guard
LOOK_AHEAD = 0.25        # [s] reaction of the software and the arm
REST = 0.004             # [rad/s] slower than this in every joint: the arm stands
# [Nm] per joint, about twice the largest difference in the motions of the first real run (1.3 3.0 2.4 5.3 3.1 0.7 1.6)
TORQUE = np.array([4.0, 6.0, 5.0, 9.0, 6.0, 2.0, 3.5])
TORQUE_TIME = 0.05       # [s] this long above the limit, a single sample is noise
PAYLOAD = {"none": (0.0, 0.0), "gripper": (1.22, 0.08), "squeegee": (0.552, 0.19)}      # [kg], centre ahead of the flange [m]
TOOL = {"none": (0.02, 0.05), "gripper": (0.17, 0.075), "squeegee": (0.43, 0.06)}       # cylinder: length, radius [m]
LINKS = ("link_base", "link1", "link2", "link3", "link4", "link5", "link6", "link7")
# Pairs that can meet; neighbours touch by construction, and the tool is at a fixed distance from link5
PAIRS = [(a, b) for a in range(4) for b in (5, 6, 7, 8)] + [(0, 4), (1, 4), (4, 7), (4, 8)]
HEARTBEAT = "/arm_move/guard"


class Shapes:
    """The arm as points on the surfaces of its links (link_points.npz, frames as in the model) and the tool as a cylinder."""

    def __init__(self, model, tool="gripper", room=None):
        with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "link_points.npz")) as f:
            self.points = [f[name].astype(np.float32) for name in LINKS]
        length, radius = TOOL[tool]
        a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 20, endpoint=False), np.linspace(0.0, length, 2 + int(length / 0.02)))
        self.points.append(np.stack([radius * np.cos(a), radius * np.sin(a), z], axis=-1).reshape(-1, 3).astype(np.float32))
        self.names, self.model, self.room = (*LINKS, "tool"), model, room
        m = model.m
        base = m.body("link_base").id
        self.bodies = [base, *model.links, model.links[-1]]
        mass, ahead = PAYLOAD[tool]
        self.masses = [(b, m.body_mass[b], m.body_ipos[b].copy()) for b in model.links] + [(model.links[-1], mass, np.array([0, 0, ahead]))]
        self.dof = m.jnt_dofadr[[m.joint(j).id for j in JOINTS]]

    def _pose(self, q):
        self.model.fk(q)
        d = self.model.d
        origin = d.xpos[self.bodies[0]]
        return [(p @ d.xmat[b].reshape(3, 3).T.astype(np.float32)) + (d.xpos[b] - origin).astype(np.float32)
                for p, b in zip(self.points, self.bodies, strict=True)]

    def gap(self, q):
        """(least distance [m] between parts that can meet, their names) with the arm at q (7,)."""
        world = self._pose(q)
        square = [(p**2).sum(1) for p in world]
        least = min((float((square[a][:, None] + square[b] - 2 * world[a] @ world[b].T).min()), a, b) for a, b in PAIRS)
        return max(least[0], 0.0) ** 0.5, f"{self.names[least[1]]} and {self.names[least[2]]}"

    def outside(self, q, margin):
        """"" or which side of the room the arm at q comes closer to than `margin` [m]."""
        if self.room is None:
            return ""
        ahead, behind, left, right, up = self.room
        points = np.concatenate(self._pose(q)[1:])
        low, high = points.min(0), points.max(0)
        for name, space in (("ahead", ahead - high[0]), ("behind", behind + low[0]), ("left", left - high[1]), ("right", right + low[1]),
                            ("up", up - high[2])):
            if space < margin:
                return f"{name}: {100 * space:.0f} cm to the limit of the room"
        return ""

    def weight(self, q):
        """(7,) joint torques [Nm] that hold the arm and its load at q."""
        self.model.fk(q)
        m, d, mj = self.model.m, self.model.d, self.model._mj
        mj.mj_comPos(m, d)
        out, jacobian = np.zeros(m.nv), np.zeros((3, m.nv))
        for body, mass, centre in self.masses:
            mj.mj_jac(m, d, jacobian, None, d.xpos[body] + d.xmat[body].reshape(3, 3) @ centre, body)
            out += 9.81 * mass * jacobian[2]
        return out[self.dof]


class Watch:
    """What the guard decides, without ROS: feed it every joint state."""

    def __init__(self, shapes, torques):
        self.shapes, self.torques = shapes, torques            # torques: False for an arm that reports none (fake hardware)
        self.history, self.checked, self.zero, self.over, self.resting = [], float("-inf"), None, None, []
        self.rest_gap, self.least = 9.0, 9.0                   # [m] when the arm last stood; now
        self.rest_outside = ""                                 # it stood outside the room already: it may come back

    def step(self, t, q, effort):
        """"" or the reason to stop. t [s] monotonic, q (7,) [rad], effort (7,) [Nm]."""
        self.history = [h for h in self.history if t - h[0] < 0.15] + [(t, np.asarray(q, float))]
        first = self.history[0]
        speed = (q - first[1]) / (t - first[0]) if t - first[0] > 0.05 else None
        if speed is None:
            return ""
        standing = np.abs(speed).max() < REST
        reason = self._push(t, q, effort, standing) if self.torques else ""
        if not reason and t - self.checked >= 0.04:
            self.checked, soon = t, q + LOOK_AHEAD * speed
            self.least, pair = self.shapes.gap(q if standing else soon)
            if standing:
                self.rest_gap, self.rest_outside = self.least, self.shapes.outside(q, ROOM_MARGIN[1])
            elif self.least < min(STOP_GAP, self.rest_gap - 0.003):          # a folded arm may open
                reason = f"{pair} come within {100 * self.least:.1f} cm"
            elif not self.rest_outside:
                reason = self.shapes.outside(soon, ROOM_MARGIN[1])
        return reason

    def _push(self, t, q, effort, standing):
        rest = np.asarray(effort, float) - self.shapes.weight(q)
        if standing:
            self.resting, self.over = [*self.resting[-40:], rest], None
            self.zero = np.mean(self.resting, axis=0)
            return ""
        self.resting = []
        if self.zero is None or not (np.abs(rest - self.zero) > TORQUE).any():
            self.over = None
            return ""
        self.over = self.over or t
        if t - self.over < TORQUE_TIME:
            return ""
        i = int(np.argmax(np.abs(rest - self.zero) / TORQUE))
        return f"it pushes something: J{i + 1} has {rest[i] - self.zero[i]:+.1f} Nm more than its weight (limit {TORQUE[i]:g})"


def main():
    import rclpy
    import yaml
    from action_msgs.srv import CancelGoal
    from ament_index_python.packages import get_package_share_directory
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from window_washer.topics import STOP_TOPIC, TRAJECTORY_ACTION

    setup_file = "/data/log/arm_setup.yaml"                    # written by arm.launch.py
    while not os.path.exists(setup_file):
        time.sleep(0.2)
    with open(setup_file) as f:
        setup = yaml.safe_load(f)
    model = SafetyModel(os.path.join(get_package_share_directory("window_washer_description"), "mjcf", "xarm7_tool.xml"))
    watch = Watch(Shapes(model, setup["tool"], setup["room"]), torques=setup["real"])
    rclpy.init()
    node = rclpy.create_node("arm_guard")
    cancel = node.create_client(CancelGoal, TRAJECTORY_ACTION + "/_action/cancel_goal")
    stop, alive = node.create_publisher(String, STOP_TOPIC, 10), node.create_publisher(String, HEARTBEAT, 10)
    said = [float("-inf"), float("-inf")]                      # last stop, last sign of life

    def on_joints(msg):
        now, position, effort = time.monotonic(), dict(zip(msg.name, msg.position, strict=False)), dict(zip(msg.name, msg.effort, strict=False))
        if not all(j in position for j in JOINTS):
            return
        reason = watch.step(now, np.array([position[j] for j in JOINTS]), np.array([effort.get(j, 0.0) for j in JOINTS]))
        if reason and now - said[0] > 0.2:
            said[0] = now
            cancel.call_async(CancelGoal.Request())
            stop.publish(String(data=f"collision guard: {reason}"))
            node.get_logger().error(f"STOP: {reason}")
        if now - said[1] > 0.1:
            said[1] = now
            alive.publish(String(data=f"{watch.least:.3f}"))

    node.create_subscription(JointState, setup["joint_states"], on_joints, qos_profile_sensor_data)
    node.get_logger().info(f"guard ready: tool {setup['tool']}, room {setup['room']}, torques {'on' if setup['real'] else 'off'}")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
