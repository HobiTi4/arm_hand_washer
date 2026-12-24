"""Move the arm by typed commands and play files of them. Start it with arm_move/move.sh, not directly.

Every motion is planned from where the arm stands, checked (joint limits, speed, collisions in MoveIt) and shown; the arm moves
only after Enter. Ctrl-C stops it. The arm holds its position after a stop and refuses to move until `reset`.
"""
import os
import re
import time
from contextlib import contextmanager

import numpy as np
from arm_guard import HEARTBEAT, PLAN_GAP, ROOM_MARGIN, Shapes
from window_washer.lane_planner import speed_profile
from window_washer.simple_paths import joint_line

HELP = """  pos                    where the arm is
  j7 +10    j1 -5        turn one joint by so many degrees        j7 =30   to this angle
  x +50   y -20   z +30  move the flange in a straight line [mm]; x, y, z of the arm's base, as in UFactory Studio
  joints 0 -30 0 40 0 70 0      all seven joint angles [deg]
  save NAME   go NAME   list    remember this pose, go to it, show all
  speed 30               [mm/s] of the fastest point of the arm, 1 to 50
  play FILE [TIMES]      a text file in ~/arm_wipe with these commands, one per line, also `wait 2` [s]; # = comment
  reset                  allow motions again after a stop
  quit                   the arm stays where it is"""
MAX_SPEED = 50.0         # [mm/s] of any point of the arm (CLAUDE.md: first runs)
JOINT_SPEED = 0.35       # [rad/s] of any joint
LIMIT_MARGIN = 0.05      # [rad] to the joint limits
GUARD_SILENT = 1.0       # [s] without a sign of life of arm_guard.py: no motion
CHECK_STEP = 0.02        # [rad] between the poses that MoveIt checks
SETUP = "/data/log/arm_setup.yaml"   # written by arm.launch.py
DATA = "/data"
LOG = DATA + "/log/arm_launch.log"   # of arm.launch.py, written by move.sh
NUMBER = r"\d+(?:\.\d+)?"


class Planner:
    """Turns command lines into timed joint paths. No ROS here.

    kin: kinematics.ArmKinematics; model: safety.SafetyModel; poses: name -> 7 angles [deg]; shapes: arm_guard.Shapes."""

    def __init__(self, kin, model, poses, shapes):
        self.kin, self.model, self.poses, self.shapes, self.speed = kin, model, poses, shapes, 40.0

    def flange(self, q):
        """Position of the flange [mm] in the arm's base."""
        self.model.fk(q)
        return 1000 * self.model.d.xpos[self.model.links[-1]]

    def plan(self, lines, q):
        """[(text, t, path)] of the command lines, one after the other from joints q [rad]; path is None for a wait.
        ValueError with the line and the reason if one of them is not possible. `speed` counts from its line on."""
        steps, q = [], np.asarray(q, float)
        for number, line in enumerate(lines, 1):
            words = line.split("#")[0].split()
            if not words:
                continue
            try:
                step = self._step(words, q)
            except ValueError as e:
                raise ValueError(f"line {number}, {' '.join(words)}: {e}" if len(lines) > 1 else str(e)) from None
            if step is not None:
                steps.append((" ".join(words), *step))
                q = q if step[1] is None else step[1][-1]
        return steps

    def _step(self, words, q):
        name, values = words[0].lower(), words[1:]
        if name == "speed":
            speed = _number(values)
            if not 1 <= speed <= MAX_SPEED:
                raise ValueError(f"the speed must be 1 to {MAX_SPEED:g} mm/s")
            self.speed = speed
            return None
        if name == "wait":
            return np.array([0.0, _number(values)]), None
        if name in ("x", "y", "z"):
            return self._line(q, np.eye(3)["xyz".index(name)] * _signed(values))
        if re.fullmatch("j[1-7]", name):
            goal, joint = q.copy(), int(name[1]) - 1
            if len(values) == 1 and re.fullmatch(f"=-?{NUMBER}", values[0]):
                goal[joint] = np.radians(float(values[0][1:]))
            else:
                goal[joint] += np.radians(_signed(values))
        elif name == "joints":
            if len(values) != 7 or not all(re.fullmatch(f"[+-]?{NUMBER}", v) for v in values):
                raise ValueError("seven angles in degrees are needed, with a decimal point")
            goal = np.radians([float(v) for v in values])
        elif name == "go":
            if len(values) != 1 or values[0] not in self.poses:
                raise ValueError(f"no such pose; saved: {', '.join(self.poses) or 'none'}")
            goal = np.radians(self.poses[values[0]])
        else:
            raise ValueError(f"unknown command {ascii(name)}, `help` shows all" + ("" if name.isascii() else " (not Latin letters)"))
        return self._checked(*joint_line(q, goal, self.model, self.speed / 1000, JOINT_SPEED))

    def _line(self, q, move):
        """Straight line of the flange by `move` [mm] without turning it."""
        (p,), (R,) = self.kin.fk(q[None])                      # of the squeegee's TCP: it moves as the flange does
        length = np.linalg.norm(move) / 1000
        if length < 1e-4:
            raise ValueError("that is no motion")
        t, s = speed_profile(length, self.speed / 1000)
        path = [q]
        for x in s[1:]:
            (qi,), (ok,) = self.kin.ik(path[-1][None], p + x / length * move / 1000, R)
            if not ok or np.abs(qi - path[-1]).max() > 0.1:
                raise ValueError(f"the arm cannot go straight on after {1000 * x:.0f} mm")
            path.append(qi)
        return self._checked(t, np.array(path))

    def _keep_apart(self, q):
        """ValueError if parts of the arm come too close to each other or to the limits of the room. MoveIt accepts any gap."""
        start, _ = self.shapes.gap(q[0])
        outside = self.shapes.outside(q[0], ROOM_MARGIN[0])
        for x in q:
            gap, pair = self.shapes.gap(x)
            if gap < min(PLAN_GAP, start - 0.005):             # an arm that is folded already may open
                raise ValueError(f"{pair} would come within {100 * gap:.1f} cm, {100 * PLAN_GAP:.0f} cm are the least")
            if not outside and (why := self.shapes.outside(x, ROOM_MARGIN[0])):
                raise ValueError(why)

    def _checked(self, t, q):
        """The path within the joint limits, slowed down until no joint and no point of the arm is too fast."""
        if len(t) < 2:
            raise ValueError("the arm is there already")
        for i in range(7):
            low, high = self.model.lower[i] + LIMIT_MARGIN, self.model.upper[i] - LIMIT_MARGIN
            # an arm that stands outside may come back
            if q[:, i].min() < min(low, q[0, i]) or q[:, i].max() > max(high, q[0, i]):
                raise ValueError(f"J{i + 1} may only go from {np.degrees(low):.0f} to {np.degrees(high):.0f} deg")
        self._keep_apart(q[samples(q, 2 * CHECK_STEP)])
        tcp, _, points = self.model.path(q)
        points = np.concatenate([tcp[:, None], points], axis=1)
        dt = np.diff(t)
        fastest = (np.linalg.norm(np.diff(points, axis=0), axis=2).max(axis=1) / dt).max()
        joint = (np.abs(np.diff(q, axis=0)).max(axis=1) / dt).max()
        return t * max(1.0, 1000 * fastest / self.speed, joint / JOINT_SPEED), q


class Guarded:
    """Lets the arm move only while arm_guard.py is alive, and stops it when that falls silent."""

    def __init__(self, node, arm):
        from std_msgs.msg import String
        self.arm, self.heard, self.moving, self.run = arm, float("-inf"), False, arm.run_path
        node.create_subscription(String, HEARTBEAT, self._on_life, 10)
        node.create_timer(0.1, self._check)
        arm.run_path = self.run_path

    def _on_life(self, _):
        self.heard = time.monotonic()

    def silent(self):
        return time.monotonic() - self.heard > GUARD_SILENT

    def _check(self):
        if self.moving and self.silent():
            self.moving = False
            self.arm.stop("the collision guard (arm_guard.py) is silent")

    def run_path(self, t, q, what):
        if self.silent():
            raise ValueError("the collision guard (arm_guard.py) does not run, see ~/arm_wipe/log/guard.log")
        self.moving = True
        try:
            self.run(t, q, what)
        finally:
            self.moving = False


def _clean(line):
    """Only what can be typed on purpose: after Backspace over a Cyrillic letter the terminal leaves an invisible byte."""
    return "".join(c for c in line if c.isprintable())


def _number(values):
    if len(values) != 1 or not re.fullmatch(NUMBER, values[0]):
        raise ValueError("one number is needed, with a decimal point")
    return float(values[0])


def _signed(values):
    """Relative motions need their sign: `j7 10` could mean "to 10" as well."""
    if len(values) != 1 or not re.fullmatch(f"[+-]{NUMBER}", values[0]):
        raise ValueError("write the sign, + or -: how far to move from here")
    return float(values[0])


def samples(q, step=CHECK_STEP):
    """Indices of poses of a path (n, 7) at most `step` [rad] apart, with both ends."""
    way = np.r_[0.0, np.cumsum(np.abs(np.diff(q, axis=0)).max(axis=1))]
    return np.unique(np.r_[np.searchsorted(way, np.arange(0, way[-1], step)), len(q) - 1])


def save_pose(poses, name, q, poses_file):
    import yaml
    poses[name] = [round(float(x), 2) for x in np.degrees(q)]
    with open(poses_file, "w") as f:
        yaml.safe_dump(poses, f, default_flow_style=None, allow_unicode=True)


class Prompt:
    def __init__(self, arm, planner, collision, poses_file):
        self.arm, self.planner, self.collision, self.poses_file = arm, planner, collision, poses_file

    def run(self):
        import readline  # noqa: F401  editing and the arrow keys in input()
        print(f"\n{HELP}\n\nCtrl-C stops the arm. It is no replacement for the emergency stop.\n")
        self.show()
        while True:
            try:
                words = _clean(input("arm> ")).split()
                if words and words[0] in ("quit", "exit"):
                    return
                if words:
                    self.command(words)
            except EOFError:
                return
            except KeyboardInterrupt:
                print("\n(nothing moves; `quit` ends the program)")
            except (ValueError, OSError) as e:
                print(f"NO: {e}")
            except RuntimeError as e:                              # ArmError
                print(f"NO: {explain(e)}")

    def command(self, words):
        name = words[0].lower()
        if name == "help":
            print(HELP)
        elif name == "pos":
            self.show()
        elif name == "list":
            for pose, angles in self.planner.poses.items():
                print(f"  {pose}: {_text(angles)}")
        elif name == "save":
            self.save(words[1:])
        elif name == "reset":
            self.arm.reset()
            print("motions are allowed again")
        elif name == "play":
            self.play(words[1:])
        else:
            self.move([" ".join(words)])

    def show(self):
        q = self.arm.current_q()
        x, y, z = self.planner.flange(q)
        print(f"  joints [deg]: {_text(np.degrees(q))}\n  flange [mm]: x {x:.0f}  y {y:.0f}  z {z:.0f}")

    def save(self, words):
        if len(words) != 1:
            raise ValueError("save NAME, one word")
        save_pose(self.planner.poses, words[0], self.arm.current_q(), self.poses_file)
        print(f"  saved as {words[0]}")

    def play(self, words):
        if not words or len(words) > 2 or (len(words) == 2 and not re.fullmatch("[1-9][0-9]?", words[1])):
            raise ValueError("play FILE [TIMES], at most 99 times")
        if not re.fullmatch(r"[\w-]+(\.\w+)?", words[0]):
            raise ValueError("the name of a file in ~/arm_wipe, without a folder")
        with open(os.path.join(DATA, os.path.basename(words[0]))) as f:
            self.move(f.read().splitlines() * int(words[1] if len(words) == 2 else 1))

    def move(self, lines):
        speed = self.planner.speed
        try:
            steps = self.planner.plan(lines, self.arm.current_q())
            for text, _, q in steps:
                if q is not None and (why := self.collision(q)):
                    raise ValueError(f"{text}: {why}")
        except ValueError:
            self.planner.speed = speed
            raise
        if not steps:
            print(f"  speed {self.planner.speed:g} mm/s")
            return
        for i, (text, t, q) in enumerate(steps, 1):
            print(f"  {i}. {text}   {t[-1]:.1f} s" + ("" if q is None else f"   -> {_text(np.degrees(q[-1]))}"))
        answer = input(f"No collision found, {sum(t[-1] for _, t, _ in steps):.0f} s in all. Enter = MOVE, n = no: ")
        if answer.strip():
            print("not moved")
            return
        try:
            for i, (text, t, q) in enumerate(steps, 1):
                print(f"  {i}/{len(steps)} {text}")
                if q is None:
                    time.sleep(t[-1])
                else:
                    self.arm.run_path(t, q, text)
        except KeyboardInterrupt:
            print("\nSTOPPED by Ctrl-C. `reset` allows motions again")
            self.arm.stop("Ctrl-C")                            # also when it came during a wait
            return
        self.show()


def _text(angles):
    return " ".join(f"{x:.1f}" for x in angles)


def collision_check(node, group):
    """Function q (n, 7) -> "" or what MoveIt finds in the way."""
    from moveit_msgs.srv import GetStateValidity
    from window_washer.executor import GROUP, _robot_state, _wait
    client = node.create_client(GetStateValidity, "/check_state_validity", callback_group=group)

    def check(q):
        chosen = samples(q)
        for i in range(0, len(chosen), 8):                     # a ROS service queues 10 requests and drops the rest
            futures = [client.call_async(GetStateValidity.Request(robot_state=_robot_state(q[k]), group_name=GROUP))
                       for k in chosen[i:i + 8]]
            for k, future in zip(chosen[i:i + 8], futures, strict=True):
                answer = _wait(future, 10.0, "MoveIt state validity")
                if not answer.valid:
                    pairs = sorted({f"{c.contact_body_1} and {c.contact_body_2}" for c in answer.contacts})
                    where = "already where the arm stands now" if k == 0 else f"after {100 * k / (len(q) - 1):.0f} % of the way"
                    return f"collision {where}: {', '.join(pairs) or 'joint limit'}"
        return ""
    return check


def driver_error():
    """The last error of the arm itself in the log of its driver, or ""."""
    try:
        with open(LOG, errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return ""
    if any("Tcp control connection failed" in line for line in lines):
        return "no connection to its control box: is it on (it needs a few minutes to start), and does it answer a ping?"
    errors = [line.split("UFACTORY Error detected!")[1].strip() for line in lines if "UFACTORY Error detected!" in line]
    return errors[-1] if errors else ""


def explain(error):
    """The text of an ArmError; if the arm itself reported an error, that one is the reason."""
    time.sleep(0.3)                                            # the log is written by another process
    reason = driver_error()
    return str(error) if not reason else (f"the arm stopped itself: {reason} ({error}). quit, look at the arm, clear the error in "
                                          "UFactory Studio, close Studio and start again")


def _wait_ready(arm, timeout=60.0):
    """arm.wait_ready, but an error of the arm itself ends it at once with the arm's own words."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return arm.wait_ready(timeout=2.0, need_window=False)
        except RuntimeError as e:
            if reason := driver_error():
                raise RuntimeError(f"the arm is not ready: {reason}") from e
            if time.monotonic() > deadline:
                raise


def _wait_at(arm, q, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if np.abs(arm.current_q() - q).max() < 1e-3:
                return
        except RuntimeError:                                   # a busy computer: no joint states for a moment
            pass
        time.sleep(0.2)
    raise RuntimeError("the simulated arm did not reach its first pose")


@contextmanager
def connection():
    """(arm, planner, collision, poses_file) once the arm of arm.launch.py is ready; SystemExit with the reason if it is not."""
    import threading

    import rclpy
    import yaml
    from ament_index_python.packages import get_package_share_directory
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.signals import SignalHandlerOptions
    from window_washer.executor import ArmExecutor
    from window_washer.kinematics import ArmKinematics
    from window_washer.safety import SafetyModel

    print("waiting for the arm and MoveIt (about 20 s) ...")
    deadline = time.monotonic() + 40
    while not os.path.exists(SETUP):
        if time.monotonic() > deadline:
            raise SystemExit("arm.launch.py did not start")
        time.sleep(0.2)
    with open(SETUP) as f:
        setup = yaml.safe_load(f)
    share = get_package_share_directory("window_washer")
    with open(os.path.join(share, "config", "poc.yaml")) as f:
        parameters = {**yaml.safe_load(f)["/**"]["ros__parameters"], "scene_file": setup["scene_file"]}

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)     # Ctrl-C has to cancel the motion, not end ROS
    node = rclpy.create_node("arm_move", cli_args=["--ros-args", "-r", f"/joint_states:={setup['joint_states']}"],
                             parameter_overrides=[Parameter(k, value=v) for k, v in parameters.items()])
    arm, collision = ArmExecutor(node), collision_check(node, ReentrantCallbackGroup())
    guard = Guarded(node, arm)
    executor = MultiThreadedExecutor(4)
    executor.add_node(node)
    spinning = threading.Thread(target=executor.spin, daemon=True)
    spinning.start()
    try:
        _wait_ready(arm)
        if setup["start"]:
            _wait_at(arm, setup["start"])                      # the simulated arm goes there first
        deadline = time.monotonic() + 15
        while guard.silent():
            if time.monotonic() > deadline:
                raise RuntimeError("the collision guard did not start, see ~/arm_wipe/log/guard.log")
            time.sleep(0.1)
        poses_file, poses = os.path.join(DATA, "arm_poses.yaml"), {}
        if os.path.exists(poses_file):
            with open(poses_file) as f:
                poses = yaml.safe_load(f) or {}
        model = os.path.join(get_package_share_directory("window_washer_description"), "mjcf", "xarm7_tool.xml")
        model, kin = SafetyModel(model), ArmKinematics(model)
        yield arm, Planner(kin, model, poses, Shapes(model, setup["tool"], setup["room"])), collision, poses_file
    except RuntimeError as e:
        raise SystemExit(f"NO: {e}") from e
    finally:
        rclpy.shutdown()                                       # ends the thread, too
        spinning.join(2.0)


if __name__ == "__main__":
    with connection() as connected:
        Prompt(*connected).run()
