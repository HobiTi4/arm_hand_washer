# Session notes (handoff for Claude Code)

State of the arm_hand_washer work on 2026-12-23. The repo's `.claude/CLAUDE.md` (on branch `wave-1`, newest) holds
the project rules; this file only covers what is in flight. Chat replies to the user are in Ukrainian.

## The plan: stages and waves (everything in simulation, no hardware measurements, CV left out)
Window pose in sim = the scene's ground truth; on the real arm CV publishes the same message.
- Stage 0, interface `Window` (pose of the glass centre, size) on `/window` - DONE, PR #12.
- Wave 1 (parallel after stage 0) - DONE on branch `wave-1`, PR not opened yet:
  1. window source from SCENE with an optional known error (for the tolerance test),
  2. stroke generator (pure library, pytest) + reachability check in MuJoCo,
  3. contact force monitor from joint torques (monitor only, compared with the true force in MuJoCo),
  4. MoveIt collision scene: frame, sill, glass, stand.
- Wave 2 (parallel, needs stroke generator 2):
  5. execute the strokes with `moveit_py` Cartesian paths on fake hardware (uses the scene from 4; check IK
     continuity between waypoints, not checked yet),
  6. wiping in MuJoCo: the same TCP poses through simlib.ik + pd_gravity, force plot per stroke (later: replay
     the MoveIt trajectory so sim and arm run the same motion).
- Wave 3:
  7. tolerance test (needs 1 + 6): runs with window errors -> map of the error (mm, deg) at which the force stays
     in 15-25 N and the rubber stays on the glass; the result is the accuracy requirement for CV,
  8. scenario + one launch (needs 1, 3, 5): home -> window -> wipe -> home on fake hardware, the monitor logs.
- Main line: 0 -> 2 -> 5 -> 8; the rest runs beside it. Suggested split: person 1 stages 0/2/5/8, person 2 1/6/7,
  person 3 stages 3/4.
- Team topics (for splitting work later): CV, trajectories/planning, contact and force, simulation and model,
  integration/scenario, hardware and runs on the real arm. Hardware tasks (people at the arm): weigh the tool,
  confirm the mounting and camera model, payload/TCP in the controller, measure blade stiffness (N/mm).
- The user wants: each wave fully autonomous (subagents in worktrees are fine), one PR per wave with a picture of
  every part, system tests that open the simulation, everything tested in sim + unit tests, then reviewers for
  simplicity and correctness. Ask questions early.

## Decisions taken in the last session
- No touch refinement of the glass plane: the plane comes from the camera only (frame around the glass); blade
  compliance absorbs its error. The current-based force estimate is computed and logged as a monitor only, it does
  not affect motion; checks can be built on it later. (PR #11, docs only.)
- In simulation the window pose is the scene's ground truth; on the real arm perception (CV) publishes the same
  `window_washer_msgs/Window` on `/window`. CV is out of scope for now.
- Wiping pattern: vertical lanes top -> bottom, blade horizontal (chosen by Claude, the user did not object).
- Sim scene: glass moved to 0.75 m from the base axis (at 0.55 the wrist hits the base/stand and the glass bottom
  is unreachable; found by a sweep of glass distance and stand height). Default blade drag 10 deg, approach/retract
  2 cm. Open question to the user: the real distance from the arm base to the glass.

## PRs
- #11 `docs-no-touch-refinement`: open, docs only.
- #12 `window-interface` (stage 0): Window.msg, `window_washer.window.Window`, `window_msg`, `window_sim.yaml`
  from generate.py, `viz.py`. Open, waiting for the user's review.
- `wave-1` (pushed, NO PR yet, based on `window-interface`): the four wave-1 parts, built by 4 parallel subagents in
  worktrees and merged:
  1. `window_source` node + `window_error.apply_error` (ground truth with a known error),
  2. `strokes.py` (wipe_strokes) + `tests/system/test_strokes_sim.py` (all waypoints and every 4 cm of every lane
     reachable without collisions, self-collisions included),
  3. `contact_force.py` + `contact_monitor` node (monitor only),
  4. `scene_objects.py` + `scene_objects` node (frame, sill, glass, stand in MoveIt; headless fake MoveIt test).
  Also: `simlib.py` (load_scene(self_collisions=True) = arm link meshes as MoveIt checks them, contacts, ik,
  pd_gravity, WORK_Q, FOLDED_Q, R_PRESS, paths), `tests/conftest.py`, `tests/system/helpers.py`.
  Last run: pytest 77/77 (ROS system tests ran in the container), colcon test 4/4, ruff clean.
  PR images are already on `pr-pictures` under `wave-1/` (window_source, strokes_sim, contact_monitor,
  scene_objects).

## Left to do (the user's request: finish wave 1 autonomously, then one PR with pictures of every part, then
## reviewers for simplicity and correctness)
1. Rest of the simplicity review (already applied: shared test setup, helpers, simlib constants/paths):
   - `scene_objects` node: one `scene_file` parameter + `load_params` instead of 8 separate parameters (and the
     README table),
   - drop unused `Waypoint.matrix()` and `strokes.LABELS` (+ their test asserts and README line),
   - same `main()` shape in the three nodes (catch ExternalShutdownException everywhere),
   - comment that `link_tcp` (xarm_ros2) == MJCF `tool_tcp`; explain the hard-coded lane offsets in test_strokes.
2. Correctness review: the reviewer subagent died on a lost claude.ai login, rerun it (or review yourself).
3. Full test run in the container (command in `tests/system/conftest.py`), commit, push `wave-1`, open one PR
   (base `window-interface`) with the four pictures and how each part was verified.
4. Wave 2 next (see the plan doc): MoveIt Cartesian execution of the strokes (stage 5; IK continuity between
   waypoints is not checked yet), wiping in MuJoCo with force plots (6), tolerance test with window_source errors
   (7), scenario + launch (8).

## Environment notes
- Everything runs in `ghcr.io/hobiti4/arm-ros:jazzy` with the repo mounted at /project; MuJoCo EGL renders there.
  After switching between plain and `--symlink-install` colcon builds, delete `ros_ws/build` and `ros_ws/install`.
- `gh`: PRs need `GH_TOKEN=$(gh auth token --user HobiTi4)` per command (see memory gh-account-hobiti4).
- PR images: `ros_ws/log/push_pics.sh` (gitignored, on the old laptop) pushed them to `pr-pictures` with git
  plumbing; on a new machine re-create it or follow CLAUDE.md.
- Session transcripts are not in this branch (public repo).
