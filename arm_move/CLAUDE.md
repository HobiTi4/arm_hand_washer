# arm_move

Manual motion of the arm, the collision guard, and the camera search. User documentation: `README.md` (Ukrainian).

- `move.sh`: runs on the host, copies the scripts to `~/arm_wipe/arm_move` and starts itself again in the published image (`docker/run.sh`), so changes need no new image. Starts `arm.launch.py`, `arm_guard.py`, a rosbag and one program: `arm_move.py` (prompt), `arm_ui.py` (page, port 8080) or `arm_search.py` (prompt + camera, page on 8081).
- `arm_move.py`: `Planner` (commands -> checked, timed joint paths; no ROS), `Prompt`, `connection()` (ROS node, `ArmExecutor`, waits for arm and guard). `arm_ui.py` and `arm_search.py` build on it.
- `arm_guard.py`: `Shapes` (gaps between links from surface points, `link_points.npz` made by `make_link_points.py`), `Watch` (decisions, no ROS). A process of its own; `arm_move` refuses to move without its sign of life.
- The torque limits `TORQUE` come from ONE real run (`tests/data/first_real_run.npz`, payload 1.22 kg). Another tool: change `PAYLOAD` and `TOOL`.
- In search mode camera programs are pinned to cores 0-3 and everything of the arm to the others: without that the pictures starve the guard and motions stop.

## Rules
- Claude never starts anything here with `arm:=real` or `robot_ip:=`. Reading logs and rosbags in `~/arm_wipe` is fine.
- No heavy work (simulation, training on the CPU, builds) on the computer that drives the real arm: a frozen computer interrupts motions.
- Every motion: plan, check, show, Enter. No motion without a person's confirmation, no random planner in free space whose room nobody has measured: paths here are fixed joint or straight lines.
- Example numbers in instructions get typed in as they are. Say clearly which ones a person must measure, and check the result independently (the square size of the ChArUco board was found wrong only through the depth camera).
