# arm_hand_washer

Роборука для миття вікон: UFactory xArm7 з друкованим інструментом-скребком.

| Шлях | Що це |
|---|---|
| [`sim/xarm7_window_head/`](sim/xarm7_window_head/) | Модель: xArm7 з друкованим скребком (STL), URDF/MJCF, сцена з вікном у MuJoCo |
| [`ros_ws/src/`](ros_ws/src/) | Пакети ROS 2. `window_washer_description` — меш інструмента, TCP і запуск MoveIt поверх xarm_ros2. `window_washer_msgs` — спільні повідомлення (вікно). [`window_washer`](ros_ws/src/window_washer/) — вузли й бібліотеки |
| [`docker/`](docker/) | Образ ROS 2 Jazzy + MoveIt 2 + xarm_ros2 |
| [`tests/`](tests/) | pytest |

## Налаштування для учасника команди

Потрібні Docker і Git:
- **Windows:** Docker Desktop, у ньому Settings → Resources → WSL integration → увімкнути свій дистрибутив WSL. Репозиторій клонувати всередину WSL, а не на диск `C:`.
- **macOS:** Docker Desktop. Для RViz — XQuartz (див. нижче).
- **Linux:** Docker Engine з плагіном compose.

```bash
git clone https://github.com/HobiTi4/arm_hand_washer.git && cd arm_hand_washer
docker compose -f docker/compose.yaml pull          # готовий образ з ghcr.io (amd64 і arm64)
docker compose -f docker/compose.yaml run --rm ros  # оболонка ROS 2, репозиторій змонтовано в /project
# у контейнері:
cd /project/ros_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch window_washer_description fake_moveit.launch.py   # MoveIt + RViz, імітована рука з інструментом
ros2 launch window_washer_description mujoco_moveit.launch.py # те саме, але рука в MuJoCo: справжній контакт і сили
cd /project && python3 -m pytest && ruff check .              # тести й lint (є в образі)
```

Образ збирає CI (amd64 і arm64): після злиття в `main` це тег `jazzy`, а кожен PR публікує свій тег `pr-<номер>`. Щоб спробувати PR до злиття: `docker pull ghcr.io/hobiti4/arm-ros:pr-<номер>` і `docker tag` його як `ghcr.io/hobiti4/arm-ros:jazzy`. Локально (`docker compose -f docker/compose.yaml build`) його треба збирати лише після зміни `docker/Dockerfile` або `requirements.lock`.

**VS Code:** розширення Dev Containers → «Reopen in Container». Проєкт відкриється всередині того самого образу.

**RViz (графіка з контейнера):**
- WSL: працює одразу через WSLg.
- Linux: один раз за сесію `xhost +local:docker`.
- macOS: встановити XQuartz, у його налаштуваннях Security увімкнути «Allow connections from network clients», перезапустити, виконати `xhost +localhost` і запускати compose з `DISPLAY=host.docker.internal:0`.

`real_moveit.launch.py robot_ip:=...` **рухає справжню руку**. Його запускає тільки людина біля аварійної кнопки.

## Симуляція й тести без Docker (необов'язково)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest && .venv/bin/ruff check .
```

## Залежності

- Після зміни `requirements.txt` чи `requirements-dev.txt` перегенеруйте lock-файли (`requirements.lock` для Docker-образу, `requirements-dev.lock` для CI): `docker/update-lock.sh`.
- Версія xarm_ros2 закріплена комітом (`XARM_ROS2_COMMIT` у `docker/Dockerfile`), оновлювати свідомо.
- Після зміни параметрів інструмента (`TOOL` у `sim/xarm7_window_head/scripts/generate.py`) перегенеруйте моделі: `generate.py` оновлює і MuJoCo/URDF, і меш та TCP у `window_washer_description`.
