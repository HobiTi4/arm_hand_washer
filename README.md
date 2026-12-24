# arm_hand_washer

Роборука для миття вікон: UFactory xArm7 з друкованим інструментом-скребком.

| Шлях | Що це |
|---|---|
| [`sim/xarm7_window_head/`](sim/xarm7_window_head/) | Модель: xArm7 з друкованим скребком (STL), URDF/MJCF, сцена з вікном у MuJoCo |
| [`ros_ws/src/`](ros_ws/src/) | Пакети ROS 2. `window_washer_description` — меш інструмента, TCP і запуск MoveIt поверх xarm_ros2. `window_washer_msgs` — спільні повідомлення (вікно). [`window_washer`](ros_ws/src/window_washer/) — вузли й бібліотеки |
| [`arm_move/`](arm_move/) | Рухати справжню руку: команди, кнопки, калібрування камери, пошук вікна, стопер колізій |
| [`camera_test/`](camera_test/) | Що бачить камера; запис кадрів |
| [`docker/`](docker/) | Образ ROS 2 Jazzy + MoveIt 2 + xarm_ros2 |
| [`tests/`](tests/) | pytest |

**Продовжуєте роботу? Почніть з [docs/HANDOVER.md](docs/HANDOVER.md):** що працює, що ми знаємо про руку і що далі.

## Запуск готової програми

На комп'ютері (Linux або WSL) потрібен лише Docker і файл [`docker/run.sh`](docker/run.sh): наш код уже всередині образу `app`, нічого збирати не треба.

```bash
docker/run.sh                                     # імітована рука й вікно, RViz; лезо в 5 см від скла
docker/run.sh scene:=board press_depth:=0.005     # імітована дошка, з контактом
docker/run.sh --show-args                         # усі аргументи (файл wipe.launch.py)
docker exec -it wipe bash                         # другий термінал, для команд оператора
```

Рука стоїть, доки оператор у другому терміналі не підтвердить: `ros2 service call /wipe/start std_srvs/srv/Trigger`. Зупинити рух: `ros2 topic pub -r 10 /wipe/stop std_msgs/msg/String '{data: оператор}'`; завершити все: Ctrl-C або `docker stop wipe`.

Тека `~/arm_wipe` на комп'ютері — це `/data` у контейнері:

| Файл | Що це |
|---|---|
| `poc.yaml` | параметри, які ви змінюєте; решта береться з образу. Помилка в назві — програма не запуститься |
| `poc_defaults.yaml` | усі параметри з поясненнями (копія з образу, міняти її марно) |
| `log/`, `log/wipe_runs/` | журнали й записані прогони |

Своя сцена для симуляції: `docker/run.sh python3 /app/sim/xarm7_window_head/scripts/make_scene.py /data/scene --kind board --distance 0.8 --width 0.6`, далі `docker/run.sh scene:=/data/scene`. RViz можна закрити, прогін триває. Якщо його вікно не з'являється (Linux): один раз за сесію `xhost +local:docker`; без екрана — `rviz:=false`.

### Дивитися наживо і записувати

У RViz праворуч від руки — панель Camera: що бачить камера, що розпізнала модель (помаранчеве — рама, блакитне — скло, зелене — дошка), контур знайденого вікна (червоний) і рядок стану. Поки рука рухається, кадр теж іде, але з написом `NOT EVALUATED`. Картинка є лише з `window:=camera`.

Усе інше — у другому терміналі (`docker exec -it wipe bash`):

```bash
ros2 run rqt_image_view rqt_image_view /perception/image                 # та сама картинка в окремому вікні
ros2 run rqt_image_view rqt_image_view /camera/camera/color/image_raw    # сама камера
ros2 run rqt_plot rqt_plot /contact_wrench_estimate/wrench/force/z       # оцінка сили притиску, Н

# прогін без картинок: ~50 КБ/с, можна вмикати під час руху. Зупинити: Ctrl-C
ros2 bag record -s mcap -o /data/bags/run1 --topics /joint_states /xarm/joint_states /tf /tf_static /wipe/state /wipe/stop /wipe/plan_markers /window /window_raw /perception/status /contact_wrench_estimate /contact_force_true /rosout

# камера, 15 секунд, ЛИШЕ поки рука стоїть
timeout -s INT 15 ros2 bag record -s mcap -o /data/bags/camera1 --topics /camera/camera/color/image_raw /camera/camera/aligned_depth_to_color/image_raw /camera/camera/color/camera_info /joint_states /xarm/joint_states /tf_static

ros2 bag info /data/bags/run1
ros2 bag play /data/bags/run1            # лише коли програму зупинено: docker/run.sh bash
```

- **Камеру не записуйте, поки рука рухається.** Справжня камера (1280×720, 15 кадрів/с) дає ~70 МБ/с, це ~4 ГБ за хвилину. Комп'ютер може завмерти поруч із рукою.
- Вікна rqt відкривайте **до** `/wipe/start`. На завантаженому комп'ютері їхній запуск уже зупиняв прогін: `STOPPED: no new joint states for 0.3 s`.
- Крива сили порожня, доки силу не обнулено; сценарій робить це сам перед першою смугою. Вікно rqt_plot відкривається маленьким, розтягніть його.
- Записи лежать у `~/arm_wipe/bags`. Назва теки щоразу нова: у наявну `ros2 bag` не пише.
- Відтворений запис публікує ті самі топіки, що й рука (`/joint_states`, `/wipe/stop`). Ніколи не відтворюйте його поруч із рукою, що працює.

### Справжня рука

1. Зробити сцену цього місця — від чого MoveIt тримає руку подалі. Без неї програма відмовляється стартувати: сцени `window` і `board` мають стійку, раму й підвіконня із симуляції.

   ```bash
   docker/run.sh python3 /app/sim/xarm7_window_head/scripts/make_scene.py /data/scene --kind <window або board> --stand-height <м>
   ```

   Потім у `~/arm_wipe/scene/surroundings.yaml` вписати виміряне на місці: стійку або стіл під рукою (`stand`), раму (`frame`), підвіконня (`sill`) чи полицю (`tray`).
2. Запустити. Команда **рухає справжню руку**, її запускає тільки людина біля аварійної кнопки. Усі `manual_*` міряють рулеткою, пояснення до них — у `poc_defaults.yaml`; готових значень немає навмисно.

   ```bash
   docker/run.sh arm:=real robot_ip:=<адреса контролера> scene:=/data/scene rviz:=false window:=manual manual_kind:=<window або board> \
       manual_distance:=<м> manual_offset_left:=<м> manual_center_height:=<м> manual_width:=<м> manual_height:=<м> \
       manual_yaw_deg:=<градуси> manual_tilt_deg:=<градуси>
   docker/run.sh arm:=real robot_ip:=<адреса контролера> scene:=/data/scene rviz:=false window:=camera      # вікно шукає камера
   ```

- `rviz:=false`: RViz малює процесором і забирає його в керування рукою.
- Програма не стартує, якщо вільно менше за 2 ГБ пам'яті: коли комп'ютер завмирає, рука потім стрибає. Не стартує й тоді, коли в цьому контейнері вже працює якась рука, справжня чи імітована.
- У RViz навмисно немає кнопки Execute. Якщо `safety_monitor` чи інший обов'язковий вузол завершиться, завершиться все, і рука стане на місці (перевірено на імітованих руках, на справжній — ще ні).
- Вузли ROS видно лише на цьому комп'ютері (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`): симуляція на іншому ноутбуці в тій самій мережі не заважає руці.
- Камера на WSL: у Windows від адміністратора `usbipd list`, `usbipd bind --busid <id>`, `usbipd attach --wsl --busid <id>`; до запуску має з'явитися `/dev/video0`.
- Щоб версія не змінилася між прогонами, закріпіть її: `ARM_ROS_IMAGE=ghcr.io/hobiti4/arm-ros:<коміт>-app docker/run.sh ...`.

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

Образ збирає CI (amd64 і arm64): після злиття в `main` це тег `jazzy`, а кожен PR публікує свій тег `pr-<номер>`. Поруч — той самий образ із зібраним нашим кодом: `app`, `<коміт>-app` і `pr-<номер>-app`. Щоб спробувати PR до злиття: `docker pull ghcr.io/hobiti4/arm-ros:pr-<номер>` і `docker tag` його як `ghcr.io/hobiti4/arm-ros:jazzy`. Локально (`docker compose -f docker/compose.yaml build`) його треба збирати лише після зміни `docker/Dockerfile` або `requirements.lock`.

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
