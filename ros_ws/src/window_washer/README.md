# window_washer

Вузли й бібліотеки мийки вікон. Бібліотеки (`window_washer/*.py` без імпорту `rclpy`) працюють і без ROS, тому їх тестує звичайний `pytest` з кореня репозиторію. Вузли й перетворення в повідомлення ROS тестує `colcon test`.

## Вікно — спільний інтерфейс

Вікно, яке треба помити, описує повідомлення `window_washer_msgs/Window`:

| Поле | Що це |
|---|---|
| `header.frame_id` | кадр пози, зазвичай `link_base` (основа руки) |
| `pose.position` | центр поверхні скла |
| `pose.orientation` | x — уздовж ширини, y — вгору вздовж висоти, z — нормаль скла, від скла до руки |
| `width`, `height` | розмір видимого скла, м |

Топік — `/window` (`WINDOW_TOPIC`), QoS reliable + transient local (`WINDOW_QOS`): вузол, що підписався пізніше, все одно отримає останнє вікно.

На справжній руці вікно публікує CV. У симуляції — точне положення вікна зі сцени: `generate.py` записує його в `window_washer_description/config/window_sim.yaml`.

У Python вікно — це `window_washer.window.Window` (numpy-масиви, без ROS): `normal`, `to_frame(u, v)` (точка на склі за координатами від центру), `corners()`, `Window.from_yaml(...)`. Перетворення в повідомлення й назад — `window_washer.window_msg.to_msg` / `from_msg`.

## Джерело вікна в симуляції

Вузол `window_source` замінює CV у симуляції: читає точне вікно зі сцени (`window_sim.yaml`), за потреби додає до нього відому похибку й один раз публікує його в `/window` (повідомлення зберігається, тож пізніші підписники його отримають). Похибку рахує чиста функція `window_washer.window_error.apply_error` — нею ж користуватиметься тест допусків, щоб з'ясувати, наскільки точним має бути CV.

| Параметр | Типово | Що це |
|---|---|---|
| `window_file` | `window_washer_description/config/window_sim.yaml` | звідки брати вікно |
| `normal_offset` | `0.0` | зсув центру вздовж нормалі, м (додатний — до руки) |
| `offset_x`, `offset_y` | `0.0` | зсув центру вздовж ширини (x) і висоти (y) вікна, м |
| `tilt_deg` | `0.0` | нахил вікна навколо його центру, ° |
| `tilt_axis_deg` | `0.0` | напрям осі нахилу в площині скла, °: 0 — навколо x вікна, 90 — навколо y |

Ширина й висота не змінюються. Значення параметрів пишіть дробовими (`0.03`, `5.0`), бо вони типу double.

```bash
ros2 run window_washer window_source --ros-args -p normal_offset:=0.03 -p tilt_deg:=5.0
ros2 topic echo /window --once
```

## Монітор притиску

На руці немає датчика сили, тому вузол `contact_monitor` оцінює силу, з якою лезо тисне на скло, з моментів у суглобах: зовнішній момент = виміряний момент − момент моделі (гравітація руки й інструмента, MuJoCo-модель `xarm7_tool.xml`), а сила на TCP = демпфована псевдообернена до Jᵀ, застосована до нього. Це **лише монітор**: вузол нічого не командує і на рух не впливає; на його основі пізніше можна будувати перевірки.

- Вхід: `/joint_states` — позиції й `effort` суглобів joint1..joint7. На справжній руці `effort` — це оцінка моменту контролером xArm зі струмів двигунів (припущення, треба підтвердити на руці).
- Вихід: `/contact_wrench_estimate` (`geometry_msgs/WrenchStamped`) — сила й момент, з якими інструмент діє на скло, у кадрі TCP; `force.z` — нормальна сила притиску, Н. Середню нормальну силу вузол пише в лог раз на `log_period`.
- Параметри: `model_path` (типово `share/window_washer_description/mjcf/xarm7_tool.xml`, встановлюється з `sim/`), `frame_id` (`link_tcp`), `damping` (1e-3), `log_period` (1.0 с).
- Запуск: `ros2 run window_washer contact_monitor`.

Точність у симуляції (`tests/system/test_contact_force_sim.py`, лезо горизонтально, притиск 0–24 Н):
- з точною моделлю оцінка збігається з силою контакту до 0.06 Н;
- маса інструмента в моделі ±20 % майже не впливає на нормальну силу на вертикальному склі (< 0.1 Н): вага вертикальна, тож похибка ~0.9 Н іде у вертикальну складову;
- шум моментів 1 % від межі моменту кожного двигуна (0.8…0.18 Н·м) дає ~5 Н (σ) на один відлік; усереднення n відліків зменшує це в √n разів (50 відліків — ~0.75 Н).

## Колізійна сцена MoveIt

Вузол `scene_objects` кладе в planning scene MoveIt усе, у що рука не повинна врізатися:

| Об'єкт | Що це |
|---|---|
| `window_frame_top`, `window_frame_bottom`, `window_frame_pos_x`, `window_frame_neg_x` | бруски рами навколо скла (`pos_x`/`neg_x` — за знаком осі x вікна) |
| `window_sill` | підвіконня під нижнім бруском |
| `window_glass` | скло (тонкий бокс за поверхнею) |
| `stand` | стійка під `link_base` |

Стійку вузол додає один раз на старті, а об'єкти вікна замінює на кожне повідомлення `/window`. Скло в сцені є, але інструменту (`other_geometry_link`, лінк `add_other_geometry` з xarm_ros2) дозволено його торкатися в allowed collision matrix: лезо притискається до скла на кілька мм. Решта руки крізь скло пройти не може. Так само дозволено `link_base` ↔ `stand`: рука стоїть на стійці.

Розміри (`window_washer/scene_objects.py` рахує бокси без ROS) — параметри вузла: `frame_width`, `frame_depth`, `frame_lip` (наскільки рама виступає зі скла до руки), `sill_depth`, `sill_thickness`, `sill_overhang`, `glass_thickness` (0 — без скла), `stand_size` [x, y, z], а також `tool_link`, `base_link`. Типові значення — зі сцени симуляції: `generate.py` пише їх у `window_washer_description/config/scene_sim.yaml`.

Запуск з fake hardware (у контейнері без RViz — `show_rviz:=false`):

```bash
ros2 launch window_washer_description fake_moveit.launch.py show_rviz:=false &
ros2 run window_washer scene_objects
```

Вікно публікує CV (або тест — `window_msg.to_msg` з `window_sim.yaml`). Перевірка — `tests/system/test_scene_objects_moveit.py`: об'єкти є в `/get_planning_scene`, а `/check_state_validity` відкидає стани, де інструмент б'є раму, підвіконня чи стійку або зап'ястя проходить крізь скло, і приймає стан з лезом на 3 мм у склі.

Увага: робоча поза `simlib.WORK_Q` для MoveIt недійсна — скло за 0,55 м від основи, інструмент 0,43 м, тож `link5`/`link6` лежать на `link_base` (у MJCF самоколізії вимкнені, тому MuJoCo цього не бачить).
