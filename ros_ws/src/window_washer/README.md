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
