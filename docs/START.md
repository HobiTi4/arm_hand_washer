# Швидкий старт: усі команди

Усе запускається з теки репозиторію. Потрібні Docker і Git; на Windows — WSL з Ubuntu і Docker Desktop (Settings → Resources → WSL integration).

```bash
git clone https://github.com/HobiTi4/arm_hand_washer.git && cd arm_hand_washer
```

Що працює і що далі — [HANDOVER.md](HANDOVER.md). Подробиці — у README: [arm_move](../arm_move/README.md), [camera_test](../camera_test/README.md), [повне миття](../README.md#запуск-готової-програми).

`<IP>` нижче — адреса з наклейки на блоці керування руки. Перевірити зв'язок: `ping <IP>`, у браузері `http://<IP>:18333` (UFactory Studio).

## 1. Симуляція, справжня рука не потрібна

```bash
arm_move/move.sh tool:=gripper            # рухати руку командами
arm_move/move.sh ui tool:=gripper         # кнопками: http://localhost:8080
docker/run.sh                             # повне миття вікна, сухий прогін, RViz
docker/run.sh scene:=board press_depth:=0.005        # миття дошки з контактом
```

Для `docker/run.sh` у другому терміналі: `docker exec -it wipe bash`, далі `ros2 service call /wipe/start std_srvs/srv/Trigger` (двічі: план, потім рух).

## 2. Справжня рука

**Перед запуском:** одна людина біля аварійної кнопки, у зоні руки нікого, **вкладка UFactory Studio закрита**, вага в Studio відповідає тому, що на руці (гріпер з камерою — 1,22 кг). Розміри опори й кімнати в метрах виміряйте свої.

```bash
arm_move/move.sh arm:=real robot_ip:=<IP> tool:=gripper stand:=0.3,0.3,1.0 room:=0.9,0.4,0.35,0.55,0.95        # команди
arm_move/move.sh ui arm:=real robot_ip:=<IP> tool:=gripper stand:=0.3,0.3,1.0                                  # кнопки, http://localhost:8080
arm_move/move.sh search arm:=real robot_ip:=<IP> tool:=gripper stand:=0.3,0.3,1.0                              # команди + камера
```

`stand` — на чому стоїть рука: довжина, ширина, висота. `room` — вільне місце від осі основи: вперед, назад, вліво, вправо, вгору.

Після `arm>`:

```
speed 30
pos
j7 +10
z +30
joints -36.1 -41.3 -35.0 80.2 57.3 89.4 -37.8
save start
go start
play air_wipe.txt
quit
```

Рядок `joints ...` — наша стандартна поза. `play air_wipe.txt` — дві смуги миття в повітрі, ~1,5 хв, спереду потрібен вільний метр. Рух починається лише після **Enter**, зупиняє **Ctrl-C**, далі `reset`.

## 3. Камера

**Windows, PowerShell від адміністратора** (перший раз `winget install usbipd`):

```powershell
usbipd list
usbipd bind --busid <номер RealSense>
usbipd attach --wsl --busid <номер RealSense>
```

`bind` — один раз, `attach` — щоразу після підключення камери чи перезавантаження. **У WSL:**

```bash
sudo modprobe uvcvideo; ls /dev/video*
camera_test/camera_test.sh                # що бачить камера й модель: http://localhost:8081, там же запис кадрів
```

## 4. Калібрування камери (наступне, що треба зробити)

Дошка ChArUco 6 × 6, клітинка 46,67 мм, маркер 34 мм, словник 4X4_50. Закріпити нерухомо біля вікна, 60–70 см від камери. Лікоть відхиляється на ~30 см убік: навколо має бути вільно. Запустити третю команду з розділу 2 (`search`), далі після `arm>`:

```
speed 30
board 6 6 46.67 34 4X4_50
joints -106.1 -52.2 11.8 30.4 18.8 -4.8 83.0
calib
joints -28.7 -45.4 -18.6 48.4 81.9 -58.7 -2.1
calib
```

Кути підходять, лише якщо руку й вікно не переставляли. Дошку між двома `calib` не рухати. Добре, коли знімки, яких програма не бачила, передбачено точніше ніж **1,5 пікселя** (`that was not used is predicted to`). Камеру знімали чи зачепили — перший раз `calib new`.

Ще виміряти: **рівнем** нахил основи руки вздовж X і Y, **рулеткою** відстань від осі основи до рами вікна (очікуємо 1168 або 1188 мм).

## 5. Пошук вікна

Там само, камера навпроти вікна, 70–80 см, від гріпера до скла не менше 40 см:

```
speed 30
search
```

Результат — на http://localhost:8081. Наближатися до скла за цими числами поки не можна.

## Якщо щось не так

| Що видно | Що робити |
|---|---|
| `no connection to its control box` | живлення й кабель блока керування, `ping <IP>`; після ввімкнення зачекати кілька хвилин |
| `Robot Mode detected! Mode: 0`, рука не слухає | щось натиснули в Studio: закрити Studio, `quit`, запустити знову |
| `C22` самозіткнення | у Studio прибрати помилку, `Enable`, 5 %, J4 у плюс до ~40°. Не допомогло — `Manual Mode`, вага має бути правильна, лікоть розвести руками |
| `C19` | хтось увімкнув керування гріпером; у наших командах його немає |
| `collision guard: it pushes something` | подивитися, чи рука нічого не торкається; якщо ні — `reset` |
| `no joint states for 0.3 s` | комп'ютер завмирав: закрити важкі програми, `reset` або запустити знову |
| `No camera (/dev/video*)` | розділ 3, `attach` і `modprobe` |
| **`Initial Position` у Studio** | **не натискати:** лікоть складається повністю |

Журнали й записи: `~/arm_wipe/log/`, rosbag кожного запуску — `~/arm_wipe/log/bags/`.

## Для розробки

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check . && .venv/bin/pytest          # лінтер і тести без ROS
tests/in_container.sh                               # тести з ROS, у контейнері
```

Навчання моделі — [cv/README.md](../cv/README.md). Образ `ghcr.io/hobiti4/arm-ros:app` GitHub збирає сам після кожного злиття в `main`; інша версія: `export ARM_ROS_IMAGE=ghcr.io/hobiti4/arm-ros:pr-<номер>-app`.

Незавершене лежить у гілках: `frame-with-step` (площина вікна, у якого стулка виступає над рамою), `model-robot-data` (навчання на кадрах нашої камери; самі кадри ще не розмічені).
