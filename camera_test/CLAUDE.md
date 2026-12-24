# camera_test

`camera_test.py`: page on port 8081 (camera driver -> model -> plane), also the camera process of `arm_move/move.sh search` (`/capture` gives a picture with median depth). `hand_eye.py`: ChArUco detection for any board (both ways makers place the markers) and calibration: `calibrate` (camera only), `calibrate_arm` (camera + zero offsets of joints 2-6). `make_charuco.py` needs OpenCV, i.e. the image.

- Recorded pictures (`~/arm_wipe/camera`, `data/cv/robot`) show people and a street: never commit, upload or quote them. PR pictures come from drawn scenes.
- Tests that need OpenCV are in `tests/system/test_hand_eye.py`; the local venv has none.
