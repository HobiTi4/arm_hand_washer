"""Writes the ChArUco board for calibrating the camera on the arm: charuco.png (the board alone) and charuco.pdf (A4, print at 100 %).
Needs OpenCV with aruco, which is in the image: docker run ... python3 make_charuco.py"""
from pathlib import Path

import cv2
from hand_eye import DICTIONARIES, OWN
from PIL import Image, ImageDraw

DPI = 300


def main():
    here, mm = Path(__file__).parent, DPI / 25.4
    columns, rows, square, marker, dictionary = OWN
    w, h = round(columns * square * mm), round(rows * square * mm)
    pattern = cv2.aruco.CharucoBoard_create(columns, rows, square, marker, cv2.aruco.getPredefinedDictionary(DICTIONARIES[dictionary]))
    board = Image.fromarray(pattern.draw((w, h)))
    board.save(here / "charuco.png", dpi=(DPI, DPI))
    page = Image.new("L", (round(297 * mm), round(210 * mm)), 255)
    left, top = (page.width - w) // 2, round(8 * mm)
    page.paste(board, (left, top))
    pen, y = ImageDraw.Draw(page), top + h + round(4 * mm)
    pen.line([(left, y), (left + round(100 * mm), y)], fill=0, width=4)
    for x in (left, left + round(100 * mm)):
        pen.line([(x, y - 15), (x, y + 15)], fill=0, width=4)
    page.save(here / "charuco.pdf", resolution=DPI)
    print(f"board {w / mm:.0f} x {h / mm:.0f} mm; the line below it is 100 mm long: check the print with a ruler")
    assert cv2.imread(str(here / "charuco.png")) is not None


if __name__ == "__main__":
    main()
