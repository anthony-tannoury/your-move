"""Cut one recorded game into labelled square crops, with the same code the app uses to read the board.

Usage: python make_crops.py data/game1 crops/game1          a training game: near-copies are skipped
       python make_crops.py data/game5 crops/game5 --all    the test game: every crop is kept
Reads <game>/labels.csv and <game>/camera_*/ (written by record_game.py). Writes one folder per class
(empty, white_pawn, ...) and <crops>_check.jpg: 15 random crops of each class, labelled.

Near-copies: a piece that stays on its square looks the same in every photo of a camera. A crop is kept only if,
after a light blur of both in gray, more than CHANGED_SHARE of its pixels moved by more than CHANGED_LEVELS since
the last crop kept of the same square and camera. Measured on game 1: camera noise moves 99 % of the pixels of an
unchanged crop by 14 levels or less; every square whose piece changed had at least 7.8 % of its pixels move by
more than 25. The crops of the neighbouring squares are kept too when the moving piece shows in them.
"""
import csv, os, sys, random
import chess, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the shared modules are in Code/
from classifier import MAX_PIECE_HEIGHT_CM, crop_square
from game import class_name
from geometry import find_homography, pose_from_homography, square_box_pixels

CHANGED_LEVELS = 25    # a pixel changed if its blurred gray value moved by more than this (0-255)
CHANGED_SHARE = 0.05   # a crop is new if more than this share of its pixels changed


def blurred_gray(crop):
    return cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0)


source, target = sys.argv[1], os.path.expanduser(sys.argv[2])
keep_all = "--all" in sys.argv[3:]
game = os.path.basename(os.path.normpath(source))
labels = list(csv.reader(open(f"{source}/labels.csv")))
cameras = sorted(d for d in os.listdir(source) if d.startswith("camera_"))

skipped = cut = copies = 0
last_kept = {}  # (camera, square) -> blurred gray of the last crop kept
for name, fen in labels:
    board = chess.Board(fen)
    for camera in cameras:
        frame = cv2.imread(f"{source}/{camera}/{name}")
        H = None if frame is None else find_homography(frame)
        pose = None if H is None else pose_from_homography(H, (frame.shape[1], frame.shape[0]))
        if pose is None:
            skipped += 1
            continue
        boxes = square_box_pixels(pose, MAX_PIECE_HEIGHT_CM)
        for square in chess.SQUARES:
            crop = crop_square(frame, boxes[square])
            if crop is None:  # the box leaves the photo: the app never reads such a square either
                continue
            gray, last = blurred_gray(crop), last_kept.get((camera, square))
            if not keep_all and last is not None and (cv2.absdiff(gray, last) > CHANGED_LEVELS).mean() <= CHANGED_SHARE:
                copies += 1  # nearly the same as the last crop kept: nothing new to learn
                continue
            last_kept[(camera, square)] = gray
            label = class_name(board.piece_at(square))
            os.makedirs(f"{target}/{label}", exist_ok=True)
            path = f"{target}/{label}/{game}_cam{camera[-1]}_{name[:-4]}_{chess.square_name(square)}.jpg"
            cv2.imwrite(path, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cut += 1
print(f"{len(labels) * len(cameras) - skipped} photos cut into {cut} crops, {copies} near-copies skipped, "
      f"{skipped} photos skipped (board not found)")

# Contact sheet: one row per class, 15 random crops each, label written on every crop.
random.seed(0)
rows = []
for label in sorted(os.listdir(target)):
    files = sorted(os.listdir(f"{target}/{label}"))
    print(f"{label:>13}: {len(files)} crops")
    tiles = [cv2.imread(f"{target}/{label}/{f}") for f in random.sample(files, min(15, len(files)))]
    for tile in tiles:
        cv2.putText(tile, label, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 3)
        cv2.putText(tile, label, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    tiles += [np.zeros_like(tiles[0])] * (15 - len(tiles))
    rows.append(np.hstack(tiles))
cv2.imwrite(f"{target}_check.jpg", np.vstack(rows))
