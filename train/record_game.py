"""Record training photos: replay a PGN game on the printed board, one photo per camera after each move.

Usage: python record_game.py games/game5.pgn data/game5
Opens every camera found. Space: the board shows the position, take the photos; b: back one move; q: quit.
Writes <out>/camera_<i>/<position>_<shot>.jpg and <out>/labels.csv (photo name, FEN), the input of make_crops.py.
"""
import csv, os, sys
import chess.pgn, cv2
import subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the shared modules are in Code/
from board_view import WINDOW, describe, render
from camera import CameraSelector
from classifier import MAX_PIECE_HEIGHT_CM
from geometry import find_homography, pose_from_homography, square_box_pixels

SHOTS, SKIP = 1, 0

game = chess.pgn.read_game(open(sys.argv[1], encoding="utf-8-sig"))
out = sys.argv[2]
moves, board = list(game.mainline_moves()), game.board()
labels, index = {}, -1

cameras = CameraSelector.list_cameras()
caps = [cv2.VideoCapture(camera) for camera in cameras]

for cap in caps:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

for i in range(len(cameras)):
    os.makedirs(f"{out}/camera_{i}", exist_ok=True)


def alert_sound():
    if sys.platform == "darwin":
        subprocess.Popen(["afplay", "/System/Library/Sounds/Hero.aiff"])
    else:
        print("\a", end="", flush=True)  # terminal bell


def read_all():
    grabbed = [cap.grab() for cap in caps]
    if not all(grabbed):
        return None

    results = [cap.retrieve() for cap in caps]
    if not all(ok for ok, _ in results):
        return None

    return [frame for _, frame in results]


def save_position(candidate_board, position):
    shots = []

    for shot in range(SHOTS):
        for _ in range(SKIP):
            for cap in caps:
                cap.grab()

        frames = read_all()
        if frames is None:
            print("Failed to read camera frames")
            alert_sound()
            return False

        valid = True
        for i, frame in enumerate(frames):
            H = find_homography(frame)
            pose = None if H is None else pose_from_homography(H, (frame.shape[1], frame.shape[0]))
            if pose is None:
                print(f"Camera {i}: board not found")
                alert_sound()
                valid = False
                continue

            boxes = square_box_pixels(pose, MAX_PIECE_HEIGHT_CM)
            height, width = frame.shape[:2]
            if not ((boxes >= 0) & (boxes <= [width - 1, height - 1])).all():
                print(f"Camera {i}: piece tops leave the frame, reframe this camera")
                alert_sound()
                valid = False

        if not valid:
            return False

        shots.append(frames)

    for shot, frames in enumerate(shots):
        name = f"{position:03d}_{shot}.jpg"

        for i, frame in enumerate(frames):
            success = cv2.imwrite(
                f"{out}/camera_{i}/{name}",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 95]
            )
            if not success:
                print(f"Failed to save image from camera {i}")
                alert_sound()
                return False

        labels[name] = candidate_board.fen()

    with open(f"{out}/labels.csv", "w", newline="") as f:
        csv.writer(f).writerows(labels.items())

    return True


while True:
    frames = read_all()
    if frames is None:
        cv2.waitKey(1)
        continue

    for i, frame in enumerate(frames):
        cv2.imshow(f"Camera {i}", frame)

    if index < 0:
        text = "Set up the board, then press space"
    elif index < len(moves):
        text = describe(board, moves[index], index, len(moves))
    else:
        text = "Game finished: press q"

    next_move = moves[index] if 0 <= index < len(moves) else None
    cv2.imshow(WINDOW, render(board, next_move, sys.argv[1], text))

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("b") and index > 0:
        board.pop()
        index -= 1

    elif key == ord(" ") and index < len(moves):
        candidate_board = board.copy()

        if index >= 0:
            candidate_board.push(moves[index])

        if save_position(candidate_board, index + 2):
            board = candidate_board
            index += 1


for cap in caps:
    cap.release()

cv2.destroyAllWindows()
