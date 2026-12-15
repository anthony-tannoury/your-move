"""Follows a chess game played on the printed board and shows Stockfish's suggestion.

Main thread, every frame: markers -> square boxes, hands -> covered squares, keys, drawing.
Worker thread, one frame after the other: reads the squares with the CNN, checks the setup, finds the moves,
runs Stockfish. Only the worker touches the sure board and the chess.Board; the main thread draws what the
worker leaves in self.red, self.yellow, self.suggestion, self.evaluation and self.message.

Keys: q quit, r rescan, z undo the last move, w / b your color (when asked).
"""
import sys
import threading
import time
from pathlib import Path

import chess
import chess.engine
import cv2
import mediapipe as mp
import numpy as np
import torch
import torchvision.transforms.functional as TF
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from board_generator import GAP_CM, MARKER_CM, SQUARE_CM
from camera import CameraSelector
from classifier import DEVICE, MAX_PIECE_HEIGHT_CM, MEAN, MODEL_PATH, STD, crop_square, load_model, to_tensor
from game import BLACK, EMPTY, WHITE, ask_promotion, board_to_classes, board_to_groups, class_groups, find_move
from geometry import BOTTOM_LEFT_CM, board_surface_to_image, board_3D_to_image, board_to_camera, camera_tilt_deg, find_homography, pose_from_homography, square_box_pixels

PIECE_HEIGHT_CM = {
    chess.PAWN: 3.0, 
    chess.KNIGHT: 3.9, 
    chess.BISHOP: 4.1, 
    chess.ROOK: 3.3, 
    chess.QUEEN: 4.4, 
    chess.KING: 5.0
}

HAND_MODEL_PATH = str(Path(__file__).with_name("hand_landmarker.task"))  # next to this file
SURE = 0.995       # a reading above this probability goes into the sure board
MIN_TILT_DEG = 40  # camera lower than this: the crops look nothing like the training crops, nothing is read
BLACK_PIXEL = (-MEAN / STD).tolist()  # a black pixel once normalized: fills the borders of the shifted copies
ALPHA = 0.3                                            # opacity of the fill inside a highlighted square
GRAY, RED, YELLOW = (128, 128, 128), (80, 40, 255), (0, 235, 255)   # neon versions (BGR)
BOARD_COLOR = (253, 227, 8)                            # cyan, as in the reference
FROM_COLOR, TO_COLOR = BOARD_COLOR, (255, 40, 210)     # the suggested move's origin uses the board's cyan
RING_CM = 0.1                                          # width of a square's ring: about 5 % of a square
BOARD_RING_CM = 0.1                                    # width of the board's outline, outside the grid
NO_SQUARES = np.zeros((8, 8), dtype=bool)

PAPER_MAX_SATURATION = 60  # Saturation measured: paper 3-10, orange pieces and skin above 110
PAPER_MIN_VALUE = 70       # Value measured: gray squares ~120, black pieces 25-45
PAPER_SMOOTH_SIGMA = 6

CALLOUT_PX_PER_CM = 48   # pixels per cm at which the callout has its base size (the mockup's rook top)
CALLOUT_MIN_SCALE = 0.7  # never smaller than this: below it, "NEXT MOVE" is too small to read

# Square k is chess square k (a1 = 0, b1 = 1, ..., h8 = 63). The sure board and the masks are indexed [file, rank].
FILES, RANKS = np.arange(64) % 8, np.arange(64) // 8
CORNERS_CM = BOTTOM_LEFT_CM[:, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * SQUARE_CM

INNER_CM = CORNERS_CM + np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * RING_CM          # each square, shrunk
GRID_CM = np.array([[0, 0], [8, 0], [8, 8], [0, 8]]) * SQUARE_CM                         # corners of the 8 x 8 grid
BOARD_OUTER_CM = GRID_CM + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * BOARD_RING_CM  # the grid, grown


def paper_mask(frame):
    """True when a pixel looks like the printed board using PAPER_MAX_SATURATION and PAPER_MIN_VALUE."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[..., 1], hsv[..., 2]
    paper = (saturation < PAPER_MAX_SATURATION) & (value > PAPER_MIN_VALUE)
    smooth = cv2.GaussianBlur(paper.astype(np.uint8) * 255, (0, 0), PAPER_SMOOTH_SIGMA)
    return smooth > 127


def draw_message(display, text):
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(display, (20, 20), (40 + w, 40 + h), (0, 0, 0), -1)
    cv2.putText(display, text, (30, 30 + h), font, scale, (255, 255, 255), thickness)


def to_pixels(H, points_cm):
    """Board points in cm -> integer pixels, as OpenCV's drawing functions need."""
    return np.rint(board_surface_to_image(H, points_cm)).astype(np.int32)


def draw_evaluation_bar(display, H, player, player_share, label):
    """The bar drawn on the paper along the h file, beyond the markers on that side, as wide as a marker.
    White's part starts at rank 1, Black's at rank 8. The label is at the player's end."""
    left = 8 * SQUARE_CM + GAP_CM + MARKER_CM + GAP_CM
    right = left + MARKER_CM
    length = 8 * SQUARE_CM
    split = (player_share if player == chess.WHITE else 1 - player_share) * length
    white_part, black_part = np.rint(board_surface_to_image(H, np.array([
        [[left, 0], [right, 0], [right, split], [left, split]],
        [[left, split], [right, split], [right, length], [left, length]],
    ]))).astype(np.int32)
    cv2.fillConvexPoly(display, white_part, (111, 170, 213))
    cv2.fillConvexPoly(display, black_part, (40, 40, 40))
    end_cm = [left, -1.0] if player == chess.WHITE else [left, length + 1.0]
    x, y = np.rint(board_surface_to_image(H, np.array(end_cm))).astype(int)
    cv2.putText(display, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 5)


def draw_callout(display, pose, move, piece):
    """The suggested move in a see-through teal box, linked by a line to the top of the piece to move.
    Its size follows the piece's distance to the camera, down to CALLOUT_MIN_SCALE."""
    K, R, t = pose
    file, rank = chess.square_file(move.from_square), chess.square_rank(move.from_square)
    top_cm = np.array([(file + 0.5) * SQUARE_CM, (rank + 0.5) * SQUARE_CM, PIECE_HEIGHT_CM[piece]])
    anchor = np.rint(board_3D_to_image(K, R, t, top_cm)).astype(int)
    px_per_cm = K[0, 0] / board_to_camera(top_cm, t, R=R)[2]  # pinhole: 1 cm at depth Z covers f / Z pixels
    s = max(float(px_per_cm) / CALLOUT_PX_PER_CM, CALLOUT_MIN_SCALE)

    def px(n):  # a size in pixels at the base size -> at this distance
        return round(n * s)

    font, pad, gap, arrow = cv2.FONT_HERSHEY_SIMPLEX, px(8), px(6), px(28)
    big, small = 0.8 * s, 0.45 * s             # font scales
    thick, thin = max(1, px(2)), max(1, px(1))  # line widths
    label = "NEXT MOVE"
    left_text = f"{chess.piece_name(piece).upper()}  {chess.square_name(move.from_square)}"
    right_text = chess.square_name(move.to_square)
    (label_w, label_h), _ = cv2.getTextSize(label, font, small, thin)
    (left_w, text_h), baseline = cv2.getTextSize(left_text, font, big, thick)
    (right_w, _), _ = cv2.getTextSize(right_text, font, big, thick)
    width = pad + max(label_w, left_w + arrow + right_w) + pad
    height = pad + label_h + gap + text_h + baseline + pad

    elbow = anchor + [px(45), -px(45)]  # up and to the right
    entry = elbow + [px(30), 0]         # middle of the box's left side
    x0, y0 = entry[0], entry[1] - height // 2
    x1, y1 = x0 + width, y0 + height

    teal = np.array(FROM_COLOR) * 0.25
    roi = display[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]  # the box, cut where it leaves the frame
    roi[:] = roi * 0.15 + teal * 0.85                              # dark teal, 85 % opaque
    cv2.rectangle(display, (x0, y0), (x1, y1), FROM_COLOR, thin, cv2.LINE_AA)
    cv2.line(display, tuple(anchor), tuple(elbow), FROM_COLOR, thick, cv2.LINE_AA)
    cv2.line(display, tuple(elbow), tuple(entry), FROM_COLOR, thick, cv2.LINE_AA)

    light = tuple(int(0.5 * c + 127.5) for c in FROM_COLOR)  # half the accent color, half white
    cv2.putText(display, label, (x0 + pad, y0 + pad + label_h), font, small, light, thin, cv2.LINE_AA)
    text_y = y0 + pad + label_h + gap + text_h  # baseline of the main line
    cv2.putText(display, left_text, (x0 + pad, text_y), font, big, (255, 255, 255), thick, cv2.LINE_AA)
    arrow_x, arrow_y = x0 + pad + left_w + px(7), text_y - text_h // 2 + px(3)
    cv2.arrowedLine(display, (arrow_x, arrow_y), (arrow_x + arrow - px(14), arrow_y), (255, 255, 255), thick,
                    cv2.LINE_AA, tipLength=0.4)
    cv2.putText(display, right_text, (arrow_x + arrow - px(7), text_y), font, big, (255, 255, 255), thick, cv2.LINE_AA)
    

class App:
    def __init__(self):
        self.model, self.classes = load_model(MODEL_PATH)
        self.groups = class_groups(self.classes)
        self.hands = HandLandmarker.create_from_options(HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
        ))
        self.start_time = time.monotonic()  # VIDEO mode needs a growing timestamp for each frame
        self.engine = chess.engine.SimpleEngine.popen_uci("stockfish")
        self.running = True

        # Main thread -> worker, under self.lock
        self.lock = threading.Lock()
        self.latest = None                            # (frame, boxes, covered, camera_too_low) of the newest frame
        self.touched = np.zeros((8, 8), dtype=bool)   # squares under a hand since the worker's last pass
        self.keys = []                                # r, z, w, b pressed since the worker's last pass

        # Worker only
        self.sure = np.full((8, 8), -1, dtype=np.int8)  # last confident reading of each square, -1: unsure.
                                                        # Setup: class index. Game: EMPTY / WHITE / BLACK.
        self.board = None                               # the game, None during the setup
        self.player = None
        self.put_back = np.zeros((8, 8), dtype=bool)    # after an undo: squares that must show the position again
        self.previous_error = None
        self.last_move = ""

        # Worker -> main thread, for drawing
        self.red = self.yellow = NO_SQUARES
        self.suggestion = None
        self.suggested_piece = None
        self.evaluation = None  # (player's expected score from 0 to 1, label)
        self.message = ""

    # ---------------------------------------------------------------- worker thread

    def worker(self):
        while self.running:
            with self.lock:
                sample, touched, keys = self.latest, self.touched, self.keys
                self.latest, self.touched, self.keys = None, np.zeros((8, 8), dtype=bool), []
            if sample is None:  # no new frame yet
                time.sleep(0.01)
                continue
            frame, boxes, covered, camera_too_low = sample

            if "r" in keys:
                self.sure[:] = -1
            self.sure[touched] = -1  # a hand was there: the square may have changed
            if boxes is not None and not camera_too_low:
                self.read_squares(frame, boxes, covered)

            if self.board is None:
                self.set_up(keys)
            else:
                self.follow_game(covered, keys)

    def read_squares(self, frame, boxes, covered):
        """Puts the confident readings of the squares in view and not under a hand into the sure board."""
        crops = {k: crop_square(frame, boxes[k]) for k in range(64) if not covered[FILES[k], RANKS[k]]}
        crops = {k: crop for k, crop in crops.items() if crop is not None}  # None: the box leaves the frame
        if not crops:
            return
        probs = self.classify(list(crops.values()))
        if self.board is not None:  # during the game, only empty / white / black matters
            probs = np.stack([probs[:, self.groups == g].sum(axis=1) for g in (EMPTY, WHITE, BLACK)], axis=1)
        k = np.array(list(crops))
        sure = probs.max(axis=1) > SURE
        self.sure[FILES[k[sure]], RANKS[k[sure]]] = probs[sure].argmax(axis=1)

    def classify(self, crops):
        """Class probabilities of each crop, averaged over the crop, its mirror and two shifted copies."""
        x = to_tensor(crops)
        versions = [
            x,
            x.flip(3),
            TF.affine(x, angle=0, translate=[4, 4], scale=1.0, shear=0, fill=BLACK_PIXEL),
            TF.affine(x, angle=0, translate=[-4, -4], scale=1.05, shear=0, fill=BLACK_PIXEL),
        ]
        with torch.no_grad():
            probs = torch.softmax(self.model(torch.cat(versions).to(DEVICE)), dim=1)
        return probs.reshape(len(versions), len(crops), -1).mean(dim=0).cpu().numpy()

    def set_up(self, keys):
        """Until the board shows the starting position: yellow = not read yet, red = not the starting piece.
        Then asks the player's color and starts the game."""
        start = board_to_classes(chess.Board(), self.classes)
        self.yellow = self.sure < 0
        self.red = ~self.yellow & (self.sure != start)
        if self.yellow.any() or self.red.any():
            self.message = f"Set up the board: {self.yellow.sum()} squares to read, {self.red.sum()} wrong"
            return

        self.message = "Your color? Press w or b"
        if "w" in keys or "b" in keys:
            self.player = chess.WHITE if "w" in keys else chess.BLACK
            self.board = chess.Board()
            self.sure = board_to_groups(self.board)
            self.message = ""
            self.update_engine()

    def follow_game(self, covered, keys):
        """Plays the move the board shows, once no hand is over it."""
        if "z" in keys and self.board.move_stack:
            self.undo()
        if covered.any() or self.board.is_game_over():
            return  # mid-move states look like errors. No marker in view counts as covered too.

        position = board_to_groups(self.board)
        if self.put_back.any():  # after an undo: its squares stay red until they show the position again
            self.red = self.put_back & (self.sure != position)
            if self.red.any():
                return
            self.put_back = np.zeros((8, 8), dtype=bool)

        self.red = self.yellow = NO_SQUARES
        read = self.sure >= 0
        if (self.sure[read] == position[read]).all():  # nothing changed
            self.message = self.last_move
            self.previous_error = None
            return

        kind, result = find_move(self.board, self.sure)
        if kind == "move":
            self.play(result[0])
        elif kind == "waiting":
            self.yellow = result
            self.message = "Read the yellow squares"
        elif np.array_equal(result, self.previous_error):  # the same error two passes in a row: not a passing misread
            self.red = result
            self.message = "Unexpected change: fix the red squares"
        self.previous_error = result if kind == "error" else None

    def play(self, move):
        if move.promotion:  # only colors are read during the game: ask which piece
            self.message = "Promotion: answer in the terminal"
            move = chess.Move(move.from_square, move.to_square, promotion=ask_promotion())
        side = "White" if self.board.turn == chess.WHITE else "Black"
        self.last_move = f"{side} played {self.board.san(move)}"  # san() before push()
        self.board.push(move)
        if self.board.is_game_over():
            self.last_move += f". Game over: {self.board.result()}"
        self.message = self.last_move
        self.update_engine()

    def undo(self):
        """Forgets the last move. The move test then waits until its squares show the position before it."""
        before = board_to_groups(self.board)
        self.board.pop()
        self.put_back |= before != board_to_groups(self.board)
        self.red = self.yellow = NO_SQUARES
        self.previous_error = None
        self.last_move = ""
        self.message = "Move undone, fix the board"
        self.update_engine()

    def update_engine(self):
        """Evaluation for every position, suggested move on the player's turn."""
        self.suggestion = None  # it was for the previous position. The old bar stays until the new one is ready.
        if self.board.is_game_over():
            self.evaluation = None
            return
        info = self.engine.analyse(self.board, chess.engine.Limit(time=0.5))
        score = info["score"].pov(self.player)  # "+1.3": the player is ahead, "-M5": the opponent mates in 5
        if score.is_mate():
            label = f"{'+' if score.mate() > 0 else '-'}M{abs(score.mate())}"
        else:
            label = f"{score.score() / 100:+.1f}"
        self.evaluation = (score.wdl(ply=self.board.ply()).expectation(), label)
        if self.board.turn == self.player:
            move = info["pv"][0]
            self.suggested_piece = self.board.piece_type_at(move.from_square)  # castling: the king
            self.suggestion = move

    # ---------------------------------------------------------------- main thread

    def square_boxes(self, pose):
        """(64, 8, 2) pixels of each square's box (the square and MAX_PIECE_HEIGHT_CM above it) and the
        camera tilt in degrees, or (None, None)."""
        _, R, t = pose
        return square_box_pixels(pose, MAX_PIECE_HEIGHT_CM), camera_tilt_deg(R, t)

    def covered_squares(self, frame, boxes):
        """(8, 8) booleans: True where a square's box overlaps a hand."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.hands.detect_for_video(image, int((time.monotonic() - self.start_time) * 1000))
        height, width = frame.shape[:2]
        hands = [cv2.convexHull(np.array([[p.x * width, p.y * height] for p in hand], dtype=np.float32))
                 for hand in result.hand_landmarks]
        covered = np.zeros((8, 8), dtype=bool)
        if hands:
            for k in range(64):
                box = cv2.convexHull(boxes[k].astype(np.float32))
                covered[FILES[k], RANKS[k]] = any(cv2.intersectConvexConvex(box, hand)[0] > 0 for hand in hands)
        return covered

    def draw(self, frame, H, pose, tilt_too_low):
        display = frame.copy()  # the worker may still be reading frame
        if H is not None:
            outer, inner = to_pixels(H, CORNERS_CM), to_pixels(H, INNER_CM)
            board_outer, board_inner = to_pixels(H, BOARD_OUTER_CM), to_pixels(H, GRID_CM)
            overlay = display.copy()
            move, piece, evaluation = self.suggestion, self.suggested_piece, self.evaluation  # read once

            highlights = []  # (square, color) in drawing order: the last color wins
            if move is not None:
                highlights += [(move.from_square, FROM_COLOR), (move.to_square, TO_COLOR)]

            for mask, color in ((self.yellow, YELLOW), (self.red, RED)):
                highlights += [(k, color) for k in np.flatnonzero(mask.T)]  # mask.T flattened is in chess square order

            for k, color in highlights:  # the whole square, made transparent by the blend below
                cv2.fillConvexPoly(overlay, outer[k], color)

            blended = cv2.addWeighted(overlay, ALPHA, display, 1 - ALPHA, 0)

            # The board's outline and the rings, drawn after the blend: opaque
            cv2.fillPoly(blended, [board_outer, board_inner], BOARD_COLOR, cv2.LINE_AA)
            for k, color in highlights:
                cv2.fillPoly(blended, [outer[k], inner[k]], color, cv2.LINE_AA)

            paper = paper_mask(frame)
            np.copyto(display, blended, where=paper[..., None])  # the fill and the band stay behind what is not paper

            if evaluation is not None:
                draw_evaluation_bar(display, H, self.player, *evaluation)

            if move is not None and pose is not None:
                draw_callout(display, pose, move, piece)  # last: it floats above the board and the pieces

        text = f"Raise the camera: {tilt_too_low:.0f} deg" if tilt_too_low is not None else self.message
        if text:
            draw_message(display, text)
        return display

    def run(self):
        index, name = CameraSelector.choose_camera()
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            sys.exit(f"Could not open {name}.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        threading.Thread(target=self.worker, daemon=True).start()

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            H = find_homography(frame)
            pose = None if H is None else pose_from_homography(H, (frame.shape[1], frame.shape[0]))
            boxes, tilt = (None, None) if pose is None else self.square_boxes(pose)
            camera_too_low = tilt is not None and tilt < MIN_TILT_DEG
            # No board in view counts as a hand over every square: all become unsure, nothing is decided.
            covered = np.ones((8, 8), dtype=bool) if boxes is None else self.covered_squares(frame, boxes)
            with self.lock:
                self.latest = (frame, boxes, covered, camera_too_low)
                self.touched |= covered

            cv2.imshow(name, self.draw(frame, H, pose, tilt if camera_too_low else None))
            key = chr(cv2.waitKey(1) & 0xFF)
            if key == "q":
                break
            if key in "rzwb":
                with self.lock:
                    self.keys.append(key)

        self.running = False
        self.hands.close()
        self.engine.quit()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    App().run()
