"""2D drawing of a position, for record_game.py. Pieces are letters: K Q R B N P."""
import chess, cv2, numpy as np

WINDOW = "Board"
SQUARE = 64                # pixels per square
TOP, BOTTOM = 36, 44       # title and text bands, pixels
LIGHT, DARK = (225, 232, 238), (150, 160, 170)   # BGR
FROM, TO = (120, 220, 255), (110, 210, 110)      # the squares of the move to play


def corner(square):
    """Top-left pixel of a square in the drawing, a1 at the bottom left."""
    return chess.square_file(square) * SQUARE, TOP + (7 - chess.square_rank(square)) * SQUARE


def render(board, move, title, text):
    """The position, with the squares of `move` (or None) highlighted, `title` above and `text` below."""
    image = np.full((TOP + 8 * SQUARE + BOTTOM, 8 * SQUARE, 3), 255, np.uint8)
    for square in chess.SQUARES:
        x, y = corner(square)
        color = DARK if (chess.square_file(square) + chess.square_rank(square)) % 2 == 0 else LIGHT
        if move is not None and square == move.from_square:
            color = FROM
        if move is not None and square == move.to_square:
            color = TO
        cv2.rectangle(image, (x, y), (x + SQUARE - 1, y + SQUARE - 1), color, -1)
        piece = board.piece_at(square)
        if piece:
            letter, font = piece.symbol().upper(), cv2.FONT_HERSHEY_DUPLEX
            (w, h), _ = cv2.getTextSize(letter, font, 1.4, 2)
            at = (x + (SQUARE - w) // 2, y + (SQUARE + h) // 2)
            ink, outline = ((255, 255, 255), (0, 0, 0)) if piece.color == chess.WHITE else ((0, 0, 0), (255, 255, 255))
            cv2.putText(image, letter, at, font, 1.4, outline, 6, cv2.LINE_AA)
            cv2.putText(image, letter, at, font, 1.4, ink, 2, cv2.LINE_AA)
    cv2.putText(image, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(image, text, (8, TOP + 8 * SQUARE + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def describe(board, move, index, total):
    """What to do next while recording: play move number index (0-based) of total."""
    return f"Move {index + 1}/{total}: play {board.san(move)}, then press space (b: back)"
