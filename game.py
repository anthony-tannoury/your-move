import chess
import numpy as np


EMPTY, WHITE, BLACK = 0, 1, 2


def class_groups(classes):
    """Group of each CNN class, to add up their probabilities."""
    return np.array([EMPTY if c == "empty" else WHITE if c.startswith("white") else BLACK for c in classes])


def board_to_groups(board):
    """chess.Board -> (8, 8) EMPTY / WHITE / BLACK, board[file, rank]."""
    def group(square):
        piece = board.piece_at(square)
        if piece is None:
            return EMPTY
        return WHITE if piece.color == chess.WHITE else BLACK
    return np.array([[group(chess.square(file, rank)) for rank in range(8)] for file in range(8)], dtype=np.int8)


def class_name(piece):
    """chess.Piece -> the CNN's class name ("white_knight"); None (no piece) -> "empty"."""
    if piece is None:
        return "empty"
    color = "white" if piece.color == chess.WHITE else "black"
    return f"{color}_{chess.piece_name(piece.piece_type)}"


def class_to_piece(index, classes):
    """Class index -> chess.Piece, or None for "empty"."""
    name = classes[index]
    if name == "empty":
        return None
    color, kind = name.split("_")
    return chess.Piece(chess.PIECE_NAMES.index(kind), color == "white")


def board_to_classes(board, classes):
    """chess.Board -> (8, 8) class indices, board[file, rank] like the sure board."""
    def seen(square):
        piece = board.piece_at(square)
        return classes.index(class_name(piece))
    return np.array([[seen(chess.square(file, rank)) for rank in range(8)] for file in range(8)], dtype=np.int8)


def board_from_sure(sure_board, classes):
    """Fully sure board -> chess.Board with those pieces (turn and castling are set later)."""
    assert (sure_board >= 0).all(), "every square must be sure"
    board = chess.Board(None)  # empty board
    for file in range(8):
        for rank in range(8):
            board.set_piece_at(chess.square(file, rank), class_to_piece(sure_board[file, rank], classes))
    return board


def ask_color(question):
    while True:
        answer = input(question).strip().lower()
        if answer == 'w':
            return chess.WHITE
        elif answer == 'b':
            return chess.BLACK


def ask_promotion():
    pieces = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
    while True:
        answer = input("Promotion: which piece (q/r/b/n)? ").strip().lower()
        if answer in pieces:
            return pieces[answer]


def find_move(board, evidence):
    """evidence: (8, 8) groups read since each square was last covered (-1: not read since).
    Keeps the hypotheses ("nothing moved", or a legal move) that agree with every read square. Returns
    ("move", moves):      a move whose changed squares are all read (4 moves = the 4 promotion pieces)
    ("waiting", squares): squares still to read to decide (yellow); none = nothing moved
    ("error", squares):   nothing agrees; read squares that differ from the position (red)"""
    known = evidence >= 0
    now = board_to_groups(board)
    consistent = []
    for move in [None, *board.legal_moves]:  # None: nothing moved
        if move is None:
            after = now
        else:
            board.push(move)
            after = board_to_groups(board)
            board.pop()
        if (evidence[known] == after[known]).all():
            consistent.append((move, after))

    if not consistent:
        return "error", known & (evidence != now)
    proven = [move for move, after in consistent if move is not None and known[after != now].all()]
    if proven:
        return "move", proven
    waiting = np.zeros((8, 8), dtype=bool)
    for move, after in consistent:
        waiting |= ~known & (after != now)
    return "waiting", waiting

