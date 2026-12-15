"""Generate colored and grayscale 8-marker chessboards on two A4 pages.

Run with ``python board_generator.py`` (writes the PDFs in the current folder) and print at actual size.
"""

import cv2
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

# Physical dimensions, in centimetres.
PAGE_W_CM = 29.7  # A4 landscape width.
PAGE_H_CM = 21.0  # A4 landscape height.
SQUARE_CM = 2.6
MARKER_CM = 1.5
GAP_CM = 0.3  # Space between the grid and each marker or coordinate label.
JOIN_MARGIN_CM = 1.0  # Blank paper beyond the join for printers' edge margins.

# Appearance and output filenames (written to the current working directory).
LIGHT = "#BFD7EA"
DARK = "#5B8DB8"
INK = "#282828"
MARKER_INK = "black"
LABEL_SIZE_PT = 8
EDGE_WIDTH_PT = 0.2
PALETTES = {
    "board_8_colored.pdf": (LIGHT, DARK),
    "board_8_bnw.pdf": ("#FFFFFF", "#808080"),
}

# ArUco settings and marker IDs on each printed half.
ARUCO_DICTIONARY = cv2.aruco.DICT_4X4_50
MARKER_CELLS = 6  # Four payload cells plus a one-cell black border on each side.
TOP_PAGE_IDS = (3, 2, 6, 7)
BOTTOM_PAGE_IDS = (0, 1, 4, 5)

# Derived marker positions in board units: one square is 1 unit, a1 is (0, 0),
# and h8 is (8, 8). Each position is the marker's bottom-left corner.
MARKER_SIDE_SQUARES = MARKER_CM / SQUARE_CM
MARKER_GAP_SQUARES = GAP_CM / SQUARE_CM
MARKER_OUTER_SQUARES = (GAP_CM + MARKER_CM) / SQUARE_CM
MARKER_ORIGINS = {
    0: (-MARKER_OUTER_SQUARES, -MARKER_OUTER_SQUARES),
    1: (8 + MARKER_GAP_SQUARES, -MARKER_OUTER_SQUARES),
    2: (8 + MARKER_GAP_SQUARES, 8 + MARKER_GAP_SQUARES),
    3: (-MARKER_OUTER_SQUARES, 8 + MARKER_GAP_SQUARES),
    4: (4 - MARKER_SIDE_SQUARES / 2, -MARKER_GAP_SQUARES - MARKER_SIDE_SQUARES),
    5: (8 + MARKER_GAP_SQUARES, 3 - MARKER_SIDE_SQUARES / 2),
    6: (4 - MARKER_SIDE_SQUARES / 2, 8 + MARKER_GAP_SQUARES),
    7: (-MARKER_GAP_SQUARES - MARKER_SIDE_SQUARES, 5 - MARKER_SIDE_SQUARES / 2),
}
# Side markers 5 and 7 sit one square away from the rank 4/5 page join.

# Derived page geometry, in centimetres.
GRID_LEFT_CM = (PAGE_W_CM - 8 * SQUARE_CM) / 2
GRID_RIGHT_CM = GRID_LEFT_CM + 8 * SQUARE_CM
RANK8_Y_CM = PAGE_H_CM - JOIN_MARGIN_CM - 4 * SQUARE_CM
RANK4_Y_CM = JOIN_MARGIN_CM


def marker_corners(marker_id: int) -> np.ndarray:
    """Return board coordinates in ArUco order: TL, TR, BR, BL (IDs 0-7)."""
    if marker_id not in MARKER_ORIGINS:
        raise ValueError("marker_id must be between 0 and 7")
    u0, v0 = MARKER_ORIGINS[marker_id]
    u1, v1 = u0 + MARKER_SIDE_SQUARES, v0 + MARKER_SIDE_SQUARES
    return np.array([[u0, v1], [u1, v1], [u1, v0], [u0, v0]])


def get_marker_corners(marker_ids: np.ndarray | None = None) -> np.ndarray:
        ids = sorted(MARKER_ORIGINS) if marker_ids is None else np.asarray(marker_ids).reshape(-1)
        object_points = np.zeros((4 * len(ids), 3), dtype=np.float32)
        for row, marker_id in enumerate(ids):
            object_points[4 * row:4 * row + 4, :2] = marker_corners(marker_id) * SQUARE_CM
        return object_points


def to_page_cm(u: float, v: float, top_page: bool) -> tuple[float, float]:
    y = RANK8_Y_CM + (8 - v) * SQUARE_CM if top_page else RANK4_Y_CM + (4 - v) * SQUARE_CM
    return GRID_LEFT_CM + u * SQUARE_CM, y


def make_page(top_page: bool, light: str = LIGHT, dark: str = DARK) -> Figure:
    figure = Figure(figsize=(PAGE_W_CM / 2.54, PAGE_H_CM / 2.54))
    ax = figure.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W_CM)
    ax.set_ylim(PAGE_H_CM, 0)
    ax.axis("off")
    ax.autoscale(False)

    def box(x_cm: float, y_cm: float, width_cm: float, height_cm: float, color: str) -> None:
        ax.add_patch(Rectangle((x_cm, y_cm), width_cm, height_cm, facecolor=color, edgecolor=color, linewidth=EDGE_WIDTH_PT))

    def text(x_cm: float, y_cm: float, string: str, **options) -> None:
        ax.text(x_cm, y_cm, string, fontsize=LABEL_SIZE_PT, color=INK, **options)

    ranks = range(4, 8) if top_page else range(0, 4)
    for rank in ranks:
        for file in range(8):
            x, y = to_page_cm(file, rank + 1, top_page)
            box(x, y, SQUARE_CM, SQUARE_CM, dark if (file + rank) % 2 == 0 else light)
        y = to_page_cm(0, rank + 0.5, top_page)[1]
        text(GRID_LEFT_CM - GAP_CM, y, str(rank + 1), ha="center", va="center")
        text(GRID_RIGHT_CM + GAP_CM, y, str(rank + 1), ha="center", va="center")

    aruco = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY)
    cell = MARKER_CM / MARKER_CELLS
    for marker_id in TOP_PAGE_IDS if top_page else BOTTOM_PAGE_IDS:
        x, y = to_page_cm(*marker_corners(marker_id)[0], top_page)
        bits = cv2.aruco.generateImageMarker(aruco, marker_id, MARKER_CELLS)
        for row, col in np.argwhere(bits == 0):
            box(x + col * cell, y + row * cell, cell, cell, MARKER_INK)

    edge_y = RANK8_Y_CM - GAP_CM if top_page else RANK4_Y_CM + 4 * SQUARE_CM + GAP_CM
    for file in range(8):
        text(to_page_cm(file + 0.5, 0, top_page)[0], edge_y, "abcdefgh"[file], ha="center", va="center")
    return figure


if __name__ == "__main__":
    for output, (light, dark) in PALETTES.items():
        with PdfPages(output) as pdf:
            pdf.savefig(make_page(True, light, dark))
            pdf.savefig(make_page(False, light, dark))
        print(f"Wrote {output}: 2 A4 pages, 8 markers, squares of {SQUARE_CM} cm.")
