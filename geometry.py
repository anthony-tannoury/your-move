import cv2
import numpy as np

from board_generator import ARUCO_DICTIONARY, SQUARE_CM, get_marker_corners

ARUCO = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY), cv2.aruco.DetectorParameters())
BOTTOM_LEFT_CM = np.stack([np.arange(64) % 8, np.arange(64) // 8], axis=1) * SQUARE_CM  # square k = chess square k


def find_homography(frame):
    """Board cm -> pixels, from the board's markers (ids 0 to 7), or None."""
    corners, ids, _ = ARUCO.detectMarkers(frame)
    if ids is None:
        return None
    keep = ids.ravel() < 8
    if not keep.any():
        return None
    image_points = np.asarray(corners, dtype=np.float32)[keep].reshape(-1, 2)
    H, _ = cv2.findHomography(get_marker_corners(ids.ravel()[keep])[:, :2], image_points, cv2.RANSAC)
    return H


def pose_from_homography(H: cv2.typing.MatLike, image_size: tuple[int, int]):
    """H maps board (x, y, 1) in cm to image pixels."""
    w, h = image_size
    cx, cy = w / 2, h / 2
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    (a1, a2, _), (b1, b2, _), (c1, c2, _) = T @ H
    A = np.array([a1 * a2 + b1 * b2, a1**2 + b1**2 - a2**2 - b2**2])
    C = np.array([c1 * c2, c1**2 - c2**2])

    if (A @ C >= 0):
        return None
    
    f = np.sqrt(-(A @ A) / (A @ C))          # least squares for 1/f^2
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])

    M = np.linalg.inv(K) @ H                  # = scale * [r1 r2 t]
    scale = (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1])) / 2
    if M[2, 2] < 0:                           # board in front of the camera
        scale = -scale
    r1, r2, t = (M / scale).T
    return K, np.column_stack([r1, r2, np.cross(r1, r2)]), t


def camera_tilt_deg(R, tvec_cm):
    """Angle between the board plane and the line from the board's centre to the camera:
    90 straight above, 0 on the board plane."""
    camera = -R.T @ np.asarray(tvec_cm, dtype=float).reshape(3)   # camera position, board cm
    offset = camera - [4 * SQUARE_CM, 4 * SQUARE_CM, 0]           # from the board's centre
    return np.degrees(np.arctan2(offset[2], np.hypot(offset[0], offset[1])))


def board_to_camera(board_points_cm: np.ndarray, tvec_cm: cv2.typing.MatLike, **kwargs: cv2.typing.MatLike) -> np.ndarray:
    R = kwargs["R"] if "R" in kwargs else cv2.Rodrigues(kwargs["rvec"])[0]
    t = np.asarray(tvec_cm, dtype=float).reshape(3)
    return board_points_cm @ R.T + t


def area_bounding_box(R: np.ndarray, tvec_cm: cv2.typing.MatLike, bottom_left_cm: np.ndarray, top_right_cm: np.ndarray, max_piece_height_cm: float) -> np.ndarray:
    # bottom_left_cm/top_right_cm: (..., 2) real-world board coordinates in cm from a1's bottom-left corner.
    # Corner order: ground TL, TR, BR, BL, then the same four raised corners.
    corners = np.array([
        [0, 1, 0], [1, 1, 0], [1, 0, 0], [0, 0, 0],
        [0, 1, 1], [1, 1, 1], [1, 0, 1], [0, 0, 1],
    ])
    points = np.empty(bottom_left_cm.shape[:-1] + (8, 3))
    points[..., :2] = bottom_left_cm[..., None, :] + (top_right_cm - bottom_left_cm)[..., None, :] * corners[:, :2]
    points[..., 2] = max_piece_height_cm * corners[:, 2]
    return board_to_camera(points, R=R, tvec_cm=tvec_cm)


def board_bounding_box(R: np.ndarray, tvec_cm: cv2.typing.MatLike, max_piece_height_cm: float) -> np.ndarray:
    side = 8 * SQUARE_CM
    return area_bounding_box(R, tvec_cm, np.array([0, 0]), np.array([side, side]), max_piece_height_cm)


def square_box_pixels(pose, height_cm: float) -> np.ndarray:
    """(64, 8, 2) pixels of each square's box: the square and height_cm above it. pose: pose_from_homography's output."""
    K, R, t = pose
    return camera_to_image(K, area_bounding_box(R, t, BOTTOM_LEFT_CM, BOTTOM_LEFT_CM + SQUARE_CM, height_cm))


def camera_to_image(K: cv2.typing.MatLike, camera_points_cm: np.ndarray) -> np.ndarray:
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    return (camera_points_cm[..., :2] / camera_points_cm[..., 2:]) * [fx, fy] + [cx, cy]


def board_surface_to_image(H: cv2.typing.MatLike, points_cm: np.ndarray) -> np.ndarray:
    """(..., 2) points on the board surface, in cm from a1's corner -> (..., 2) pixels.
    Uses only the homography, so it is exact at height 0 and wrong for anything above the board."""
    points_cm = np.asarray(points_cm, dtype=float)
    q = np.concatenate([points_cm, np.ones(points_cm.shape[:-1] + (1,))], axis=-1) @ H.T
    return q[..., :2] / q[..., 2:]


def board_3D_to_image(K: cv2.typing.MatLike, R: np.ndarray, tvec_cm: cv2.typing.MatLike, points_cm: np.ndarray) -> np.ndarray:
    """(..., 3) board points (x, y, height) in cm, a1's corner at (0, 0, 0) -> (..., 2) pixels.
    Works above the board too. K, R, tvec_cm are the outputs of pose_from_homography."""
    return camera_to_image(K, board_to_camera(np.asarray(points_cm, dtype=float), R=R, tvec_cm=tvec_cm))
