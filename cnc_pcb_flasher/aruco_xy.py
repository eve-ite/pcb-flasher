from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from grbl import GrblController
from vision import CameraDevice


EXPECTED_IDS = (1, 2)
ORIGIN_CORNER = {1: 1, 2: 2}
U_CORNER = {1: 2, 2: 3}
V_CORNER = {1: 0, 2: 1}
MARKER_SIZE_MM = 36.75


@dataclass(frozen=True)
class MarkerObservation:
    marker_id: int
    corners_px: tuple[tuple[float, float], ...]

    @property
    def center_px(self) -> tuple[float, float]:
        points = np.asarray(self.corners_px)
        center = points.mean(axis=0)
        return float(center[0]), float(center[1])


@dataclass(frozen=True)
class CameraMotionCalibration:
    pixel_to_head_mm: tuple[tuple[float, float], tuple[float, float]]
    x_test_mm: float
    y_test_mm: float
    return_error_mm: float
    marker_size_measured_mm: float


@dataclass(frozen=True)
class TrayCalibration:
    marker_id: int
    marker_center_xy_mm: tuple[float, float]
    origin_xy_mm: tuple[float, float]
    u_axis: tuple[float, float]
    v_axis: tuple[float, float]
    angle_deg: float
    marker_size_measured_mm: float
    centering_error_mm: float


def detect_markers(frame: np.ndarray) -> dict[int, MarkerObservation]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(gray)
    if ids is None:
        return {}
    result = {}
    for marker_id, marker_corners in zip(ids.flatten(), corners):
        marker_id = int(marker_id)
        points = marker_corners.reshape(4, 2)
        result[marker_id] = MarkerObservation(
            marker_id,
            tuple((float(x), float(y)) for x, y in points),
        )
    return result


def annotate_markers(frame: np.ndarray, observations: dict[int, MarkerObservation]) -> np.ndarray:
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    cv2.drawMarker(annotated, (width // 2, height // 2), (255, 180, 0), cv2.MARKER_CROSS, 28, 2)
    for marker_id, observation in observations.items():
        points = np.rint(np.asarray(observation.corners_px)).astype(np.int32)
        cv2.polylines(annotated, [points], True, (0, 220, 0), 2)
        for index, point in enumerate(points):
            color = (0, 0, 255) if index == ORIGIN_CORNER.get(marker_id) else (255, 0, 255)
            cv2.circle(annotated, tuple(point), 6, color, -1)
            cv2.putText(
                annotated,
                f"{marker_id}:{index}",
                tuple(point),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        center = tuple(np.rint(observation.center_px).astype(int))
        cv2.putText(annotated, f"ID {marker_id}", center, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
    return annotated


def average_observations(camera: CameraDevice, frame_count: int = 8) -> tuple[np.ndarray, dict[int, MarkerObservation]]:
    frames = []
    samples: dict[int, list[np.ndarray]] = {}
    for _ in range(frame_count):
        frame = camera.read()
        frames.append(frame)
        for marker_id, observation in detect_markers(frame).items():
            samples.setdefault(marker_id, []).append(np.asarray(observation.corners_px))
    observations = {}
    for marker_id, marker_samples in samples.items():
        if len(marker_samples) < max(3, frame_count // 2):
            continue
        mean = np.mean(marker_samples, axis=0)
        observations[marker_id] = MarkerObservation(
            marker_id,
            tuple((float(x), float(y)) for x, y in mean),
        )
    return frames[-1], observations


def _common_center_shift(
    before: dict[int, MarkerObservation],
    after: dict[int, MarkerObservation],
) -> np.ndarray:
    common = sorted(set(before) & set(after) & set(EXPECTED_IDS))
    if not common:
        raise RuntimeError("No expected ArUco marker remained visible across the calibration move")
    shifts = [np.asarray(after[i].center_px) - np.asarray(before[i].center_px) for i in common]
    return np.mean(shifts, axis=0)


def _mean_marker_size(observations: dict[int, MarkerObservation], pixel_to_head: np.ndarray) -> float:
    sizes = []
    for marker_id in set(observations) & set(EXPECTED_IDS):
        points = np.asarray(observations[marker_id].corners_px)
        for index in range(4):
            pixel_edge = points[(index + 1) % 4] - points[index]
            sizes.append(float(np.linalg.norm(-pixel_to_head @ pixel_edge)))
    return float(np.mean(sizes)) if sizes else float("nan")


def adaptive_matrix_for_marker(
    observation: MarkerObservation,
    base_pixel_to_head: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Scale a calibrated motion matrix for the marker's current camera Z."""
    points = np.asarray(observation.corners_px)
    apparent_sizes = []
    for index in range(4):
        pixel_edge = points[(index + 1) % 4] - points[index]
        apparent_sizes.append(float(np.linalg.norm(-base_pixel_to_head @ pixel_edge)))
    apparent_size_mm = float(np.mean(apparent_sizes))
    if apparent_size_mm <= 0:
        raise RuntimeError("Detected marker has an invalid apparent size")
    scale = MARKER_SIZE_MM / apparent_size_mm
    if not 0.25 <= scale <= 4.0:
        raise RuntimeError(
            f"Current camera scale differs too much from calibration (adaptive factor {scale:.3f})"
        )
    return base_pixel_to_head * scale, scale


def calibrate_camera_motion(
    camera: CameraDevice,
    cnc: GrblController,
    move_mm: float = 10.0,
    feed_mm_min: float = 500.0,
) -> CameraMotionCalibration:
    _, baseline = average_observations(camera)
    if not (set(baseline) & set(EXPECTED_IDS)):
        raise RuntimeError("Position the camera so marker ID 1 or 2 is fully visible")

    displacement = np.zeros(2)
    try:
        cnc.move_relative_xy(move_mm, 0.0, feed_mm_min)
        displacement[0] += move_mm
        _, after_x = average_observations(camera)
        x_pixel_shift = _common_center_shift(baseline, after_x)

        cnc.move_relative_xy(-move_mm, 0.0, feed_mm_min)
        displacement[0] -= move_mm
        _, returned_x = average_observations(camera)

        cnc.move_relative_xy(0.0, move_mm, feed_mm_min)
        displacement[1] += move_mm
        _, after_y = average_observations(camera)
        y_pixel_shift = _common_center_shift(returned_x, after_y)

        cnc.move_relative_xy(0.0, -move_mm, feed_mm_min)
        displacement[1] -= move_mm
        _, final = average_observations(camera)
    finally:
        if abs(displacement[0]) > 1e-9 or abs(displacement[1]) > 1e-9:
            cnc.move_relative_xy(-float(displacement[0]), -float(displacement[1]), feed_mm_min)

    jacobian = np.column_stack((x_pixel_shift / move_mm, y_pixel_shift / move_mm))
    if abs(float(np.linalg.det(jacobian))) < 1e-6:
        raise RuntimeError("Camera motion calibration matrix is singular")
    pixel_to_head = np.linalg.inv(jacobian)
    return_shift = _common_center_shift(baseline, final)
    return_error = float(np.linalg.norm(pixel_to_head @ return_shift))
    marker_size = _mean_marker_size(final, pixel_to_head)
    return CameraMotionCalibration(
        pixel_to_head_mm=tuple(tuple(float(value) for value in row) for row in pixel_to_head),
        x_test_mm=move_mm,
        y_test_mm=move_mm,
        return_error_mm=return_error,
        marker_size_measured_mm=marker_size,
    )


def calculate_trays(
    observations: dict[int, MarkerObservation],
    calibration: CameraMotionCalibration,
    head_xy_mm: tuple[float, float],
    frame_shape: tuple[int, ...],
    camera_offset_mm: tuple[float, float] = (0.0, 0.0),
) -> dict[int, TrayCalibration]:
    matrix = np.asarray(calibration.pixel_to_head_mm)
    image_center = np.asarray([frame_shape[1] / 2.0, frame_shape[0] / 2.0])
    head = np.asarray(head_xy_mm)
    camera_offset = np.asarray(camera_offset_mm)
    result = {}
    for marker_id in EXPECTED_IDS:
        if marker_id not in observations:
            continue
        points = np.asarray(observations[marker_id].corners_px)
        center_px = np.asarray(observations[marker_id].center_px)
        center_correction = matrix @ (image_center - center_px)
        marker_center = head + camera_offset + center_correction
        origin_px = points[ORIGIN_CORNER[marker_id]]
        u_vector = -matrix @ (points[U_CORNER[marker_id]] - origin_px)
        v_vector = -matrix @ (points[V_CORNER[marker_id]] - origin_px)
        u_size = float(np.linalg.norm(u_vector))
        v_size = float(np.linalg.norm(v_vector))
        u_axis = u_vector / u_size
        v_axis = v_vector / v_size
        result[marker_id] = TrayCalibration(
            marker_id=marker_id,
            marker_center_xy_mm=(float(marker_center[0]), float(marker_center[1])),
            origin_xy_mm=(float(marker_center[0]), float(marker_center[1])),
            u_axis=(float(u_axis[0]), float(u_axis[1])),
            v_axis=(float(v_axis[0]), float(v_axis[1])),
            angle_deg=math.degrees(math.atan2(float(u_axis[1]), float(u_axis[0]))),
            marker_size_measured_mm=(u_size + v_size) / 2.0,
            centering_error_mm=float(np.linalg.norm(center_correction)),
        )
    return result


def center_marker(
    camera: CameraDevice,
    cnc: GrblController,
    calibration: CameraMotionCalibration,
    marker_id: int,
    camera_offset_mm: tuple[float, float] = (0.0, 0.0),
    tolerance_mm: float = 0.08,
    maximum_step_mm: float | None = 10.0,
    maximum_total_mm: float | None = 35.0,
    maximum_iterations: int = 8,
    feed_mm_min: float = 500.0,
) -> TrayCalibration:
    base_matrix = np.asarray(calibration.pixel_to_head_mm)
    last_frame = None
    last_observation = None
    previous_center_px: np.ndarray | None = None
    expected_visual_shift_px: float | None = None
    total_commanded_mm = 0.0
    for iteration in range(1, maximum_iterations + 1):
        frame, observations = average_observations(camera, 8)
        if marker_id not in observations:
            raise RuntimeError(f"Marker ID {marker_id} left the camera view while centering")
        observation = observations[marker_id]
        center_px = np.asarray(observation.center_px, dtype=float)
        if (
            previous_center_px is not None
            and expected_visual_shift_px is not None
            and expected_visual_shift_px >= 4.0
        ):
            observed_visual_shift = float(np.linalg.norm(center_px - previous_center_px))
            minimum_response = max(2.0, expected_visual_shift_px * 0.08)
            if observed_visual_shift < minimum_response:
                raise RuntimeError(
                    f"Marker ID {marker_id} barely moved in the camera "
                    f"({observed_visual_shift:.1f}px after an expected "
                    f"{expected_visual_shift_px:.1f}px shift); centering stopped at a possible axis limit"
                )
        matrix, scale = adaptive_matrix_for_marker(observation, base_matrix)
        image_center = np.asarray([frame.shape[1] / 2.0, frame.shape[0] / 2.0])
        pixel_error = image_center - center_px
        correction = matrix @ pixel_error
        error = float(np.linalg.norm(correction))
        cnc.log(
            f"CENTER ID {marker_id}: iteration {iteration}, error {error:.4f} mm, "
            f"camera-Z scale {scale:.4f}"
        )
        last_frame, last_observation = frame, observation
        if error <= tolerance_mm:
            break
        uncapped_error = error
        if maximum_step_mm is not None and error > maximum_step_mm:
            correction *= maximum_step_mm / error
        step_mm = float(np.linalg.norm(correction))
        if (
            maximum_total_mm is not None
            and total_commanded_mm + step_mm > maximum_total_mm
        ):
            raise RuntimeError(
                f"Marker ID {marker_id} centering exceeded the {maximum_total_mm:.1f} mm "
                "total-travel safety cap"
            )
        expected_visual_shift_px = float(np.linalg.norm(pixel_error)) * (
            step_mm / uncapped_error if uncapped_error > 0 else 0.0
        )
        previous_center_px = center_px
        total_commanded_mm += step_mm
        cnc.move_relative_xy(float(correction[0]), float(correction[1]), feed_mm_min)
    else:
        raise RuntimeError(f"Marker ID {marker_id} did not center within {maximum_iterations} iterations")

    assert last_frame is not None and last_observation is not None
    final_matrix, _ = adaptive_matrix_for_marker(last_observation, base_matrix)
    adjusted_calibration = CameraMotionCalibration(
        pixel_to_head_mm=tuple(tuple(float(value) for value in row) for row in final_matrix),
        x_test_mm=calibration.x_test_mm,
        y_test_mm=calibration.y_test_mm,
        return_error_mm=calibration.return_error_mm,
        marker_size_measured_mm=MARKER_SIZE_MM,
    )
    status = cnc.query_status()
    position = status.get("MPos")
    if not isinstance(position, tuple):
        raise RuntimeError("GRBL did not report MPos while recording marker center")
    return calculate_trays(
        {marker_id: last_observation},
        adjusted_calibration,
        (position[0], position[1]),
        last_frame.shape,
        camera_offset_mm,
    )[marker_id]


def center_both_markers(
    camera: CameraDevice,
    cnc: GrblController,
    calibration: CameraMotionCalibration,
    camera_offset_mm: tuple[float, float] = (0.0, 0.0),
) -> dict[int, TrayCalibration]:
    _, initial = average_observations(camera, 10)
    if not {1, 2}.issubset(initial):
        raise RuntimeError("Both marker IDs 1 and 2 must be visible at the starting midpoint")
    status = cnc.query_status()
    start = status.get("MPos")
    if not isinstance(start, tuple):
        raise RuntimeError("GRBL did not report the midpoint MPos")
    start_xy = np.asarray(start[:2], dtype=np.float64)
    trays = {}
    try:
        for marker_id in EXPECTED_IDS:
            current = cnc.query_status().get("MPos")
            if not isinstance(current, tuple):
                raise RuntimeError("GRBL did not report MPos")
            return_delta = start_xy - np.asarray(current[:2])
            if float(np.linalg.norm(return_delta)) > 0.02:
                cnc.move_relative_xy(float(return_delta[0]), float(return_delta[1]), 500.0)
            trays[marker_id] = center_marker(camera, cnc, calibration, marker_id, camera_offset_mm)
    finally:
        current = cnc.query_status().get("MPos")
        if isinstance(current, tuple):
            return_delta = start_xy - np.asarray(current[:2])
            if float(np.linalg.norm(return_delta)) > 0.02:
                cnc.move_relative_xy(float(return_delta[0]), float(return_delta[1]), 500.0)
    return trays


def save_xy_calibration(
    path: Path,
    motion: CameraMotionCalibration,
    trays: dict[int, TrayCalibration],
) -> None:
    import json

    payload = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "session_only_tray_coordinates": True,
        "marker_dictionary": "DICT_6X6_50",
        "marker_size_mm": MARKER_SIZE_MM,
        "tray_coordinate_origin": "aruco_marker_center",
        "motion": asdict(motion),
        "trays": {str(marker_id): asdict(tray) for marker_id, tray in trays.items()},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_motion_calibration(path: Path) -> CameraMotionCalibration | None:
    import json

    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    motion = payload.get("motion")
    if not isinstance(motion, dict):
        return None
    matrix = motion.get("pixel_to_head_mm")
    if not isinstance(matrix, list) or len(matrix) != 2:
        return None
    return CameraMotionCalibration(
        pixel_to_head_mm=tuple(tuple(float(value) for value in row) for row in matrix),
        x_test_mm=float(motion.get("x_test_mm", 10.0)),
        y_test_mm=float(motion.get("y_test_mm", 10.0)),
        return_error_mm=float(motion.get("return_error_mm", 0.0)),
        marker_size_measured_mm=float(motion.get("marker_size_measured_mm", MARKER_SIZE_MM)),
    )
