from __future__ import annotations

import threading
import sys
from dataclasses import dataclass

import cv2
import numpy as np

from config import CameraConfig, FiducialConfig, Point


@dataclass(frozen=True)
class FiducialDetection:
    center_px: Point
    area_px: float
    aspect_ratio: float
    angle_deg: float
    confidence: float
    box_points: tuple[Point, Point, Point, Point]


def detect_fiducial(
    frame: np.ndarray,
    settings: FiducialConfig,
) -> FiducialDetection | None:
    if frame is None or frame.size == 0:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    threshold_type = cv2.THRESH_BINARY_INV if settings.threshold_invert else cv2.THRESH_BINARY
    _, thresholded = cv2.threshold(gray, 0, 255, threshold_type | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_center = np.asarray([frame.shape[1] / 2.0, frame.shape[0] / 2.0])
    diagonal = float(np.hypot(frame.shape[1], frame.shape[0]))
    candidates: list[tuple[float, FiducialDetection]] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < settings.min_area_px or area > settings.max_area_px:
            continue
        (center_x, center_y), (width, height), angle = cv2.minAreaRect(contour)
        short_side = min(width, height)
        long_side = max(width, height)
        if short_side <= 0:
            continue
        aspect = float(long_side / short_side)
        aspect_error = abs(aspect - settings.aspect_ratio) / settings.aspect_ratio
        if aspect_error > settings.aspect_tolerance:
            continue
        box_area = float(width * height)
        rectangularity = min(1.0, area / box_area) if box_area > 0 else 0.0
        center_distance = float(np.linalg.norm(np.asarray([center_x, center_y]) - image_center))
        center_score = max(0.0, 1.0 - center_distance / (diagonal / 2.0))
        aspect_score = max(0.0, 1.0 - aspect_error / settings.aspect_tolerance)
        confidence = 0.45 * center_score + 0.35 * aspect_score + 0.20 * rectangularity
        box = cv2.boxPoints(((center_x, center_y), (width, height), angle))
        detection = FiducialDetection(
            center_px=(float(center_x), float(center_y)),
            area_px=area,
            aspect_ratio=aspect,
            angle_deg=float(angle),
            confidence=float(confidence),
            box_points=tuple((float(point[0]), float(point[1])) for point in box),
        )
        candidates.append((center_distance, detection))

    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def annotate_detection(frame: np.ndarray, detection: FiducialDetection | None) -> np.ndarray:
    annotated = frame.copy()
    if detection is None:
        cv2.putText(
            annotated,
            "NO FIDUCIAL",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        return annotated
    points = np.asarray(detection.box_points, dtype=np.int32)
    cv2.polylines(annotated, [points], True, (0, 220, 0), 2)
    center = (round(detection.center_px[0]), round(detection.center_px[1]))
    cv2.drawMarker(annotated, center, (0, 220, 0), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(
        annotated,
        f"confidence {detection.confidence:.2f}",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 220, 0),
        2,
        cv2.LINE_AA,
    )
    return annotated


def pixel_to_machine(
    center_px: Point,
    frame_shape: tuple[int, ...],
    commanded_head_xy_mm: Point,
    camera: CameraConfig,
) -> Point:
    pixel_delta = np.asarray(
        [center_px[0] - frame_shape[1] / 2.0, center_px[1] - frame_shape[0] / 2.0],
        dtype=np.float64,
    )
    matrix = np.asarray(camera.pixel_to_machine_mm, dtype=np.float64)
    machine_delta = matrix @ pixel_delta
    return (
        commanded_head_xy_mm[0] + camera.camera_offset_mm[0] + float(machine_delta[0]),
        commanded_head_xy_mm[1] + camera.camera_offset_mm[1] + float(machine_delta[1]),
    )


class CameraDevice:
    def __init__(self, settings: CameraConfig) -> None:
        self.settings = settings
        self.capture_device: cv2.VideoCapture | None = None
        self.lock = threading.Lock()

    @property
    def connected(self) -> bool:
        return self.capture_device is not None and self.capture_device.isOpened()

    def connect(self) -> None:
        self.disconnect()
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_DSHOW
        capture = cv2.VideoCapture(self.settings.index, backend)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open camera index {self.settings.index}")
        self.capture_device = capture

    def read(self, settle: bool = False) -> np.ndarray:
        with self.lock:
            if not self.connected or self.capture_device is None:
                raise RuntimeError("Camera is not connected")
            frame: np.ndarray | None = None
            count = self.settings.settle_frames if settle else 1
            for _ in range(max(1, count)):
                ok, candidate = self.capture_device.read()
                if not ok:
                    raise RuntimeError("Camera frame capture failed")
                frame = candidate
            assert frame is not None
            return frame

    def disconnect(self) -> None:
        with self.lock:
            if self.capture_device is not None:
                self.capture_device.release()
                self.capture_device = None
