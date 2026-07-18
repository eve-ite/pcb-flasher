from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

import cv2
import numpy as np


@dataclass(frozen=True)
class WhiteRectangle:
    center_px: tuple[float, float]
    bbox_xywh: tuple[int, int, int, int]
    white_area_px: int
    aspect_ratio: float
    fill_ratio: float
    appearance_score: float
    detection_source: str = "white"


@dataclass(frozen=True)
class WhiteRectangleGrid:
    rectangles: tuple[WhiteRectangle, ...]
    row_pitch_px: float
    line_dx_per_y: float
    rms_residual_px: float


def detect_large_white_rectangles(frame: np.ndarray) -> tuple[WhiteRectangle, ...]:
    """Find wide white housings while rejecting the smaller, squarer PCB features."""
    if frame is None or frame.size == 0:
        return ()
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # The housings remain low-saturation even under the warm illumination. A low
    # value floor tolerates the camera's deliberately conservative exposure.
    mask = cv2.inRange(hsv, (0, 0, 105), (179, 25, 255))
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(mask)

    result: list[WhiteRectangle] = []
    for index in range(1, component_count):
        x, y, box_width, box_height, area = (int(value) for value in stats[index])
        if not (0.045 * width <= box_width <= 0.11 * width):
            continue
        if not (0.035 * height <= box_height <= 0.08 * height):
            continue
        if x <= 1 or y <= 1 or x + box_width >= width - 1 or y + box_height >= height - 1:
            continue
        aspect = box_width / box_height if box_height else 0.0
        if not 1.15 <= aspect <= 2.25:
            continue
        fill = area / float(box_width * box_height)
        if not 0.08 <= fill <= 0.95:
            continue

        # Score only ranks candidates; the grid fit below is the acceptance gate.
        aspect_score = max(0.0, 1.0 - abs(aspect - 1.55) / 0.8)
        fill_score = max(0.0, 1.0 - abs(fill - 0.22) / 0.35)
        appearance_score = 0.65 * aspect_score + 0.35 * fill_score
        result.append(
            WhiteRectangle(
                center_px=(x + box_width / 2.0, y + box_height / 2.0),
                bbox_xywh=(x, y, box_width, box_height),
                white_area_px=area,
                aspect_ratio=aspect,
                fill_ratio=fill,
                appearance_score=appearance_score,
            )
        )
    return tuple(result)


def detect_red_centered_white_rectangles(frame: np.ndarray) -> tuple[WhiteRectangle, ...]:
    """Find the stable red/dark insert at the center of each large white housing.

    The white housing itself is easily split into several components by glare.  Its
    narrow red insert is much more stable, so this detector uses that insert as the
    center and verifies that a housing-sized bright region surrounds it.
    """
    if frame is None or frame.size == 0:
        return ()
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red_high = cv2.inRange(hsv, (155, 45, 30), (179, 255, 190))
    red_low = cv2.inRange(hsv, (0, 45, 30), (10, 255, 190))
    mask = cv2.bitwise_or(red_high, red_low)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    component_count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)

    estimated_width = max(16, round(0.055 * width))
    estimated_height = max(12, round(0.055 * height))
    minimum_area = max(16, round(0.000009 * width * height))
    maximum_area = max(180, round(0.0007 * width * height))
    result: list[WhiteRectangle] = []
    for index in range(1, component_count):
        x, y, box_width, box_height, area = (int(value) for value in stats[index])
        if not (0.0025 * width <= box_width <= 0.025 * width):
            continue
        if not (0.010 * height <= box_height <= 0.060 * height):
            continue
        if not minimum_area <= area <= maximum_area:
            continue
        insert_aspect = box_height / box_width if box_width else 0.0
        # The sensor insert is a vertical bar. Circular pogo pads can have a
        # similar hue, but their component aspect remains close to 1:1.
        if not 1.2 <= insert_aspect <= 4.5:
            continue

        center_x, center_y = (float(value) for value in centroids[index])
        housing_x = round(center_x - estimated_width / 2.0)
        housing_y = round(center_y - estimated_height / 2.0)
        x0 = max(0, housing_x)
        y0 = max(0, housing_y)
        x1 = min(width, housing_x + estimated_width)
        y1 = min(height, housing_y + estimated_height)
        if x1 - x0 < estimated_width * 0.8 or y1 - y0 < estimated_height * 0.8:
            continue
        housing_hsv = hsv[y0:y1, x0:x1]
        bright_pixels = (housing_hsv[:, :, 1] <= 110) & (housing_hsv[:, :, 2] >= 110)
        bright_ratio = float(np.mean(bright_pixels))
        mean_value = float(np.mean(housing_hsv[:, :, 2]))
        if bright_ratio < 0.20 or mean_value < 105.0:
            continue

        aspect_score = max(0.0, 1.0 - abs(insert_aspect - 2.0) / 2.0)
        surround_score = min(1.0, bright_ratio / 0.55)
        appearance_score = 0.35 * aspect_score + 0.65 * surround_score
        result.append(
            WhiteRectangle(
                center_px=(center_x, center_y),
                bbox_xywh=(housing_x, housing_y, estimated_width, estimated_height),
                white_area_px=int(np.count_nonzero(bright_pixels)),
                aspect_ratio=estimated_width / estimated_height,
                fill_ratio=bright_ratio,
                appearance_score=appearance_score,
                detection_source="red center",
            )
        )
    return tuple(result)


def detect_exposure_shifted_white_rectangles(frame: np.ndarray) -> tuple[WhiteRectangle, ...]:
    """Find sensors using only housing/insert geometry and relative contrast."""
    if frame is None or frame.size == 0:
        return ()
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blackhat = cv2.morphologyEx(
        gray,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)),
    )
    mask = (blackhat >= 25).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    component_count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    estimated_width = max(16, round(0.055 * width))
    estimated_height = max(12, round(0.055 * height))
    result: list[WhiteRectangle] = []
    for index in range(1, component_count):
        _, _, insert_width, insert_height, area = (int(value) for value in stats[index])
        if not 0.005 * width <= insert_width <= 0.014 * width:
            continue
        if not 0.016 * height <= insert_height <= 0.042 * height:
            continue
        if area < max(60, round(0.00005 * width * height)):
            continue
        if insert_width <= 0 or not 1.35 <= insert_height / insert_width <= 3.5:
            continue
        center_x, center_y = (float(value) for value in centroids[index])
        housing_x = round(center_x - estimated_width / 2.0)
        housing_y = round(center_y - estimated_height / 2.0)
        if (
            housing_x <= 1
            or housing_y <= 1
            or housing_x + estimated_width >= width - 1
            or housing_y + estimated_height >= height - 1
        ):
            continue
        x0, y0 = max(0, housing_x), max(0, housing_y)
        x1 = min(width, housing_x + estimated_width)
        y1 = min(height, housing_y + estimated_height)
        if x1 - x0 < 0.8 * estimated_width or y1 - y0 < 0.8 * estimated_height:
            continue
        housing_gray = gray[y0:y1, x0:x1]
        relative_x = int(round(center_x)) - x0
        relative_y = int(round(center_y)) - y0
        insert_half_width = max(2, insert_width // 2 + 1)
        insert_half_height = max(3, insert_height // 2 + 1)
        insert_region = housing_gray[
            max(0, relative_y - insert_half_height):min(housing_gray.shape[0], relative_y + insert_half_height + 1),
            max(0, relative_x - insert_half_width):min(housing_gray.shape[1], relative_x + insert_half_width + 1),
        ]
        side_width = max(1, round(0.32 * housing_gray.shape[1]))
        side_pixels = np.concatenate(
            (housing_gray[:, :side_width].ravel(), housing_gray[:, -side_width:].ravel())
        )
        insert_level = float(np.median(insert_region))
        contrast = float(np.median(side_pixels) - insert_level)
        brighter_ratio = float(np.mean(side_pixels > insert_level + 20.0))
        if contrast < 22.0 or brighter_ratio < 0.55:
            continue
        result.append(
            WhiteRectangle(
                center_px=(center_x, center_y),
                bbox_xywh=(housing_x, housing_y, estimated_width, estimated_height),
                white_area_px=int(np.count_nonzero(side_pixels > insert_level + 20.0)),
                aspect_ratio=estimated_width / estimated_height,
                fill_ratio=brighter_ratio,
                appearance_score=min(1.0, contrast / 60.0),
                detection_source="geometry center",
            )
        )
    return tuple(result)


def white_rectangle_has_center_insert(
    frame: np.ndarray,
    rectangle: WhiteRectangle,
) -> bool:
    """Verify the sensor housing's narrow vertical insert.

    Pogo-pad groups and other bright PCB features can have roughly the same
    outer brightness as the sensor housing, but they do not contain one narrow,
    elongated dark insert near the housing center.  Work in ratios of the
    candidate bounding box so this remains valid at modestly different camera
    heights and reject unrelated dark components near the housing edges.
    """
    if frame is None or frame.size == 0:
        return False
    frame_height, frame_width = frame.shape[:2]
    x, y, box_width, box_height = rectangle.bbox_xywh
    if box_width <= 0 or box_height <= 0:
        return False

    center_x = x + box_width / 2.0
    center_y = y + box_height / 2.0
    x0 = max(0, round(center_x - 0.22 * box_width))
    x1 = min(frame_width, round(center_x + 0.22 * box_width))
    y0 = max(0, round(center_y - 0.48 * box_height))
    y1 = min(frame_height, round(center_y + 0.48 * box_height))
    if x1 <= x0 or y1 <= y0:
        return False

    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    # Segment relative to this housing's own brightness. This preserves the
    # insert when the entire image turns warmer, greener, darker, or brighter.
    local_level = float(np.median(gray))
    dark = (gray < local_level - 25.0).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    component_count, _, stats, centroids = cv2.connectedComponentsWithStats(dark)
    for index in range(1, component_count):
        _, _, insert_width, insert_height, area = (
            int(value) for value in stats[index]
        )
        if area < 25:
            continue
        if not 0.04 * box_width <= insert_width <= 0.22 * box_width:
            continue
        if not 0.25 * box_height <= insert_height <= 0.95 * box_height:
            continue
        if insert_width <= 0 or not 1.5 <= insert_height / insert_width <= 5.0:
            continue
        insert_x = x0 + float(centroids[index][0])
        insert_y = y0 + float(centroids[index][1])
        if abs(insert_x - center_x) > 0.14 * box_width:
            continue
        if abs(insert_y - center_y) > 0.18 * box_height:
            continue
        return True
    return False


def detect_exposure_tolerant_sensor_near(
    frame: np.ndarray,
    expected_px: tuple[float, float] | np.ndarray,
    radius_px: float = 75.0,
) -> WhiteRectangle | None:
    """Recover a locally expected sensor using relative contrast and geometry."""
    if frame is None or frame.size == 0:
        return None
    height, width = frame.shape[:2]
    expected = np.asarray(expected_px, dtype=float)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x0 = max(0, int(np.floor(expected[0] - radius_px)))
    x1 = min(width, int(np.ceil(expected[0] + radius_px + 1)))
    y0 = max(0, int(np.floor(expected[1] - radius_px)))
    y1 = min(height, int(np.ceil(expected[1] + radius_px + 1)))
    if x1 <= x0 or y1 <= y0:
        return None

    local_gray = gray[y0:y1, x0:x1]
    blackhat = cv2.morphologyEx(
        local_gray,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)),
    )
    mask = (blackhat >= 18).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    component_count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    estimated_width = max(16, round(0.055 * width))
    estimated_height = max(12, round(0.055 * height))
    matches: list[tuple[float, WhiteRectangle]] = []
    for index in range(1, component_count):
        _, _, insert_width, insert_height, area = (int(value) for value in stats[index])
        if area < max(20, round(0.000015 * width * height)):
            continue
        # At the commissioned dark exposure the housing's two center slots can
        # merge into one nearly square blackhat component.  This local detector
        # already has a strict 75 px machine-position prior and verifies bright
        # housing sides, so accept that merged geometry without weakening the
        # unconstrained/global candidate detector.
        if not 0.0025 * width <= insert_width <= 0.030 * width:
            continue
        if not 0.010 * height <= insert_height <= 0.060 * height:
            continue
        if insert_width <= 0 or not 1.05 <= insert_height / insert_width <= 4.5:
            continue
        center = np.asarray(
            [x0 + float(centroids[index][0]), y0 + float(centroids[index][1])],
            dtype=float,
        )
        distance = float(np.linalg.norm(center - expected))
        if distance > radius_px:
            continue
        housing_x = round(center[0] - estimated_width / 2.0)
        housing_y = round(center[1] - estimated_height / 2.0)
        hx0, hy0 = max(0, housing_x), max(0, housing_y)
        hx1 = min(width, housing_x + estimated_width)
        hy1 = min(height, housing_y + estimated_height)
        if hx1 - hx0 < 0.8 * estimated_width or hy1 - hy0 < 0.8 * estimated_height:
            continue
        housing_gray = gray[hy0:hy1, hx0:hx1]
        relative_x = int(round(center[0])) - hx0
        relative_y = int(round(center[1])) - hy0
        insert_half_width = max(2, insert_width // 2 + 1)
        insert_half_height = max(3, insert_height // 2 + 1)
        insert_region = housing_gray[
            max(0, relative_y - insert_half_height):min(housing_gray.shape[0], relative_y + insert_half_height + 1),
            max(0, relative_x - insert_half_width):min(housing_gray.shape[1], relative_x + insert_half_width + 1),
        ]
        side_width = max(1, round(0.32 * housing_gray.shape[1]))
        side_pixels = np.concatenate(
            (housing_gray[:, :side_width].ravel(), housing_gray[:, -side_width:].ravel())
        )
        insert_level = float(np.median(insert_region))
        contrast = float(np.median(side_pixels) - insert_level)
        brighter_ratio = float(np.mean(side_pixels > insert_level + 12.0))
        if contrast < 15.0 or brighter_ratio < 0.45:
            continue
        matches.append(
            (
                distance,
                WhiteRectangle(
                    center_px=(float(center[0]), float(center[1])),
                    bbox_xywh=(housing_x, housing_y, estimated_width, estimated_height),
                    white_area_px=int(np.count_nonzero(side_pixels > insert_level + 12.0)),
                    aspect_ratio=estimated_width / estimated_height,
                    fill_ratio=brighter_ratio,
                    appearance_score=min(1.0, contrast / 60.0),
                    detection_source="geometry center",
                ),
            )
        )
    return min(matches, key=lambda item: item[0])[1] if matches else None


def fit_vertical_rectangle_grid(
    candidates: tuple[WhiteRectangle, ...],
    frame_shape: tuple[int, ...],
    minimum_count: int = 3,
) -> WhiteRectangleGrid | None:
    """Robustly select one tray column whose centers form a regular row lattice."""
    if len(candidates) < minimum_count:
        return None
    height, width = frame_shape[:2]
    # At the fixed commissioned camera height, adjacent PCB rows occupy about
    # 20-22% of the image height. Keep enough tolerance for exposure/cropping,
    # while rejecting accidental half-pitch lattices formed by smaller white
    # PCB features under glare.
    min_pitch = 0.14 * height
    max_pitch = 0.30 * height
    x_tolerance = max(8.0, 0.022 * width)
    y_tolerance = max(6.0, 0.018 * height)
    best: tuple[float, WhiteRectangleGrid] | None = None

    for first, second in combinations(candidates, 2):
        if second.center_px[1] < first.center_px[1]:
            first, second = second, first
        dy = second.center_px[1] - first.center_px[1]
        if dy <= 0:
            continue
        for row_gap in range(1, 6):
            pitch = dy / row_gap
            if not min_pitch <= pitch <= max_pitch:
                continue
            slope = (second.center_px[0] - first.center_px[0]) / dy
            chosen: dict[int, tuple[float, WhiteRectangle]] = {}
            residual_terms: list[float] = []
            for candidate in candidates:
                relative_row = (candidate.center_px[1] - first.center_px[1]) / pitch
                row_index = round(relative_row)
                expected_y = first.center_px[1] + row_index * pitch
                expected_x = first.center_px[0] + slope * (expected_y - first.center_px[1])
                x_error = candidate.center_px[0] - expected_x
                y_error = candidate.center_px[1] - expected_y
                if abs(x_error) > x_tolerance or abs(y_error) > y_tolerance:
                    continue
                residual = float(np.hypot(x_error, y_error))
                previous = chosen.get(row_index)
                if previous is None or residual < previous[0]:
                    chosen[row_index] = (residual, candidate)

            if len(chosen) < minimum_count:
                continue
            ordered_items = sorted(chosen.items())
            ordered = tuple(item[1][1] for item in ordered_items)
            residual_terms = [item[1][0] for item in ordered_items]
            widths = np.asarray([rectangle.bbox_xywh[2] for rectangle in ordered], dtype=float)
            heights = np.asarray([rectangle.bbox_xywh[3] for rectangle in ordered], dtype=float)
            size_variation = float(np.std(widths) / np.mean(widths) + np.std(heights) / np.mean(heights))
            rms = float(np.sqrt(np.mean(np.square(residual_terms))))
            mean_appearance = float(np.mean([rectangle.appearance_score for rectangle in ordered]))
            score = len(ordered) * 20.0 + mean_appearance * 4.0 - rms - size_variation * 12.0
            grid = WhiteRectangleGrid(
                rectangles=ordered,
                row_pitch_px=pitch,
                line_dx_per_y=slope,
                rms_residual_px=rms,
            )
            if best is None or score > best[0]:
                best = score, grid
    return None if best is None else best[1]


def detect_white_rectangle_grid(frame: np.ndarray, minimum_count: int = 3) -> WhiteRectangleGrid | None:
    candidates = detect_white_rectangle_candidates(frame, minimum_count)
    return fit_vertical_rectangle_grid(candidates, frame.shape, minimum_count)


def _single_exposure_candidates(
    frame: np.ndarray,
    include_exposure_shifted: bool = True,
) -> list[WhiteRectangle]:
    """Merge insert-verified sensor detections in one rendition."""
    exposure_shifted = (
        detect_exposure_shifted_white_rectangles(frame)
        if include_exposure_shifted
        else ()
    )
    white = tuple(
        replace(candidate, detection_source="dark center")
        for candidate in detect_large_white_rectangles(frame)
        if white_rectangle_has_center_insert(frame, candidate)
    )
    height, width = frame.shape[:2]
    merged: list[WhiteRectangle] = []
    for candidate in exposure_shifted:
        duplicate = any(
            abs(candidate.center_px[0] - anchor.center_px[0]) <= 0.025 * width
            and abs(candidate.center_px[1] - anchor.center_px[1]) <= 0.025 * height
            for anchor in merged
        )
        if not duplicate:
            merged.append(candidate)
    for candidate in white:
        duplicate = any(
            abs(candidate.center_px[0] - anchor.center_px[0]) <= 0.035 * width
            and abs(candidate.center_px[1] - anchor.center_px[1]) <= 0.035 * height
            for anchor in merged
        )
        if not duplicate:
            merged.append(candidate)
    return merged


def normalize_glare_for_detection(frame: np.ndarray) -> np.ndarray:
    """Recover local housing contrast without moving any image coordinates.

    The UVC webcam does not expose manual exposure controls through macOS
    AVFoundation.  CLAHE on LAB luminance compensates for the strong spatial
    illumination gradient while leaving hue and pixel geometry intact.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def detect_vertical_sheet_divider(frame: np.ndarray) -> float | None:
    """Locate the continuous pale divider between the two PCB sheets.

    Median saturation/value down each full image column rejects horizontal
    white PCB features and the irregular glare patches.  A divider touching an
    image edge is reported at its sheet-facing edge instead of the center of
    the large off-sheet white region.
    """
    if frame is None or frame.size == 0:
        return None
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    median_saturation = np.median(hsv[:, :, 1], axis=0)
    median_value = np.median(hsv[:, :, 2], axis=0)
    divider_columns = (median_saturation < 85.0) & (median_value > 175.0)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, active in enumerate(np.append(divider_columns, False)):
        if active and start is None:
            start = index
        elif not active and start is not None:
            if index - start >= max(18, round(0.014 * width)):
                runs.append((start, index - 1))
            start = None
    if not runs:
        return None
    # Prefer a substantial band near the image middle. Very wide edge bands
    # are the empty white tray beyond the divider and remain valid evidence.
    center_x = width / 2.0
    left, right = min(
        runs,
        key=lambda run: (
            abs(((run[0] + run[1]) / 2.0) - center_x),
            -(run[1] - run[0]),
        ),
    )
    if right >= width - 2:
        return float(left)
    if left <= 1:
        return float(right)
    return (left + right) / 2.0


def detect_white_rectangle_candidates(
    frame: np.ndarray,
    minimum_count: int = 3,
) -> tuple[WhiteRectangle, ...]:
    """Merge raw and locally normalized housing detections.

    Geometry is accepted later by the regular-grid fitter.  The normalized
    rendition only restores candidates hidden by glare; close duplicates keep
    the raw-frame center so normalization cannot shift an already visible
    target.
    """
    del minimum_count  # retained for compatibility with older callers
    merged = _single_exposure_candidates(frame)
    # CLAHE is useful for restoring the original white-component detector, but
    # it can manufacture dark-bar contrast on ordinary PCB features. Run the
    # exposure-shifted insert detector only on the real camera rendition.
    normalized = _single_exposure_candidates(
        normalize_glare_for_detection(frame),
        include_exposure_shifted=False,
    )
    height, width = frame.shape[:2]
    for candidate in normalized:
        duplicate = any(
            abs(candidate.center_px[0] - anchor.center_px[0]) <= 0.025 * width
            and abs(candidate.center_px[1] - anchor.center_px[1]) <= 0.025 * height
            for anchor in merged
        )
        if not duplicate:
            merged.append(candidate)
    return tuple(merged)


def prefer_standalone_sensor_candidates(
    candidates: tuple[WhiteRectangle, ...],
) -> tuple[WhiteRectangle, ...]:
    """Keep only housings with the characteristic red/dark central insert.

    Standalone targeting intentionally has no grid fallback. The insert
    distinguishes the true sensor housing from the smaller white PCB features;
    an unverified white feature must never become a motion target.
    """
    centered = tuple(
        rectangle
        for rectangle in candidates
        if rectangle.detection_source in {"dark center", "geometry center", "exposure center"}
    )
    return centered


def nearest_standalone_sensor(
    candidates: tuple[WhiteRectangle, ...],
    reference_px: tuple[float, float] | np.ndarray,
) -> WhiteRectangle | None:
    """Choose the verified standalone sensor nearest a pixel reference."""
    verified = prefer_standalone_sensor_candidates(candidates)
    if not verified:
        return None
    reference = np.asarray(reference_px, dtype=float)
    return min(
        verified,
        key=lambda rectangle: (
            float(np.sum(np.square(np.asarray(rectangle.center_px) - reference))),
            -rectangle.appearance_score,
            rectangle.center_px[1],
            rectangle.center_px[0],
        ),
    )


def candidate_matches_sheet_column(
    candidate: WhiteRectangle,
    candidates: tuple[WhiteRectangle, ...],
    expected_column: int,
    frame_shape: tuple[int, ...],
) -> bool:
    """Reject a look-alike from the other physical PCB column when observable.

    Column 1 is physically left of column 2 in the camera image.  At the sheet
    extremes a single row cannot form a vertical lattice, but the companion
    housing in the other column is often still visible.  Its side relative to
    the candidate identifies the column and prevents a stalled XY move from
    silently accepting whichever housing remained under the crosshair.

    If the companion is outside the image this deliberately returns True: the
    normal appearance, proximity, temporal-stability, and motion-limit gates
    still apply, while column identity is enforced whenever the frame contains
    enough evidence to determine it.
    """
    if expected_column not in (1, 2):
        raise ValueError("expected_column must be 1 or 2")
    height, width = frame_shape[:2]
    x, y = candidate.center_px
    minimum_separation = 0.25 * width
    maximum_separation = 0.55 * width
    row_tolerance = 0.10 * height
    has_left_companion = any(
        minimum_separation <= x - other.center_px[0] <= maximum_separation
        and abs(y - other.center_px[1]) <= row_tolerance
        for other in candidates
        if other is not candidate
    )
    has_right_companion = any(
        minimum_separation <= other.center_px[0] - x <= maximum_separation
        and abs(y - other.center_px[1]) <= row_tolerance
        for other in candidates
        if other is not candidate
    )
    return not (has_left_companion if expected_column == 1 else has_right_companion)


def find_vertical_rectangle_grids(
    candidates: tuple[WhiteRectangle, ...],
    frame_shape: tuple[int, ...],
    minimum_count: int = 3,
    maximum_count: int = 2,
) -> tuple[WhiteRectangleGrid, ...]:
    """Extract separate regular columns instead of letting the best one hide another."""
    remaining = list(candidates)
    grids: list[WhiteRectangleGrid] = []
    height, width = frame_shape[:2]
    while len(remaining) >= minimum_count and len(grids) < maximum_count:
        grid = fit_vertical_rectangle_grid(tuple(remaining), frame_shape, minimum_count)
        if grid is None:
            break
        grids.append(grid)
        first = grid.rectangles[0]
        base_x, base_y = first.center_px
        # Remove every detection on the fitted column, including a duplicate
        # white/red detection or an intermittently visible row not selected by
        # the fit. A distinct PCB column is far outside this tolerance.
        remaining = [
            candidate
            for candidate in remaining
            if abs(
                candidate.center_px[0]
                - (base_x + grid.line_dx_per_y * (candidate.center_px[1] - base_y))
            )
            > max(18.0, 0.055 * width)
        ]
    return tuple(sorted(grids, key=lambda item: np.mean([r.center_px[0] for r in item.rectangles])))


def expand_vertical_grid_centers(
    grid: WhiteRectangleGrid,
    frame_shape: tuple[int, ...],
    target_count: int = 5,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Return a complete row array, reconstructing at most two glare-missing slots.

    The survey pose is designed so all five rows span nearly the full image.
    That boundary prior disambiguates whether the missing slot is at the top,
    bottom, or interior; no reconstruction is attempted with fewer than three.
    """
    ordered = sorted(grid.rectangles, key=lambda rectangle: rectangle.center_px[1])
    if len(ordered) == target_count:
        return np.asarray([rectangle.center_px for rectangle in ordered], dtype=float), ()
    if len(ordered) < target_count - 2 or len(ordered) >= target_count:
        raise ValueError(
            f"Need {target_count} rows with at most two missing; detected {len(ordered)}"
        )
    height, _width = frame_shape[:2]
    observed = np.asarray([rectangle.center_px for rectangle in ordered], dtype=float)
    pitch = float(grid.row_pitch_px)
    slope = float(grid.line_dx_per_y)
    best: tuple[float, np.ndarray, tuple[int, ...]] | None = None
    for index_tuple in combinations(range(target_count), len(ordered)):
        indices = np.asarray(index_tuple)
        missing_indices = tuple(index for index in range(target_count) if index not in index_tuple)
        y0 = float(np.mean(observed[:, 1] - indices * pitch))
        predicted_y = y0 + np.arange(target_count) * pitch
        x0 = float(np.mean(observed[:, 0] - slope * (observed[:, 1] - y0)))
        predicted_x = x0 + slope * (predicted_y - y0)
        predicted = np.column_stack((predicted_x, predicted_y))
        residual = float(np.sqrt(np.mean(np.sum((predicted[indices] - observed) ** 2, axis=1))))
        # At a valid five-row survey pose the first row is near the top and the
        # fifth near the bottom. Penalize hypotheses that extrapolate a whole
        # row beyond that commissioned field of view.
        top_penalty = max(0.0, predicted_y[0] - 0.20 * height) + max(
            0.0, -0.08 * height - predicted_y[0]
        )
        bottom_penalty = max(0.0, 0.74 * height - predicted_y[-1]) + max(
            0.0, predicted_y[-1] - 1.08 * height
        )
        score = residual + 2.0 * (top_penalty + bottom_penalty)
        completed = predicted.copy()
        completed[indices] = observed
        if best is None or score < best[0]:
            best = score, completed, missing_indices
    assert best is not None
    score, completed, missing_indices = best
    if score > max(12.0, 0.025 * height):
        raise ValueError(f"Missing-row reconstruction is ambiguous (score {score:.1f} px)")
    return completed, missing_indices


def annotate_white_rectangles(
    frame: np.ndarray,
    candidates: tuple[WhiteRectangle, ...],
    grid: WhiteRectangleGrid | tuple[WhiteRectangleGrid, ...] | None,
    standalone: bool = False,
) -> np.ndarray:
    annotated = frame.copy()
    grids = () if grid is None else ((grid,) if isinstance(grid, WhiteRectangleGrid) else grid)
    accepted = (
        set(prefer_standalone_sensor_candidates(candidates))
        if standalone
        else {rectangle for item in grids for rectangle in item.rectangles}
    )
    for rectangle in candidates:
        x, y, width, height = rectangle.bbox_xywh
        color = (0, 220, 0) if rectangle in accepted else (0, 170, 255)
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
        center = tuple(round(value) for value in rectangle.center_px)
        cv2.drawMarker(annotated, center, color, cv2.MARKER_CROSS, 18, 2)
    if grids:
        for column_index, item in enumerate(grids, start=1):
            for row_index, rectangle in enumerate(item.rectangles, start=1):
                center = tuple(round(value) for value in rectangle.center_px)
                cv2.putText(
                    annotated,
                    f"C{column_index}R{row_index}" if len(grids) > 1 else f"R{row_index}",
                    (center[0] + 8, center[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 220, 0),
                    2,
                    cv2.LINE_AA,
                )
        cv2.putText(
            annotated,
            " | ".join(
                f"C{index} n={len(item.rectangles)} pitch={item.row_pitch_px:.1f}px rms={item.rms_residual_px:.1f}px"
                for index, item in enumerate(grids, start=1)
            ),
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated
