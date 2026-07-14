from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PcbGridTarget:
    column: int
    row: int
    machine_xy_mm: tuple[float, float]
    camera_reference_reachable: bool


@dataclass(frozen=True)
class PcbGridMap:
    targets: tuple[PcbGridTarget, ...]
    right_vector_mm: tuple[float, float]
    down_vector_mm: tuple[float, float]
    upper_anchor_xy_mm: tuple[float, float]
    lower_validation_error_mm: float
    upper_reference_error_px: float
    lower_reference_error_px: float

    def target(self, column: int, row: int) -> PcbGridTarget:
        return next(item for item in self.targets if item.column == column and item.row == row)


def _normalized_like(raw: np.ndarray, expected: np.ndarray) -> np.ndarray:
    magnitude = float(np.linalg.norm(expected))
    raw_magnitude = float(np.linalg.norm(raw))
    if magnitude <= 0 or raw_magnitude <= 0:
        raise ValueError("Grid vectors must have non-zero magnitude")
    result = raw / raw_magnitude * magnitude
    if float(np.dot(result, expected)) < 0:
        result *= -1.0
    return result


def build_pcb_grid_map(
    upper_centers_px: np.ndarray,
    lower_centers_px: np.ndarray,
    upper_head_xy_mm: tuple[float, float],
    lower_head_xy_mm: tuple[float, float],
    pixel_to_head_mm: tuple[tuple[float, float], tuple[float, float]],
    expected_right_vector_mm: tuple[float, float],
    expected_down_vector_mm: tuple[float, float],
    reference_px: tuple[float, float],
    reachability_margin_mm: float = 1.0,
) -> PcbGridMap:
    """Build a 2x10 machine map from upper/lower 2x5 CV surveys.

    Pixel measurements determine sheet orientation. Previously measured physical
    row and column magnitudes determine scale, avoiding webcam lens distortion
    away from the reference. C1/R1 is the upper-pose anchor and C1/R6 is the
    independent lower-pose validation point.
    """
    upper = np.asarray(upper_centers_px, dtype=float)
    lower = np.asarray(lower_centers_px, dtype=float)
    if upper.shape != (2, 5, 2) or lower.shape != (2, 5, 2):
        raise ValueError("Both surveys must contain two columns by five rows of XY pixels")
    matrix = np.asarray(pixel_to_head_mm, dtype=float)
    if matrix.shape != (2, 2) or abs(float(np.linalg.det(matrix))) < 1e-9:
        raise ValueError("Pixel-to-head matrix must be a non-singular 2x2 matrix")
    expected_right = np.asarray(expected_right_vector_mm, dtype=float)
    expected_down = np.asarray(expected_down_vector_mm, dtype=float)
    reference = np.asarray(reference_px, dtype=float)
    upper_head = np.asarray(upper_head_xy_mm, dtype=float)
    lower_head = np.asarray(lower_head_xy_mm, dtype=float)

    pixel_down = np.median(
        np.concatenate((np.diff(upper, axis=1), np.diff(lower, axis=1)), axis=0).reshape(-1, 2),
        axis=0,
    )
    pixel_right = np.median(
        np.concatenate((upper[1] - upper[0], lower[1] - lower[0]), axis=0),
        axis=0,
    )
    down_vector = _normalized_like(matrix @ (-pixel_down), expected_down)
    right_vector = _normalized_like(matrix @ (-pixel_right), expected_right)

    # Scale the old matrix only for the small correction near the reference.
    # Full-grid coordinates use the normalized physical lattice vectors above.
    upper_scale = float(np.linalg.norm(expected_down) / np.linalg.norm(matrix @ (-pixel_down)))
    # The commissioned reference is near the upper-left of the camera image.
    # At the uninstrumented top/left-side survey pose it coincides with C1/R1;
    # after the five-row survey move it coincides with C1/R6.  All subsequent
    # moves then proceed away from those two mechanical sides.
    upper_anchor_center = upper[0, 0]  # column 1, row 1
    lower_anchor_center = lower[0, 0]  # column 1, row 6
    upper_anchor = upper_head + matrix @ (reference - upper_anchor_center) * upper_scale
    lower_observed_anchor = lower_head + matrix @ (reference - lower_anchor_center) * upper_scale
    lower_predicted_anchor = upper_anchor + 5.0 * down_vector
    lower_validation_error = float(np.linalg.norm(lower_observed_anchor - lower_predicted_anchor))

    down_unit = down_vector / np.linalg.norm(down_vector)
    targets: list[PcbGridTarget] = []
    for column in (1, 2):
        for row in range(1, 11):
            position = upper_anchor + (column - 1) * right_vector + (row - 1) * down_vector
            travel_from_upper = float(np.dot(position - upper_head, down_unit))
            # The upper survey pose is the measured, uninstrumented +Y-side
            # boundary.  Perspective can fit a small cross-column Y skew that
            # would put row 1 a fraction of a millimeter beyond that boundary.
            # Clamp only that unsafe outward component; local vision still
            # performs the final submillimeter centering.
            if row == 1 and travel_from_upper < 0.0:
                position = position - travel_from_upper * down_unit
                travel_from_upper = 0.0
            targets.append(
                PcbGridTarget(
                    column=column,
                    row=row,
                    machine_xy_mm=(float(position[0]), float(position[1])),
                    camera_reference_reachable=travel_from_upper >= -reachability_margin_mm,
                )
            )

    return PcbGridMap(
        targets=tuple(targets),
        right_vector_mm=(float(right_vector[0]), float(right_vector[1])),
        down_vector_mm=(float(down_vector[0]), float(down_vector[1])),
        upper_anchor_xy_mm=(float(upper_anchor[0]), float(upper_anchor[1])),
        lower_validation_error_mm=lower_validation_error,
        upper_reference_error_px=float(np.linalg.norm(reference - upper_anchor_center)),
        lower_reference_error_px=float(np.linalg.norm(reference - lower_anchor_center)),
    )
