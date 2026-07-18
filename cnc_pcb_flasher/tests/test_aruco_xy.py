import unittest
from unittest.mock import patch

import cv2
import numpy as np

from aruco_xy import (
    CameraMotionCalibration,
    MarkerObservation,
    adaptive_matrix_for_marker,
    calculate_trays,
    center_marker,
    detect_markers,
)


class ArucoXyTests(unittest.TestCase):
    def test_marker_centering_can_disable_step_and_total_travel_caps(self) -> None:
        frame = np.zeros((100, 100), dtype=np.uint8)
        side = 36.75

        def observation(center_x: float) -> MarkerObservation:
            half = side / 2.0
            return MarkerObservation(
                2,
                (
                    (center_x - half, 50.0 + half),
                    (center_x - half, 50.0 - half),
                    (center_x + half, 50.0 - half),
                    (center_x + half, 50.0 + half),
                ),
            )

        class CncStub:
            def __init__(self) -> None:
                self.moves: list[tuple[float, float, float]] = []

            def log(self, _message: str) -> None:
                pass

            def move_relative_xy(self, x: float, y: float, feed: float) -> None:
                self.moves.append((x, y, feed))

            def query_status(self) -> dict[str, object]:
                return {"MPos": (50.0, 0.0, 0.0)}

        cnc = CncStub()
        calibration = CameraMotionCalibration(
            ((1.0, 0.0), (0.0, 1.0)), 10.0, 10.0, 0.0, side
        )
        samples = [
            (frame, {2: observation(0.0)}),
            (frame, {2: observation(50.0)}),
        ]

        with patch("aruco_xy.average_observations", side_effect=samples):
            center_marker(
                object(),
                cnc,
                calibration,
                2,
                maximum_step_mm=None,
                maximum_total_mm=None,
            )

        self.assertEqual(len(cnc.moves), 1)
        self.assertAlmostEqual(cnc.moves[0][0], 50.0)
        self.assertAlmostEqual(cnc.moves[0][1], 0.0)

    def test_detects_6x6_marker_id_1(self) -> None:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
        marker = cv2.aruco.generateImageMarker(dictionary, 1, 240)
        frame = np.full((400, 400), 255, np.uint8)
        frame[80:320, 80:320] = marker

        observations = detect_markers(frame)

        self.assertEqual(set(observations), {1})

    def test_marker_centers_are_origins_and_axes_are_mirrored(self) -> None:
        observations = {
            1: MarkerObservation(1, ((100, 200), (100, 100), (200, 100), (200, 200))),
            2: MarkerObservation(2, ((300, 100), (400, 100), (400, 200), (300, 200))),
        }
        # In this fixture, head +X shifts features left while head +Y shifts
        # them toward increasing image Y.
        motion = CameraMotionCalibration(((-0.1, 0.0), (0.0, 0.1)), 10, 10, 0, 10)

        trays = calculate_trays(observations, motion, (0, 0), (300, 500))

        self.assertAlmostEqual(trays[1].v_axis[1], -1.0)
        self.assertAlmostEqual(trays[2].v_axis[1], 1.0)
        self.assertEqual(trays[1].origin_xy_mm, trays[1].marker_center_xy_mm)
        self.assertEqual(trays[2].origin_xy_mm, trays[2].marker_center_xy_mm)

    def test_matrix_scale_adapts_when_marker_appears_twice_as_large(self) -> None:
        observation = MarkerObservation(1, ((0, 200), (0, 0), (200, 0), (200, 200)))
        base = np.asarray(((0.3675, 0.0), (0.0, 0.3675)))

        adjusted, scale = adaptive_matrix_for_marker(observation, base)

        self.assertAlmostEqual(scale, 0.5)
        self.assertAlmostEqual(adjusted[0, 0], 0.18375)


if __name__ == "__main__":
    unittest.main()
