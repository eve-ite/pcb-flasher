import unittest

import cv2
import numpy as np

from aruco_xy import CameraMotionCalibration, MarkerObservation, adaptive_matrix_for_marker, calculate_trays, detect_markers


class ArucoXyTests(unittest.TestCase):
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
