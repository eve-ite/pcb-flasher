import unittest

import cv2
import numpy as np

from config import CameraConfig, FiducialConfig
from vision import detect_fiducial, pixel_to_machine


class VisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = FiducialConfig(
            min_area_px=1000,
            max_area_px=10000,
            aspect_ratio=2.0,
            aspect_tolerance=0.15,
            threshold_invert=False,
        )

    def test_detects_white_rectangle_center(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (260, 210), (380, 270), (255, 255, 255), -1)

        detection = detect_fiducial(frame, self.settings)

        self.assertIsNotNone(detection)
        assert detection is not None
        self.assertAlmostEqual(detection.center_px[0], 320.0, places=1)
        self.assertAlmostEqual(detection.center_px[1], 240.0, places=1)
        self.assertAlmostEqual(detection.aspect_ratio, 2.0, places=1)

    def test_chooses_matching_rectangle_closest_to_frame_center(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (20, 20), (140, 80), (255, 255, 255), -1)
        cv2.rectangle(frame, (270, 215), (370, 265), (255, 255, 255), -1)

        detection = detect_fiducial(frame, self.settings)

        self.assertIsNotNone(detection)
        assert detection is not None
        self.assertAlmostEqual(detection.center_px[0], 320.0, places=1)
        self.assertAlmostEqual(detection.center_px[1], 240.0, places=1)

    def test_pixel_to_machine_uses_matrix_and_camera_offset(self) -> None:
        camera = CameraConfig(
            index=0,
            width=640,
            height=480,
            pixel_to_machine_mm=((0.1, 0.0), (0.0, -0.1)),
            camera_offset_mm=(5.0, -3.0),
            settle_frames=1,
        )

        measured = pixel_to_machine((330.0, 220.0), (480, 640, 3), (100.0, 50.0), camera)

        self.assertAlmostEqual(measured[0], 106.0)
        self.assertAlmostEqual(measured[1], 49.0)


if __name__ == "__main__":
    unittest.main()
