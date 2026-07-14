import unittest

import numpy as np

from pcb_grid_map import build_pcb_grid_map


class PcbGridMapTests(unittest.TestCase):
    def test_builds_twenty_targets_reachable_at_upper_left_image_reference(self) -> None:
        reference = np.asarray((120.0, 120.0))
        row_px = np.asarray((-4.0, 150.0))
        column_px = np.asarray((520.0, 4.0))
        upper = np.empty((2, 5, 2), dtype=float)
        for column in range(2):
            for row in range(5):
                upper[column, row] = reference + column * column_px + row * row_px
        lower = upper.copy()

        result = build_pcb_grid_map(
            upper,
            lower,
            upper_head_xy_mm=(100.0, 50.0),
            lower_head_xy_mm=(100.0, 50.0 - 5 * 19.4425),
            pixel_to_head_mm=((-0.13, -0.004), (-0.003, 0.13)),
            expected_right_vector_mm=(68.29, 0.0),
            expected_down_vector_mm=(0.0, -19.4425),
            reference_px=tuple(reference),
        )

        self.assertEqual(len(result.targets), 20)
        self.assertTrue(all(target.camera_reference_reachable for target in result.targets))
        down_unit = np.asarray(result.down_vector_mm) / np.linalg.norm(result.down_vector_mm)
        for column in (1, 2):
            row_one_travel = float(
                np.dot(
                    np.asarray(result.target(column, 1).machine_xy_mm) - np.asarray((100.0, 50.0)),
                    down_unit,
                )
            )
            self.assertGreaterEqual(row_one_travel, -1e-9)
        self.assertLess(result.lower_validation_error_mm, 0.5)
        row_delta = np.asarray(result.target(2, 10).machine_xy_mm) - np.asarray(
            result.target(2, 9).machine_xy_mm
        )
        self.assertAlmostEqual(float(np.linalg.norm(row_delta)), 19.4425, places=4)
        column_delta = np.asarray(result.target(2, 5).machine_xy_mm) - np.asarray(
            result.target(1, 5).machine_xy_mm
        )
        self.assertAlmostEqual(float(np.linalg.norm(column_delta)), 68.29, places=4)


if __name__ == "__main__":
    unittest.main()
