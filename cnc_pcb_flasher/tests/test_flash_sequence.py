import unittest
from types import SimpleNamespace

import numpy as np

from pcb_flasher import PcbFlasherApp, estimate_sheet_lattice, rebase_xy


class RecordingPathCnc:
    def __init__(self) -> None:
        self.paths: list[list[tuple[float, float, float, float]]] = []

    def move_queued_relative_path(
        self, path: list[tuple[float, float, float, float]]
    ) -> None:
        self.paths.append(path)


class FlashSequenceTests(unittest.TestCase):
    def test_route_visits_every_slot_once_and_starts_bottom_left(self) -> None:
        route = PcbFlasherApp._bottom_left_flash_route()
        self.assertEqual(len(route), 20)
        self.assertEqual(len(set(route)), 20)
        self.assertEqual(route[0], (0, 0))
        self.assertEqual(route[:10], tuple((0, row) for row in range(10)))
        self.assertEqual(route[10:], tuple((1, row) for row in range(9, -1, -1)))
        self.assertEqual(set(route), {(column, row) for column in range(2) for row in range(10)})

    def test_global_pcb_numbers_are_stable_across_both_sheets(self) -> None:
        self.assertEqual(PcbFlasherApp._global_pcb_number(1, 0), 1)
        self.assertEqual(PcbFlasherApp._global_pcb_number(1, 19), 20)
        self.assertEqual(PcbFlasherApp._global_pcb_number(2, 0), 21)
        self.assertEqual(PcbFlasherApp._global_pcb_number(2, 19), 40)

    def test_only_top_three_rows_skip_camera_centering(self) -> None:
        self.assertTrue(PcbFlasherApp._slot_camera_reachable(6))
        self.assertFalse(PcbFlasherApp._slot_camera_reachable(7))
        self.assertFalse(PcbFlasherApp._slot_camera_reachable(8))
        self.assertFalse(PcbFlasherApp._slot_camera_reachable(9))

    def test_automatic_cv_schedule_builds_early_fit_then_checks_every_third_position(self) -> None:
        route = PcbFlasherApp._bottom_left_flash_route()
        centered = {
            index + 1
            for index, (_column, row) in enumerate(route)
            if PcbFlasherApp._automatic_slot_uses_cv(index, row)
        }
        self.assertEqual(centered, {1, 2, 3, 4, 7, 14, 17, 20})

    def test_automatic_flash_is_point_two_mm_deeper_than_recorded(self) -> None:
        self.assertAlmostEqual(PcbFlasherApp._automatic_flash_z(-23.5), -23.7)

    def test_pogo_release_queues_z_only_first_without_intermediate_wait(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.cnc = RecordingPathCnc()
        app.config = SimpleNamespace(motion=SimpleNamespace(xy_feed_mm_min=1000.0))
        app._queue_log = lambda _message: None

        app._move_from_flash_contact_to_xy(0.0, 19.5, -23.7)

        self.assertEqual(len(app.cnc.paths), 1)
        self.assertEqual(app.cnc.paths[0][0], (0.0, 0.0, 1.5, 400.0))
        self.assertTrue(app.cnc.paths[0][1][1] > 0.0)
        self.assertTrue(app.cnc.paths[0][1][2] > 0.0)

    def test_saved_pogo_is_rebased_relative_to_new_aruco_origin(self) -> None:
        old_origin = (124.665, 85.778)
        old_pogo = (-34.600, 42.183)
        new_origin = (0.250, -0.125)

        rebased = rebase_xy(old_pogo, old_origin, new_origin)

        self.assertAlmostEqual(rebased[0] - new_origin[0], old_pogo[0] - old_origin[0])
        self.assertAlmostEqual(rebased[1] - new_origin[1], old_pogo[1] - old_origin[1])

    def test_lattice_estimate_learns_rotation_from_partial_observations(self) -> None:
        origin = np.asarray((41.0, -58.0))
        right = np.asarray((68.20, 1.15))
        up = np.asarray((-0.35, 19.44))
        observations = {
            (0, 0): tuple(origin),
            (1, 0): tuple(origin + right),
            (1, 3): tuple(origin + right + 3 * up),
            (1, 7): tuple(origin + right + 7 * up),
        }
        fitted_origin, fitted_right, fitted_up = estimate_sheet_lattice(
            observations,
            nominal_right=(68.29, 0.0),
            nominal_up=(0.0, 19.4425),
        )
        np.testing.assert_allclose(fitted_origin, origin, atol=1e-8)
        np.testing.assert_allclose(fitted_right, right, atol=1e-8)
        np.testing.assert_allclose(fitted_up, up, atol=1e-8)

    def test_sheet2_start_uses_actual_sheet1_endpoint_in_aruco_frame(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.sheet2_start_record = {
            "sheet1_checkpoint_last_pogo_mpos_mm": [0.113, -97.608, 1.975],
            "sheet1_checkpoint_aruco_origin_mpos_xy_mm": [90.504, 63.525],
            "sheet1_last_pogo_to_sheet2_sensor_xy_mm": [125.0, 30.0],
        }
        app._flash_sequence_geometry = lambda: (
            (-115.0, -138.249),
            (-54.0, -43.6),
            (68.29, 0.0),
            (0.0, 19.4425),
        )

        self.assertEqual(app._sheet_start_offset_from_aruco(1), (-115.0, -138.249))
        sheet2 = app._sheet_start_offset_from_aruco(2)
        self.assertAlmostEqual(sheet2[0], 34.609)
        self.assertAlmostEqual(sheet2[1], -131.133)

    def test_saved_run_has_remaining_slots_on_current_sheet(self) -> None:
        self.assertTrue(
            PcbFlasherApp._saved_run_has_remaining(
                {
                    "sheet_number": 2,
                    "current_sequence_number": 15,
                    "automatic_run_sheet_numbers": [2],
                }
            )
        )

    def test_completed_sheet_one_still_resumes_sheet_two_for_run_all(self) -> None:
        self.assertTrue(
            PcbFlasherApp._saved_run_has_remaining(
                {
                    "sheet_number": 1,
                    "current_sequence_number": 20,
                    "automatic_run_sheet_numbers": [1, 2],
                }
            )
        )

    def test_completed_single_sheet_has_nothing_to_resume(self) -> None:
        self.assertFalse(
            PcbFlasherApp._saved_run_has_remaining(
                {
                    "sheet_number": 2,
                    "current_sequence_number": 20,
                    "automatic_run_sheet_numbers": [2],
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
