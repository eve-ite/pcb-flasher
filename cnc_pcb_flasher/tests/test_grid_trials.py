import unittest

from pcb_flasher import PcbFlasherApp


class GridTrialSummaryTests(unittest.TestCase):
    def test_program_reference_is_literal_camera_center(self) -> None:
        self.assertEqual(PcbFlasherApp._pcb_reference_px((1280, 720)), (640.0, 360.0))

    def test_multiple_one_pad_trials_are_averaged_and_spread_is_retained(self) -> None:
        trials = [
            {"step_vector_machine_xy_mm": (-68.4, 0.1), "magnitude_mm": 68.4},
            {"step_vector_machine_xy_mm": (-68.6, 0.3), "magnitude_mm": 68.6},
        ]

        summary = PcbFlasherApp._summarize_grid_trials(trials)

        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary["trial_count"], 2)
        self.assertEqual(summary["average_step_vector_machine_xy_mm"], [-68.5, 0.2])
        self.assertAlmostEqual(summary["average_magnitude_mm"], 68.5)
        self.assertAlmostEqual(summary["component_population_stddev_mm"][0], 0.1)
        self.assertAlmostEqual(summary["component_population_stddev_mm"][1], 0.1)
        self.assertEqual(summary["selected_step_vector_machine_xy_mm"], [-68.5, 0.2])

    def test_long_span_is_divided_and_reversed_to_machine_down(self) -> None:
        vector, reversed_direction = PcbFlasherApp._canonical_grid_vector("y", (-0.6, 178.3), 9)

        self.assertTrue(reversed_direction)
        self.assertAlmostEqual(vector[0], 0.0666666667)
        self.assertAlmostEqual(vector[1], -19.8111111111)

    def test_no_trials_has_no_summary(self) -> None:
        self.assertIsNone(PcbFlasherApp._summarize_grid_trials([]))

    def test_2x4_offsets_complete_each_column_together(self) -> None:
        offsets = PcbFlasherApp._grid_2x4_offsets((10.0, 0.5), (0.25, -4.0))

        self.assertEqual([(column, row) for column, row, _, _ in offsets], [
            (0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (1, 2), (1, 1), (1, 0)
        ])
        self.assertEqual(offsets[-1], (1, 0, 10.0, 0.5))

    def test_preview_click_maps_through_centered_letterboxing(self) -> None:
        pixel = PcbFlasherApp._preview_click_to_frame_pixel(
            click_xy=(250.0, 200.0),
            label_size=(500.0, 400.0),
            display_size=(400.0, 200.0),
            frame_size=(800.0, 400.0),
        )

        self.assertEqual(pixel, (400.0, 200.0))
        self.assertIsNone(
            PcbFlasherApp._preview_click_to_frame_pixel(
                click_xy=(20.0, 200.0),
                label_size=(500.0, 400.0),
                display_size=(400.0, 200.0),
                frame_size=(800.0, 400.0),
            )
        )

    def test_full_series_visits_all_twenty_targets_once(self) -> None:
        route = PcbFlasherApp._reachable_series_order()

        self.assertEqual(len(route), 20)
        self.assertEqual(len(set(route)), 20)
        self.assertEqual(set(route), {(column, row) for column in (1, 2) for row in range(1, 11)})
        for first, second in zip(route, route[1:]):
            changed_columns = abs(first[0] - second[0])
            changed_rows = abs(first[1] - second[1])
            self.assertIn((changed_columns, changed_rows), {(0, 1), (1, 0)})

    def test_visible_series_can_serpentine_from_either_top_column(self) -> None:
        for start_column in (1, 2):
            other_column = 3 - start_column
            route = (
                [(start_column, row) for row in range(1, 6)]
                + [(other_column, row) for row in range(5, 0, -1)]
            )
            self.assertEqual(len(route), 10)
            self.assertEqual(len(set(route)), 10)
            for first, second in zip(route, route[1:]):
                self.assertIn(
                    (abs(first[0] - second[0]), abs(first[1] - second[1])),
                    {(0, 1), (1, 0)},
                )


if __name__ == "__main__":
    unittest.main()
