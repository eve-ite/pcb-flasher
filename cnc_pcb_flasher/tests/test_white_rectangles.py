import unittest

import cv2
import numpy as np

from white_rectangles import (
    WhiteRectangle,
    candidate_matches_sheet_column,
    detect_large_white_rectangles,
    detect_red_centered_white_rectangles,
    detect_exposure_tolerant_sensor_near,
    detect_exposure_shifted_white_rectangles,
    detect_vertical_sheet_divider,
    detect_white_rectangle_candidates,
    detect_white_rectangle_grid,
    expand_vertical_grid_centers,
    find_vertical_rectangle_grids,
    nearest_standalone_sensor,
    prefer_standalone_sensor_candidates,
    white_rectangle_has_center_insert,
)


class WhiteRectangleTests(unittest.TestCase):
    def test_local_exposure_fallback_recovers_non_red_dark_insert(self) -> None:
        frame = np.full((720, 1280, 3), (70, 145, 175), dtype=np.uint8)
        # Green-cast housing defeats the strict low-saturation white mask; the
        # nearly black insert also has no stable red hue.
        cv2.rectangle(frame, (605, 338), (675, 382), (145, 175, 155), -1)
        cv2.rectangle(frame, (635, 350), (645, 371), (35, 55, 40), -1)

        shifted = detect_exposure_shifted_white_rectangles(frame)
        self.assertEqual(len(shifted), 1)
        recovered = detect_exposure_tolerant_sensor_near(frame, (640.0, 360.0))

        self.assertIsNotNone(recovered)
        assert recovered is not None
        self.assertAlmostEqual(recovered.center_px[0], 640.0, delta=2.0)
        self.assertAlmostEqual(recovered.center_px[1], 360.0, delta=2.0)
        self.assertEqual(recovered.detection_source, "geometry center")

    def test_local_exposure_fallback_accepts_merged_double_slot(self) -> None:
        frame = np.full((720, 1280, 3), (18, 42, 48), dtype=np.uint8)
        # The real bottom-row housing is strongly color-cast and its two dark
        # slots merge into a broad ~22x31 blackhat component (the real frame
        # measures about 25x31 after PCB texture joins its edge pixels).
        cv2.rectangle(frame, (583, 365), (653, 405), (70, 92, 82), -1)
        cv2.rectangle(frame, (607, 370), (628, 400), (4, 8, 7), -1)

        recovered = detect_exposure_tolerant_sensor_near(frame, (640.0, 360.0))

        self.assertIsNotNone(recovered)
        assert recovered is not None
        self.assertAlmostEqual(recovered.center_px[0], 618.0, delta=3.0)
        self.assertAlmostEqual(recovered.center_px[1], 385.0, delta=3.0)
        self.assertEqual(recovered.detection_source, "geometry center")

    def test_center_insert_rejects_pogo_pad_cluster(self) -> None:
        frame = np.full((720, 1280, 3), (70, 150, 175), dtype=np.uint8)
        sensor = WhiteRectangle(
            (420.0, 220.0), (380, 196, 80, 48), 1200, 1.67, 0.35, 0.8
        )
        pogo_cluster = WhiteRectangle(
            (700.0, 220.0), (660, 196, 80, 48), 1200, 1.67, 0.35, 0.8
        )
        cv2.rectangle(frame, (380, 196), (459, 243), (190, 190, 190), -1)
        cv2.rectangle(frame, (415, 207), (425, 232), (55, 35, 95), -1)
        cv2.rectangle(frame, (660, 196), (739, 243), (190, 190, 190), -1)
        for row in range(2):
            for column in range(4):
                cv2.circle(frame, (675 + column * 16, 210 + row * 18), 4, (55, 35, 95), -1)

        self.assertTrue(white_rectangle_has_center_insert(frame, sensor))
        self.assertFalse(white_rectangle_has_center_insert(frame, pogo_cluster))

    def test_candidate_detection_keeps_sensor_and_drops_bright_pogo_feature(self) -> None:
        frame = np.full((720, 1280, 3), (70, 150, 175), dtype=np.uint8)
        cv2.rectangle(frame, (380, 196), (459, 243), (190, 190, 190), -1)
        cv2.rectangle(frame, (415, 207), (425, 232), (55, 35, 95), -1)
        cv2.rectangle(frame, (660, 196), (739, 243), (190, 190, 190), -1)
        for row in range(2):
            for column in range(4):
                cv2.circle(frame, (675 + column * 16, 210 + row * 18), 4, (55, 35, 95), -1)

        candidates = detect_white_rectangle_candidates(frame)

        self.assertEqual(len(candidates), 1)
        self.assertAlmostEqual(candidates[0].center_px[0], 420.0, delta=3.0)
        self.assertIn(candidates[0].detection_source, {"geometry center", "dark center"})

    def test_standalone_start_prefers_dark_centered_sensor_over_closer_white_feature(self) -> None:
        white_feature = WhiteRectangle(
            (640.0, 360.0), (600, 340, 80, 40), 800, 2.0, 0.25, 0.7, "white"
        )
        sensor = WhiteRectangle(
            (450.0, 284.0), (415, 264, 70, 40), 2600, 1.75, 0.9, 0.9, "geometry center"
        )

        preferred = prefer_standalone_sensor_candidates((white_feature, sensor))

        self.assertEqual(preferred, (sensor,))

    def test_standalone_start_rejects_unverified_white_fallback(self) -> None:
        unverified = WhiteRectangle(
            (450.0, 284.0), (410, 260, 80, 48), 1500, 1.67, 0.4, 0.75, "white"
        )

        self.assertEqual(prefer_standalone_sensor_candidates((unverified,)), ())

    def test_nearest_standalone_sensor_ignores_grid_and_unverified_feature(self) -> None:
        unverified = WhiteRectangle(
            (640.0, 360.0), (600, 340, 80, 40), 800, 2.0, 0.25, 0.99, "white"
        )
        near = WhiteRectangle(
            (500.0, 320.0), (465, 300, 70, 40), 2000, 1.75, 0.8, 0.8, "dark center"
        )
        far = WhiteRectangle(
            (900.0, 200.0), (865, 180, 70, 40), 2000, 1.75, 0.8, 0.9, "red center"
        )

        selected = nearest_standalone_sensor((unverified, far, near), (640.0, 360.0))

        self.assertEqual(selected, near)

    def test_detects_continuous_vertical_sheet_divider(self) -> None:
        frame = np.full((720, 1280, 3), (65, 145, 175), dtype=np.uint8)
        cv2.rectangle(frame, (608, 0), (670, 719), (205, 205, 205), -1)
        # Horizontal glare must not become a divider.
        cv2.rectangle(frame, (800, 280), (1200, 370), (230, 230, 230), -1)

        divider = detect_vertical_sheet_divider(frame)

        self.assertIsNotNone(divider)
        assert divider is not None
        self.assertAlmostEqual(divider, 639.0, delta=3.0)

    def test_edge_white_region_reports_sheet_facing_divider_edge(self) -> None:
        frame = np.full((720, 1280, 3), (65, 145, 175), dtype=np.uint8)
        cv2.rectangle(frame, (720, 0), (1279, 719), (220, 220, 220), -1)

        self.assertAlmostEqual(detect_vertical_sheet_divider(frame), 720.0, delta=2.0)

    def test_uses_horizontal_companion_to_reject_wrong_physical_column(self) -> None:
        left = WhiteRectangle((138.0, 134.0), (103, 114, 70, 40), 1000, 1.75, 0.4, 0.9)
        right = WhiteRectangle((660.0, 145.0), (625, 125, 70, 40), 1000, 1.75, 0.4, 0.9)
        candidates = (left, right)

        self.assertTrue(candidate_matches_sheet_column(left, candidates, 1, (720, 1280, 3)))
        self.assertFalse(candidate_matches_sheet_column(right, candidates, 1, (720, 1280, 3)))
        self.assertFalse(candidate_matches_sheet_column(left, candidates, 2, (720, 1280, 3)))
        self.assertTrue(candidate_matches_sheet_column(right, candidates, 2, (720, 1280, 3)))

    def test_column_gate_allows_isolated_candidate_when_companion_is_offscreen(self) -> None:
        target = WhiteRectangle((640.0, 30.0), (605, 10, 70, 40), 1000, 1.75, 0.4, 0.9)

        self.assertTrue(candidate_matches_sheet_column(target, (target,), 1, (720, 1280, 3)))
        self.assertTrue(candidate_matches_sheet_column(target, (target,), 2, (720, 1280, 3)))

    def test_detects_wide_white_grid_and_rejects_small_squares(self) -> None:
        frame = np.full((720, 1024, 3), (70, 150, 175), dtype=np.uint8)
        for row in range(4):
            y = 95 + row * 145
            cv2.rectangle(frame, (455, y), (525, y + 42), (180, 180, 180), -1)
            cv2.rectangle(frame, (486, y + 12), (494, y + 31), (65, 65, 75), -1)
            cv2.rectangle(frame, (350, y + 5), (382, y + 36), (190, 190, 190), -1)

        candidates = detect_large_white_rectangles(frame)
        grid = detect_white_rectangle_grid(frame)

        self.assertEqual(len(candidates), 4)
        self.assertIsNotNone(grid)
        assert grid is not None
        self.assertEqual(len(grid.rectangles), 4)
        self.assertAlmostEqual(grid.row_pitch_px, 145.0)

    def test_requires_multiple_regularly_spaced_rectangles(self) -> None:
        frame = np.full((720, 1024, 3), (70, 150, 175), dtype=np.uint8)
        cv2.rectangle(frame, (455, 100), (525, 142), (180, 180, 180), -1)

        self.assertIsNone(detect_white_rectangle_grid(frame))

    def test_red_inserts_anchor_housings_when_glare_splits_white_components(self) -> None:
        frame = np.full((720, 1024, 3), (70, 150, 175), dtype=np.uint8)
        for row in range(4):
            center_x = 510 - row * 2
            center_y = 115 + row * 145
            cv2.rectangle(frame, (center_x - 38, center_y - 22), (center_x + 38, center_y + 22), (190, 190, 190), -1)
            cv2.line(frame, (center_x - 38, center_y), (center_x + 38, center_y), (245, 245, 245), 7)
            cv2.rectangle(frame, (center_x - 5, center_y - 13), (center_x + 5, center_y + 13), (55, 35, 95), -1)

        anchors = detect_red_centered_white_rectangles(frame)
        candidates = detect_white_rectangle_candidates(frame)
        grid = detect_white_rectangle_grid(frame)

        self.assertEqual(len(anchors), 4)
        self.assertEqual(len(candidates), 4)
        self.assertIsNotNone(grid)
        assert grid is not None
        self.assertEqual(len(grid.rectangles), 4)
        self.assertAlmostEqual(grid.row_pitch_px, 145.0, delta=0.5)
        self.assertTrue(
            all(item.detection_source in {"geometry center", "dark center"} for item in grid.rectangles)
        )

    def test_extracts_two_columns_without_switching_to_the_stronger_one(self) -> None:
        frame = np.full((720, 1280, 3), (70, 150, 175), dtype=np.uint8)
        for column_x in (410, 930):
            for row in range(4):
                center_y = 105 + row * 150
                cv2.rectangle(frame, (column_x - 36, center_y - 21), (column_x + 36, center_y + 21), (190, 190, 190), -1)
                cv2.rectangle(frame, (column_x - 5, center_y - 13), (column_x + 5, center_y + 13), (55, 35, 95), -1)

        candidates = detect_white_rectangle_candidates(frame)
        grids = find_vertical_rectangle_grids(candidates, frame.shape)

        self.assertEqual(len(grids), 2)
        self.assertEqual([len(grid.rectangles) for grid in grids], [4, 4])
        self.assertLess(grids[0].rectangles[0].center_px[0], grids[1].rectangles[0].center_px[0])

    def test_rejects_false_half_pitch_lattice_from_intermediate_features(self) -> None:
        frame = np.full((720, 1024, 3), (70, 150, 175), dtype=np.uint8)
        for center_y in (100, 250, 400, 550):
            cv2.rectangle(frame, (470, center_y - 20), (548, center_y + 20), (190, 190, 190), -1)
            cv2.rectangle(frame, (504, center_y - 12), (514, center_y + 12), (55, 35, 95), -1)
        for center_y in (175, 325, 475):
            cv2.rectangle(frame, (472, center_y - 18), (546, center_y + 18), (185, 185, 185), -1)
            cv2.rectangle(frame, (504, center_y - 11), (514, center_y + 11), (55, 35, 95), -1)

        grid = detect_white_rectangle_grid(frame)

        self.assertIsNotNone(grid)
        assert grid is not None
        self.assertAlmostEqual(grid.row_pitch_px, 150.0, delta=2.0)

    def test_reconstructs_one_missing_bottom_row_from_five_row_survey(self) -> None:
        frame = np.full((720, 1024, 3), (70, 150, 175), dtype=np.uint8)
        for center_y in (35, 190, 345, 500):
            cv2.rectangle(frame, (470, center_y - 20), (548, center_y + 20), (190, 190, 190), -1)
            cv2.rectangle(frame, (504, center_y - 12), (514, center_y + 12), (55, 35, 95), -1)
        candidates = detect_white_rectangle_candidates(frame)
        grid = find_vertical_rectangle_grids(candidates, frame.shape)[0]

        centers, missing_index = expand_vertical_grid_centers(grid, frame.shape)

        self.assertEqual(missing_index, (4,))
        self.assertEqual(centers.shape, (5, 2))
        self.assertAlmostEqual(centers[4, 1], 655.0, delta=3.0)

    def test_reconstructs_two_missing_bottom_rows_with_full_height_prior(self) -> None:
        frame = np.full((720, 1024, 3), (70, 150, 175), dtype=np.uint8)
        for center_y in (36, 190, 344):
            cv2.rectangle(frame, (470, center_y - 20), (548, center_y + 20), (190, 190, 190), -1)
            cv2.rectangle(frame, (504, center_y - 12), (514, center_y + 12), (55, 35, 95), -1)
        grid = find_vertical_rectangle_grids(detect_white_rectangle_candidates(frame), frame.shape)[0]

        centers, missing_indices = expand_vertical_grid_centers(grid, frame.shape)

        self.assertEqual(missing_indices, (3, 4))
        self.assertAlmostEqual(centers[3, 1], 498.0, delta=5.0)
        self.assertAlmostEqual(centers[4, 1], 652.0, delta=5.0)


if __name__ == "__main__":
    unittest.main()
