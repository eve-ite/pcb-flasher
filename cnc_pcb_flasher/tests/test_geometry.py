import math
import tempfile
import unittest
from pathlib import Path

from geometry import fit_rigid_transform, load_transform


class GeometryTests(unittest.TestCase):
    def test_fits_rotation_and_translation(self) -> None:
        theta = math.radians(2.5)
        cosine = math.cos(theta)
        sine = math.sin(theta)

        def actual(point: tuple[float, float]) -> tuple[float, float]:
            return (
                cosine * point[0] - sine * point[1] + 3.2,
                sine * point[0] + cosine * point[1] - 1.7,
            )

        nominal = [(0.0, 0.0), (20.0, 0.0), (0.0, 30.0), (20.0, 30.0)]
        pairs = [(f"A{index}", point, actual(point)) for index, point in enumerate(nominal)]
        result = fit_rigid_transform("A", pairs, outlier_threshold_mm=0.05)

        self.assertAlmostEqual(result.transform.theta_rad, theta, places=10)
        self.assertAlmostEqual(result.transform.tx_mm, 3.2, places=10)
        self.assertAlmostEqual(result.transform.ty_mm, -1.7, places=10)
        self.assertAlmostEqual(result.rms_error_mm, 0.0, places=10)

    def test_rejects_bad_measurement_before_final_least_squares_fit(self) -> None:
        nominal = [(float(x * 10), float(y * 12)) for y in range(4) for x in range(5)]
        pairs = [
            (f"A{index + 1:02d}", point, (point[0] + 1.25, point[1] - 0.75))
            for index, point in enumerate(nominal)
        ]
        board_id, point, measured = pairs[7]
        pairs[7] = (board_id, point, (measured[0] + 5.0, measured[1] - 4.0))

        result = fit_rigid_transform("A", pairs, outlier_threshold_mm=0.2)

        self.assertAlmostEqual(result.transform.tx_mm, 1.25, places=8)
        self.assertAlmostEqual(result.transform.ty_mm, -0.75, places=8)
        self.assertEqual(sum(item.inlier for item in result.residuals), 19)
        self.assertFalse(result.residuals[7].inlier)

    def test_transform_round_trip_file(self) -> None:
        pairs = [
            ("B01", (0.0, 0.0), (2.0, 3.0)),
            ("B02", (10.0, 0.0), (12.0, 3.0)),
            ("B03", (0.0, 10.0), (2.0, 13.0)),
        ]
        result = fit_rigid_transform("B", pairs, outlier_threshold_mm=0.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transform.json"
            result.save(path)
            loaded = load_transform(path)
        self.assertEqual(loaded, result.transform)


if __name__ == "__main__":
    unittest.main()
