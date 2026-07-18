import json
import tempfile
import unittest
from pathlib import Path

from pcb_flasher import PcbFlasherApp


class DisconnectCheckpointTests(unittest.TestCase):
    @staticmethod
    def _app(root: Path) -> PcbFlasherApp:
        app = object.__new__(PcbFlasherApp)
        app.config_path = root / "config.json"
        return app

    @staticmethod
    def _write_anchor(
        root: Path,
        *,
        sheet_number: int | None = 2,
        current: tuple[float, float, float] = (68.643, -96.751, -0.013),
        origin: tuple[float, float] = (5.189, 64.085),
        sequence_number: int = 20,
    ) -> None:
        payload = {
            "coordinate_frame_preserved": True,
            "checkpoint_reason": "disconnect",
            "coordinate_reference_type": "aruco_id_2",
            "current_machine_mpos_mm": list(current),
            "aruco_origin_mpos_xy_mm": list(origin),
            "sequence_number": sequence_number,
            "saved_at": "2026-07-15T13:00:00-0700",
        }
        if sheet_number is not None:
            payload["sheet_number"] = sheet_number
        (root / "last_machine_position.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    @staticmethod
    def _sequence(
        sheet_number: int,
        *,
        current: tuple[float, float, float] = (68.643, -96.751, -0.013),
        origin: tuple[float, float] = (5.189, 64.085),
        sequence_number: int = 20,
    ) -> dict[str, object]:
        return {
            "sheet_number": sheet_number,
            "current_sequence_number": sequence_number,
            "current_machine_mpos_mm": list(current),
            "aruco_origin_mpos_xy_mm": list(origin),
        }

    def test_disconnect_save_is_frame_preserving_and_records_sheet_number(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = self._app(root)
            app.saved_flash_sequence = {
                "sheet_number": 2,
                "coordinate_reference_type": "aruco_id_2",
                "aruco_origin_mpos_xy_mm": [5.189, 64.085],
                "current_sequence_number": 20,
                "last_completed_sequence_number": 20,
            }
            app.flash_sequence_index = None
            app.motion_only_run_in_progress = False
            app.z_work_offset_mpos_mm = 15.987

            app._save_last_machine_position_unlocked(
                (68.643, -96.751, -0.013), "disconnect"
            )

            payload = json.loads(
                (root / "last_machine_position.json").read_text(encoding="utf-8")
            )
            self.assertTrue(payload["coordinate_frame_preserved"])
            self.assertEqual(payload["checkpoint_reason"], "disconnect")
            self.assertEqual(payload["sheet_number"], 2)
            self.assertEqual(payload["sequence_number"], 20)
            self.assertEqual(
                payload["current_machine_mpos_mm"], [68.643, -96.751, -0.013]
            )
            self.assertEqual(payload["z_work_offset_mpos_mm"], 15.987)
            self.assertAlmostEqual(payload["work_z_mm"], -16.0)

    def test_clean_close_anchor_accepts_disconnect_for_explicit_sheet_two(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = self._app(root)
            self._write_anchor(root, sheet_number=2)
            sequence = self._sequence(2)
            app._load_saved_flash_sequence = (
                lambda sheet_number=None: sequence if sheet_number == 2 else None
            )

            anchor = app._load_clean_close_anchor()

            self.assertIsNotNone(anchor)
            assert anchor is not None
            self.assertEqual(anchor["sheet_number"], 2)
            self.assertEqual(anchor["checkpoint_reason"], "disconnect")
            self.assertEqual(
                anchor["saved_anchor_mpos_mm"], (68.643, -96.751, -0.013)
            )
            self.assertEqual(anchor["old_aruco_origin_xy_mm"], (5.189, 64.085))
            self.assertAlmostEqual(
                anchor["saved_z_work_offset_mpos_mm"], 15.987
            )

    def test_clean_close_anchor_infers_sheet_two_for_legacy_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = self._app(root)
            self._write_anchor(root, sheet_number=None)
            sequences = {
                1: self._sequence(1, origin=(90.504, 63.525)),
                2: self._sequence(2),
            }
            app._load_saved_flash_sequence = lambda sheet_number=None: sequences.get(
                sheet_number
            )

            anchor = app._load_clean_close_anchor()

            self.assertIsNotNone(anchor)
            assert anchor is not None
            self.assertEqual(anchor["sheet_number"], 2)

    def test_explicit_sheet_two_anchor_rejects_mismatched_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = self._app(root)
            self._write_anchor(root, sheet_number=2)
            sequences = {
                # Sheet 1 happens to match, but an explicit Sheet 2 checkpoint
                # must never fall back to a different coordinate frame.
                1: self._sequence(1),
                2: self._sequence(2, current=(69.0, -96.751, -0.013)),
            }
            app._load_saved_flash_sequence = lambda sheet_number=None: sequences.get(
                sheet_number
            )

            self.assertIsNone(app._load_clean_close_anchor())


if __name__ == "__main__":
    unittest.main()
