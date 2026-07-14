import unittest
from pathlib import Path

from config import load_config
from grbl import GrblController


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RecordingGrbl(GrblController):
    def __init__(self) -> None:
        config = load_config(PROJECT_ROOT / "config.json")
        super().__init__(config.cnc)
        self.commands: list[str] = []
        self.cancel_event.clear()

    def send_line(self, command: str) -> None:
        self.commands.append(command)

    def wait_for_idle(self) -> None:
        pass

    def _write_realtime(self, payload: bytes, description: str, *, log_write: bool = True) -> None:
        self.commands.append(payload.decode("latin-1"))


class RecoveryGrbl(RecordingGrbl):
    def __init__(self, states: list[str]) -> None:
        super().__init__()
        self.states = iter(states)

    def query_status(self) -> dict[str, object]:
        return {"state": next(self.states)}


class FakeSerial:
    def __init__(self) -> None:
        self.is_open = True
        self.writes: list[bytes] = []

    def write(self, payload: bytes) -> None:
        self.writes.append(payload)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False


class GrblCommandTests(unittest.TestCase):
    def test_moves_force_absolute_metric_mode(self) -> None:
        controller = RecordingGrbl()

        controller.move_xy(12.5, -4.0, 800)
        controller.move_relative_xy(10.0, -2.0, 500)
        controller.move_z(5.0, 200)

        self.assertEqual(
            controller.commands,
            [
                "G90 G21 G1 X12.5000 Y-4.0000 F800.0",
                "$J=G91 G21 X10.0000 Y-2.0000 F500.0",
                "G90 G21 G1 Z5.0000 F200.0",
            ],
        )

    def test_resume_uses_grbl_cycle_start_character(self) -> None:
        controller = RecordingGrbl()
        controller.resume()
        self.assertEqual(controller.commands, ["~"])

    def test_keyboard_style_xyz_jog_is_relative(self) -> None:
        controller = RecordingGrbl()
        controller.jog_relative(x_mm=1.0, y_mm=-2.0, z_mm=0.5, feed_mm_min=500)
        self.assertEqual(controller.commands, ["$J=G91 G21 X1.0000 Y-2.0000 Z0.5000 F500.0"])

    def test_continuous_diagonal_jog_does_not_wait_for_idle(self) -> None:
        controller = RecordingGrbl()

        controller.start_continuous_jog(
            x_direction=1,
            y_direction=-1,
            travel_mm=100.0,
            feed_mm_min=1200.0,
        )

        self.assertEqual(
            controller.commands,
            ["$J=G91 G21 X100.0000 Y-100.0000 F1200.0"],
        )

    def test_keyboard_jog_cancel_does_not_send_feed_hold(self) -> None:
        controller = RecordingGrbl()

        controller.cancel_jog()

        self.assertEqual(controller.commands, ["\x85"])

    def test_keyboard_jog_recovery_cancels_lingering_jog(self) -> None:
        controller = RecoveryGrbl(["Jog", "Idle"])

        controller.recover_jog_idle()

        self.assertEqual(controller.commands, ["\x85"])

    def test_keyboard_jog_recovery_releases_lingering_hold(self) -> None:
        controller = RecoveryGrbl(["Hold:0", "Idle"])

        controller.recover_jog_idle()

        self.assertEqual(controller.commands, ["~"])

    def test_clean_disconnect_preserves_grbl_coordinate_frame(self) -> None:
        controller = RecordingGrbl()
        serial_port = FakeSerial()
        controller.serial_port = serial_port  # type: ignore[assignment]

        controller.disconnect()

        self.assertEqual(serial_port.writes, [b"\x85"])

    def test_unsafe_disconnect_soft_resets_controller(self) -> None:
        controller = RecordingGrbl()
        serial_port = FakeSerial()
        controller.serial_port = serial_port  # type: ignore[assignment]

        controller.disconnect(reset_controller=True)

        self.assertEqual(serial_port.writes, [b"\x85", b"!", b"\x18"])


if __name__ == "__main__":
    unittest.main()
