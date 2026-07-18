import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from config import load_config
from grbl import GrblController, GrblError, choose_serial_port


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RecordingGrbl(GrblController):
    def __init__(self) -> None:
        config = load_config(PROJECT_ROOT / "config.json")
        super().__init__(config.cnc)
        self.commands: list[str] = []
        self.idle_waits = 0
        self.cancel_event.clear()

    def send_line(self, command: str) -> None:
        self.commands.append(command)

    def wait_for_idle(self) -> None:
        self.idle_waits += 1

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


class BrokenWriteSerial(FakeSerial):
    def write(self, payload: bytes) -> None:
        raise OSError(6, "Device not configured")


class GrblCommandTests(unittest.TestCase):
    def test_auto_port_selection_rejects_jlink_and_uses_ch340_cnc(self) -> None:
        ports = [
            SimpleNamespace(
                device="/dev/cu.usbmodem0004830764951",
                description="J-Link",
                manufacturer="SEGGER",
                product="J-Link",
                hwid="USB VID:PID=1366:0105 SER=000483076495",
            ),
            SimpleNamespace(
                device="/dev/cu.usbserial-1130",
                description="USB Serial",
                manufacturer=None,
                product="USB Serial",
                hwid="USB VID:PID=1A86:7523",
            ),
        ]
        with patch("grbl.list_ports.comports", return_value=ports):
            self.assertEqual(choose_serial_port("auto"), "/dev/cu.usbserial-1130")

    def test_explicit_port_is_never_replaced_by_auto_selection(self) -> None:
        with patch("grbl.list_ports.comports", return_value=[]):
            self.assertEqual(
                choose_serial_port("/dev/cu.custom-grbl"),
                "/dev/cu.custom-grbl",
            )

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

    def test_saved_z_pose_can_be_rebased_without_motion(self) -> None:
        controller = RecordingGrbl()

        controller.set_work_z(-8.0)

        self.assertEqual(controller.commands, ["G10 L20 P1 Z-8.0000"])
        self.assertEqual(controller.idle_waits, 0)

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

    def test_relative_path_queues_all_segments_before_one_idle_wait(self) -> None:
        controller = RecordingGrbl()

        controller.move_queued_relative_path(
            [
                (0.0, 0.0, 1.5, 400.0),
                (12.0, -9.0, 6.0, 1077.0),
                (8.0, -6.0, 0.0, 1000.0),
            ]
        )

        self.assertEqual(
            controller.commands,
            [
                "G91 G21 G1 Z1.5000 F400.0",
                "G91 G21 G1 X12.0000 Y-9.0000 Z6.0000 F1077.0",
                "G91 G21 G1 X8.0000 Y-6.0000 F1000.0",
            ],
        )
        self.assertEqual(controller.idle_waits, 1)

    def test_keyboard_jog_cancel_does_not_send_feed_hold(self) -> None:
        controller = RecordingGrbl()

        controller.cancel_jog()

        self.assertEqual(controller.commands, ["\x85"])
        self.assertFalse(controller.cancel_event.is_set())

    def test_keyboard_recovery_does_not_clear_operation_cancel(self) -> None:
        controller = RecoveryGrbl(["Idle"])
        controller.cancel_event.set()

        controller.recover_jog_idle()

        self.assertTrue(controller.cancel_event.is_set())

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

    def test_transport_write_error_invalidates_stale_open_port(self) -> None:
        controller = GrblController(load_config(PROJECT_ROOT / "config.json").cnc)
        serial_port = BrokenWriteSerial()
        controller.serial_port = serial_port  # type: ignore[assignment]
        controller.port_name = "/dev/cu.usbserial-test"

        with self.assertRaisesRegex(GrblError, "Device not configured"):
            controller.send_line("G21")

        self.assertFalse(controller.connected)
        self.assertIsNone(controller.serial_port)
        self.assertIsNone(controller.port_name)
        self.assertFalse(serial_port.is_open)


if __name__ == "__main__":
    unittest.main()
