import queue
import unittest
from contextlib import redirect_stdout
from io import StringIO

import serial

from cnc_arrow_control import ControllerApp, GrblConnection, preferred_serial_device


class FakeSerial:
    def __init__(self) -> None:
        self.is_open = True
        self.writes: list[bytes] = []
        self.flush_count = 0

    def write(self, payload: bytes) -> None:
        self.writes.append(payload)

    def flush(self) -> None:
        self.flush_count += 1

    def close(self) -> None:
        self.is_open = False


class FailingSerial(FakeSerial):
    def write(self, payload: bytes) -> None:
        raise serial.SerialException("test failure")


class GrblConnectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.logs: queue.Queue[str] = queue.Queue()
        self.connection = GrblConnection(self.logs)
        self.serial = FakeSerial()
        self.connection.serial_port = self.serial

    def drain_logs(self) -> list[str]:
        messages = []
        while not self.logs.empty():
            messages.append(self.logs.get_nowait())
        return messages

    def test_jog_writes_relative_metric_command(self) -> None:
        sent = self.connection.jog(x=-1.25, y=2.5, feed=600)

        self.assertTrue(sent)
        self.assertEqual(
            self.serial.writes,
            [b"$J=G91 G21 X-1.2500 Y2.5000 F600\n"],
        )
        self.assertEqual(self.serial.flush_count, 1)

    def test_realtime_controls_use_exact_grbl_bytes(self) -> None:
        self.assertTrue(self.connection.feed_hold())
        self.assertTrue(self.connection.cancel_jog())
        self.assertTrue(self.connection.soft_reset())

        self.assertEqual(self.serial.writes, [b"!", b"\x85", b"\x18"])

    def test_empty_jog_is_ignored(self) -> None:
        self.assertFalse(self.connection.jog())
        self.assertEqual(self.serial.writes, [])

    def test_disconnected_write_is_rejected(self) -> None:
        self.connection.serial_port = None

        self.assertFalse(self.connection.feed_hold())
        self.assertIn("Not connected", self.drain_logs())

    def test_serial_write_error_is_reported(self) -> None:
        self.connection.serial_port = FailingSerial()

        self.assertFalse(self.connection.cancel_jog())
        self.assertIn("Serial write error: test failure", self.drain_logs())

    def test_disconnect_cancels_motion_before_closing(self) -> None:
        self.connection.disconnect()

        self.assertEqual(self.serial.writes, [b"\x85"])
        self.assertFalse(self.serial.is_open)
        self.assertIsNone(self.connection.serial_port)

    def test_limit_press_prints_once_until_released(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            self.connection._handle_grbl_line("<Idle|MPos:0,0,0|Pn:Z>")
            self.connection._handle_grbl_line("<Idle|MPos:0,0,0|Pn:Z>")
            self.connection._handle_grbl_line("<Idle|MPos:0,0,0>")
            self.connection._handle_grbl_line("<Idle|MPos:0,0,0|Pn:Z>")

        self.assertEqual(output.getvalue().count("LIMIT SWITCH PRESSED: Z"), 2)
        self.assertEqual(
            self.drain_logs(),
            ["LIMIT SWITCH PRESSED: Z", "LIMIT SWITCH PRESSED: Z"],
        )

    def test_usb_serial_is_preferred_over_macos_pseudo_ports(self) -> None:
        class Port:
            def __init__(self, device: str) -> None:
                self.device = device

        ports = [
            Port("/dev/cu.debug-console"),
            Port("/dev/cu.Bluetooth-Incoming-Port"),
            Port("/dev/cu.usbserial-130"),
        ]
        self.assertEqual(preferred_serial_device(ports), "/dev/cu.usbserial-130")

    def test_escape_repeat_is_suppressed_and_release_clears_key(self) -> None:
        app = ControllerApp.__new__(ControllerApp)
        app.grbl = self.connection
        app.active_realtime_keys = set()

        self.assertEqual(
            app._on_realtime_press(None, "escape", self.connection.feed_hold),
            "break",
        )
        self.assertEqual(
            app._on_realtime_press(None, "escape", self.connection.feed_hold),
            "break",
        )
        self.assertEqual(
            app._on_realtime_release(None, "escape", self.connection.cancel_jog),
            "break",
        )

        self.assertEqual(self.serial.writes, [b"!", b"\x85"])
        self.assertEqual(app.active_realtime_keys, set())


if __name__ == "__main__":
    unittest.main()
