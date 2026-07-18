import queue
import unittest

from pcb_flasher import PcbFlasherApp


class LogRoutingTests(unittest.TestCase):
    def test_cnc_and_programmer_messages_use_separate_ui_channels(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.ui_queue = queue.Queue()

        app._queue_log("G1 X1")
        app._queue_programmer_log("Verify flash readback")

        self.assertEqual(app.ui_queue.get_nowait(), ("log", "G1 X1"))
        self.assertEqual(
            app.ui_queue.get_nowait(),
            ("programmer_log", "Verify flash readback"),
        )
        self.assertTrue(app.ui_queue.empty())


if __name__ == "__main__":
    unittest.main()
