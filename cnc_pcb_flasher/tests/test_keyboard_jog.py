import threading
import unittest
from collections import deque
from types import SimpleNamespace

from pcb_flasher import PcbFlasherApp


class KeyboardJogTests(unittest.TestCase):
    @staticmethod
    def _value(value):
        return SimpleNamespace(get=lambda: value)

    def test_key_release_only_updates_held_state(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.jog_release_after_ids = {}
        app.jog_release_times = {}
        app.pressed_jog_keys = {
            "Up": (0, 1, 0),
            "Right": (1, 0, 0),
        }
        app.jog_step_var = self._value(5.0)
        app.jog_feed_var = self._value(1000)
        app.keyboard_hold_active = False
        app.keyboard_chord_active = True
        app.keyboard_tap_committed = False
        app.keyboard_hold_after_id = None
        queued = []
        app._enqueue_keyboard_tap = lambda vector, step, feed: queued.append(
            (vector, step, feed)
        )

        app._finalize_jog_key_release("Right")
        app._finalize_jog_key_release("Up")

        self.assertEqual(queued, [])
        self.assertEqual(app.pressed_jog_keys, {})
        self.assertFalse(app.keyboard_chord_active)

    def test_releasing_continuous_diagonal_does_not_cancel_or_revector(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.jog_release_after_ids = {}
        app.jog_release_times = {}
        app.pressed_jog_keys = {
            "Up": (0, 1, 0),
            "Right": (1, 0, 0),
        }
        app.jog_step_var = self._value(5.0)
        app.jog_feed_var = self._value(1000)
        app.keyboard_hold_active = True
        app.keyboard_chord_active = True
        app.keyboard_tap_committed = False
        app.keyboard_jog_heartbeat = 0.0
        app.keyboard_jogging = True
        app.operation_var = SimpleNamespace(set=lambda _value: None)
        app._ensure_keyboard_jog_thread = lambda: None
        restarts = []
        stops = []
        app._restart_keyboard_jog = lambda step, feed, **kwargs: restarts.append(
            (app._current_jog_vector(), step, feed, kwargs)
        )
        app._publish_keyboard_jog_stop_request = lambda **kwargs: stops.append(kwargs)

        app._finalize_jog_key_release("Right")
        app._finalize_jog_key_release("Up")

        self.assertEqual(restarts, [])
        self.assertEqual(stops, [])

    def test_rapid_taps_are_queued_instead_of_collapsed(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.keyboard_jog_condition = threading.Condition()
        app.keyboard_jog_generation = 0
        app.keyboard_cancel_epoch = 0
        app.keyboard_tap_queue = deque()
        app.keyboard_jog_request = (0, 0, 0, 1.0, 1000, 0, False, 0)
        app.keyboard_jogging = False
        app.operation_var = SimpleNamespace(set=lambda _value: None)
        app._refresh_keyboard_focus_status = lambda: None
        app._update_button_states = lambda: None
        app._ensure_keyboard_jog_thread = lambda: None

        app._enqueue_keyboard_tap((1, 0, 0), 1.0, 1000)
        app._enqueue_keyboard_tap((1, 0, 0), 1.0, 1000)

        self.assertEqual(len(app.keyboard_tap_queue), 2)
        self.assertEqual([item[5] for item in app.keyboard_tap_queue], [1, 2])
        self.assertEqual([item[6] for item in app.keyboard_tap_queue], [0, 0])

    def test_stopped_continuous_generation_is_rejected_before_dispatch(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.keyboard_jog_condition = threading.Condition()
        app.keyboard_cancel_epoch = 2
        app.keyboard_jog_request = (0, 0, 0, 1.0, 1000, 8, False, 2)

        self.assertFalse(app._keyboard_request_is_current(7, 1, continuous=True))

    def test_fifo_taps_share_epoch_but_stop_invalidates_popped_tap(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.keyboard_jog_condition = threading.Condition()
        app.keyboard_cancel_epoch = 3
        app.keyboard_jog_request = (0, 0, 0, 1.0, 1000, 11, False, 3)

        self.assertTrue(app._keyboard_request_is_current(10, 3, continuous=False))
        app.keyboard_cancel_epoch = 4
        self.assertFalse(app._keyboard_request_is_current(10, 3, continuous=False))

    def test_chord_release_leaves_other_key_held_without_scheduling_motion(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.jog_release_after_ids = {}
        app.jog_release_times = {}
        app.pressed_jog_keys = {
            "Up": (0, 1, 0),
            "Right": (1, 0, 0),
        }
        app.jog_step_var = self._value(5.0)
        app.jog_feed_var = self._value(1000)
        app.keyboard_hold_active = False
        app.keyboard_chord_active = True
        app.keyboard_tap_committed = False
        app.keyboard_hold_after_id = "old"
        app.after_cancel = lambda _timer: None
        queued = []
        scheduled = []
        app._enqueue_keyboard_tap = lambda vector, step, feed: queued.append(vector)
        app._schedule_keyboard_hold_after_committed_tap = lambda: scheduled.append(
            app._current_jog_vector()
        )

        app._finalize_jog_key_release("Right")

        self.assertEqual(queued, [])
        self.assertEqual(scheduled, [])
        self.assertEqual(app.pressed_jog_keys, {"Up": (0, 1, 0)})

    def test_continuous_chunks_have_bounded_xy_and_z_travel(self) -> None:
        self.assertEqual(PcbFlasherApp._continuous_jog_travel_mm(5.0, 1, 0, 0), 2.0)
        self.assertEqual(PcbFlasherApp._continuous_jog_travel_mm(0.1, 1, 1, 0), 0.5)
        self.assertEqual(PcbFlasherApp._continuous_jog_travel_mm(5.0, 0, 0, 1), 1.0)

    def test_machine_task_barrier_invalidates_pending_keyboard_recovery(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.keyboard_dispatch_lock = threading.Lock()
        app.keyboard_jog_condition = threading.Condition()
        app.keyboard_cancel_epoch = 4
        app.keyboard_jog_generation = 12
        app.keyboard_tap_queue = deque([(1, 0, 0, 1.0, 1000, 12, 4)])
        app.keyboard_jog_request = (1, 0, 0, 1.0, 1000, 12, True, 4)
        recoveries = []
        app.cnc = SimpleNamespace(
            connected=True,
            recover_jog_idle=lambda: recoveries.append("recovered"),
        )

        app._keyboard_task_barrier(recover_active_jog=True)

        self.assertEqual(recoveries, ["recovered"])
        self.assertEqual(app.keyboard_cancel_epoch, 5)
        self.assertEqual(app.keyboard_jog_generation, 13)
        self.assertEqual(list(app.keyboard_tap_queue), [])
        self.assertFalse(app._keyboard_request_is_current(12, 4, continuous=True))


if __name__ == "__main__":
    unittest.main()
