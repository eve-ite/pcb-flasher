import queue
import threading
import unittest
from types import SimpleNamespace

from factory_programmer import ProgramClassification, ProgramResult
from pcb_flasher import FactoryRunPaused, PcbFlasherApp


def outcome(classification: ProgramClassification) -> ProgramResult:
    return ProgramResult(
        classification=classification,
        return_code=0 if classification is ProgramClassification.PASS else 1,
        final_line=(
            "PROVISION PASS image_sha256=7c360bc7 otp=skipped"
            if classification is ProgramClassification.PASS
            else "PROVISION FAIL step=verify reason=read_flash-failed"
        ),
        step=None if classification is ProgramClassification.PASS else "verify",
        reason=None if classification is ProgramClassification.PASS else "read_flash-failed",
        image_sha256_prefix=(
            "7c360bc7" if classification is ProgramClassification.PASS else None
        ),
        otp_state="skipped" if classification is ProgramClassification.PASS else None,
        output="factory output\n",
        duration_s=1.0,
    )


class FakeCnc:
    def __init__(self) -> None:
        self.position = [12.0, 34.0, -16.0]
        self.z_moves: list[tuple[float, float, float]] = []
        self.connected = True

    def query_status(self):
        return {"state": "Idle", "MPos": tuple(self.position)}

    def move_z(self, z_mm, _feed):
        self.position[2] = float(z_mm)
        self.z_moves.append(tuple(self.position))

    def clear_cancel(self):
        pass

    def resume(self):
        pass


class FakeProgrammer:
    def __init__(self, results):
        self.results = list(results)
        self.preflights = 0

    def program(self, _pcb, _attempt):
        return self.results.pop(0)

    def preflight(self):
        self.preflights += 1


def make_app(results) -> PcbFlasherApp:
    app = object.__new__(PcbFlasherApp)
    app.cnc = FakeCnc()
    app.factory_programmer = FakeProgrammer(results)
    app.flash_sequence_route = app._bottom_left_flash_route()
    app.automatic_pause_requested = threading.Event()
    app.automatic_cancel_requested = threading.Event()
    app.automatic_pause_condition = threading.Condition()
    app.closing_event = threading.Event()
    app.programmer_active = False
    app.ui_queue = queue.Queue()
    app._queue_log = lambda _message: None
    app._factory_target_failures = lambda _pcb: 0
    app._checkpoint_factory_active = lambda *_args, **_kwargs: None
    invocation = iter(range(1, 100))
    app._start_factory_attempt = lambda *_args: next(invocation)
    app._finish_factory_attempt = lambda *_args: None
    app._pause_factory_run = lambda *_args, **_kwargs: None
    return app


class ProductionRetryTests(unittest.TestCase):
    def test_target_failure_retracts_and_retries_at_exact_same_xy(self) -> None:
        app = make_app(
            [
                outcome(ProgramClassification.TARGET_FAILURE),
                outcome(ProgramClassification.PASS),
            ]
        )

        result = app._program_pcb_with_retry(1, 0, -23.7)

        self.assertTrue(result["passed"])
        self.assertTrue(result["contact_active"])
        self.assertEqual(
            app.cnc.z_moves,
            [(12.0, 34.0, -23.7), (12.0, 34.0, -16.0), (12.0, 34.0, -23.7)],
        )
        self.assertEqual(app.factory_programmer.preflights, 1)

    def test_two_target_failures_retract_and_return_terminal_failure(self) -> None:
        app = make_app(
            [
                outcome(ProgramClassification.TARGET_FAILURE),
                outcome(ProgramClassification.TARGET_FAILURE),
            ]
        )

        result = app._program_pcb_with_retry(1, 4, -23.7)

        self.assertFalse(result["passed"])
        self.assertFalse(result["contact_active"])
        self.assertEqual(
            app.cnc.z_moves,
            [
                (12.0, 34.0, -23.7),
                (12.0, 34.0, -16.0),
                (12.0, 34.0, -23.7),
                (12.0, 34.0, -16.0),
            ],
        )

    def test_infrastructure_failure_retracts_and_leaves_pcb_pending(self) -> None:
        app = make_app([outcome(ProgramClassification.INFRASTRUCTURE_FAILURE)])

        with self.assertRaises(FactoryRunPaused):
            app._program_pcb_with_retry(1, 2, -23.7)

        self.assertEqual(
            app.cnc.z_moves,
            [(12.0, 34.0, -23.7), (12.0, 34.0, -16.0)],
        )


if __name__ == "__main__":
    unittest.main()
