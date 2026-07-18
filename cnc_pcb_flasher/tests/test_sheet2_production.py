import json
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from factory_programmer import (
    FactoryRunJournal,
    ProgramClassification,
    ProgramResult,
)
from pcb_flasher import (
    PcbFlasherApp,
    PositionReferenceError,
    SensorDetectionError,
    SensorTravelBudgetError,
)


def program_outcome(classification: ProgramClassification) -> ProgramResult:
    passed = classification is ProgramClassification.PASS
    return ProgramResult(
        classification=classification,
        return_code=0 if passed else 1,
        final_line=(
            "PROVISION PASS image_sha256=7c360bc7 otp=skipped"
            if passed
            else "PROVISION FAIL step=verify reason=read-flash-failed"
        ),
        step=None if passed else "verify",
        reason=None if passed else "read-flash-failed",
        image_sha256_prefix="7c360bc7" if passed else None,
        otp_state="skipped" if passed else None,
        output="factory output\n",
        duration_s=1.0,
    )


class FakeCnc:
    connected = True

    def __init__(self) -> None:
        self.position = [12.0, 34.0, -16.0]
        self.z_moves: list[tuple[float, float, float]] = []
        self.xy_moves: list[tuple[float, float]] = []
        self.dwells: list[float] = []
        self.queued_paths: list[list[tuple[float, float, float, float]]] = []

    def query_status(self):
        return {"state": "Idle", "MPos": tuple(self.position)}

    def move_z(self, z_mm, _feed):
        self.position[2] = float(z_mm)
        self.z_moves.append(tuple(self.position))

    def move_relative_xy(self, x_mm, y_mm, _feed):
        self.position[0] += float(x_mm)
        self.position[1] += float(y_mm)
        self.xy_moves.append((float(x_mm), float(y_mm)))

    def move_queued_relative_path(self, path):
        copied = [tuple(float(value) for value in waypoint) for waypoint in path]
        self.queued_paths.append(copied)
        for x_mm, y_mm, z_mm, _feed in copied:
            self.position[0] += x_mm
            self.position[1] += y_mm
            self.position[2] += z_mm

    def dwell(self, seconds):
        self.dwells.append(float(seconds))

    def clear_cancel(self):
        pass

    def resume(self):
        pass


class RecordingProgrammer:
    def __init__(self, results) -> None:
        self.repository = Path("/tmp/factory-repository")
        self.results = list(results)
        self.calls: list[tuple[int, int]] = []
        self.preflight_calls = 0

    def program(self, pcb_number: int, target_attempt: int) -> ProgramResult:
        self.calls.append((pcb_number, target_attempt))
        return self.results.pop(0)

    def preflight(self):
        self.preflight_calls += 1


class ForbiddenProgrammer:
    def program(self, *_args, **_kwargs):
        raise AssertionError("movement-only flow called FactoryProgrammer.program")

    def preflight(self):
        raise AssertionError("movement-only flow called FactoryProgrammer.preflight")


class ForbiddenJournal:
    def save(self, *_args, **_kwargs):
        raise AssertionError("movement-only flow wrote a factory journal")


def make_journal_app(root: Path) -> PcbFlasherApp:
    app = object.__new__(PcbFlasherApp)
    app.config_path = root / "config.json"
    app.factory_state_lock = threading.RLock()
    app.factory_journals = {
        sheet: FactoryRunJournal(root / app._factory_run_filename(sheet))
        for sheet in (1, 2)
    }
    app.active_factory_sheet = 1
    app.factory_journal = app.factory_journals[1]
    app.factory_run_state = None
    app.factory_programmer = RecordingProgrammer([])
    app.controller_session_id = "controller-session"
    app.flash_sequence_route = app._bottom_left_flash_route()
    return app


def make_retry_app(results) -> PcbFlasherApp:
    app = object.__new__(PcbFlasherApp)
    app.cnc = FakeCnc()
    app.factory_programmer = RecordingProgrammer(results)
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


class Sheet2ProductionTests(unittest.TestCase):
    def test_completed_batch_supplies_precise_first_sensor_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            logs = root / "factory_batch_logs"
            logs.mkdir()
            (logs / "batch_previous.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "parameters": {"sensor_to_pogo_xy_mm": [-54.0, -43.6]},
                        "sheets": {
                            "1": {"aruco_origin_mpos_xy_mm": [20.643, 123.920]}
                        },
                        "results": {
                            "1": {
                                "status": "pass",
                                "terminal_mpos_mm": [-136.189, -37.405, -8.181],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            app = object.__new__(PcbFlasherApp)
            app.config_path = root / "config.json"

            offset = app._historical_first_sensor_offset(1)

            self.assertIsNotNone(offset)
            assert offset is not None
            self.assertAlmostEqual(offset[0], -102.832)
            self.assertAlmostEqual(offset[1], -117.725)

    def test_position_seven_remains_camera_reachable(self) -> None:
        self.assertTrue(PcbFlasherApp._slot_camera_reachable(6))
        for row in range(7, 10):
            self.assertFalse(PcbFlasherApp._slot_camera_reachable(row))
        self.assertTrue(PcbFlasherApp._automatic_slot_uses_cv(6, 6))

    def test_sheet_handoff_detects_a_reset_numeric_xy_frame(self) -> None:
        self.assertAlmostEqual(
            PcbFlasherApp._xy_checkpoint_error_mm(
                (-151.793, -0.223, -0.001),
                [-151.793, -0.223, -0.001],
            ),
            0.0,
        )
        self.assertGreater(
            PcbFlasherApp._xy_checkpoint_error_mm(
                (0.0, 0.0, 0.0),
                [-151.793, -0.223, -0.001],
            ),
            150.0,
        )

    def test_batch_logs_are_distinct_and_preserve_prior_sheet_pair(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = make_journal_app(root)
            app.active_factory_batch_id = "first"
            app._write_factory_batch_payload(
                "first",
                {
                    "batch_id": "first",
                    "status": "running",
                    "sheets": {},
                    "results": {},
                    "failed_pcbs": [],
                },
            )
            app.factory_journals[1].save(
                {
                    "batch_id": "first",
                    "sheet_numbers": [1],
                    "status": "complete",
                    "next_route_index": 20,
                    "results": {"1": {"status": "pass"}},
                    "failed_pcbs": [],
                }
            )
            app.factory_journals[2].save(
                {
                    "batch_id": "first",
                    "sheet_numbers": [2],
                    "status": "complete",
                    "next_route_index": 20,
                    "results": {"21": {"status": "failed"}},
                    "failed_pcbs": [21],
                }
            )
            app._snapshot_factory_batch_log(status="complete")
            first_path = app._factory_batch_log_path("first")
            first_bytes = first_path.read_bytes()
            first = json.loads(first_bytes)
            self.assertEqual(first["failed_pcbs"], [21])
            self.assertEqual(first["passed_count"], 1)

            app.active_factory_batch_id = "second"
            app._write_factory_batch_payload(
                "second",
                {
                    "batch_id": "second",
                    "status": "starting",
                    "sheets": {},
                    "results": {},
                    "failed_pcbs": [],
                },
            )

            self.assertEqual(first_path.read_bytes(), first_bytes)
            self.assertTrue(app._factory_batch_log_path("second").exists())

    def test_next_physical_sheet_pair_advances_past_highest_recorded_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = make_journal_app(root)
            app._write_factory_batch_payload(
                "older", {"batch_id": "older", "physical_sheet_numbers": [12, 13]}
            )
            app._write_factory_batch_payload(
                "current", {"batch_id": "current", "physical_sheet_numbers": [16, 17]}
            )

            self.assertEqual(app._next_physical_sheet_numbers(), (18, 19))

    def test_saved_xyz_restore_rebases_z_without_homing_or_motion(self) -> None:
        class RestoreCnc:
            def __init__(self) -> None:
                self.position = (0.0, 0.0, 0.0)
                self.work_z = 0.0
                self.set_work_z_calls: list[float] = []

            def clear_cancel(self):
                pass

            def home_z(self):
                raise AssertionError("saved XYZ restoration must not home Z")

            def set_work_z(self, value):
                self.work_z = float(value)
                self.set_work_z_calls.append(float(value))

            def query_status(self):
                return {
                    "state": "Idle",
                    "MPos": self.position,
                    "WPos": (0.0, 0.0, self.work_z),
                }

        app = object.__new__(PcbFlasherApp)
        app.cnc = RestoreCnc()
        app.clean_close_anchor = {
            "saved_anchor_mpos_mm": (68.643, -96.751, -0.013),
            "old_aruco_origin_xy_mm": (5.189, 64.085),
            "saved_z_work_offset_mpos_mm": 15.987,
            "sheet_number": 2,
            "saved_at": "2026-07-15T13:00:00-0700",
        }
        app._sheet2_frame_ready = lambda: False
        app._show_error = lambda error: self.fail(str(error))
        captured: dict[str, object] = {}

        def run_task(_label, operation, _done):
            captured.update(operation())

        app._run_task = run_task

        app._restore_sheet2_frame_from_clean_close(
            stationary_restart_confirmed=True
        )

        self.assertEqual(app.cnc.set_work_z_calls, [-16.0])
        self.assertEqual(app.cnc.position, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(float(captured["z_offset"]), 16.0)
        self.assertEqual(captured["mpos"], (0.0, 0.0, 0.0))

    def test_physical_result_grid_matches_tray_corners(self) -> None:
        rows = PcbFlasherApp._physical_result_grid_rows()

        self.assertEqual(rows[0], (10, 10, 11, 30, 31))
        self.assertEqual(rows[-1], (1, 1, 20, 21, 40))
        self.assertEqual([row[1] for row in rows], list(range(10, 0, -1)))
        self.assertEqual([row[4] for row in rows], list(range(31, 41)))

    def test_sheet_specific_paths_and_global_numbers_are_separate(self) -> None:
        self.assertEqual(PcbFlasherApp._factory_run_filename(1), "factory_sheet1_run.json")
        self.assertEqual(PcbFlasherApp._factory_run_filename(2), "factory_sheet2_run.json")
        self.assertEqual(
            PcbFlasherApp._sequence_checkpoint_filename(1),
            "sheet1_manual_flash_sequence.json",
        )
        self.assertEqual(
            PcbFlasherApp._sequence_checkpoint_filename(2),
            "sheet2_manual_flash_sequence.json",
        )
        self.assertEqual(
            [PcbFlasherApp._global_pcb_number(2, index) for index in range(20)],
            list(range(21, 41)),
        )
        self.assertTrue(
            PcbFlasherApp._factory_state_has_remaining_payload(
                {"sheet_numbers": [2], "next_route_index": 0, "status": "running"}
            )
        )
        self.assertFalse(
            PcbFlasherApp._factory_state_has_remaining_payload(
                {"sheet_numbers": [2], "next_route_index": 20, "status": "complete"}
            )
        )
        self.assertFalse(
            PcbFlasherApp._factory_state_has_remaining_payload(
                {
                    "sheet_numbers": [1],
                    "next_route_index": 7,
                    "status": "superseded_restart",
                }
            )
        )

    def test_prepare_restart_supersedes_only_selected_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = make_journal_app(Path(directory))
            paused = {
                "status": "paused_positioning",
                "sheet_numbers": [1],
                "next_route_index": 7,
                "active": {"pcb_number": 8},
                "results": {"1": {"status": "pass"}},
            }
            sheet2 = {
                "status": "complete",
                "sheet_numbers": [2],
                "next_route_index": 20,
                "active": None,
                "results": {"21": {"status": "pass"}},
            }
            app.factory_journals[1].save(paused)
            app.factory_journals[2].save(sheet2)
            sheet2_before = app.factory_journals[2].path.read_bytes()
            app.factory_startup_conflict = False
            app.selected_reflash_pcbs = {1, 8, 21}
            messages: list[str] = []
            app._queue_log = messages.append
            refreshes: list[bool] = []
            app._refresh_pcb_results_from_journals = lambda: refreshes.append(True)

            app._prepare_factory_journals_for_restart((1,))

            restarted = app.factory_journals[1].load()
            untouched = app.factory_journals[2].load()
            assert restarted is not None and untouched is not None
            self.assertEqual(restarted["status"], "superseded_restart")
            self.assertIsNone(restarted["active"])
            self.assertFalse(app._factory_state_has_remaining_payload(restarted))
            self.assertEqual(untouched["status"], "complete")
            self.assertEqual(app.factory_journals[2].path.read_bytes(), sheet2_before)
            self.assertEqual(app.selected_reflash_pcbs, {21})
            self.assertEqual(refreshes, [True])
            self.assertTrue(any("restarting from PCB 1" in message for message in messages))

    def test_superseded_restart_results_are_hidden_from_result_grid(self) -> None:
        statuses = PcbFlasherApp._factory_pcb_statuses(
            {
                1: {
                    "status": "superseded_restart",
                    "results": {"1": {"status": "pass"}},
                    "active": None,
                },
                2: None,
            }
        )

        self.assertEqual(statuses[1], "unattempted")

    def test_completed_pair_can_be_replaced_by_next_flash_all_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = make_journal_app(Path(directory))
            app.factory_startup_conflict = False
            app.selected_reflash_pcbs = {1, 17, 21, 40}
            app._queue_log = lambda _message: None
            refreshes: list[dict[int, str]] = []
            app._refresh_pcb_result_grid_widgets = lambda: refreshes.append(
                dict(app.pcb_result_statuses)
            )
            for sheet_number, first_pcb in ((1, 1), (2, 21)):
                app.factory_journals[sheet_number].save(
                    {
                        "status": "complete",
                        "sheet_numbers": [sheet_number],
                        "next_route_index": 20,
                        "active": None,
                        "failed_pcbs": [],
                        "results": {
                            str(pcb_number): {"status": "pass"}
                            for pcb_number in range(first_pcb, first_pcb + 20)
                        },
                    }
                )

            app._prepare_factory_journals_for_restart((1, 2))

            states = {
                sheet: app.factory_journals[sheet].load() for sheet in (1, 2)
            }
            self.assertEqual(states[1]["status"], "superseded_restart")
            self.assertEqual(states[2]["status"], "superseded_restart")
            self.assertEqual(app._unfinished_factory_sheets(), [])
            self.assertTrue(
                all(status == "unattempted" for status in app.pcb_result_statuses.values())
            )
            self.assertEqual(app.selected_reflash_pcbs, set())
            self.assertTrue(refreshes)

    def test_verified_near_center_alignment_is_usable_after_camera_jitter(self) -> None:
        matrix = np.asarray(
            ((-0.1332544517, -0.0048087241), (-0.0035465395, 0.1321214325)),
            dtype=float,
        )

        usable, machine_error = PcbFlasherApp._usable_centering_alignment(
            np.asarray((3.0, -1.0), dtype=float),
            matrix,
            1.0,
            high_precision=True,
        )
        unsafe, unsafe_error = PcbFlasherApp._usable_centering_alignment(
            np.asarray((9.0, 2.0), dtype=float),
            matrix,
            1.0,
            high_precision=True,
        )

        self.assertTrue(usable)
        self.assertLessEqual(machine_error, 0.50)
        self.assertFalse(unsafe)
        self.assertGreater(unsafe_error, 0.50)

    def test_off_center_regression_keeps_correcting_until_centered(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app._require_vision_z = lambda: None
        app.xy_motion_calibration = SimpleNamespace(
            pixel_to_head_mm=((0.1, 0.0), (0.0, 0.1))
        )
        app.config = SimpleNamespace(motion=SimpleNamespace(xy_feed_mm_min=1000.0))
        app.cnc = FakeCnc()
        app._queue_log = lambda _message: None
        observations = iter(
            (
                (np.asarray((40.0, 50.0)), np.zeros(2), (100, 100), 20, -1),
                (np.asarray((34.0, 50.0)), np.zeros(2), (100, 100), 20, -1),
                (np.asarray((49.5, 50.0)), np.zeros(2), (100, 100), 20, -1),
            )
        )
        app._observe_stable_pcb_target = lambda *_args, **_kwargs: next(observations)

        result = app._center_pcb_target_operation(
            maximum_total_mm=12.0,
            positive_y_limit_mm=12.0,
            allow_isolated_near_reference=True,
            high_precision=True,
        )

        self.assertEqual(len(app.cnc.xy_moves), 2)
        self.assertEqual(result["error_px"], (0.5, 0.0))

    def test_initial_budget_failure_marks_saved_reference_invalid(self) -> None:
        self.assertTrue(
            PcbFlasherApp._factory_position_reference_invalid(
                {
                    "status": "paused_reference",
                    "next_route_index": 0,
                }
            )
        )
        self.assertTrue(
            PcbFlasherApp._factory_position_reference_invalid(
                {
                    "status": "paused_positioning",
                    "next_route_index": 0,
                    "pause_reason": (
                        "Production positioning paused: PCB centering exceeded its "
                        "verified in-frame travel budget (10.0 mm)."
                    ),
                    "active": {"attempts_started": 0},
                }
            )
        )
        self.assertFalse(
            PcbFlasherApp._factory_position_reference_invalid(
                {
                    "status": "paused_positioning",
                    "next_route_index": 4,
                    "pause_reason": "different positioning problem",
                    "active": {"attempts_started": 1},
                }
            )
        )

    def test_begin_sheet2_journal_sets_active_pcb21_without_touching_sheet1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = make_journal_app(root)
            sheet1_payload = {
                "status": "complete",
                "sheet_numbers": [1],
                "next_route_index": 20,
                "results": {"1": {"status": "pass"}},
            }
            app.factory_journals[1].save(sheet1_payload)
            sheet1_before = app.factory_journals[1].path.read_bytes()

            app._begin_factory_run_state(
                2,
                aruco_origin=(87.524, 161.266),
                start_offset=(37.476, -131.266),
                flash_offset=(-54.0, -43.6),
                flash_z=-23.7,
                current_mpos=(0.0, 0.0, -0.01),
                run_plan=(2,),
            )

            self.assertEqual(app.factory_journals[1].path.read_bytes(), sheet1_before)
            saved = app.factory_journals[2].load()
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved["sheet_numbers"], [2])
            self.assertEqual(saved["run_plan"], [2])
            self.assertEqual(saved["next_route_index"], 0)
            self.assertEqual(saved["results"], {})
            self.assertEqual(
                saved["active"],
                {
                    "sheet_number": 2,
                    "route_index": 0,
                    "sequence_number": 1,
                    "pcb_number": 21,
                    "phase": "initialized",
                    "attempts_started": 0,
                },
            )
            self.assertEqual(app.active_factory_sheet, 2)
            self.assertIs(app.factory_journal, app.factory_journals[2])

    def test_finishing_sheet2_pcb40_completes_with_global_failed_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = make_journal_app(Path(directory))
            app._begin_factory_run_state(
                2,
                aruco_origin=(0.0, 0.0),
                start_offset=(1.0, 2.0),
                flash_offset=(-54.0, -43.6),
                flash_z=-23.7,
                current_mpos=(10.0, 20.0, -16.0),
            )
            app._checkpoint_factory_active(2, 19, "positioning", (30.0, 40.0, -16.0))
            assert app.factory_run_state is not None
            app.factory_run_state["failed_pcbs"] = [23]

            app._finish_factory_pcb(
                2,
                19,
                passed=False,
                mpos=(30.0, 40.0, -16.0),
            )

            saved = app.factory_journals[2].load()
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved["status"], "complete")
            self.assertEqual(saved["next_route_index"], 20)
            self.assertEqual(saved["last_terminal_route_index"], 19)
            self.assertEqual(saved["failed_pcbs"], [23, 40])
            self.assertEqual(saved["results"]["40"]["pcb_number"], 40)
            self.assertEqual(saved["results"]["40"]["sequence_number"], 20)
            self.assertEqual(saved["results"]["40"]["status"], "failed")

    def test_sheet2_sequence_checkpoint_uses_separate_filename_and_global_slots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sheet1_path = root / "sheet1_manual_flash_sequence.json"
            sheet1_path.write_text('{"sentinel":"sheet-one"}\n', encoding="utf-8")
            sheet1_before = sheet1_path.read_bytes()

            app = object.__new__(PcbFlasherApp)
            app.config_path = root / "config.json"
            app.flash_sequence_route = app._bottom_left_flash_route()
            app.flash_sequence_index = 0
            app.flash_sequence_sheet = 2
            app.flash_sequence_aruco_origin = (87.524, 161.266)
            app.flash_sequence_observations = {(0, 0): (125.0, 30.0)}
            app.flash_sequence_actual_positions = {}
            app.automatic_run_sheet_numbers = (2,)
            app.controller_session_id = "sheet2-session"
            app.cnc = SimpleNamespace(connected=False)
            app._flash_sequence_geometry = lambda: (
                (37.476, -131.266),
                (-54.0, -43.6),
                (68.29, 0.0),
                (0.0, 19.4425),
            )
            app._flash_lattice = lambda: (
                np.asarray((125.0, 30.0)),
                np.asarray((68.29, 0.0)),
                np.asarray((0.0, 19.4425)),
            )

            app._save_flash_sequence_map_unlocked(
                None, checkpoint_reason="sheet2_preview"
            )

            self.assertEqual(sheet1_path.read_bytes(), sheet1_before)
            sheet2_path = root / "sheet2_manual_flash_sequence.json"
            payload = json.loads(sheet2_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["sheet_number"], 2)
            self.assertEqual(payload["current_global_pcb_number"], 21)
            self.assertEqual(
                [slot["global_pcb_number"] for slot in payload["slots"]],
                list(range(21, 41)),
            )

    def test_stationary_anchor_rebase_preserves_origin_relative_geometry(self) -> None:
        old_origin = (-0.099, -0.110)
        saved_anchor = (-87.623, -161.376)
        live_anchor = (0.0, 0.0)

        rebased_origin = PcbFlasherApp._rebase_origin_from_stationary_anchor(
            old_origin, saved_anchor, live_anchor
        )

        self.assertAlmostEqual(rebased_origin[0], 87.524)
        self.assertAlmostEqual(rebased_origin[1], 161.266)
        old_relative = np.asarray(saved_anchor) - np.asarray(old_origin)
        new_relative = np.asarray(live_anchor) - np.asarray(rebased_origin)
        np.testing.assert_allclose(new_relative, old_relative, atol=1e-9)

    def test_sheet2_retry_programs_global_pcb21_on_both_attempts(self) -> None:
        app = make_retry_app(
            [
                program_outcome(ProgramClassification.TARGET_FAILURE),
                program_outcome(ProgramClassification.PASS),
            ]
        )

        result = app._program_pcb_with_retry(2, 0, -23.7)

        self.assertTrue(result["passed"])
        self.assertEqual(app.factory_programmer.calls, [(21, 1), (21, 2)])
        self.assertEqual(app.factory_programmer.preflight_calls, 1)
        self.assertEqual(
            app.cnc.z_moves,
            [
                (12.0, 34.0, -23.7),
                (12.0, 34.0, -16.0),
                (12.0, 34.0, -23.7),
            ],
        )

    def test_run_plan_returns_sheet2_only_after_sheet1(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.factory_run_state = {"run_plan": [1, 2]}

        self.assertEqual(app._next_planned_factory_sheet(1), 2)
        self.assertIsNone(app._next_planned_factory_sheet(2))

        app.factory_run_state = {"run_plan": [2]}
        self.assertIsNone(app._next_planned_factory_sheet(2))

    def test_movement_only_sheet_contacts_and_dwells_without_programming_or_checkpoints(
        self,
    ) -> None:
        app = object.__new__(PcbFlasherApp)
        app.cnc = FakeCnc()
        app.cnc.position = [0.0, 0.0, -16.0]
        app.config = SimpleNamespace(
            motion=SimpleNamespace(xy_feed_mm_min=1000.0)
        )
        app.flash_sequence_route = app._bottom_left_flash_route()
        app.flash_sequence_sheet = 1
        app.flash_sequence_index = None
        app.flash_sequence_aruco_origin = None
        app.flash_sequence_observations = {}
        app.flash_sequence_actual_positions = {}
        app.automatic_pause_requested = threading.Event()
        app.automatic_cancel_requested = threading.Event()
        app.automatic_pause_condition = threading.Condition()
        app.closing_event = threading.Event()
        app.ui_queue = queue.Queue()
        app.factory_programmer = ForbiddenProgrammer()
        app.factory_journal = ForbiddenJournal()
        app.factory_run_state = {"sentinel": "must remain unchanged"}
        app._queue_log = lambda _message: None
        app._flash_sequence_geometry = lambda: (
            (0.0, 0.0),
            (-1.0, -1.0),
            (10.0, 0.0),
            (0.0, 5.0),
        )
        center_calls: list[dict[str, object]] = []

        def fake_center(**kwargs):
            center_calls.append(dict(kwargs))
            return {"error_px": (0.0, 0.0)}

        app._center_pcb_target_operation = fake_center

        def forbidden_checkpoint(*_args, **_kwargs):
            raise AssertionError("movement-only flow wrote a sequence/factory checkpoint")

        app._checkpoint_factory_active = forbidden_checkpoint
        app._save_flash_sequence_map = forbidden_checkpoint
        app._finish_factory_pcb = forbidden_checkpoint
        app._pause_factory_run = forbidden_checkpoint

        completed = app._run_one_automatic_sheet(
            1,
            aruco_origin=(0.0, 0.0),
            start_offset=(0.0, 0.0),
            flash_offset=(-1.0, -1.0),
            flash_z=-23.7,
            program_targets=False,
        )

        self.assertEqual(len(completed), 20)
        self.assertEqual(
            [record["global_pcb_number"] for record in completed],
            list(range(1, 21)),
        )
        self.assertEqual(app.factory_run_state, {"sentinel": "must remain unchanged"})
        self.assertEqual(app.cnc.dwells, [app.AUTOMATIC_FLASH_DWELL_S] * 20)
        self.assertEqual(
            sum(1 for _x, _y, z in app.cnc.z_moves if z == -23.7),
            20,
        )
        self.assertEqual(app.cnc.position[2], app.VISION_Z_MM)
        self.assertTrue(app.cnc.queued_paths)
        self.assertEqual(center_calls[0]["maximum_total_mm"], 30.0)
        self.assertEqual(center_calls[0]["maximum_step_mm"], 30.0)
        self.assertFalse(center_calls[0]["allow_isolated_near_reference"])
        self.assertTrue(center_calls[0]["allow_isolated_anywhere"])

    def test_sheet2_initial_registration_uses_bounded_nearest_sensor_mode(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.cnc = FakeCnc()
        app.cnc.position = [0.0, 0.0, -16.0]
        app.config = SimpleNamespace(motion=SimpleNamespace(xy_feed_mm_min=1000.0))
        app.flash_sequence_route = app._bottom_left_flash_route()
        app.flash_sequence_sheet = 2
        app.flash_sequence_index = None
        app.flash_sequence_aruco_origin = None
        app.flash_sequence_observations = {}
        app.flash_sequence_actual_positions = {}
        app.automatic_pause_requested = threading.Event()
        app.automatic_cancel_requested = threading.Event()
        app.automatic_pause_condition = threading.Condition()
        app.closing_event = threading.Event()
        app.ui_queue = queue.Queue()
        app.factory_programmer = ForbiddenProgrammer()
        app.factory_journal = ForbiddenJournal()
        app.factory_run_state = None
        app._queue_log = lambda _message: None
        app._flash_sequence_geometry = lambda: (
            (0.0, 0.0),
            (-1.0, -1.0),
            (10.0, 0.0),
            (0.0, 5.0),
        )
        center_calls: list[dict[str, object]] = []

        def fake_center(**kwargs):
            center_calls.append(dict(kwargs))
            return {"error_px": (0.0, 0.0)}

        app._center_pcb_target_operation = fake_center
        app._checkpoint_factory_active = lambda *_args, **_kwargs: None
        app._save_flash_sequence_map = lambda *_args, **_kwargs: None
        app._finish_factory_pcb = lambda *_args, **_kwargs: None
        app._pause_factory_run = lambda *_args, **_kwargs: None

        completed = app._run_one_automatic_sheet(
            2,
            aruco_origin=(0.0, 0.0),
            start_offset=(0.0, 0.0),
            flash_offset=(-1.0, -1.0),
            flash_z=-23.7,
            program_targets=False,
        )

        self.assertEqual(len(completed), 20)
        self.assertEqual(center_calls[0]["maximum_total_mm"], 30.0)
        self.assertEqual(center_calls[0]["positive_y_limit_mm"], 30.0)
        self.assertTrue(center_calls[0]["allow_isolated_anywhere"])
        self.assertFalse(center_calls[0]["allow_isolated_near_reference"])
        self.assertEqual(app.cnc.dwells, [app.AUTOMATIC_FLASH_DWELL_S] * 20)

    def test_initial_sensor_detection_failure_uses_nominal_pogo_and_continues(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.cnc = FakeCnc()
        app.cnc.position = [0.0, 0.0, -16.0]
        app.config = SimpleNamespace(motion=SimpleNamespace(xy_feed_mm_min=1000.0))
        app.flash_sequence_route = ((0, 0),)
        app.flash_sequence_sheet = 1
        app.flash_sequence_index = None
        app.flash_sequence_aruco_origin = None
        app.flash_sequence_observations = {}
        app.flash_sequence_actual_positions = {}
        app.automatic_pause_requested = threading.Event()
        app.automatic_cancel_requested = threading.Event()
        app.automatic_pause_condition = threading.Condition()
        app.closing_event = threading.Event()
        app.ui_queue = queue.Queue()
        messages: list[str] = []
        app._queue_log = messages.append
        app._flash_sequence_geometry = lambda: (
            (0.0, 0.0),
            (-1.0, -2.0),
            (10.0, 0.0),
            (0.0, 5.0),
        )

        def missing_sensor(**_kwargs):
            raise SensorDetectionError(
                "Standalone sensor was not stable enough (0/20 locked frames)."
            )

        app._center_pcb_target_operation = missing_sensor

        completed = app._run_one_automatic_sheet(
            1,
            aruco_origin=(0.0, 0.0),
            start_offset=(0.0, 0.0),
            flash_offset=(-1.0, -2.0),
            flash_z=-23.7,
            program_targets=False,
        )

        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["global_pcb_number"], 1)
        self.assertIn("grid fallback", completed[0]["source"])
        self.assertEqual(completed[0]["sensor_xy"], (0.0, 0.0))
        self.assertEqual(completed[0]["pogo_mpos_at_vision"][:2], (-1.0, -2.0))
        self.assertTrue(any("VISION FALLBACK" in message for message in messages))
        self.assertEqual(app.cnc.dwells, [app.AUTOMATIC_FLASH_DWELL_S])

    def test_initial_sensor_travel_budget_failure_rejects_saved_xy_reference(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.cnc = FakeCnc()
        app.cnc.position = [0.0, 0.0, -16.0]
        app.config = SimpleNamespace(motion=SimpleNamespace(xy_feed_mm_min=1000.0))
        app.flash_sequence_route = ((0, 0),)
        app.flash_sequence_sheet = 1
        app.flash_sequence_index = None
        app.flash_sequence_aruco_origin = None
        app.flash_sequence_observations = {}
        app.flash_sequence_actual_positions = {}
        app.automatic_pause_requested = threading.Event()
        app.automatic_cancel_requested = threading.Event()
        app.automatic_pause_condition = threading.Condition()
        app.closing_event = threading.Event()
        app.ui_queue = queue.Queue()
        app._queue_log = lambda _message: None
        app._flash_sequence_geometry = lambda: (
            (0.0, 0.0),
            (-1.0, -2.0),
            (10.0, 0.0),
            (0.0, 5.0),
        )

        def excessive_correction(**_kwargs):
            raise SensorTravelBudgetError(
                "PCB centering exceeded its verified in-frame travel budget (10.0 mm)."
            )

        app._center_pcb_target_operation = excessive_correction

        with self.assertRaisesRegex(PositionReferenceError, "Calibrate"):
            app._run_one_automatic_sheet(
                1,
                aruco_origin=(0.0, 0.0),
                start_offset=(0.0, 0.0),
                flash_offset=(-1.0, -2.0),
                flash_z=-23.7,
                program_targets=False,
            )

        self.assertEqual(app.cnc.position[:2], [0.0, 0.0])
        self.assertEqual(app.cnc.dwells, [])

    def test_sheet2_preview_uses_nearest_sensor_without_contact(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.cnc = FakeCnc()
        app.cnc.position = [0.0, 0.0, -16.0]
        app.qr1_head_center_xy = (0.0, 0.0)
        app.config = SimpleNamespace(motion=SimpleNamespace(xy_feed_mm_min=1000.0))
        app._sheet2_frame_ready = lambda: True
        app._sheet_start_offset_from_aruco = lambda sheet: (0.0, 0.0)
        app._ensure_vision_z = lambda: None
        app._query_idle_mpos = lambda: tuple(app.cnc.position)
        center_calls: list[dict[str, object]] = []

        def fake_center(**kwargs):
            center_calls.append(dict(kwargs))
            return {"error_px": (0.0, 0.0)}

        app._center_pcb_target_operation = fake_center
        app._run_task = lambda _label, operation, done: done(operation())
        app.pcb_vision_var = SimpleNamespace(set=lambda _value: None)
        app.operation_var = SimpleNamespace(set=lambda _value: None)
        app._queue_log = lambda _message: None
        app._update_button_states = lambda: None

        app._preview_sheet2_start()

        self.assertEqual(center_calls[0]["maximum_total_mm"], 30.0)
        self.assertEqual(center_calls[0]["positive_y_limit_mm"], 30.0)
        self.assertTrue(center_calls[0]["allow_isolated_anywhere"])
        self.assertEqual(app.cnc.z_moves, [])
        self.assertEqual(app.cnc.dwells, [])

    def test_sheet1_restart_restores_frame_then_reenters_sheet1(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.flash_sequence_route = app._bottom_left_flash_route()
        app.factory_startup_conflict = False
        app._sheet2_frame_ready = lambda: False
        restore_kwargs: dict[str, object] = {}

        def capture_restore(**kwargs):
            restore_kwargs.update(kwargs)

        app._restore_sheet2_frame_from_clean_close = capture_restore

        PcbFlasherApp._flash_automatic_sheets(app, (1,))

        callback = restore_kwargs.get("on_ready")
        self.assertTrue(callable(callback))
        redispatched: list[tuple[tuple[int, ...], dict[str, object]]] = []
        app._flash_automatic_sheets = lambda sheets, **kwargs: redispatched.append(
            (sheets, dict(kwargs))
        )
        assert callable(callback)
        callback()
        self.assertEqual(redispatched[0][0], (1,))
        self.assertTrue(redispatched[0][1]["stationary_restart_confirmed"])

    def test_flash_all_chains_sheet1_to_sheet2_exactly_once(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app._start_flash_all_timer = lambda **_kwargs: None
        app._stop_flash_all_timer = lambda: None
        app._sheet2_frame_ready = lambda: True
        app._factory_failed_pcbs = lambda: []
        calls: list[tuple[tuple[int, ...], dict[str, object]]] = []

        def fake_flash(sheet_numbers, **kwargs):
            calls.append((sheet_numbers, dict(kwargs)))
            callback = kwargs.get("on_complete")
            if sheet_numbers == (1,) and callable(callback):
                callback({"status": "complete", "completed": []})

        app._flash_automatic_sheets = fake_flash

        app._flash_all_sheets(motion_and_otp_confirmed=True)

        self.assertEqual([sheet_numbers for sheet_numbers, _kwargs in calls], [(1,), (2,)])
        first_kwargs = calls[0][1]
        second_kwargs = calls[1][1]
        self.assertEqual(first_kwargs["run_plan"], (1, 2))
        self.assertTrue(first_kwargs["motion_and_otp_confirmed"])
        self.assertTrue(callable(first_kwargs.get("on_complete")))
        self.assertEqual(first_kwargs["restart_scope"], (1, 2))
        self.assertEqual(second_kwargs["run_plan"], (1, 2))
        self.assertTrue(second_kwargs["motion_and_otp_confirmed"])
        self.assertTrue(callable(second_kwargs.get("on_complete")))
        self.assertTrue(second_kwargs["journal_restart_prepared"])

    def test_flash_all_continues_after_frame_restore_without_second_button_press(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app._start_flash_all_timer = lambda **_kwargs: None
        frame_ready = False
        app._sheet2_frame_ready = lambda: frame_ready
        restore_call: dict[str, object] = {}
        app._restore_sheet2_frame_from_clean_close = lambda **kwargs: restore_call.update(
            kwargs
        )
        flash_calls: list[tuple[tuple[int, ...], dict[str, object]]] = []
        app._flash_automatic_sheets = lambda sheets, **kwargs: flash_calls.append(
            (sheets, dict(kwargs))
        )

        app._flash_all_sheets(motion_and_otp_confirmed=True)

        continuation = restore_call.get("on_ready")
        self.assertTrue(callable(continuation))
        frame_ready = True
        assert callable(continuation)
        continuation()
        self.assertEqual([sheets for sheets, _kwargs in flash_calls], [(1,)])
        self.assertEqual(flash_calls[0][1]["restart_scope"], (1, 2))

    def test_completed_flash_all_parks_above_vision_height(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.cnc = FakeCnc()
        app.factory_run_state = {"run_plan": [1, 2]}
        app.factory_state_lock = threading.RLock()
        saved_states: list[dict[str, object]] = []
        app.factory_journal = SimpleNamespace(
            save=lambda state: saved_states.append(dict(state))
        )
        checkpoints: list[tuple[tuple[float, ...], str]] = []
        app._save_flash_sequence_map = lambda mpos, checkpoint_reason: checkpoints.append(
            (tuple(mpos), checkpoint_reason)
        )
        app._queue_log = lambda _message: None

        app._park_after_completed_flash_all(2)

        self.assertEqual(app.cnc.position[2], app.BATCH_END_Z_MM)
        self.assertEqual(
            app.factory_run_state["current_machine_mpos_mm"],
            [12.0, 34.0, app.BATCH_END_Z_MM],
        )
        self.assertTrue(saved_states)
        self.assertEqual(checkpoints[-1][1], "factory_batch_complete_park")


if __name__ == "__main__":
    unittest.main()
