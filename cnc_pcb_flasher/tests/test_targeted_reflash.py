import json
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

from factory_programmer import FactoryRunJournal
from pcb_flasher import PcbFlasherApp


def complete_sheet_state(
    *,
    pcb_number: int = 34,
    result_status: str = "failed",
    failed_pcbs: list[int] | None = None,
    prior_attempts: int = 2,
) -> dict[str, object]:
    sheet_number, route_index = PcbFlasherApp._pcb_sheet_and_route_index(pcb_number)
    attempts = [
        {
            "invocation": invocation,
            "target_attempt": invocation,
            "status": "target_failure",
            "classification": "target_failure",
        }
        for invocation in range(1, prior_attempts + 1)
    ]
    return {
        "status": "complete",
        "sheet_numbers": [sheet_number],
        "next_route_index": 20,
        "last_terminal_route_index": 19,
        "active": None,
        "failed_pcbs": (
            list(failed_pcbs)
            if failed_pcbs is not None
            else ([pcb_number] if result_status == "failed" else [])
        ),
        "results": {
            str(pcb_number): {
                "pcb_number": pcb_number,
                "route_index": route_index,
                "status": result_status,
                "attempts": attempts,
            }
        },
    }


def make_app(root: Path, state: dict[str, object]) -> PcbFlasherApp:
    app = object.__new__(PcbFlasherApp)
    app.config_path = root / "config.json"
    app.factory_state_lock = threading.RLock()
    app.factory_journals = {
        sheet: FactoryRunJournal(root / app._factory_run_filename(sheet))
        for sheet in (1, 2)
    }
    sheet_number = int(state["sheet_numbers"][0])  # type: ignore[index]
    app.factory_journals[sheet_number].save(state)
    app.active_factory_sheet = sheet_number
    app.factory_journal = app.factory_journals[sheet_number]
    app.factory_run_state = app.factory_journal.load()
    app.ui_queue = queue.Queue()
    return app


def write_sequence_map(
    root: Path,
    *,
    sheet_number: int,
    old_origin: tuple[float, float],
    target_pcb: int,
    actual_xy: tuple[float, float],
    commanded_xy: tuple[float, float],
) -> None:
    route = PcbFlasherApp._bottom_left_flash_route()
    slots: list[dict[str, object]] = []
    for route_index, (column, row) in enumerate(route):
        pcb_number = PcbFlasherApp._global_pcb_number(sheet_number, route_index)
        sensor_xy = [column * 68.29, row * 19.4425]
        slots.append(
            {
                "global_pcb_number": pcb_number,
                "column": column + 1,
                "row_from_bottom": row + 1,
                "sensor_mpos_xy_mm": sensor_xy,
                "pogo_mpos_xy_mm": (
                    list(commanded_xy) if pcb_number == target_pcb else [0.0, 0.0]
                ),
                "actual_visit_mpos_mm": (
                    [actual_xy[0], actual_xy[1], -16.0]
                    if pcb_number == target_pcb
                    else None
                ),
            }
        )
    payload = {
        "sheet_number": sheet_number,
        "current_sequence_number": 20,
        "aruco_origin_mpos_xy_mm": list(old_origin),
        "sensor_to_pogo_xy_mm": [-54.0, -43.6],
        "fitted_up_vector_mm": [0.0, 19.4425],
        "slots": slots,
    }
    path = root / PcbFlasherApp._sequence_checkpoint_filename(sheet_number)
    path.write_text(json.dumps(payload), encoding="utf-8")


class TargetedReflashTests(unittest.TestCase):
    def assert_completed_route_invariants(self, state: dict[str, object]) -> None:
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["next_route_index"], 20)
        self.assertEqual(state["last_terminal_route_index"], 19)
        self.assertIsNone(state["active"])

    def test_result_grid_rows_match_physical_sheet_positions(self) -> None:
        rows = PcbFlasherApp._physical_result_grid_rows()

        self.assertEqual(rows[0], (10, 10, 11, 30, 31))
        self.assertEqual(rows[-1], (1, 1, 20, 21, 40))
        displayed_pcbs = [number for row in rows for number in row[1:]]
        self.assertEqual(sorted(displayed_pcbs), list(range(1, 41)))

    def test_selected_reflash_numbers_are_sorted_and_skip_unattempted(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.selected_reflash_pcbs = {35, 2, 25, 40}
        app.pcb_result_statuses = {
            number: ("unattempted" if number == 40 else "failed")
            for number in range(1, 41)
        }

        self.assertEqual(app._selected_reflash_numbers(), [2, 25, 35])

    def test_clicking_result_cell_toggles_multi_selection(self) -> None:
        app = object.__new__(PcbFlasherApp)
        app.busy = False
        app.reflash_in_progress = False
        app.selected_reflash_pcbs = {25}
        app.pcb_result_statuses = {
            number: "pass" for number in range(1, 41)
        }
        app._refresh_pcb_result_grid_widgets = lambda: None
        app._update_button_states = lambda: None

        app._toggle_reflash_pcb_selection(35)
        self.assertEqual(app.selected_reflash_pcbs, {25, 35})

        app._toggle_reflash_pcb_selection(25)
        self.assertEqual(app.selected_reflash_pcbs, {35})

    def test_saved_target_prefers_actual_visit_and_rebases_from_aruco_origin(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = object.__new__(PcbFlasherApp)
            app.config_path = root / "config.json"
            app.qr1_head_center_xy = (10.0, 20.0)
            app.xy_session_active = True
            write_sequence_map(
                root,
                sheet_number=2,
                old_origin=(100.0, 200.0),
                target_pcb=34,
                actual_xy=(150.0, 250.0),
                commanded_xy=(140.0, 240.0),
            )

            target = app._resolve_reflash_target(34)

            self.assertEqual(target["sheet_number"], 2)
            self.assertEqual(target["route_index"], 13)
            self.assertEqual(target["target_source"], "actual visit")
            self.assertEqual(target["target_xy"], (60.0, 70.0))

    def test_reflash_vision_plan_centers_reachable_selected_sensor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = object.__new__(PcbFlasherApp)
            app.config_path = root / "config.json"
            app.flash_sequence_route = app._bottom_left_flash_route()
            app.qr1_head_center_xy = (100.0, 200.0)
            app.xy_session_active = True
            write_sequence_map(
                root,
                sheet_number=1,
                old_origin=(100.0, 200.0),
                target_pcb=7,
                actual_xy=(0.0, 0.0),
                commanded_xy=(0.0, 0.0),
            )

            target = app._resolve_reflash_target(7)
            plan = app._resolve_reflash_vision_plan(target)

            self.assertEqual(plan["anchor_row"], 6)
            self.assertEqual(plan["target_row"], 6)
            self.assertFalse(plan["blind_target"])
            self.assertAlmostEqual(plan["approach_sensor_xy"][0], 0.0)  # type: ignore[index]
            self.assertAlmostEqual(plan["approach_sensor_xy"][1], 116.655)  # type: ignore[index]
            self.assertEqual(plan["anchor_to_target_sensor_xy"], (0.0, 0.0))

    def test_blind_top_row_reflash_registers_highest_reachable_same_column_sensor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = object.__new__(PcbFlasherApp)
            app.config_path = root / "config.json"
            app.flash_sequence_route = app._bottom_left_flash_route()
            app.qr1_head_center_xy = (100.0, 200.0)
            app.xy_session_active = True
            write_sequence_map(
                root,
                sheet_number=1,
                old_origin=(100.0, 200.0),
                target_pcb=10,
                actual_xy=(0.0, 0.0),
                commanded_xy=(0.0, 0.0),
            )

            target = app._resolve_reflash_target(10)
            plan = app._resolve_reflash_vision_plan(target)

            self.assertEqual(plan["column"], 0)
            self.assertEqual(plan["anchor_row"], 6)
            self.assertEqual(plan["target_row"], 9)
            self.assertTrue(plan["blind_target"])
            self.assertAlmostEqual(plan["approach_sensor_xy"][0], 0.0)  # type: ignore[index]
            self.assertAlmostEqual(plan["approach_sensor_xy"][1], 116.655)  # type: ignore[index]
            self.assertEqual(plan["anchor_to_target_sensor_xy"], (0.0, 58.3275))

    def test_begin_and_finish_leave_completed_route_invariants_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = make_app(
                root,
                complete_sheet_state(result_status="pass", failed_pcbs=[35]),
            )
            target = {
                "pcb_number": 34,
                "sheet_number": 2,
                "route_index": 13,
                "target_xy": (68.4, 20.3),
                "target_source": "actual visit",
            }

            round_id = app._begin_reflash_round(target, (1.0, 2.0, -16.0))
            begun = app.factory_journals[2].load()
            assert begun is not None
            self.assert_completed_route_invariants(begun)
            self.assertEqual(begun["results"]["34"]["status"], "pending")  # type: ignore[index]
            self.assertEqual(begun["failed_pcbs"], [34, 35])

            app._finish_reflash_round(
                34,
                round_id,
                outcome="pass",
                terminal_mpos=(68.4, 20.3, -16.0),
            )
            finished = app.factory_journals[2].load()
            assert finished is not None
            self.assert_completed_route_invariants(finished)
            self.assertIsNone(finished["reflash_active"])
            self.assertEqual(finished["results"]["34"]["status"], "pass")  # type: ignore[index]
            self.assertEqual(finished["failed_pcbs"], [35])

    def test_previous_batch_reflash_isolated_from_live_sheet_journal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            live_state = complete_sheet_state(
                pcb_number=34, result_status="pass", failed_pcbs=[]
            )
            live_state["batch_id"] = "live_batch"
            app = make_app(root, live_state)
            app.active_reflash_record_context = None
            app.reflash_source_batch_ids = {"Previous batch": "old_batch"}
            app.reflash_source_var = Mock()
            app.reflash_source_var.get.return_value = "Previous batch"
            historical_state = complete_sheet_state(
                pcb_number=34, result_status="failed", failed_pcbs=[34]
            )
            app._write_factory_batch_payload(
                "old_batch",
                {
                    "schema_version": 1,
                    "batch_id": "old_batch",
                    "status": "complete",
                    "sheets": {"2": historical_state},
                    "results": historical_state["results"],
                    "failed_pcbs": [34],
                },
            )
            target = {
                "pcb_number": 34,
                "sheet_number": 2,
                "route_index": 13,
                "target_xy": (68.4, 20.3),
                "target_source": "fresh visual registration",
            }
            live_before = app.factory_journals[2].load()

            round_id = app._begin_reflash_round(target, (1.0, 2.0, -16.0))
            app._finish_reflash_round(
                34,
                round_id,
                outcome="pass",
                terminal_mpos=(68.4, 20.3, -16.0),
            )

            self.assertEqual(app.factory_journals[2].load(), live_before)
            archived = json.loads(
                app._factory_batch_log_path("old_batch").read_text(encoding="utf-8")
            )
            self.assertEqual(archived["sheets"]["2"]["results"]["34"]["status"], "failed")
            self.assertEqual(archived["reflash_outcomes"]["34"]["status"], "pass")
            self.assertEqual(archived["reflash_rounds"][-1]["round_id"], round_id)

    def test_failed_then_passing_reflash_updates_failed_pcb_set(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = make_app(
                Path(directory),
                complete_sheet_state(result_status="pass", failed_pcbs=[35]),
            )
            target = {
                "pcb_number": 34,
                "sheet_number": 2,
                "route_index": 13,
                "target_xy": (68.4, 20.3),
                "target_source": "commanded pogo",
            }

            failed_round = app._begin_reflash_round(target, (0.0, 0.0, -16.0))
            app._finish_reflash_round(
                34,
                failed_round,
                outcome="failed",
                terminal_mpos=(68.4, 20.3, -16.0),
            )
            failed = app.factory_journals[2].load()
            assert failed is not None
            self.assertEqual(failed["failed_pcbs"], [34, 35])

            passing_round = app._begin_reflash_round(target, (68.4, 20.3, -16.0))
            app._finish_reflash_round(
                34,
                passing_round,
                outcome="pass",
                terminal_mpos=(68.4, 20.3, -16.0),
            )
            passed = app.factory_journals[2].load()
            assert passed is not None
            self.assertEqual(passed["failed_pcbs"], [35])
            self.assertEqual(passed["results"]["34"]["status"], "pass")  # type: ignore[index]

    def test_each_reflash_round_has_fresh_attempt_budget_and_append_only_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = make_app(
                Path(directory),
                complete_sheet_state(result_status="failed", failed_pcbs=[34]),
            )
            target = {
                "pcb_number": 34,
                "sheet_number": 2,
                "route_index": 13,
                "target_xy": (68.4, 20.3),
                "target_source": "actual visit",
            }

            first_round = app._begin_reflash_round(target, (0.0, 0.0, -16.0))
            self.assertEqual(app._start_reflash_attempt(34, first_round, 1), 3)
            self.assertEqual(app._start_reflash_attempt(34, first_round, 2), 4)
            app._finish_reflash_round(
                34,
                first_round,
                outcome="failed",
                terminal_mpos=(68.4, 20.3, -16.0),
            )

            second_round = app._begin_reflash_round(target, (68.4, 20.3, -16.0))
            self.assertNotEqual(second_round, first_round)
            self.assertEqual(app._start_reflash_attempt(34, second_round, 1), 5)
            app._finish_reflash_round(
                34,
                second_round,
                outcome="pass",
                terminal_mpos=(68.4, 20.3, -16.0),
            )

            saved = app.factory_journals[2].load()
            assert saved is not None
            attempts = saved["results"]["34"]["attempts"]  # type: ignore[index]
            self.assertEqual([item["invocation"] for item in attempts], [1, 2, 3, 4, 5])
            self.assertEqual(
                [item["target_attempt"] for item in attempts],
                [1, 2, 1, 2, 1],
            )
            rounds = saved["reflash_rounds"]
            self.assertEqual([item["round_id"] for item in rounds], [first_round, second_round])
            self.assertEqual(rounds[0]["attempt_invocations"], [3, 4])
            self.assertEqual(rounds[1]["attempt_invocations"], [5])
            self.assertEqual([item["status"] for item in rounds], ["failed", "pass"])
            self.assert_completed_route_invariants(saved)


if __name__ == "__main__":
    unittest.main()
