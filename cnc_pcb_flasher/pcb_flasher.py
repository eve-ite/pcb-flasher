from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from statistics import fmean, pstdev
from tkinter import messagebox, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

from aruco_xy import (
    CameraMotionCalibration,
    TrayCalibration,
    annotate_markers,
    average_observations,
    calculate_trays,
    calibrate_camera_motion,
    center_both_markers,
    center_marker,
    detect_markers,
    load_motion_calibration,
    save_xy_calibration,
)
from config import AppConfig, load_config
from factory_programmer import (
    FactoryInfrastructureError,
    FactoryProgrammer,
    FactoryRunJournal,
    ProgramClassification,
    ProgramResult,
)
from geometry import CalibrationResult, RigidTransform, load_transform
from grbl import GrblController
from pcb_grid_map import PcbGridMap, build_pcb_grid_map
from vision import CameraDevice, annotate_detection, detect_fiducial
from workflow import (
    FlashMove,
    MoveKind,
    calibrate_sheet,
    execute_flash_moves,
    generate_flash_moves,
    validate_sheet_ready,
)
from white_rectangles import (
    WhiteRectangleGrid,
    annotate_white_rectangles,
    candidate_matches_sheet_column,
    detect_white_rectangle_candidates,
    detect_vertical_sheet_divider,
    detect_exposure_tolerant_sensor_near,
    expand_vertical_grid_centers,
    find_vertical_rectangle_grids,
    nearest_standalone_sensor,
    prefer_standalone_sensor_candidates,
)


class SensorDetectionError(RuntimeError):
    """The expected sensor could not be locked reliably in the camera frames."""


class SensorTravelBudgetError(RuntimeError):
    """A detected sensor requires more correction than the trusted XY budget."""


class PositionReferenceError(RuntimeError):
    """The saved XY frame failed physical validation and must be recalibrated."""


class FactoryRunPaused(RuntimeError):
    """The production run is checkpointed and requires operator/developer recovery."""

    def __init__(self, message: str, result: ProgramResult | None = None) -> None:
        super().__init__(message)
        self.result = result


def rebase_xy(
    point: tuple[float, float],
    old_origin: tuple[float, float],
    new_origin: tuple[float, float],
) -> tuple[float, float]:
    """Preserve an ArUco-relative point in a newly reset GRBL XY frame."""
    return (
        float(new_origin[0]) + float(point[0]) - float(old_origin[0]),
        float(new_origin[1]) + float(point[1]) - float(old_origin[1]),
    )


def estimate_sheet_lattice(
    observations: dict[tuple[int, int], tuple[float, float]],
    nominal_right: tuple[float, float],
    nominal_up: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate origin/right/up vectors without requiring a complete grid.

    Same-column and same-row observation pairs refine the relevant vector.
    Until such a pair exists, the commissioned nominal vector is retained.
    Missing vector information retains the commissioned nominal spacing until
    enough centered sensors have been observed to refine it.
    """
    if not observations:
        raise ValueError("At least one centered sensor observation is required")
    right = np.asarray(nominal_right, dtype=float)
    up = np.asarray(nominal_up, dtype=float)
    right_samples: list[np.ndarray] = []
    up_samples: list[np.ndarray] = []
    items = list(observations.items())
    for index, ((column_a, row_a), point_a_raw) in enumerate(items):
        point_a = np.asarray(point_a_raw, dtype=float)
        for (column_b, row_b), point_b_raw in items[index + 1 :]:
            point_b = np.asarray(point_b_raw, dtype=float)
            if row_a == row_b and column_a != column_b:
                right_samples.append((point_b - point_a) / (column_b - column_a))
            if column_a == column_b and row_a != row_b:
                up_samples.append((point_b - point_a) / (row_b - row_a))
    if right_samples:
        measured = np.median(np.asarray(right_samples), axis=0)
        if float(np.linalg.norm(measured - right)) <= 8.0:
            right = measured
    if up_samples:
        measured = np.median(np.asarray(up_samples), axis=0)
        if float(np.linalg.norm(measured - up)) <= 4.0:
            up = measured
    origin_samples = [
        np.asarray(point, dtype=float) - column * right - row * up
        for (column, row), point in observations.items()
    ]
    origin = np.median(np.asarray(origin_samples), axis=0)
    return origin, right, up


class PcbFlasherApp(tk.Tk):
    # This is the previously measured collision-safe XY travel level. It also
    # places the camera closer to the sheet for more precise sensor centering.
    VISION_Z_MM = -16.0
    BATCH_END_Z_MM = -8.0
    Z_RETRACT_FEED_MM_MIN = 400.0
    Z_INITIAL_RELEASE_MM = 1.5
    CV_CORRECTION_FEED_MM_MIN = 600.0
    AUTOMATIC_FLASH_DWELL_S = 1.0
    AUTOMATIC_FLASH_EXTRA_DEPTH_MM = 0.2
    # Center every position the camera can physically reach. The top three
    # rows of each column remain lattice-only because moving the camera over
    # those sensors exceeds Y travel.
    AUTOMATIC_CV_SEQUENCE_NUMBERS = frozenset(
        {1, 2, 3, 4, 5, 6, 7, 14, 15, 16, 17, 18, 19, 20}
    )
    ARUCO_MARKER_ID = 2
    SHEET_COLUMNS = 2
    SHEET_ROWS = 10
    CAMERA_UNREACHABLE_TOP_ROWS = 3
    # Startup centers the nearest large white sensor on the literal optical
    # center. Later grid/flash stages will build from this registered pose.
    VISION_REFERENCE_X_RATIO = 0.5
    VISION_REFERENCE_Y_RATIO = 0.5
    KEYBOARD_HOLD_DELAY_MS = 140
    KEYBOARD_HEARTBEAT_TIMEOUT_S = 0.9
    FACTORY_COMMIT = "94e3f4362a9330617d16ed0d976bee88c19821c4"
    FACTORY_IMAGE_SHA256 = "2d112c924dc258c90e1014189437d89c6dddd7a7cf894c963a48b94a2faa6232"
    FACTORY_JLINK_SERIAL = "483076495"
    FACTORY_MAX_TARGET_FAILURES = 2
    FACTORY_CONSECUTIVE_FAILURE_PAUSE = 2
    FACTORY_TERMINAL_STATUSES = frozenset({"complete", "superseded_restart"})
    FRAME_PRESERVING_CHECKPOINT_REASONS = frozenset(
        {"app_close", "reload", "disconnect"}
    )
    POWER_LOSS_RECOVERY_CHECKPOINT_REASONS = frozenset(
        {"factory_pcb_terminal", "factory_batch_complete_park", "pause"}
    )

    @classmethod
    def _pcb_reference_px(cls, frame_size: tuple[int, int]) -> tuple[float, float]:
        return (
            frame_size[0] * cls.VISION_REFERENCE_X_RATIO,
            frame_size[1] * cls.VISION_REFERENCE_Y_RATIO,
        )

    @classmethod
    def _bottom_left_flash_route(cls) -> tuple[tuple[int, int], ...]:
        # Start at bottom-left, travel up the complete left column, cross at
        # the top, then descend the complete right column. Rows are zero-based.
        return tuple(
            [(0, row) for row in range(cls.SHEET_ROWS)]
            + [(1, row) for row in range(cls.SHEET_ROWS - 1, -1, -1)]
        )

    @classmethod
    def _physical_result_grid_rows(
        cls,
    ) -> tuple[tuple[int, int, int, int, int], ...]:
        """Rows from physical top to bottom: row, S1-L, S1-R, S2-L, S2-R."""
        return tuple(
            (
                cls.SHEET_ROWS - row_from_top,
                10 - row_from_top,
                11 + row_from_top,
                30 - row_from_top,
                31 + row_from_top,
            )
            for row_from_top in range(cls.SHEET_ROWS)
        )

    @classmethod
    def _global_pcb_number(cls, sheet_number: int, route_index: int) -> int:
        """Return the stable 1-40 identifier used by automatic flashing.

        Sheet 1 owns PCB 1-20 and Sheet 2 owns PCB 21-40. Within either
        sheet, numbering follows the commissioned flash route.
        """
        if sheet_number not in {1, 2}:
            raise ValueError(f"Unsupported sheet number: {sheet_number}")
        slots_per_sheet = cls.SHEET_COLUMNS * cls.SHEET_ROWS
        if not 0 <= route_index < slots_per_sheet:
            raise ValueError(f"Invalid route index: {route_index}")
        return (sheet_number - 1) * slots_per_sheet + route_index + 1

    @staticmethod
    def _factory_run_filename(sheet_number: int) -> str:
        if sheet_number not in {1, 2}:
            raise ValueError(f"Unsupported sheet number: {sheet_number}")
        return f"factory_sheet{sheet_number}_run.json"

    @staticmethod
    def _sequence_checkpoint_filename(sheet_number: int) -> str:
        if sheet_number not in {1, 2}:
            raise ValueError(f"Unsupported sheet number: {sheet_number}")
        return f"sheet{sheet_number}_manual_flash_sequence.json"

    @classmethod
    def _factory_state_has_remaining_payload(cls, payload: object) -> bool:
        if not isinstance(payload, dict):
            return False
        sheets = payload.get("sheet_numbers")
        if not isinstance(sheets, list) or len(sheets) != 1 or sheets[0] not in {1, 2}:
            return False
        try:
            next_index = int(payload.get("next_route_index", cls.SHEET_COLUMNS * cls.SHEET_ROWS))
        except (TypeError, ValueError):
            return False
        return (
            0 <= next_index < cls.SHEET_COLUMNS * cls.SHEET_ROWS
            and payload.get("status") not in cls.FACTORY_TERMINAL_STATUSES
        )

    @staticmethod
    def _rebase_origin_from_stationary_anchor(
        old_origin: tuple[float, float],
        saved_anchor_xy: tuple[float, float],
        live_anchor_xy: tuple[float, float],
    ) -> tuple[float, float]:
        """Rebase a reference frame after serial reconnect at unchanged physical XY."""
        return (
            old_origin[0] + live_anchor_xy[0] - saved_anchor_xy[0],
            old_origin[1] + live_anchor_xy[1] - saved_anchor_xy[1],
        )

    @staticmethod
    def _xy_checkpoint_error_mm(
        live_mpos: tuple[float, ...], saved_mpos: list[object]
    ) -> float:
        if len(live_mpos) < 2 or len(saved_mpos) < 2:
            raise ValueError("XY continuity requires two coordinates")
        return float(
            np.linalg.norm(
                np.asarray(live_mpos[:2], dtype=float)
                - np.asarray(saved_mpos[:2], dtype=float)
            )
        )

    @classmethod
    def _slot_camera_reachable(cls, row: int) -> bool:
        return row < cls.SHEET_ROWS - cls.CAMERA_UNREACHABLE_TOP_ROWS

    @classmethod
    def _automatic_slot_uses_cv(cls, route_index: int, row: int) -> bool:
        return (
            route_index + 1 in cls.AUTOMATIC_CV_SEQUENCE_NUMBERS
            and cls._slot_camera_reachable(row)
        )

    @classmethod
    def _automatic_flash_z(cls, recorded_flash_z: float) -> float:
        return recorded_flash_z - cls.AUTOMATIC_FLASH_EXTRA_DEPTH_MM

    def __init__(self, config_path: Path, auto_connect: bool = True) -> None:
        super().__init__()
        self.title("Vision-Calibrated CNC PCB Flasher")
        self.geometry("1500x850")
        self.minsize(1200, 720)
        self.attributes("-fullscreen", True)
        self.bind("<F11>", self._toggle_fullscreen)

        self.config_path = config_path.resolve()
        self.config = load_config(self.config_path)
        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.cnc = GrblController(self.config.cnc, self._queue_log)
        self.camera = CameraDevice(self.config.camera)
        self.factory_programmer = FactoryProgrammer(
            self.config_path.parent.parent / "chargerless5-factory",
            expected_commit=self.FACTORY_COMMIT,
            expected_image_sha256=self.FACTORY_IMAGE_SHA256,
            jlink_serial=self.FACTORY_JLINK_SERIAL,
            log=self._queue_programmer_log,
        )
        self.factory_journals = {
            sheet: FactoryRunJournal(
                self.config_path.parent / self._factory_run_filename(sheet)
            )
            for sheet in (1, 2)
        }
        self.factory_state_lock = threading.RLock()
        self.factory_batch_event_lock = threading.Lock()
        startup_factory_states = {
            sheet: journal.load() for sheet, journal in self.factory_journals.items()
        }
        unfinished_factory_sheets = [
            sheet
            for sheet, state in startup_factory_states.items()
            if self._factory_state_has_remaining_payload(state)
        ]
        self.factory_startup_conflict = len(unfinished_factory_sheets) > 1
        self.active_factory_sheet = (
            unfinished_factory_sheets[0] if len(unfinished_factory_sheets) == 1 else 1
        )
        self.factory_journal = self.factory_journals[self.active_factory_sheet]
        self.factory_run_state: dict[str, Any] | None = startup_factory_states[
            self.active_factory_sheet
        ]
        startup_batch_ids = {
            str(state.get("batch_id"))
            for state in startup_factory_states.values()
            if isinstance(state, dict)
            and self._factory_state_has_remaining_payload(state)
            and state.get("batch_id")
        }
        self.active_factory_batch_id: str | None = (
            next(iter(startup_batch_ids)) if len(startup_batch_ids) == 1 else None
        )
        self.automatic_pause_requested = threading.Event()
        self.automatic_cancel_requested = threading.Event()
        self.automatic_pause_condition = threading.Condition()
        self.automatic_run_in_progress = False
        self.motion_only_run_in_progress = False
        self.reflash_in_progress = False
        self.programmer_active = False
        control_path = os.environ.get("CNC_LOCAL_CONTROL_FILE")
        self.local_control_file = Path(control_path).resolve() if control_path else None
        self.processed_local_request_ids: set[str] = set()
        self.transforms: dict[str, RigidTransform] = {}
        self.generated_moves: dict[str, tuple[FlashMove, ...]] = {}
        self.busy = False
        self.action_buttons: dict[str, ttk.Button] = {}
        self.pcb_result_labels: dict[int, tk.Label] = {}
        self.pcb_result_statuses = self._factory_pcb_statuses(startup_factory_states)
        self.selected_reflash_pcbs: set[int] = set()
        self.reflash_batch_queue: deque[int] = deque()
        self.reflash_batch_results: list[dict[str, object]] = []
        self.active_reflash_record_context: dict[str, object] | None = None
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.preview_display_size: tuple[int, int] | None = None
        self.preview_frame_size: tuple[int, int] | None = None
        self.preview_worker_active = False
        self.xy_session_active = False
        self.xy_motion_calibration: CameraMotionCalibration | None = load_motion_calibration(
            self.config_path.parent / "xy_calibration.json"
        )
        self.tray_calibrations: dict[int, TrayCalibration] = {}
        self.qr1_head_center_xy: tuple[float, float] | None = None
        self.visible_marker_ids: set[int] = set()
        self.visible_white_grid: WhiteRectangleGrid | None = None
        self.visible_white_grids: tuple[WhiteRectangleGrid, ...] = ()
        self.pcb_target_centered = False
        self.pcb_vision_row_steps = 0
        self.pcb_vision_column_steps = 0
        self.pcb_grid_map: PcbGridMap | None = None
        self.pcb_upper_survey: dict[str, object] | None = None
        self.keyboard_enabled = False
        self.keyboard_jogging = False
        self.held_jog_key: str | None = None
        self.pressed_jog_keys: dict[str, tuple[int, int, int]] = {}
        self.jog_release_after_ids: dict[str, str] = {}
        self.jog_release_times: dict[str, float] = {}
        self.keyboard_hold_after_id: str | None = None
        self.keyboard_hold_active = False
        self.keyboard_chord_active = False
        self.keyboard_tap_committed = False
        self.keyboard_jog_heartbeat = 0.0
        self.keyboard_jog_generation = 0
        self.keyboard_cancel_epoch = 0
        self.keyboard_jog_condition = threading.Condition()
        # Orders realtime jog-cancel against a $J command write. Without this,
        # a stale long jog can start in the tiny window just after 0x85.
        self.keyboard_dispatch_lock = threading.Lock()
        self.keyboard_jog_request: tuple[int, int, int, float, int, int, bool, int] = (
            0, 0, 0, 1.0, 1000, 0, False, 0
        )
        self.keyboard_tap_queue: deque[tuple[int, int, int, float, int, int, int]] = deque()
        self.keyboard_jog_thread: threading.Thread | None = None
        self.z_homed_session = False
        self.z_work_offset_mpos_mm: float | None = None
        self.z_level_records = self._load_z_level_records()
        self.closing_event = threading.Event()
        self.recording_start_mpos: tuple[float, float] | None = None
        self.recording_axis: str | None = None
        self.recording_intervals: int | None = None
        self.grid_step_records = self._load_grid_step_records()
        self.sensor_flash_record = self._load_sensor_flash_record()
        self.aruco_start_record = self._load_aruco_start_record()
        self.sheet2_start_record = self._load_sheet2_start_record()
        # Opening the serial device may reset GRBL's volatile MPos frame, so a
        # half-recorded two-point transition must never span app sessions.
        self.sheet2_transition_start_mpos: tuple[float, float, float] | None = None
        if self.sheet2_start_record.get("status") == "recording":
            self.sheet2_start_record["status"] = "interrupted"
        self.saved_flash_sequence = self._load_saved_flash_sequence(
            self.active_factory_sheet
        )
        # A graceful idle close preserves an exact physical pose even if
        # reopening the serial port resets GRBL's volatile numeric XY frame.
        # Sheet 2 can rebase from this anchor without uncovering the ArUco,
        # provided the gantry was not physically moved while the app was shut.
        self.clean_close_anchor = self._load_clean_close_anchor()
        saved_run_sheets = (
            self.saved_flash_sequence.get("automatic_run_sheet_numbers", [])
            if isinstance(self.saved_flash_sequence, dict)
            else []
        )
        self.automatic_run_sheet_numbers: tuple[int, ...] = tuple(
            int(sheet) for sheet in saved_run_sheets if sheet in {1, 2}
        ) or (
            (int(self.saved_flash_sequence.get("sheet_number", 1)),)
            if isinstance(self.saved_flash_sequence, dict)
            else ()
        )
        self.program_paused = False
        self.paused_intervention_ready = False
        self.paused_intervention_task_active = False
        self.checkpoint_lock = threading.RLock()
        self.close_started = False
        self.flash_sequence_sheet = (
            int(self.saved_flash_sequence.get("sheet_number", 1))
            if isinstance(self.saved_flash_sequence, dict)
            else 1
        )
        self.flash_sequence_route = self._bottom_left_flash_route()
        self.flash_sequence_index: int | None = None
        self.flash_sequence_aruco_origin: tuple[float, float] | None = None
        self.flash_sequence_observations: dict[tuple[int, int], tuple[float, float]] = {}
        self.flash_sequence_actual_positions: dict[tuple[int, int], tuple[float, float, float]] = {}
        # Changes on every serial connection. A saved sequence carrying this
        # exact token is known to share the live GRBL MPos frame even if the
        # operator has jogged far from the last pogo.
        self.controller_session_id: str | None = None

        self.cnc_status_var = tk.StringVar(value="CNC disconnected")
        self.camera_status_var = tk.StringVar(value="Camera disconnected")
        self.operation_var = tk.StringVar(value="Ready")
        self.config_status_var = tk.StringVar()
        self.calibration_status_var = tk.StringVar(
            value=f"Calibration needed — place ArUco ID {self.ARUCO_MARKER_ID} in view and press Calibrate"
        )
        self.xy_status_var = tk.StringVar(
            value="ArUco origin not recorded" if self.xy_motion_calibration else "Camera motion matrix unavailable"
        )
        self.jog_step_var = tk.DoubleVar(value=5.0)
        self.jog_feed_var = tk.IntVar(value=1000)
        self.keyboard_focus_var = tk.StringVar(value="Keys Disabled")
        self.machine_xyz_var = tk.StringVar(value="Position: waiting for GRBL status")
        self.flash_all_timer_var = tk.StringVar(value="Batch time 00:00")
        self.flash_all_timer_started_monotonic: float | None = None
        self.flash_all_timer_after_id: str | None = None
        self.live_xy_var = tk.StringVar(value="ArUco Local XY: origin not set")
        self.z_reference_var = tk.StringVar(
            value="XY NOT INITIALIZED — ArUco initialization will home Z automatically"
        )
        self.recording_var = tk.StringVar(value="Displacement recorder ready; ArUco origin is not required")
        self.z_levels_var = tk.StringVar(value=self._z_levels_status_text())
        self.pcb_vision_var = tk.StringVar(value="Sensor vision: ready to start")
        self.sensor_flash_var = tk.StringVar(value=self._sensor_flash_status_text())
        self.aruco_start_var = tk.StringVar(value=self._aruco_start_status_text())
        self.sheet2_start_var = tk.StringVar(value=self._sheet2_start_status_text())
        self.pcb_map_var = tk.StringVar(value="2×10 map: upper survey pose not confirmed")
        self.measurement_axis_var = tk.StringVar(value="X grid step")
        self.measurement_intervals_var = tk.IntVar(value=1)
        self.dry_run_var = tk.BooleanVar(value=True)
        self.sheet_var = tk.StringVar(value="A")
        self.reflash_pcb_var = tk.StringVar(value=self._default_reflash_selection())
        reflash_sources = self._reflash_source_choices()
        self.reflash_source_var = tk.StringVar(value=reflash_sources[0])
        self.reflash_sheet1_heading_var = tk.StringVar(value="Physical Sheet 1")
        self.reflash_sheet2_heading_var = tk.StringVar(value="Physical Sheet 2")
        self._update_reflash_sheet_headings()
        self.transform_vars = {
            "A": tk.StringVar(value="Not calibrated"),
            "B": tk.StringVar(value="Not calibrated"),
        }

        self._recover_unlogged_factory_batch(startup_factory_states)

        self._build_ui()
        self._bind_jog_keys()
        self.bind_all("<FocusOut>", self._on_keyboard_focus_out, add="+")
        self._update_button_states()
        self._show_config_status()
        # Legacy multi-board transforms are intentionally not loaded while the
        # calibration-only ArUco workflow is being commissioned.
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind_all("<Escape>", self._cancel_from_key)
        self.after(75, self._drain_ui_queue)
        self.after(120, self._refresh_preview)
        if self.local_control_file is not None:
            self.after(250, self._poll_local_control)
        threading.Thread(target=self._position_monitor_loop, name="xy-position-monitor", daemon=True).start()
        if auto_connect:
            self.after(250, self._connect_all)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=12)
        root.pack(fill=tk.BOTH, expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)

        connection = ttk.Frame(root)
        connection.grid(row=0, column=0, sticky="ew")
        connection.columnconfigure(8, weight=1)
        ttk.Label(connection, textvariable=self.cnc_status_var).grid(row=0, column=0, padx=(0, 10))
        self.action_buttons["connect_cnc"] = ttk.Button(connection, text="Connect CNC", command=self._connect_cnc)
        self.action_buttons["connect_cnc"].grid(row=0, column=1, padx=3)
        self.action_buttons["disconnect_cnc"] = ttk.Button(
            connection, text="Disconnect CNC", command=self._disconnect_cnc
        )
        self.action_buttons["disconnect_cnc"].grid(row=0, column=2, padx=3)
        self.action_buttons["unlock"] = ttk.Button(connection, text="Unlock", command=self._unlock)
        self.action_buttons["unlock"].grid(row=0, column=3, padx=3)
        self.action_buttons["home_z"] = ttk.Button(connection, text="Home Z", command=self._home_z)
        self.action_buttons["home_z"].grid(row=0, column=4, padx=3)
        self.action_buttons["cancel"] = ttk.Button(connection, text="Cancel", command=self._cancel)
        self.action_buttons["cancel"].grid(row=0, column=5, padx=3)
        ttk.Separator(connection, orient=tk.VERTICAL).grid(row=0, column=7, sticky="ns", padx=10)
        ttk.Label(connection, textvariable=self.camera_status_var).grid(row=0, column=8, padx=(0, 10))
        self.action_buttons["connect_camera"] = ttk.Button(connection, text="Connect Camera", command=self._connect_camera)
        self.action_buttons["connect_camera"].grid(row=0, column=9, padx=3)
        ttk.Button(connection, text="Open Config", command=self._open_config).grid(row=0, column=10, padx=3)
        self.action_buttons["reload"] = ttk.Button(connection, text="Reload", command=self._reload_config)
        self.action_buttons["reload"].grid(row=0, column=11, padx=3)
        self.action_buttons["restart_app"] = ttk.Button(
            connection, text="Restart App", command=self._restart_app
        )
        self.action_buttons["restart_app"].grid(row=0, column=12, padx=(3, 0))

        status = ttk.Frame(root)
        status.grid(row=1, column=0, sticky="ew", pady=(10, 8))
        status.columnconfigure(0, weight=1)
        ttk.Label(status, textvariable=self.operation_var).grid(row=0, column=0, sticky="w")
        ttk.Label(status, textvariable=self.config_status_var).grid(row=0, column=1, sticky="e")

        notebook = ttk.Notebook(root)
        notebook.grid(row=2, column=0, sticky="nsew")
        self.calibration_tab = ttk.Frame(notebook, padding=10)
        self.flash_tab = ttk.Frame(notebook, padding=10)
        notebook.add(self.calibration_tab, text="Calibration")
        notebook.add(self.flash_tab, text="Flash Sequence")
        self._build_calibration_tab()
        self._build_flash_tab()
        notebook.tab(self.flash_tab, state="disabled")

        log_frame = ttk.Frame(root)
        log_frame.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        log_frame.columnconfigure(0, weight=1, uniform="output")
        log_frame.columnconfigure(1, weight=1, uniform="output")

        movement_log_frame = ttk.LabelFrame(log_frame, text="CNC / Movement", padding=4)
        movement_log_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        movement_log_frame.columnconfigure(0, weight=1)
        self.log_text = tk.Text(
            movement_log_frame, height=7, wrap=tk.WORD, state=tk.DISABLED
        )
        self.log_text.grid(row=0, column=0, sticky="nsew")
        movement_scrollbar = ttk.Scrollbar(
            movement_log_frame, orient=tk.VERTICAL, command=self.log_text.yview
        )
        movement_scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=movement_scrollbar.set)

        programmer_log_frame = ttk.LabelFrame(
            log_frame, text="Programmer / J-Link", padding=4
        )
        programmer_log_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        programmer_log_frame.columnconfigure(0, weight=1)
        self.programmer_log_text = tk.Text(
            programmer_log_frame, height=7, wrap=tk.WORD, state=tk.DISABLED
        )
        self.programmer_log_text.grid(row=0, column=0, sticky="nsew")
        programmer_scrollbar = ttk.Scrollbar(
            programmer_log_frame,
            orient=tk.VERTICAL,
            command=self.programmer_log_text.yview,
        )
        programmer_scrollbar.grid(row=0, column=1, sticky="ns")
        self.programmer_log_text.configure(yscrollcommand=programmer_scrollbar.set)

    def _load_grid_step_records(self) -> dict[str, list[dict[str, Any]]]:
        records: dict[str, list[dict[str, Any]]] = {"x": [], "y": []}
        plan_path = self.config_path.parent / "sheet1_grid_plan.json"
        if not plan_path.exists():
            return records
        try:
            payload = json.loads(plan_path.read_text())
            for axis in ("x", "y"):
                trials = payload.get(f"{axis}_grid_trials")
                if isinstance(trials, list):
                    records[axis] = [trial for trial in trials if isinstance(trial, dict)]
                    continue
                legacy = payload.get(f"{axis}_grid_step")
                if isinstance(legacy, dict) and "step_vector_machine_xy_mm" in legacy:
                    records[axis] = [legacy]
        except (OSError, ValueError, TypeError):
            return {"x": [], "y": []}
        return records

    def _load_z_level_records(self) -> dict[str, dict[str, Any]]:
        path = self.config_path.parent / "sheet1_z_levels.json"
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError, TypeError):
            return {}
        levels = payload.get("levels", {})
        return {
            key: value
            for key, value in levels.items()
            if key in {"safe", "y_travel_safe", "flash"} and isinstance(value, dict)
        }

    def _z_levels_status_text(self) -> str:
        def value(name: str) -> str:
            record = self.z_level_records.get(name)
            return "not recorded" if record is None else f"{float(record['work_z_mm']):+.3f} mm"

        return (
            f"Safe Z: {value('safe')} | Y-Travel Safe Z: {value('y_travel_safe')} | "
            f"Flash Z: {value('flash')}"
        )

    def _load_sensor_flash_record(self) -> dict[str, Any]:
        path = self.config_path.parent / "sensor_flash_offset.json"
        if not path.exists():
            return {
                "coordinate_space": "GRBL MPos",
                "sensor_position_mpos_mm": None,
                "flash_position_mpos_mm": None,
                "sensor_to_flash_xy_mm": None,
                "status": "not_recorded",
            }
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            return {
                "coordinate_space": "GRBL MPos",
                "sensor_position_mpos_mm": None,
                "flash_position_mpos_mm": None,
                "sensor_to_flash_xy_mm": None,
                "status": "invalid",
            }
        return payload if isinstance(payload, dict) else {}

    def _load_aruco_start_record(self) -> dict[str, Any]:
        path = self.config_path.parent / "aruco_to_start_offset.json"
        if not path.exists():
            return {"aruco_to_start_xy_mm": None, "status": "not_recorded"}
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            return {"aruco_to_start_xy_mm": None, "status": "invalid"}
        return payload if isinstance(payload, dict) else {}

    def _load_sheet2_start_record(self) -> dict[str, Any]:
        path = self.config_path.parent / "sheet2_start_offset.json"
        if not path.exists():
            return {"sheet1_last_pogo_to_sheet2_sensor_xy_mm": None, "status": "not_recorded"}
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError, TypeError):
            return {"sheet1_last_pogo_to_sheet2_sensor_xy_mm": None, "status": "invalid"}
        return payload if isinstance(payload, dict) else {}

    def _save_sheet2_start_record(self) -> None:
        path = self.config_path.parent / "sheet2_start_offset.json"
        path.write_text(json.dumps(self.sheet2_start_record, indent=2) + "\n")

    def _sheet2_start_status_text(self) -> str:
        start = self.sheet2_start_record.get("transition_start_mpos_mm")
        if self.sheet2_start_record.get("status") == "recording" and isinstance(start, list):
            return "Sheet 2 transition started — jog camera near bottom-left sensor, then record endpoint"
        offset = self.sheet2_start_record.get("sheet1_last_pogo_to_sheet2_sensor_xy_mm")
        if isinstance(offset, list) and len(offset) >= 2:
            return f"Sheet 1 final pogo→Sheet 2 start: X {float(offset[0]):+.3f}, Y {float(offset[1]):+.3f} mm"
        return "Sheet 2 bottom-left start not recorded"

    def _save_aruco_start_record(self) -> None:
        path = self.config_path.parent / "aruco_to_start_offset.json"
        path.write_text(json.dumps(self.aruco_start_record, indent=2) + "\n")

    def _aruco_start_status_text(self) -> str:
        offset = self.aruco_start_record.get("aruco_to_start_xy_mm")
        if isinstance(offset, list) and len(offset) >= 2:
            return f"ArUco→start: X {float(offset[0]):+.3f} mm, Y {float(offset[1]):+.3f} mm"
        return "ArUco→bottom-left start not recorded"

    def _save_sensor_flash_record(self) -> None:
        path = self.config_path.parent / "sensor_flash_offset.json"
        path.write_text(json.dumps(self.sensor_flash_record, indent=2) + "\n")

    def _sensor_flash_status_text(self) -> str:
        sensor = self.sensor_flash_record.get("sensor_position_mpos_mm")
        offset = self.sensor_flash_record.get("sensor_to_flash_xy_mm")
        if isinstance(offset, list) and len(offset) >= 2:
            return f"Sensor→flash offset: X {float(offset[0]):+.3f} mm, Y {float(offset[1]):+.3f} mm"
        if isinstance(sensor, list) and len(sensor) >= 2:
            return f"Position 1 recorded: X {float(sensor[0]):+.3f} mm, Y {float(sensor[1]):+.3f} mm — jog pogos into place"
        return "Position 1 not recorded"

    def _load_saved_flash_sequence(
        self, sheet_number: int | None = None
    ) -> dict[str, Any] | None:
        selected_sheet = (
            int(sheet_number)
            if sheet_number is not None
            else int(getattr(self, "active_factory_sheet", 1))
        )
        path = self.config_path.parent / self._sequence_checkpoint_filename(selected_sheet)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(payload, dict):
            return None
        if int(payload.get("sheet_number", 1)) != selected_sheet:
            return None
        slots = payload.get("slots")
        current = payload.get("current_sequence_number")
        if not isinstance(slots, list) or len(slots) != 20:
            return None
        if not isinstance(current, int) or not 1 <= current <= 20:
            return None
        expected_route = self._bottom_left_flash_route()
        for index, slot in enumerate(slots):
            if not isinstance(slot, dict):
                return None
            expected_column, expected_row = expected_route[index]
            if slot.get("column") != expected_column + 1:
                return None
            if slot.get("row_from_bottom") != expected_row + 1:
                return None
        return payload

    def _load_clean_close_anchor(self) -> dict[str, object] | None:
        path = self.config_path.parent / "last_machine_position.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(payload, dict):
            return None
        checkpoint_reason = payload.get("checkpoint_reason")
        graceful_checkpoint = (
            payload.get("coordinate_frame_preserved") is True
            and checkpoint_reason in self.FRAME_PRESERVING_CHECKPOINT_REASONS
        )
        recoverable_terminal_checkpoint = (
            checkpoint_reason in self.POWER_LOSS_RECOVERY_CHECKPOINT_REASONS
            and isinstance(payload.get("z_work_offset_mpos_mm"), (int, float))
        )
        if not graceful_checkpoint and not recoverable_terminal_checkpoint:
            return None
        if payload.get("coordinate_reference_type") != "aruco_id_2":
            return None
        current = payload.get("current_machine_mpos_mm")
        origin = payload.get("aruco_origin_mpos_xy_mm")
        if not isinstance(current, list) or len(current) < 3:
            return None
        if not isinstance(origin, list) or len(origin) < 2:
            return None
        try:
            saved_current = tuple(float(value) for value in current[:3])
            saved_origin = tuple(float(value) for value in origin[:2])
        except (TypeError, ValueError):
            return None
        if not np.isfinite(saved_current).all() or not np.isfinite(saved_origin).all():
            return None
        requested_sheet = payload.get("sheet_number")
        candidate_sheets = (
            (int(requested_sheet),)
            if requested_sheet in {1, 2}
            else (1, 2)
        )
        for sheet_number in candidate_sheets:
            sequence = self._load_saved_flash_sequence(sheet_number)
            if sequence is None:
                continue
            sequence_number = int(sequence.get("current_sequence_number", 0))
            if payload.get("sequence_number") != sequence_number:
                continue
            checkpoint_origin = sequence.get("aruco_origin_mpos_xy_mm")
            if not isinstance(checkpoint_origin, list) or len(checkpoint_origin) < 2:
                continue
            if float(
                np.linalg.norm(
                    np.asarray(checkpoint_origin[:2], dtype=float)
                    - np.asarray(saved_origin, dtype=float)
                )
            ) > 0.01:
                continue
            checkpoint_current = sequence.get("current_machine_mpos_mm")
            if isinstance(checkpoint_current, list) and len(checkpoint_current) >= 2:
                if float(
                    np.linalg.norm(
                        np.asarray(checkpoint_current[:2], dtype=float)
                        - np.asarray(saved_current[:2], dtype=float)
                    )
                ) > 0.25:
                    continue
            z_offset_raw = payload.get("z_work_offset_mpos_mm")
            if not isinstance(z_offset_raw, (int, float)):
                z_offset_raw = sequence.get("z_work_offset_mpos_mm")
            if isinstance(z_offset_raw, (int, float)):
                saved_z_offset = float(z_offset_raw)
            elif (
                sequence_number == self.SHEET_COLUMNS * self.SHEET_ROWS
                and isinstance(checkpoint_current, list)
                and len(checkpoint_current) >= 3
                and abs(float(checkpoint_current[2]) - saved_current[2]) <= 0.05
            ):
                # Legacy completed-sheet checkpoints predate explicit Z-offset
                # persistence. PCB 20/40 always ended at Vision Z.
                saved_z_offset = saved_current[2] - self.VISION_Z_MM
            else:
                continue
            if not np.isfinite(saved_z_offset):
                continue
            return {
                "saved_anchor_mpos_mm": saved_current,
                "old_aruco_origin_xy_mm": saved_origin,
                "saved_z_work_offset_mpos_mm": saved_z_offset,
                "sheet_number": sheet_number,
                "saved_at": payload.get("saved_at"),
                "checkpoint_reason": payload.get("checkpoint_reason"),
            }
        return None

    def _activate_factory_sheet(self, sheet_number: int) -> None:
        if sheet_number not in {1, 2}:
            raise ValueError(f"Unsupported factory sheet: {sheet_number}")
        self.active_factory_sheet = sheet_number
        self.factory_journal = self.factory_journals[sheet_number]
        self.factory_run_state = self.factory_journal.load()

    def _unfinished_factory_sheets(self) -> list[int]:
        return [
            sheet
            for sheet, journal in self.factory_journals.items()
            if self._factory_state_has_remaining_payload(journal.load())
        ]

    def _prepare_factory_journals_for_restart(
        self,
        sheet_numbers: tuple[int, ...],
    ) -> None:
        """Make selected journals terminal before a deliberate PCB-1 restart.

        The old payload is retained until the new per-sheet journal is created,
        but it is no longer resumable and its result colors are hidden. This is
        intentionally separate from Resume Saved Run, which never calls here.
        """
        if not sheet_numbers or any(sheet not in {1, 2} for sheet in sheet_numbers):
            raise ValueError(f"Invalid factory restart scope: {sheet_numbers}")
        restarted_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        for sheet_number in dict.fromkeys(sheet_numbers):
            journal = self.factory_journals[sheet_number]
            state = journal.load()
            if isinstance(state, dict):
                prior_status = str(state.get("status", "unknown"))
                prior_next = state.get("next_route_index")
                state["status"] = "superseded_restart"
                state["superseded_at"] = restarted_at
                state["superseded_reason"] = (
                    f"Flash Sheet {sheet_number} restarted from PCB 1"
                )
                state["active"] = None
                journal.save(state)
                self._queue_log(
                    f"FACTORY RESTART: Sheet {sheet_number} replaced saved status "
                    f"{prior_status!r} at route index {prior_next}; restarting from PCB 1"
                )
        self.factory_startup_conflict = False
        selected = self.__dict__.get("selected_reflash_pcbs")
        if isinstance(selected, set):
            for sheet_number in sheet_numbers:
                first = 1 if sheet_number == 1 else 21
                selected.difference_update(range(first, first + 20))
        self._refresh_pcb_results_from_journals()

    def _save_factory_run_state(self) -> None:
        with self.factory_state_lock:
            if self.factory_run_state is not None:
                self.factory_journal.save(self.factory_run_state)

    def _factory_batch_log_path(self, batch_id: str) -> Path:
        return self.config_path.parent / "factory_batch_logs" / f"batch_{batch_id}.json"

    def _live_factory_batch_ids(self) -> set[str]:
        active_batch_id = self.__dict__.get("active_factory_batch_id")
        if active_batch_id:
            # While a new pair is running, the other live journal can still
            # contain the preceding pair until that sheet begins. It is a
            # selectable previous batch, not part of the current result set.
            return {str(active_batch_id)}
        ids: set[str] = set()
        for journal in self.factory_journals.values():
            state = journal.load()
            if isinstance(state, dict) and state.get("batch_id"):
                ids.add(str(state["batch_id"]))
        return ids if len(ids) == 1 else set()

    def _reflash_source_choices(self) -> tuple[str, ...]:
        """Return physical sheet pairs instead of internal timestamps or batch IDs."""
        current_ids = self._live_factory_batch_ids()
        current_numbers: list[int] = []
        if len(current_ids) == 1:
            try:
                current_payload = json.loads(
                    self._factory_batch_log_path(next(iter(current_ids))).read_text(
                        encoding="utf-8"
                    )
                )
                raw_numbers = current_payload.get("physical_sheet_numbers", [])
                if isinstance(raw_numbers, list) and len(raw_numbers) == 2:
                    current_numbers = [int(raw_numbers[0]), int(raw_numbers[1])]
            except (OSError, ValueError, TypeError):
                pass
        current_label = (
            f"Sheets {current_numbers[0]}–{current_numbers[1]} (current)"
            if current_numbers
            else "Current sheets"
        )
        choices = [current_label]
        mapping: dict[str, str | None] = {choices[0]: None}
        logs_dir = self.config_path.parent / "factory_batch_logs"
        saved: list[tuple[int, str, str]] = []
        for path in logs_dir.glob("batch_*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            batch_id = str(payload.get("batch_id") or path.stem.removeprefix("batch_"))
            if batch_id in current_ids:
                continue
            if payload.get("physical_run_status") == "superseded_by_restart":
                continue
            raw_numbers = payload.get("physical_sheet_numbers")
            if not isinstance(raw_numbers, list) or len(raw_numbers) != 2:
                continue
            numbers = (int(raw_numbers[0]), int(raw_numbers[1]))
            label = f"Sheets {numbers[0]}–{numbers[1]}"
            saved.append((max(numbers), label, batch_id))
        for _latest_sheet, label, batch_id in sorted(saved, reverse=True):
            mapping[label] = batch_id
            choices.append(label)
        self.reflash_source_batch_ids = mapping
        return tuple(choices)

    def _selected_reflash_physical_sheet_numbers(self) -> tuple[int, int] | None:
        batch_id = self._selected_reflash_batch_id()
        if batch_id is None:
            current_ids = self._live_factory_batch_ids()
            if len(current_ids) != 1:
                return None
            batch_id = next(iter(current_ids))
        try:
            payload = json.loads(
                self._factory_batch_log_path(batch_id).read_text(encoding="utf-8")
            )
            raw = payload.get("physical_sheet_numbers")
            if isinstance(raw, list) and len(raw) == 2:
                return int(raw[0]), int(raw[1])
        except (OSError, ValueError, TypeError):
            pass
        return None

    def _update_reflash_sheet_headings(self) -> None:
        numbers = self._selected_reflash_physical_sheet_numbers()
        left = self.__dict__.get("reflash_sheet1_heading_var")
        right = self.__dict__.get("reflash_sheet2_heading_var")
        if left is not None:
            left.set("Physical Sheet 1" if numbers is None else f"Physical Sheet {numbers[0]}")
        if right is not None:
            right.set("Physical Sheet 2" if numbers is None else f"Physical Sheet {numbers[1]}")

    def _selected_reflash_batch_id(self) -> str | None:
        mapping = self.__dict__.get("reflash_source_batch_ids", {})
        variable = self.__dict__.get("reflash_source_var")
        label = variable.get() if variable is not None else ""
        return mapping.get(label)

    def _load_selected_reflash_batch(self) -> dict[str, Any] | None:
        batch_id = self._selected_reflash_batch_id()
        if batch_id is None:
            return None
        path = self._factory_batch_log_path(batch_id)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or str(payload.get("batch_id")) != batch_id:
            raise RuntimeError(f"Selected reflash record {batch_id} is invalid")
        return payload

    def _save_selected_reflash_batch(self, payload: dict[str, Any]) -> None:
        batch_id = self._selected_reflash_batch_id()
        if batch_id is None or str(payload.get("batch_id")) != batch_id:
            raise RuntimeError("The selected historical reflash record changed")
        payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self._write_factory_batch_payload(batch_id, payload)

    def _on_reflash_source_changed(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        if self.busy or self.reflash_in_progress:
            return
        self.selected_reflash_pcbs.clear()
        self._refresh_pcb_results_from_journals()
        self._update_reflash_sheet_headings()
        self.operation_var.set(f"Reflash records: {self.reflash_source_var.get()}")
        self._update_button_states()

    def _refresh_reflash_source_choices(self, *, select_current: bool = False) -> None:
        choices = self._reflash_source_choices()
        combo = self.__dict__.get("reflash_source_combo")
        if combo is not None:
            combo.configure(values=choices)
        variable = self.__dict__.get("reflash_source_var")
        if variable is not None and (select_current or variable.get() not in choices):
            variable.set(choices[0])
            self.selected_reflash_pcbs.clear()
            self._refresh_pcb_results_from_journals()
        self._update_reflash_sheet_headings()

    def _next_physical_sheet_numbers(self) -> tuple[int, int]:
        highest = 0
        logs_dir = self.config_path.parent / "factory_batch_logs"
        for path in logs_dir.glob("batch_*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                raw = payload.get("physical_sheet_numbers")
                if isinstance(raw, list) and len(raw) == 2:
                    highest = max(highest, int(raw[0]), int(raw[1]))
            except (OSError, ValueError, TypeError):
                continue
        return highest + 1, highest + 2

    def _start_factory_batch_log(self) -> str:
        """Create a durable, append-only-by-batch record for one pair of sheets."""
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        batch_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        physical_sheets = self._next_physical_sheet_numbers()
        self.active_factory_batch_id = batch_id
        payload = {
            "schema_version": 1,
            "batch_id": batch_id,
            "created_at": now,
            "updated_at": now,
            "status": "starting",
            "run_plan": [1, 2],
            "physical_sheet_numbers": list(physical_sheets),
            "release": {
                "repository": str(self.factory_programmer.repository),
                "commit": self.FACTORY_COMMIT,
                "image_sha256": self.FACTORY_IMAGE_SHA256,
                "jlink_serial": self.FACTORY_JLINK_SERIAL,
            },
            "parameters": self._factory_batch_parameters(),
            "sheets": {},
            "results": {},
            "failed_pcbs": [],
            "event_log": str(
                self.config_path.parent
                / "factory_batch_logs"
                / f"batch_{batch_id}.log"
            ),
        }
        self._write_factory_batch_payload(batch_id, payload)
        self._refresh_reflash_source_choices(select_current=True)
        self._queue_log(
            f"FACTORY BATCH LOG: started {batch_id} for physical sheets "
            f"{physical_sheets[0]}–{physical_sheets[1]}; "
            f"{self._factory_batch_log_path(batch_id)}"
        )
        return batch_id

    def _recover_unlogged_factory_batch(
        self, startup_states: dict[int, dict[str, Any] | None]
    ) -> None:
        """Upgrade an in-progress pre-batch-log Flash All without losing it."""
        if self.active_factory_batch_id is not None:
            return
        sheet1 = startup_states.get(1)
        sheet2 = startup_states.get(2)
        if not isinstance(sheet1, dict) or not isinstance(sheet2, dict):
            return
        if sheet1.get("batch_id") or sheet2.get("batch_id"):
            return
        plans = (sheet1.get("run_plan"), sheet2.get("run_plan"))
        if [1, 2] not in plans:
            return
        if not (
            self._factory_state_has_remaining_payload(sheet1)
            or self._factory_state_has_remaining_payload(sheet2)
        ):
            return
        batch_id = "recovered_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        self.active_factory_batch_id = batch_id
        for sheet_number, state in ((1, sheet1), (2, sheet2)):
            state["batch_id"] = batch_id
            self.factory_journals[sheet_number].save(state)
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self._write_factory_batch_payload(
            batch_id,
            {
                "schema_version": 1,
                "batch_id": batch_id,
                "created_at": sheet1.get("created_at", now),
                "updated_at": now,
                "status": "recovered_in_progress",
                "run_plan": [1, 2],
                "release": sheet1.get("release", sheet2.get("release", {})),
                "parameters": self._factory_batch_parameters(),
                "sheets": {},
                "results": {},
                "failed_pcbs": [],
                "event_log": str(
                    self.config_path.parent
                    / "factory_batch_logs"
                    / f"batch_{batch_id}.log"
                ),
                "note": "Recovered from pre-batch-log factory journals",
            },
        )
        self._snapshot_factory_batch_log(status="recovered_in_progress")
        self._queue_log(f"FACTORY BATCH LOG: recovered existing two-sheet run as {batch_id}")

    def _factory_batch_parameters(self) -> dict[str, Any]:
        def recorded_xy(payload: object, key: str) -> list[float] | None:
            if not isinstance(payload, dict):
                return None
            raw = payload.get(key)
            if not isinstance(raw, list) or len(raw) < 2:
                return None
            return [float(raw[0]), float(raw[1])]

        flash_record = self.z_level_records.get("flash")
        recorded_flash_z = (
            float(flash_record["work_z_mm"])
            if isinstance(flash_record, dict)
            and isinstance(flash_record.get("work_z_mm"), (int, float))
            else None
        )
        try:
            right = list(self._selected_grid_step("x"))
            down = list(self._selected_grid_step("y"))
        except Exception:
            right = None
            down = None
        return {
            "aruco_marker_id": self.ARUCO_MARKER_ID,
            "aruco_origin_mpos_xy_mm": (
                list(self.qr1_head_center_xy) if self.qr1_head_center_xy is not None else None
            ),
            "sheet1_aruco_to_sensor1_xy_mm": recorded_xy(
                self.aruco_start_record, "aruco_to_start_xy_mm"
            ),
            "sheet1_last_pogo_to_sheet2_sensor1_xy_mm": recorded_xy(
                self.sheet2_start_record,
                "sheet1_last_pogo_to_sheet2_sensor_xy_mm",
            ),
            "sensor_to_pogo_xy_mm": recorded_xy(
                self.sensor_flash_record, "sensor_to_flash_xy_mm"
            ),
            "grid_right_xy_mm": right,
            "grid_down_xy_mm": down,
            "vision_z_work_mm": self.VISION_Z_MM,
            "recorded_flash_z_work_mm": recorded_flash_z,
            "effective_flash_z_work_mm": (
                self._automatic_flash_z(recorded_flash_z)
                if recorded_flash_z is not None
                else None
            ),
            "batch_end_z_work_mm": self.BATCH_END_Z_MM,
            "xy_feed_mm_min": self.config.motion.xy_feed_mm_min,
            "z_feed_mm_min": self.Z_RETRACT_FEED_MM_MIN,
            "cv_correction_feed_mm_min": self.CV_CORRECTION_FEED_MM_MIN,
            "camera_unreachable_top_rows": self.CAMERA_UNREACHABLE_TOP_ROWS,
            "cv_route_positions": sorted(self.AUTOMATIC_CV_SEQUENCE_NUMBERS),
        }

    def _write_factory_batch_payload(
        self, batch_id: str, payload: dict[str, Any]
    ) -> None:
        path = self._factory_batch_log_path(batch_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    def _snapshot_factory_batch_log(
        self,
        *,
        status: str | None = None,
        note: str | None = None,
    ) -> None:
        batch_id = self.__dict__.get("active_factory_batch_id")
        if not batch_id:
            return
        path = self._factory_batch_log_path(batch_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            payload = {
                "schema_version": 1,
                "batch_id": batch_id,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "run_plan": [1, 2],
                "parameters": self._factory_batch_parameters(),
            }
        sheets: dict[str, Any] = {}
        combined_results: dict[str, Any] = {}
        failures: set[int] = set()
        for sheet_number, journal in self.factory_journals.items():
            state = journal.load()
            if not isinstance(state, dict) or state.get("batch_id") != batch_id:
                continue
            sheets[str(sheet_number)] = state
            results = state.get("results", {})
            if isinstance(results, dict):
                combined_results.update(results)
            failures.update(int(value) for value in state.get("failed_pcbs", []))
        payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if status is not None:
            payload["status"] = status
        if note is not None:
            payload["note"] = note
        payload["sheets"] = sheets
        payload["results"] = combined_results
        payload["failed_pcbs"] = sorted(failures)
        payload["passed_count"] = sum(
            1
            for result in combined_results.values()
            if isinstance(result, dict) and result.get("status") == "pass"
        )
        payload["failed_count"] = len(failures)
        self._write_factory_batch_payload(batch_id, payload)

    def _begin_factory_run_state(
        self,
        sheet_number: int,
        aruco_origin: tuple[float, float],
        start_offset: tuple[float, float],
        flash_offset: tuple[float, float],
        flash_z: float,
        current_mpos: tuple[float, float, float],
        run_plan: tuple[int, ...] | None = None,
    ) -> None:
        if sheet_number not in {1, 2}:
            raise ValueError(f"Unsupported factory sheet: {sheet_number}")
        if self.active_factory_sheet != sheet_number:
            self._activate_factory_sheet(sheet_number)
        created_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        first_pcb_number = self._global_pcb_number(sheet_number, 0)
        effective_plan = run_plan or (sheet_number,)
        if sheet_number not in effective_plan or any(
            sheet not in {1, 2} for sheet in effective_plan
        ):
            raise ValueError(f"Invalid factory run plan: {effective_plan}")
        with self.factory_state_lock:
            self.factory_run_state = {
                "run_id": uuid.uuid4().hex,
                "batch_id": self.__dict__.get("active_factory_batch_id"),
                "created_at": created_at,
                "status": "preflight",
                "sheet_numbers": [sheet_number],
                "run_plan": list(effective_plan),
                "release": {
                    "repository": str(self.factory_programmer.repository),
                    "commit": self.FACTORY_COMMIT,
                    "image_sha256": self.FACTORY_IMAGE_SHA256,
                    "jlink_serial": self.FACTORY_JLINK_SERIAL,
                },
                "controller_session_id": self.controller_session_id,
                "aruco_origin_mpos_xy_mm": list(aruco_origin),
                "start_offset_xy_mm": list(start_offset),
                "sensor_to_pogo_xy_mm": list(flash_offset),
                "vision_z_mm": self.VISION_Z_MM,
                "flash_z_mm": flash_z,
                "next_route_index": 0,
                "last_terminal_route_index": None,
                "active": {
                    "sheet_number": sheet_number,
                    "route_index": 0,
                    "sequence_number": 1,
                    "pcb_number": first_pcb_number,
                    "phase": "initialized",
                    "attempts_started": 0,
                },
                "results": {},
                "failed_pcbs": [],
                "current_machine_mpos_mm": list(current_mpos),
            }
            self.factory_journal.save(self.factory_run_state)

    def _factory_run_has_remaining(self, state: dict[str, Any] | None = None) -> bool:
        payload = state if state is not None else self.factory_run_state
        return self._factory_state_has_remaining_payload(payload)

    @staticmethod
    def _factory_position_reference_invalid(state: object) -> bool:
        if not isinstance(state, dict):
            return False
        if state.get("status") == "paused_reference":
            return True
        # Upgrade the positioning error produced by the immediately preceding
        # app build: PCB 1 had no programmer attempt and its restored anchor
        # failed the initial sensor travel-budget validation.
        active = state.get("active")
        try:
            next_route_index = int(state.get("next_route_index", -1))
            attempts_started = (
                int(active.get("attempts_started", -1))
                if isinstance(active, dict)
                else -1
            )
        except (TypeError, ValueError):
            return False
        return (
            next_route_index == 0
            and isinstance(active, dict)
            and attempts_started == 0
            and "centering exceeded its verified in-frame travel budget"
            in str(state.get("pause_reason", ""))
        )

    def _factory_run_sheet_number(self) -> int | None:
        state = self.factory_run_state
        if not isinstance(state, dict):
            return None
        sheets = state.get("sheet_numbers")
        if not isinstance(sheets, list) or len(sheets) != 1 or sheets[0] not in {1, 2}:
            return None
        return int(sheets[0])

    def _next_planned_factory_sheet(self, sheet_number: int) -> int | None:
        state = self.factory_run_state
        if not isinstance(state, dict):
            return None
        plan = state.get("run_plan", [sheet_number])
        if not isinstance(plan, list):
            return None
        valid = [int(sheet) for sheet in plan if sheet in {1, 2}]
        if sheet_number not in valid:
            return None
        index = valid.index(sheet_number)
        return valid[index + 1] if index + 1 < len(valid) else None

    def _factory_resume_route_index(self) -> int | None:
        with self.factory_state_lock:
            state = self.factory_run_state
            if not self._factory_run_has_remaining(state):
                return None
            assert isinstance(state, dict)
            active = state.get("active")
            if isinstance(active, dict):
                try:
                    index = int(active["route_index"])
                except (KeyError, TypeError, ValueError):
                    index = int(state["next_route_index"])
            else:
                index = int(state["next_route_index"])
            return index if 0 <= index < len(self.flash_sequence_route) else None

    def _checkpoint_factory_active(
        self,
        sheet_number: int,
        route_index: int,
        phase: str,
        mpos: tuple[float, ...] | None = None,
    ) -> None:
        pcb_number = self._global_pcb_number(sheet_number, route_index)
        with self.factory_state_lock:
            if self.factory_run_state is None:
                raise RuntimeError("Factory run journal is not initialized")
            results = self.factory_run_state.setdefault("results", {})
            record = results.setdefault(
                str(pcb_number),
                {
                    "sheet_number": sheet_number,
                    "route_index": route_index,
                    "sequence_number": route_index + 1,
                    "pcb_number": pcb_number,
                    "status": "pending",
                    "attempts": [],
                },
            )
            attempts = record.setdefault("attempts", [])
            self.factory_run_state["status"] = "running"
            self.factory_run_state["next_route_index"] = route_index
            self.factory_run_state["active"] = {
                "sheet_number": sheet_number,
                "route_index": route_index,
                "sequence_number": route_index + 1,
                "pcb_number": pcb_number,
                "phase": phase,
                "attempts_started": len(attempts),
            }
            if mpos is not None and len(mpos) >= 3:
                self.factory_run_state["current_machine_mpos_mm"] = [
                    float(mpos[0]), float(mpos[1]), float(mpos[2])
                ]
            self.factory_journal.save(self.factory_run_state)
        self._queue_pcb_result_status(pcb_number, "active")

    def _start_factory_attempt(self, pcb_number: int, target_attempt: int) -> int:
        with self.factory_state_lock:
            if self.factory_run_state is None:
                raise RuntimeError("Factory run journal is not initialized")
            record = self.factory_run_state["results"][str(pcb_number)]
            attempts = record.setdefault("attempts", [])
            invocation = len(attempts) + 1
            attempts.append(
                {
                    "invocation": invocation,
                    "target_attempt": target_attempt,
                    "status": "running",
                    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
            )
            active = self.factory_run_state.get("active")
            if isinstance(active, dict):
                active["phase"] = f"programming_attempt_{target_attempt}"
                active["attempts_started"] = len(attempts)
            self.factory_journal.save(self.factory_run_state)
            return invocation

    def _finish_factory_attempt(
        self,
        pcb_number: int,
        invocation: int,
        result: ProgramResult,
    ) -> None:
        logs_dir = self.config_path.parent / "factory_run_logs"
        active_batch_id = self.__dict__.get("active_factory_batch_id")
        if active_batch_id:
            logs_dir = logs_dir / active_batch_id
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / f"pcb_{pcb_number:02d}_invocation_{invocation:02d}.log"
        temporary = log_path.with_name(log_path.name + ".tmp")
        temporary.write_text(result.output, encoding="utf-8")
        os.replace(temporary, log_path)
        result_payload = result.to_json()
        result_payload.pop("output", None)
        result_payload["output_log"] = str(log_path)
        result_payload["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with self.factory_state_lock:
            if self.factory_run_state is None:
                raise RuntimeError("Factory run journal is not initialized")
            attempts = self.factory_run_state["results"][str(pcb_number)]["attempts"]
            attempt = next(
                item for item in attempts if int(item.get("invocation", -1)) == invocation
            )
            attempt.update(result_payload)
            attempt["status"] = result.classification.value
            self.factory_journal.save(self.factory_run_state)
        self._snapshot_factory_batch_log(status="running")

    def _factory_target_failures(self, pcb_number: int) -> int:
        with self.factory_state_lock:
            if self.factory_run_state is None:
                return 0
            record = self.factory_run_state.get("results", {}).get(str(pcb_number), {})
            return sum(
                1
                for attempt in record.get("attempts", [])
                if attempt.get("classification") == ProgramClassification.TARGET_FAILURE.value
            )

    def _finish_factory_pcb(
        self,
        sheet_number: int,
        route_index: int,
        *,
        passed: bool,
        mpos: tuple[float, ...],
    ) -> None:
        pcb_number = self._global_pcb_number(sheet_number, route_index)
        with self.factory_state_lock:
            if self.factory_run_state is None:
                raise RuntimeError("Factory run journal is not initialized")
            record = self.factory_run_state["results"][str(pcb_number)]
            record["status"] = "pass" if passed else "failed"
            record["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            record["terminal_mpos_mm"] = [float(value) for value in mpos[:3]]
            failed = set(int(value) for value in self.factory_run_state.get("failed_pcbs", []))
            if passed:
                failed.discard(pcb_number)
            else:
                failed.add(pcb_number)
            self.factory_run_state["failed_pcbs"] = sorted(failed)
            self.factory_run_state["last_terminal_route_index"] = route_index
            self.factory_run_state["next_route_index"] = route_index + 1
            self.factory_run_state["active"] = None
            self.factory_run_state["current_machine_mpos_mm"] = [
                float(mpos[0]), float(mpos[1]), float(mpos[2])
            ]
            if route_index + 1 >= len(self.flash_sequence_route):
                self.factory_run_state["status"] = "complete"
            self.factory_journal.save(self.factory_run_state)
        self._queue_pcb_result_status(pcb_number, "pass" if passed else "failed")
        self._snapshot_factory_batch_log(status="running")

    def _pause_factory_run(
        self,
        status: str,
        message: str,
        mpos: tuple[float, ...] | None = None,
    ) -> None:
        with self.factory_state_lock:
            if self.factory_run_state is None:
                return
            self.factory_run_state["status"] = status
            self.factory_run_state["pause_reason"] = message
            active = self.factory_run_state.get("active")
            if isinstance(active, dict):
                active["phase"] = status
                active["pause_phase"] = status
            if mpos is not None and len(mpos) >= 3:
                self.factory_run_state["current_machine_mpos_mm"] = [
                    float(mpos[0]), float(mpos[1]), float(mpos[2])
                ]
            self.factory_journal.save(self.factory_run_state)
        self._snapshot_factory_batch_log(status=status, note=message)

    def _factory_failed_pcbs(self) -> list[int]:
        with self.factory_state_lock:
            if self.factory_run_state is None:
                return []
            return sorted(int(value) for value in self.factory_run_state.get("failed_pcbs", []))

    @classmethod
    def _factory_pcb_statuses(
        cls,
        states: dict[int, dict[str, Any] | None],
    ) -> dict[int, str]:
        statuses = {pcb_number: "unattempted" for pcb_number in range(1, 41)}
        for sheet_number in (1, 2):
            state = states.get(sheet_number)
            if not isinstance(state, dict):
                continue
            if state.get("status") == "superseded_restart":
                continue
            results = state.get("results", {})
            if isinstance(results, dict):
                for raw_number, record in results.items():
                    if not isinstance(record, dict):
                        continue
                    try:
                        pcb_number = int(raw_number)
                    except (TypeError, ValueError):
                        continue
                    if not 1 <= pcb_number <= 40:
                        continue
                    status = str(record.get("status", "pending"))
                    statuses[pcb_number] = (
                        status if status in {"pass", "failed"} else "pending"
                    )
            active = state.get("active")
            if isinstance(active, dict):
                try:
                    active_number = int(active["pcb_number"])
                except (KeyError, TypeError, ValueError):
                    continue
                if 1 <= active_number <= 40:
                    statuses[active_number] = "active"
        return statuses

    @staticmethod
    def _reflash_choice_label(pcb_number: int, status: str) -> str:
        label = {
            "pass": "Passed",
            "failed": "Failed",
            "active": "Active",
            "pending": "Pending",
            "unattempted": "Not attempted",
        }.get(status, status.title())
        return f"{pcb_number} — {label}"

    def _reflash_choice_values(self) -> tuple[str, ...]:
        return tuple(
            self._reflash_choice_label(pcb_number, self.pcb_result_statuses[pcb_number])
            for pcb_number in range(1, 41)
        )

    def _default_reflash_selection(self) -> str:
        failed = [
            pcb_number
            for pcb_number, status in self.pcb_result_statuses.items()
            if status == "failed"
        ]
        selected = min(failed) if failed else 1
        return self._reflash_choice_label(selected, self.pcb_result_statuses[selected])

    def _selected_reflash_pcb(self) -> int | None:
        selected = self.__dict__.get("selected_reflash_pcbs", set())
        if selected:
            return min(selected)
        raw = self.reflash_pcb_var.get().strip()
        try:
            pcb_number = int(raw.split("—", 1)[0].strip())
        except (TypeError, ValueError):
            return None
        return pcb_number if 1 <= pcb_number <= 40 else None

    def _selected_reflash_numbers(self) -> list[int]:
        selected = self.__dict__.get("selected_reflash_pcbs", set())
        return sorted(
            pcb_number
            for pcb_number in selected
            if 1 <= pcb_number <= 40
            and self.pcb_result_statuses.get(pcb_number) != "unattempted"
        )

    def _toggle_reflash_pcb_selection(self, pcb_number: int) -> None:
        if self.busy or self.reflash_in_progress:
            return
        if self.pcb_result_statuses.get(pcb_number) == "unattempted":
            self.operation_var.set(
                f"PCB {pcb_number} has no completed position to reflash"
            )
            return
        if pcb_number in self.selected_reflash_pcbs:
            self.selected_reflash_pcbs.remove(pcb_number)
        else:
            self.selected_reflash_pcbs.add(pcb_number)
        self._refresh_pcb_result_grid_widgets()
        self._update_button_states()

    def _refresh_pcb_results_from_journals(self) -> None:
        payload = self._load_selected_reflash_batch()
        if payload is None:
            current_ids = self._live_factory_batch_ids()
            states = {}
            for sheet, journal in self.factory_journals.items():
                state = journal.load()
                if (
                    current_ids
                    and isinstance(state, dict)
                    and str(state.get("batch_id")) not in current_ids
                ):
                    state = None
                states[sheet] = state
        else:
            sheets = payload.get("sheets", {})
            states = {
                sheet: sheets.get(str(sheet)) if isinstance(sheets, dict) else None
                for sheet in (1, 2)
            }
        self.pcb_result_statuses = self._factory_pcb_statuses(states)
        if payload is not None:
            outcomes = payload.get("reflash_outcomes", {})
            if isinstance(outcomes, dict):
                for raw_number, record in outcomes.items():
                    if not isinstance(record, dict):
                        continue
                    try:
                        pcb_number = int(raw_number)
                    except (TypeError, ValueError):
                        continue
                    status = str(record.get("status", ""))
                    if pcb_number in self.pcb_result_statuses and status in {
                        "pass", "failed", "pending", "active"
                    }:
                        self.pcb_result_statuses[pcb_number] = status
        self._refresh_pcb_result_grid_widgets()

    def _set_pcb_result_status(self, pcb_number: int, status: str) -> None:
        if pcb_number not in self.pcb_result_statuses:
            return
        self.pcb_result_statuses[pcb_number] = status
        self._refresh_pcb_result_grid_widgets()

    def _refresh_pcb_result_grid_widgets(self) -> None:
        colors = {
            "pass": ("#237a3b", "#ffffff"),
            "failed": ("#b3261e", "#ffffff"),
            "active": ("#c77700", "#ffffff"),
            "pending": ("#9a6b00", "#ffffff"),
            "unattempted": ("#555555", "#f2f2f2"),
        }
        for pcb_number, label in self.pcb_result_labels.items():
            background, foreground = colors.get(
                self.pcb_result_statuses.get(pcb_number, "unattempted"),
                colors["unattempted"],
            )
            is_selected = pcb_number in self.__dict__.get(
                "selected_reflash_pcbs", set()
            )
            label.configure(
                background=background,
                foreground=foreground,
                highlightthickness=(3 if is_selected else 1),
                highlightbackground=("#5db7ff" if is_selected else "#707070"),
                highlightcolor=("#5db7ff" if is_selected else "#707070"),
                relief=(tk.SUNKEN if is_selected else tk.GROOVE),
                cursor=(
                    "hand2"
                    if self.pcb_result_statuses.get(pcb_number) != "unattempted"
                    else "arrow"
                ),
            )
        button = self.action_buttons.get("reflash_pcb")
        if button is not None:
            count = len(self._selected_reflash_numbers())
            button.configure(
                text=(
                    f"Reflash Selected ({count})"
                    if count
                    else "Reflash Selected"
                )
            )

    @staticmethod
    def _saved_run_has_remaining(saved: dict[str, Any]) -> bool:
        current_number = saved.get("current_sequence_number")
        if isinstance(current_number, int) and current_number < 20:
            return True
        current_sheet = int(saved.get("sheet_number", 1))
        requested = saved.get("automatic_run_sheet_numbers", [])
        if not isinstance(requested, list):
            return False
        valid = [int(sheet) for sheet in requested if sheet in {1, 2}]
        return current_sheet in valid and valid.index(current_sheet) < len(valid) - 1

    def _update_button_states(self) -> None:
        def enabled(name: str, value: bool) -> None:
            button = self.action_buttons.get(name)
            if button is not None:
                button.state(["!disabled"] if value else ["disabled"])

        idle = not self.busy and not self.keyboard_jogging
        paused_intervention = (
            self.busy
            and self.automatic_run_in_progress
            and self.program_paused
            and self.paused_intervention_ready
            and not self.paused_intervention_task_active
            and not self.keyboard_jogging
        )
        controls_idle = idle or paused_intervention
        cnc_connected = self.cnc.connected
        camera_connected = self.camera.connected
        enabled("connect_cnc", idle and not cnc_connected)
        enabled("disconnect_cnc", idle and cnc_connected)
        enabled("connect_camera", idle and not camera_connected)
        enabled("unlock", idle and cnc_connected)
        enabled("home_z", idle and cnc_connected)
        enabled(
            "center_qr1",
            controls_idle
            and cnc_connected
            and camera_connected
            and self.xy_motion_calibration is not None
            and self.ARUCO_MARKER_ID in self.visible_marker_ids,
        )
        enabled(
            "record_aruco_start",
            idle and cnc_connected and self.qr1_head_center_xy is not None,
        )
        enabled("start_record", idle and cnc_connected and self.recording_start_mpos is None)
        enabled("end_record", idle and cnc_connected and self.recording_start_mpos is not None)
        enabled("record_safe_z", idle and cnc_connected and self.z_homed_session)
        enabled("record_y_safe_z", idle and cnc_connected and self.z_homed_session)
        enabled("record_flash_z", idle and cnc_connected and self.z_homed_session)
        unfinished_factory_sheets = self._unfinished_factory_sheets()
        automatic_run_ready = (
            idle
            and cnc_connected
            and camera_connected
            and self.z_homed_session
            and self.xy_session_active
            and self.qr1_head_center_xy is not None
            and self.xy_motion_calibration is not None
            and isinstance(self.aruco_start_record.get("aruco_to_start_xy_mm"), list)
            and isinstance(self.sensor_flash_record.get("sensor_to_flash_xy_mm"), list)
            and "flash" in self.z_level_records
        )
        sheet2_recorded = (
            self.sheet2_start_record.get("status") == "recorded"
            and isinstance(
                self.sheet2_start_record.get(
                    "sheet1_last_pogo_to_sheet2_sensor_xy_mm"
                ),
                list,
            )
        )
        factory_restore_ready = (
            idle
            and cnc_connected
            and camera_connected
            and self.xy_motion_calibration is not None
            and isinstance(self.aruco_start_record.get("aruco_to_start_xy_mm"), list)
            and isinstance(
                self.sensor_flash_record.get("sensor_to_flash_xy_mm"), list
            )
            and "flash" in self.z_level_records
            and self.clean_close_anchor is not None
        )
        sheet2_ready = sheet2_recorded and (
            automatic_run_ready or factory_restore_ready
        )
        enabled(
            "flash_sheet1",
            (automatic_run_ready or factory_restore_ready)
            and not any(sheet != 1 for sheet in unfinished_factory_sheets),
        )
        enabled(
            "flash_sheet2",
            sheet2_ready
            and not any(sheet != 2 for sheet in unfinished_factory_sheets),
        )
        # Flash All deliberately supersedes both journals, so it is also the
        # recovery path for the otherwise-blocking two-journal conflict.
        enabled("flash_all", sheet2_ready)
        selected_reflashes = self._selected_reflash_numbers()
        reflash_ready = (
            idle
            and cnc_connected
            and camera_connected
            and self.z_homed_session
            and self.z_work_offset_mpos_mm is not None
            and self.xy_session_active
            and self.qr1_head_center_xy is not None
            and self.xy_motion_calibration is not None
            and "flash" in self.z_level_records
            and bool(selected_reflashes)
            and not self.factory_startup_conflict
            and not self._factory_run_has_remaining()
            and not self.reflash_in_progress
        )
        enabled("reflash_pcb", reflash_ready)
        enabled("reflash_source", idle and not self.reflash_in_progress)
        pcb_vision_ready = (
            idle
            and cnc_connected
            and camera_connected
            and self.z_homed_session
            and self.xy_motion_calibration is not None
            and bool(self.visible_white_grids)
        )
        enabled("center_pcb_target", pcb_vision_ready)
        enabled("play_2x5_series", pcb_vision_ready)
        enabled("next_pcb_down", pcb_vision_ready and self.pcb_target_centered)
        enabled(
            "next_pcb_column",
            pcb_vision_ready and self.pcb_target_centered and self.pcb_vision_column_steps == 0,
        )
        enabled("confirm_upper_survey", pcb_vision_ready)
        enabled("capture_2x10_map", pcb_vision_ready and self.pcb_upper_survey is not None)
        enabled("return_upper_survey", idle and cnc_connected and self.pcb_upper_survey is not None)
        enabled("run_reachable_series", pcb_vision_ready and self.pcb_grid_map is not None)
        enabled(
            "run_2x4_test",
            idle
            and cnc_connected
            and self.z_homed_session
            and "safe" in self.z_level_records
            and "y_travel_safe" in self.z_level_records
            and "flash" in self.z_level_records,
        )
        # Keep the toggle usable while an asynchronous 0x85 recovery settles.
        enabled("keyboard_control", cnc_connected and (not self.busy or paused_intervention))
        enabled("reset_key_signals", cnc_connected and (not self.busy or paused_intervention))
        enabled("reload", idle)
        enabled("restart_app", idle)
        # These remain available during a task as safety/recovery controls.
        enabled(
            "hold",
            cnc_connected
            and self.busy
            and self.automatic_run_in_progress
            and not self.program_paused,
        )
        saved_resume_available = (
            idle
            and self._factory_run_has_remaining()
            and not self._factory_position_reference_invalid(self.factory_run_state)
        )
        enabled(
            "resume",
            cnc_connected
            and not self.paused_intervention_task_active
            and not self.keyboard_jogging
            and ((self.busy and self.program_paused) or saved_resume_available),
        )
        resume_button = self.action_buttons.get("resume")
        if resume_button is not None:
            resume_button.configure(
                text=(
                    "Resume"
                    if self.busy
                    else (
                        f"Resume Saved Sheet {self._factory_run_sheet_number()}"
                        if self._factory_run_has_remaining()
                        else "Resume Saved Run"
                    )
                )
            )
        enabled("cancel", cnc_connected)
        self._refresh_keyboard_focus_status()

    def _bind_jog_keys(self) -> None:
        movements = {
            "Up": (0, 1, 0),
            "Down": (0, -1, 0),
            "Left": (-1, 0, 0),
            "Right": (1, 0, 0),
            "space": (0, 0, 1),
            "Shift_L": (0, 0, -1),
            "Shift_R": (0, 0, -1),
        }
        for key, (x, y, z) in movements.items():
            self.bind_class(
                "CncJogKeys",
                f"<KeyPress-{key}>",
                lambda event, x=x, y=y, z=z: self._on_jog_key_press(event, x=x, y=y, z=z),
            )
            self.bind_class("CncJogKeys", f"<KeyRelease-{key}>", self._on_jog_key_release)
        self._add_jog_bindtag(self)

    def _paused_manual_intervention_available(self) -> bool:
        return bool(
            self.busy
            and self.automatic_run_in_progress
            and self.program_paused
            and self.paused_intervention_ready
            and not self.paused_intervention_task_active
        )

    def _manual_controls_allowed(self) -> bool:
        return bool(
            self.cnc.connected
            and (not self.busy or self._paused_manual_intervention_available())
        )

    def _add_jog_bindtag(self, widget: tk.Misc) -> None:
        tags = widget.bindtags()
        if "CncJogKeys" not in tags:
            widget.bindtags(("CncJogKeys", *tags))
        for child in widget.winfo_children():
            self._add_jog_bindtag(child)

    @staticmethod
    def _bind_combobox_scroll(combo: ttk.Combobox, values: tuple[float | int, ...]) -> None:
        def scroll(event: tk.Event) -> str:
            current = combo.current()
            if current < 0:
                current = 0
            delta = int(getattr(event, "delta", 0))
            button = getattr(event, "num", 0)
            direction = -1 if delta > 0 or button == 4 else 1
            combo.current(max(0, min(len(values) - 1, current + direction)))
            return "break"

        combo.bind("<MouseWheel>", scroll)
        combo.bind("<Button-4>", scroll)
        combo.bind("<Button-5>", scroll)

    def _focus_keyboard_jogging(self, _event: tk.Event | None = None) -> str:
        if self._manual_controls_allowed():
            if self.keyboard_enabled:
                self.keyboard_enabled = False
                self._clear_keyboard_input_state()
                self.held_jog_key = None
                self._publish_keyboard_jog_stop_request(cancel_active=True)
                self.keyboard_jogging = True
                self.operation_var.set("Disabling keys and cancelling keyboard jog")
                self._ensure_keyboard_jog_thread()
            else:
                self.keyboard_enabled = True
                self.operation_var.set("Keyboard jogging enabled")
        self._refresh_keyboard_focus_status()
        self._update_button_states()
        return "break"

    def _reset_key_signals(self) -> None:
        """Recover keyboard jogging without disconnecting the GRBL session."""
        self._clear_keyboard_input_state()
        self.held_jog_key = None
        try:
            # Reset is an explicit recovery boundary and may clear a stale
            # whole-operation cancel left by an earlier emergency stop.
            self.cnc.clear_cancel()
            # Always emit 0x85. The UI may already think jogging stopped while
            # GRBL is still completing a Jog/Hold cancellation transition.
            self._publish_keyboard_jog_stop_request(cancel_active=True)
        except Exception as exc:
            self._show_error(exc)
            return
        self.keyboard_enabled = True
        self.keyboard_jogging = True
        self.operation_var.set("Resetting key signals and cancelling any active jog")
        self._ensure_keyboard_jog_thread()
        self._refresh_keyboard_focus_status()
        self._update_button_states()
        self._queue_log("KEY SIGNAL RESET: cleared held keys and requested GRBL jog cancel")

    def _refresh_keyboard_focus_status(self, _event: tk.Event | None = None) -> None:
        available = self.keyboard_enabled and self._manual_controls_allowed()
        self.keyboard_focus_var.set("Keys Enabled" if available else "Keys Disabled")

    def _on_keyboard_focus_out(self, _event: tk.Event | None = None) -> None:
        # FocusOut is also generated when focus moves between widgets. Delay
        # the check so only deactivating the whole app cancels held motion.
        self.after(60, self._cancel_keyboard_jog_if_app_unfocused)

    def _cancel_keyboard_jog_if_app_unfocused(self) -> None:
        self._refresh_keyboard_focus_status()
        # ttk combobox popdowns are native transient windows on macOS. Tk can
        # return their path from ``focus`` even though tkinter has no matching
        # Python widget, which makes focus_displayof() raise KeyError. We only
        # need to know whether this display has any focus, not resolve it.
        try:
            app_has_focus = bool(self.tk.call("focus"))
        except tk.TclError:
            app_has_focus = False
        if app_has_focus or not self.pressed_jog_keys:
            return
        self._clear_keyboard_input_state()
        self.held_jog_key = None
        try:
            self._publish_keyboard_jog_stop_request(cancel_active=True)
        except Exception as exc:
            self._show_error(exc)
            return
        self.keyboard_jogging = True
        self.operation_var.set("Keyboard jog stopping — app lost focus")
        self._ensure_keyboard_jog_thread()

    def _cancel_keyboard_timers(self) -> None:
        for timer_id in self.jog_release_after_ids.values():
            self.after_cancel(timer_id)
        self.jog_release_after_ids.clear()
        self.jog_release_times.clear()
        if self.keyboard_hold_after_id is not None:
            self.after_cancel(self.keyboard_hold_after_id)
            self.keyboard_hold_after_id = None

    def _clear_keyboard_input_state(self) -> None:
        self._cancel_keyboard_timers()
        self.pressed_jog_keys.clear()
        self.keyboard_hold_active = False
        self.keyboard_chord_active = False
        self.keyboard_tap_committed = False

    def _current_jog_vector(self) -> tuple[int, int, int]:
        return (
            max(-1, min(1, sum(vector[0] for vector in self.pressed_jog_keys.values()))),
            max(-1, min(1, sum(vector[1] for vector in self.pressed_jog_keys.values()))),
            max(-1, min(1, sum(vector[2] for vector in self.pressed_jog_keys.values()))),
        )

    @classmethod
    def _continuous_jog_travel_mm(
        cls, step: float, x: int, y: int, z: int
    ) -> float:
        """Use short completed chunks for responsive, cancel-free key release.

        A long $J block followed by 0x85 on every KeyRelease made ordinary
        arrow use look like every command was being discarded.  These chunks
        finish quickly, so release/revector can take effect at the next chunk
        without injecting a realtime cancel into the serial stream.
        """
        if z and not (x or y):
            return min(1.0, max(0.25, step * 0.2))
        return min(2.0, max(0.5, step * 0.4))

    def _schedule_keyboard_hold(self) -> None:
        if self.keyboard_hold_after_id is not None:
            self.after_cancel(self.keyboard_hold_after_id)
        self.keyboard_hold_after_id = self.after(
            self.KEYBOARD_HOLD_DELAY_MS, self._activate_keyboard_hold
        )

    def _schedule_keyboard_hold_after_committed_tap(self) -> None:
        if self.keyboard_hold_after_id is not None:
            self.after_cancel(self.keyboard_hold_after_id)
        self.keyboard_hold_after_id = self.after(
            self.KEYBOARD_HOLD_DELAY_MS, self._activate_remaining_keyboard_hold
        )

    def _activate_remaining_keyboard_hold(self) -> None:
        self.keyboard_hold_after_id = None
        if not self.pressed_jog_keys:
            return
        self.keyboard_tap_committed = False
        self.keyboard_chord_active = True
        self._activate_keyboard_hold()

    def _activate_keyboard_hold(self) -> None:
        self.keyboard_hold_after_id = None
        if not self.pressed_jog_keys or self.keyboard_tap_committed:
            return
        try:
            step = float(self.jog_step_var.get())
            feed = int(self.jog_feed_var.get())
        except (tk.TclError, ValueError):
            return
        self.keyboard_hold_active = True
        self.keyboard_jog_heartbeat = time.monotonic()
        self._restart_keyboard_jog(
            step, feed, continuous=True, cancel_active=self.keyboard_jogging
        )

    def _on_jog_key_press(self, event: tk.Event, x: int = 0, y: int = 0, z: int = 0) -> str | None:
        self._refresh_keyboard_focus_status()
        if not self.keyboard_enabled or not self._manual_controls_allowed():
            return None
        try:
            step = float(self.jog_step_var.get())
            feed = int(self.jog_feed_var.get())
        except (tk.TclError, ValueError):
            self._show_error(ValueError("Jog step and feed must be numbers"))
            return "break"
        if step <= 0 or step > 20 or feed <= 0 or feed > 1500:
            self._show_error(ValueError("Jog step must be 0-20 mm and feed must be 1-1500 mm/min"))
            return "break"

        key = str(event.keysym)
        pending_release = self.jog_release_after_ids.pop(key, None)
        if pending_release is not None:
            self.after_cancel(pending_release)
            self.jog_release_times.pop(key, None)
        new_key = key not in self.pressed_jog_keys
        self.keyboard_jog_heartbeat = time.monotonic()
        if new_key and (x or y) and not self._paused_manual_intervention_available():
            self._invalidate_pcb_target_tracking("manual keyboard XY jog")
            self._invalidate_flash_sequence("manual keyboard XY jog")
        self.pressed_jog_keys[key] = (x, y, z)
        vector = self._current_jog_vector()
        if not new_key:
            # macOS auto-repeat can arrive much faster than a selected-size
            # step can finish. Keep at most one repeat queued so holding a key
            # remains continuous without building seconds of motion that would
            # continue after release.
            with self.keyboard_jog_condition:
                repeat_already_queued = bool(self.keyboard_tap_queue)
            if repeat_already_queued:
                return "break"
        self._enqueue_keyboard_tap(vector, step, feed)
        return "break"

    def _on_jog_key_release(self, event: tk.Event) -> str | None:
        key = str(event.keysym)
        previous = self.jog_release_after_ids.pop(key, None)
        if previous is not None:
            self.after_cancel(previous)
        self.jog_release_times[key] = time.monotonic()
        # A repeat KeyPress cancels this delayed removal. Releases only update
        # the next bounded segment; they never cancel motion in progress.
        timer_id = self.after(35, lambda key=key: self._finalize_jog_key_release(key))
        self.jog_release_after_ids[key] = timer_id
        # Do not let an arrow/space release also activate whichever ttk widget
        # currently owns focus.
        return "break" if self.keyboard_enabled or key in self.pressed_jog_keys else None

    def _finalize_jog_key_release(self, key: str) -> None:
        self.jog_release_after_ids.pop(key, None)
        self.jog_release_times.pop(key, None)
        if key not in self.pressed_jog_keys:
            return
        self.pressed_jog_keys.pop(key, None)
        if not self.pressed_jog_keys:
            self.keyboard_hold_active = False
            self.keyboard_chord_active = False
            self.keyboard_tap_committed = False

    def _enqueue_keyboard_tap(
        self, vector: tuple[int, int, int], step: float, feed: int
    ) -> None:
        x, y, z = vector
        if not any(vector):
            return
        with self.keyboard_jog_condition:
            self.keyboard_jog_generation += 1
            generation = self.keyboard_jog_generation
            epoch = self.keyboard_cancel_epoch
            self.keyboard_tap_queue.append((x, y, z, step, feed, generation, epoch))
            self.keyboard_jog_request = (0, 0, 0, step, feed, generation, False, epoch)
            self.keyboard_jog_condition.notify_all()
        self.keyboard_jogging = True
        self.operation_var.set(
            f"Keyboard jog step X{x:+d} Y{y:+d} Z{z:+d} at {feed} mm/min"
        )
        self._refresh_keyboard_focus_status()
        self._update_button_states()
        self._ensure_keyboard_jog_thread()

    def _restart_keyboard_jog(
        self,
        step: float,
        feed: int,
        *,
        continuous: bool,
        cancel_active: bool,
    ) -> None:
        x, y, z = self._current_jog_vector()
        with self.keyboard_jog_condition:
            self.keyboard_cancel_epoch += 1
            epoch = self.keyboard_cancel_epoch
            self.keyboard_jog_generation += 1
            generation = self.keyboard_jog_generation
            if continuous:
                self.keyboard_tap_queue.clear()
            self.keyboard_jog_request = (
                x, y, z, step, feed, generation, continuous, epoch
            )
            self.keyboard_jog_condition.notify_all()
        if cancel_active and self.cnc.connected:
            with self.keyboard_dispatch_lock:
                self.cnc.cancel_jog()
        self.keyboard_jogging = True
        self.held_jog_key = next(iter(self.pressed_jog_keys), None)
        self.operation_var.set(
            f"Keyboard jog hold X{x:+d} Y{y:+d} Z{z:+d} at {feed} mm/min"
        )
        self._refresh_keyboard_focus_status()
        self._update_button_states()
        self._ensure_keyboard_jog_thread()

    def _ensure_keyboard_jog_thread(self) -> None:
        if self.keyboard_jog_thread is None or not self.keyboard_jog_thread.is_alive():
            self.keyboard_jog_thread = threading.Thread(
                target=self._keyboard_jog_worker_loop,
                name="keyboard-jog-controller",
                daemon=True,
            )
            self.keyboard_jog_thread.start()

    def _publish_keyboard_jog_stop_request(self, cancel_active: bool = False) -> int:
        with self.keyboard_jog_condition:
            self.keyboard_cancel_epoch += 1
            epoch = self.keyboard_cancel_epoch
            self.keyboard_jog_generation += 1
            generation = self.keyboard_jog_generation
            self.keyboard_tap_queue.clear()
            self.keyboard_jog_request = (
                0, 0, 0, 1.0, int(self.jog_feed_var.get()), generation, False, epoch
            )
            self.keyboard_jog_condition.notify_all()
        if cancel_active and self.cnc.connected:
            with self.keyboard_dispatch_lock:
                self.cnc.cancel_jog()
        return generation

    def _quiesce_keyboard_input_for_task(self) -> bool:
        """Stop keyboard motion before handing GRBL to a non-keyboard task.

        Key-release callbacks and the keyboard worker run independently of UI
        button callbacks.  Merely clearing the held-key dictionary is not
        enough: an already-published stop/recovery request could otherwise
        wake after calibration has started and mistake that legitimate motion
        for a lingering keyboard jog.  The worker-side barrier below orders
        that recovery ahead of the task and then invalidates every old request.
        """
        keyboard_was_active = bool(
            self.keyboard_jogging
            or self.pressed_jog_keys
            or self.keyboard_tap_queue
        )
        self._clear_keyboard_input_state()
        self.held_jog_key = None
        self._publish_keyboard_jog_stop_request(cancel_active=keyboard_was_active)
        self.keyboard_jogging = False
        self._refresh_keyboard_focus_status()
        return keyboard_was_active

    def _keyboard_task_barrier(self, recover_active_jog: bool) -> None:
        """Serialize stale keyboard recovery ahead of ordinary machine work."""
        with self.keyboard_dispatch_lock:
            if recover_active_jog and self.cnc.connected:
                self.cnc.recover_jog_idle()
            # Keep the request tuple on its old epoch.  Waking the worker with
            # a fresh zero-vector request would let it perform another recovery
            # later, potentially after the new task has begun moving.
            with self.keyboard_jog_condition:
                self.keyboard_cancel_epoch += 1
                self.keyboard_jog_generation += 1
                self.keyboard_tap_queue.clear()
                self.keyboard_jog_condition.notify_all()

    def _keyboard_request_is_current(
        self, generation: int, epoch: int, *, continuous: bool
    ) -> bool:
        with self.keyboard_jog_condition:
            if epoch != self.keyboard_cancel_epoch:
                return False
            if continuous:
                return (
                    self.keyboard_jog_request[5] == generation
                    and self.keyboard_jog_request[6]
                    and self.keyboard_jog_request[7] == epoch
                )
            # Ordinary taps are FIFO. Multiple queued taps intentionally have
            # different generations but share the same cancellation epoch.
            return True

    def _keyboard_jog_worker_loop(self) -> None:
        """Run exact queued taps or one cancellable held-key vector."""
        processed_generation = -1
        while not self.closing_event.is_set():
            with self.keyboard_jog_condition:
                while (
                    not self.keyboard_tap_queue
                    and self.keyboard_jog_request[5] == processed_generation
                    and not self.closing_event.is_set()
                ):
                    self.keyboard_jog_condition.wait(timeout=0.25)
                if self.closing_event.is_set():
                    return
                if self.keyboard_tap_queue:
                    x, y, z, step, feed, generation, epoch = self.keyboard_tap_queue.popleft()
                    continuous = False
                else:
                    (
                        x,
                        y,
                        z,
                        step,
                        feed,
                        generation,
                        continuous,
                        epoch,
                    ) = self.keyboard_jog_request
                processed_generation = generation
            try:
                if not self._keyboard_request_is_current(
                    generation, epoch, continuous=continuous
                ):
                    continue
                # The current-request checks and recovery must be ordered with
                # _keyboard_task_barrier().  Without this lock, a stale worker
                # can observe a new calibration jog and cancel it as recovery.
                with self.keyboard_dispatch_lock:
                    if not self._keyboard_request_is_current(
                        generation, epoch, continuous=continuous
                    ):
                        continue
                    self.cnc.recover_jog_idle()
                    if not self._keyboard_request_is_current(
                        generation, epoch, continuous=continuous
                    ):
                        continue
                    if not any((x, y, z)):
                        self.ui_queue.put(("keyboard_jog_done", generation))
                        continue
                    if not continuous:
                        if not self._keyboard_request_is_current(
                            generation, epoch, continuous=False
                        ):
                            continue
                        self.cnc.send_jog_relative(
                            x_mm=x * step,
                            y_mm=y * step,
                            z_mm=z * step,
                            feed_mm_min=feed,
                        )
                if not continuous:
                    self.cnc.wait_for_idle()
                    with self.keyboard_jog_condition:
                        current = (
                            epoch == self.keyboard_cancel_epoch
                            and not self.keyboard_tap_queue
                        )
                    if current:
                        self.ui_queue.put(("keyboard_jog_done", generation))
                    continue

                travel = self._continuous_jog_travel_mm(step, x, y, z)
                while not self.closing_event.is_set():
                    with self.keyboard_dispatch_lock:
                        if not self._keyboard_request_is_current(
                            generation, epoch, continuous=True
                        ):
                            break
                        self.cnc.start_continuous_jog(
                            x_direction=x,
                            y_direction=y,
                            z_direction=z,
                            travel_mm=travel,
                            feed_mm_min=feed,
                        )
                    self.cnc.wait_for_idle()
                    with self.keyboard_jog_condition:
                        current = (
                            self.keyboard_jog_request[5] == generation
                            and self.keyboard_jog_request[6]
                            and self.keyboard_jog_request[7] == epoch
                            and self.keyboard_cancel_epoch == epoch
                        )
                        heartbeat_fresh = (
                            time.monotonic() - self.keyboard_jog_heartbeat
                            <= self.KEYBOARD_HEARTBEAT_TIMEOUT_S
                        )
                    if not current:
                        break
                    if not heartbeat_fresh:
                        self.ui_queue.put(("keyboard_jog_watchdog", generation))
                        break
            except Exception as exc:
                with self.keyboard_jog_condition:
                    stale = (
                        self.keyboard_cancel_epoch != epoch
                        or (
                            continuous
                            and self.keyboard_jog_request[5] != generation
                        )
                    )
                if stale or self.closing_event.is_set():
                    continue
                self.ui_queue.put(("keyboard_jog_error", (generation, exc)))

    def _build_live_tab(self) -> None:
        self.live_tab.columnconfigure(0, weight=1)
        self.live_tab.rowconfigure(0, weight=1)
        self.preview_label = ttk.Label(
            self.live_tab,
            text="Camera preview unavailable",
            anchor="center",
            background="#171717",
            foreground="#f2f2f2",
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")
        self.detection_var = tk.StringVar(value="No frame")
        ttk.Label(self.live_tab, textvariable=self.detection_var).grid(row=1, column=0, sticky="w", pady=(8, 0))

    def _build_calibration_tab(self) -> None:
        self.calibration_tab.columnconfigure(0, weight=2, minsize=680)
        self.calibration_tab.columnconfigure(1, weight=3, minsize=760)
        self.calibration_tab.rowconfigure(4, weight=1)
        toolbar = ttk.Frame(self.calibration_tab)
        toolbar.grid(row=0, column=0, sticky="ew")
        self.action_buttons["center_qr1"] = ttk.Button(
            toolbar,
            text="Calibrate",
            command=self._center_qr1,
            padding=(24, 8),
        )
        self.action_buttons["center_qr1"].grid(row=0, column=0, sticky="ew", pady=(0, 4))
        jog_toolbar = ttk.Frame(self.calibration_tab)
        jog_toolbar.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(jog_toolbar, text="Keyboard jog: Arrows X/Y, Space Z+, Shift Z−").grid(
            row=0, column=0, columnspan=6, sticky="w", pady=(0, 4)
        )
        ttk.Label(jog_toolbar, text="Step mm").grid(row=1, column=0, sticky="w")
        step_values = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
        step_combo = ttk.Combobox(
            jog_toolbar,
            textvariable=self.jog_step_var,
            values=step_values,
            state="readonly",
            width=6,
        )
        step_combo.grid(row=1, column=1, sticky="w", padx=(5, 12))
        self._bind_combobox_scroll(step_combo, step_values)
        ttk.Label(jog_toolbar, text="Feed mm/min").grid(row=1, column=2, sticky="w")
        feed_values = (100, 200, 300, 500, 800, 1000, 1200, 1500)
        feed_combo = ttk.Combobox(
            jog_toolbar,
            textvariable=self.jog_feed_var,
            values=feed_values,
            state="readonly",
            width=7,
        )
        feed_combo.grid(row=1, column=3, sticky="w", padx=(5, 8))
        self._bind_combobox_scroll(feed_combo, feed_values)
        self.action_buttons["keyboard_control"] = ttk.Button(
            jog_toolbar,
            textvariable=self.keyboard_focus_var,
            command=self._focus_keyboard_jogging,
            padding=(8, 4),
            takefocus=True,
        )
        self.keyboard_focus_label = self.action_buttons["keyboard_control"]
        self.keyboard_focus_label.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.action_buttons["reset_key_signals"] = ttk.Button(
            jog_toolbar,
            text="Reset Key Signals",
            command=self._reset_key_signals,
            padding=(8, 4),
            takefocus=False,
        )
        self.action_buttons["reset_key_signals"].grid(
            row=2, column=2, columnspan=2, sticky="ew", padx=(8, 0), pady=(6, 0)
        )
        position_status = ttk.Frame(self.calibration_tab)
        position_status.grid(row=2, column=0, sticky="ew", pady=(10, 6))
        position_status.columnconfigure(0, weight=1)
        ttk.Label(
            position_status,
            textvariable=self.calibration_status_var,
            font=("TkDefaultFont", 14, "bold"),
            wraplength=650,
        ).grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        ttk.Label(
            position_status,
            textvariable=self.machine_xyz_var,
            font=("TkFixedFont", 12),
        ).grid(row=1, column=0, sticky="w", pady=(5, 0))
        ttk.Label(
            position_status,
            textvariable=self.flash_all_timer_var,
            font=("TkFixedFont", 12),
            width=20,
            anchor=tk.E,
        ).grid(row=1, column=1, sticky="e", padx=(18, 0), pady=(5, 0))
        summaries = ttk.Frame(self.calibration_tab)
        summaries.grid(row=3, column=0, sticky="ew", pady=(4, 8))
        summaries.columnconfigure(0, weight=1)
        program_controls = ttk.Frame(summaries)
        program_controls.grid(row=0, column=0, sticky="ew", pady=(8, 0))
        self.action_buttons["flash_all"] = ttk.Button(
            program_controls,
            text="Flash All",
            command=self._flash_all_sheets,
            padding=(24, 10),
        )
        self.action_buttons["flash_all"].grid(
            row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6)
        )
        self.action_buttons["flash_sheet1"] = ttk.Button(
            program_controls,
            text="Flash Sheet 1",
            command=lambda: self._flash_automatic_sheets((1,)),
            padding=(24, 10),
        )
        self.action_buttons["flash_sheet1"].grid(
            row=1, column=0, sticky="ew", padx=(0, 6), pady=(0, 6)
        )
        self.action_buttons["flash_sheet2"] = ttk.Button(
            program_controls,
            text="Flash Sheet 2",
            command=lambda: self._flash_automatic_sheets((2,)),
            padding=(24, 10),
        )
        self.action_buttons["flash_sheet2"].grid(
            row=1, column=1, sticky="ew", pady=(0, 6)
        )

        ttk.Label(program_controls, text="Reflash result set:").grid(
            row=2, column=0, sticky="w", padx=(0, 6), pady=(0, 6)
        )
        self.reflash_source_combo = ttk.Combobox(
            program_controls,
            textvariable=self.reflash_source_var,
            values=self._reflash_source_choices(),
            state="readonly",
            width=54,
        )
        self.reflash_source_combo.grid(
            row=2, column=1, sticky="ew", pady=(0, 6)
        )
        self.reflash_source_combo.bind("<<ComboboxSelected>>", self._on_reflash_source_changed)
        self.action_buttons["reflash_source"] = self.reflash_source_combo

        self.action_buttons["reflash_pcb"] = ttk.Button(
            program_controls,
            text="Reflash Selected",
            command=self._reflash_selected_pcbs,
            padding=(18, 8),
        )
        self.action_buttons["reflash_pcb"].grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(0, 6)
        )

        self.action_buttons["hold"] = ttk.Button(
            program_controls, text="Pause", command=self._hold, padding=(18, 8)
        )
        self.action_buttons["hold"].grid(row=4, column=0, sticky="ew", padx=(0, 6))
        self.action_buttons["resume"] = ttk.Button(
            program_controls, text="Resume", command=self._resume, padding=(18, 8)
        )
        self.action_buttons["resume"].grid(row=4, column=1, sticky="ew")
        program_controls.columnconfigure(0, weight=1)
        program_controls.columnconfigure(1, weight=1)

        result_grid = ttk.LabelFrame(
            program_controls,
            text="PCB Results — click cells to select for reflash",
            padding=(3, 1),
        )
        result_grid.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Label(
            result_grid,
            textvariable=self.reflash_sheet1_heading_var,
            anchor="center",
            font=("TkDefaultFont", 9),
        ).grid(row=0, column=1, columnspan=2, sticky="ew")
        ttk.Label(
            result_grid,
            textvariable=self.reflash_sheet2_heading_var,
            anchor="center",
            font=("TkDefaultFont", 9),
        ).grid(row=0, column=4, columnspan=2, sticky="ew")
        for column, heading in (
            (0, "Physical row"),
            (1, "Left"),
            (2, "Right"),
            (4, "Left"),
            (5, "Right"),
        ):
            ttk.Label(
                result_grid,
                text=heading,
                anchor="center",
                font=("TkDefaultFont", 9),
            ).grid(row=1, column=column, sticky="ew", padx=1)
        ttk.Separator(result_grid, orient=tk.VERTICAL).grid(
            row=0,
            column=3,
            rowspan=self.SHEET_ROWS + 2,
            sticky="ns",
            padx=5,
        )
        physical_rows = self._physical_result_grid_rows()
        physical_columns = (1, 2, 4, 5)
        for display_row, physical_row in enumerate(physical_rows, start=2):
            row_number, *pcb_numbers = physical_row
            ttk.Label(
                result_grid,
                text=(
                    f"Top · {row_number}"
                    if row_number == self.SHEET_ROWS
                    else (
                        f"Bottom · {row_number}"
                        if row_number == 1
                        else str(row_number)
                    )
                ),
                width=10,
                anchor="center",
                font=("TkDefaultFont", 9),
            ).grid(
                row=display_row,
                column=0,
                sticky="ew",
                padx=(0, 4),
                pady=0,
            )
            for physical_column, pcb_number in zip(physical_columns, pcb_numbers):
                label = tk.Label(
                    result_grid,
                    text=str(pcb_number),
                    width=5,
                    relief=tk.GROOVE,
                    borderwidth=1,
                    padx=2,
                    pady=0,
                    font=("TkDefaultFont", 9),
                )
                label.grid(
                    row=display_row,
                    column=physical_column,
                    sticky="ew",
                    padx=1,
                    pady=0,
                )
                result_grid.columnconfigure(
                    physical_column, weight=1, uniform="pcb"
                )
                label.bind(
                    "<Button-1>",
                    lambda _event, number=pcb_number: self._toggle_reflash_pcb_selection(number),
                )
                self.pcb_result_labels[pcb_number] = label
        self._refresh_pcb_result_grid_widgets()
        ttk.Label(
            program_controls,
            text=(
                "The table matches the physical trays: top row first, Sheet 1 on the left and Sheet 2 on the right.  "
                "Green passed   Red failed   Blue outline selected"
            ),
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=(4, 0))

        ttk.Label(
            program_controls,
            text=(
                "Flash buttons program the pinned chargerless5 factory release and verify "
                "every attempted position: Sheet 1 is PCBs 1–20 and Sheet 2 is PCBs 21–40. "
                "Click one or more PCB cells, then Reflash Selected; each uses its saved pogo position "
                "with a fresh two-attempt retry. "
                "A target failure retracts and retries once at the same XY. "
                "CV centers positions 1–4, 7, 14, 17, and 20; intervening positions use the fitted lattice. "
                f"The top {self.CAMERA_UNREACHABLE_TOP_ROWS} rows use extrapolated XY."
            ),
            wraplength=650,
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=(8, 0))
        columns = ("marker", "corner", "origin", "angle", "size", "status")
        self.residual_tree = ttk.Treeview(self.calibration_tab, columns=columns, show="headings", height=14)
        headings = {
            "marker": "Marker",
            "corner": "Marker center XY (mm)",
            "origin": "Tray-local zero XY (mm)",
            "angle": "Local U angle",
            "size": "Measured tag size",
            "status": "Status",
        }
        widths = {"marker": 80, "corner": 190, "origin": 210, "angle": 120, "size": 145, "status": 120}
        for column in columns:
            self.residual_tree.heading(column, text=headings[column])
            self.residual_tree.column(column, width=widths[column], anchor=tk.CENTER)
        # Keep the legacy result model available to calibration callbacks, but
        # give the working area to the live camera instead of an unused table.

        preview_frame = ttk.LabelFrame(self.calibration_tab, text="Live USB Camera", padding=8)
        preview_frame.grid(row=0, column=1, rowspan=5, sticky="nsew", padx=(12, 0))
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)
        self.preview_label = ttk.Label(
            preview_frame,
            text="Camera preview unavailable",
            anchor="center",
            background="#171717",
            foreground="#f2f2f2",
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")
        self.preview_label.bind("<Button-1>", self._move_camera_to_click)
        self.detection_var = tk.StringVar(value="No frame")
        ttk.Label(preview_frame, textvariable=self.detection_var, wraplength=520).grid(
            row=1, column=0, sticky="ew", pady=(8, 0)
        )
        ttk.Label(
            preview_frame,
            text="Click the live image to move that point to the camera crosshair (confirmation required).",
            wraplength=520,
        ).grid(row=2, column=0, sticky="ew", pady=(4, 0))

    @staticmethod
    def _preview_click_to_frame_pixel(
        click_xy: tuple[float, float],
        label_size: tuple[float, float],
        display_size: tuple[float, float],
        frame_size: tuple[float, float],
    ) -> tuple[float, float] | None:
        label_width, label_height = label_size
        display_width, display_height = display_size
        frame_width, frame_height = frame_size
        left = (label_width - display_width) / 2.0
        top = (label_height - display_height) / 2.0
        image_x = click_xy[0] - left
        image_y = click_xy[1] - top
        if image_x < 0 or image_y < 0 or image_x >= display_width or image_y >= display_height:
            return None
        return image_x * frame_width / display_width, image_y * frame_height / display_height

    def _move_camera_to_click(self, event: tk.Event) -> str:
        if (self.busy and not self._paused_manual_intervention_available()) or self.keyboard_jogging:
            return "break"
        if not self.cnc.connected:
            messagebox.showerror("CNC disconnected", "Connect GRBL before using click-to-move.")
            return "break"
        if not self.z_homed_session:
            messagebox.showerror("Z not homed", "Home Z in this app session before using click-to-move.")
            return "break"
        if self.xy_motion_calibration is None:
            messagebox.showerror("No camera calibration", "A saved pixel-to-machine motion calibration is required.")
            return "break"
        if self.preview_display_size is None or self.preview_frame_size is None:
            messagebox.showerror("No camera frame", "Wait for a live camera frame before clicking.")
            return "break"

        target = self._preview_click_to_frame_pixel(
            (float(event.x), float(event.y)),
            (float(self.preview_label.winfo_width()), float(self.preview_label.winfo_height())),
            self.preview_display_size,
            self.preview_frame_size,
        )
        if target is None:
            self.operation_var.set("Click ignored — select a point inside the live camera image")
            return "break"

        frame_width, frame_height = self.preview_frame_size
        pixel_error = (frame_width / 2.0 - target[0], frame_height / 2.0 - target[1])
        matrix = self.xy_motion_calibration.pixel_to_head_mm
        correction = (
            matrix[0][0] * pixel_error[0] + matrix[0][1] * pixel_error[1],
            matrix[1][0] * pixel_error[0] + matrix[1][1] * pixel_error[1],
        )
        distance = (correction[0] ** 2 + correction[1] ** 2) ** 0.5
        if distance < 0.02:
            self.operation_var.set("Clicked point is already at the camera crosshair")
            return "break"
        if distance > 80.0:
            messagebox.showerror(
                "Click move too large",
                f"Calculated move is {distance:.1f} mm; use an intermediate click within 80 mm.",
            )
            return "break"
        try:
            feed = int(self.jog_feed_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Invalid feed", "Select a valid keyboard-jog feed first.")
            return "break"
        prompt = (
            f"Move the camera crosshair to image pixel ({target[0]:.1f}, {target[1]:.1f})?\n\n"
            f"Relative machine move: X {correction[0]:+.3f} mm, Y {correction[1]:+.3f} mm\n"
            f"Distance: {distance:.3f} mm at {feed} mm/min\n\n"
            "This uses the saved camera scale. Confirm the current Z and motion path are clear."
        )
        if not messagebox.askyesno("Camera click-to-move", prompt, icon=messagebox.WARNING):
            return "break"
        paused_intervention = self._paused_manual_intervention_available()
        if not paused_intervention:
            self._invalidate_pcb_target_tracking("camera click-to-move")
            self._invalidate_flash_sequence("camera click-to-move")

        def operation() -> None:
            self.cnc.clear_cancel()
            self.cnc.move_relative_xy(correction[0], correction[1], feed)

        if paused_intervention:
            self._run_paused_intervention_task(
                "Moving clicked camera point to crosshair", operation
            )
        else:
            self._run_task("Moving clicked camera point to crosshair", operation)
        return "break"

    def _build_flash_tab(self) -> None:
        self.flash_tab.columnconfigure(0, weight=1)
        self.flash_tab.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(self.flash_tab)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(toolbar, text="Sheet").pack(side=tk.LEFT)
        ttk.Combobox(toolbar, textvariable=self.sheet_var, values=("A", "B"), state="readonly", width=5).pack(
            side=tk.LEFT, padx=(6, 12)
        )
        ttk.Button(toolbar, text="Generate", command=self._generate_selected).pack(side=tk.LEFT)
        ttk.Checkbutton(toolbar, text="Dry run", variable=self.dry_run_var).pack(side=tk.LEFT, padx=14)
        ttk.Button(toolbar, text="Run Selected", command=self._run_selected).pack(side=tk.LEFT, padx=3)
        ttk.Button(toolbar, text="Run A then B", command=self._run_all).pack(side=tk.LEFT, padx=3)

        columns = ("sheet", "board", "x", "y", "safe_z", "contact_z")
        self.moves_tree = ttk.Treeview(self.flash_tab, columns=columns, show="headings", height=15)
        labels = {
            "sheet": "Sheet",
            "board": "Board",
            "x": "Pin X (mm)",
            "y": "Pin Y (mm)",
            "safe_z": "Safe Z",
            "contact_z": "Contact Z",
        }
        for column in columns:
            self.moves_tree.heading(column, text=labels[column])
            self.moves_tree.column(column, width=115, anchor=tk.CENTER)
        self.moves_tree.grid(row=1, column=0, sticky="nsew")

    def _connect_all(self) -> None:
        def operation() -> tuple[str, bool]:
            port = self.cnc.connect()
            try:
                self.camera.connect()
                camera_ok = True
            except Exception as exc:
                self._queue_log(f"Camera connection failed: {exc}")
                camera_ok = False
            return port, camera_ok

        def done(result: tuple[str, bool]) -> None:
            port, camera_ok = result
            self.controller_session_id = uuid.uuid4().hex
            self._invalidate_xy_calibration()
            self.cnc_status_var.set(f"CNC {port} connected")
            self.camera_status_var.set("Camera connected" if camera_ok else "Camera disconnected")

        self._run_task("Connecting CNC and camera", operation, done)

    def _connect_cnc(self) -> None:
        def connected(port: str) -> None:
            self.controller_session_id = uuid.uuid4().hex
            self._invalidate_xy_calibration()
            self.cnc_status_var.set(f"CNC {port} connected")

        self._run_task(
            "Connecting CNC",
            self.cnc.connect,
            connected,
        )

    def _disconnect_cnc(self) -> None:
        """Persist an exact stationary pose before intentionally closing GRBL."""
        if not self.cnc.connected:
            return

        def operation() -> tuple[float, float, float]:
            status = self.cnc.query_status()
            if str(status.get("state")) != "Idle":
                raise RuntimeError(
                    "Disconnect cancelled: GRBL must be Idle so the saved XYZ is an exact "
                    f"stationary pose; state={status.get('state')}"
                )
            mpos = status.get("MPos")
            if not isinstance(mpos, tuple) or len(mpos) < 3:
                raise RuntimeError("Disconnect cancelled: GRBL did not report a complete MPos")
            saved = self._checkpoint_live_machine_position("disconnect")
            self.cnc.disconnect(reset_controller=False)
            return saved

        def done(saved: tuple[float, float, float]) -> None:
            self.clean_close_anchor = self._load_clean_close_anchor()
            self.controller_session_id = None
            self._invalidate_xy_calibration()
            self.cnc_status_var.set(
                "CNC disconnected — exact XYZ saved at "
                f"X {saved[0]:+.3f}, Y {saved[1]:+.3f}, Z {saved[2]:+.3f} mm"
            )
            self.operation_var.set("CNC disconnected — exact position checkpoint saved")

        self._run_task("Saving position and disconnecting CNC", operation, done)

    def _connect_camera(self) -> None:
        def done(_: object) -> None:
            self.camera_status_var.set("Camera connected")

        self._run_task("Connecting camera", self.camera.connect, done)

    def _unlock(self) -> None:
        if not messagebox.askyesno("Unlock GRBL", "Confirm the machine is clear to move, then unlock it?"):
            return
        self._run_task("Unlocking GRBL", self.cnc.unlock)

    def _home_z(self) -> None:
        if not self.cnc.connected:
            messagebox.showerror("CNC disconnected", "Connect to GRBL before homing Z.")
            return
        if not messagebox.askyesno(
            "Home Z upward",
            "Z will move UP to the limit switch, pull off, and touch slowly twice. Keep the emergency stop accessible. Continue?",
        ):
            return
        self.z_homed_session = False

        def operation() -> dict[str, object]:
            self.cnc.home_z()
            return self.cnc.query_status()

        def done(status: dict[str, object]) -> None:
            mpos = status.get("MPos")
            wpos = status.get("WPos")
            if not isinstance(mpos, tuple):
                raise RuntimeError("GRBL did not report MPos after Z homing")
            if isinstance(wpos, tuple):
                self.z_work_offset_mpos_mm = float(mpos[2]) - float(wpos[2])
            else:
                # Z homing defines the switch trigger as work Z=0 and finishes
                # with the shared homing routine's 1 mm downward pull-off.
                self.z_work_offset_mpos_mm = float(mpos[2]) + 1.0
            self.z_homed_session = True
            self.z_reference_var.set(
                f"Z HOMED — ArUco ID {self.ARUCO_MARKER_ID} centering enabled"
            )
            self.operation_var.set("Z homed — Safe Z and Flash Z can now be recorded")

        self._run_task("Homing Z", operation, done)

    def _start_program(self) -> None:
        """Use the established ArUco origin, center bottom-left, and park at pogo XY."""
        if not self.cnc.connected or not self.camera.connected:
            messagebox.showerror(
                "Machine not connected",
                "Connect both GRBL and the USB camera before starting the program.",
            )
            return
        aruco_origin = self.qr1_head_center_xy
        if aruco_origin is None or not self.z_homed_session:
            messagebox.showerror(
                "ArUco initialization required",
                f"Press Center ArUco ID {self.ARUCO_MARKER_ID} + Set XY 0,0 before Start Program.",
            )
            return
        try:
            start_offset, flash_offset, _right, _up = self._flash_sequence_geometry()
        except Exception as exc:
            self._show_error(exc)
            return
        if float(np.hypot(*flash_offset)) > 80.0:
            messagebox.showerror(
                "Flash offset rejected",
                f"The saved XY offset is {float(np.hypot(*flash_offset)):.1f} mm, above the 80 mm safety cap.",
            )
            return
        if not messagebox.askyesno(
            "Start manual flash-position sequence",
            f"Using the existing ArUco ID {self.ARUCO_MARKER_ID} origin, the machine will move to the saved "
            f"bottom-left estimate ({start_offset[0]:+.3f}, {start_offset[1]:+.3f}) mm, center that "
            f"sensor, and move to its pogo XY.\n\nNo Z contact or flashing command will occur. "
            f"Keep the emergency stop accessible. Continue?",
            icon=messagebox.WARNING,
        ):
            return
        self._invalidate_flash_sequence("new program start", update_status=False)
        self.pcb_target_centered = False

        def operation() -> dict[str, object]:
            self.cnc.clear_cancel()
            self.cnc.move_z(self.VISION_Z_MM, self.config.motion.z_feed_mm_min)
            current_status = self.cnc.query_status()
            current_mpos = current_status.get("MPos")
            if not isinstance(current_mpos, tuple):
                raise RuntimeError("GRBL did not report MPos before moving to the bottom-left estimate")
            target = np.asarray(aruco_origin, dtype=float) + np.asarray(start_offset, dtype=float)
            delta = target - np.asarray(current_mpos[:2], dtype=float)
            distance = float(np.linalg.norm(delta))
            if distance > 220.0:
                raise RuntimeError(
                    f"Move from the current position to the saved bottom-left estimate is too large ({distance:.1f} mm)."
                )
            self._queue_log(
                f"START: using established ArUco ID {self.ARUCO_MARKER_ID} origin; "
                f"moving X{delta[0]:+.3f} Y{delta[1]:+.3f} mm to bottom-left estimate"
            )
            self.cnc.move_relative_xy(
                float(delta[0]), float(delta[1]), self.config.motion.xy_feed_mm_min
            )
            result = self._center_pcb_target_operation(
                maximum_total_mm=30.0,
                positive_y_limit_mm=30.0,
                allow_isolated_anywhere=True,
                high_precision=True,
            )
            centered_status = self.cnc.query_status()
            centered_mpos = centered_status.get("MPos")
            if not isinstance(centered_mpos, tuple):
                raise RuntimeError("GRBL did not report MPos after sensor centering")
            self._queue_log(
                f"START PROGRAM: applying sensor→flash offset "
                f"X{flash_offset[0]:+.3f} Y{flash_offset[1]:+.3f} mm at Vision Z"
            )
            self.cnc.move_relative_xy(
                flash_offset[0], flash_offset[1], self.config.motion.xy_feed_mm_min
            )
            flash_mpos = self.cnc.query_status().get("MPos")
            if not isinstance(flash_mpos, tuple):
                raise RuntimeError("GRBL did not report MPos after moving to the flash XY position")
            return {
                "aruco_origin": aruco_origin,
                "centering": result,
                "position1_mpos": tuple(float(value) for value in centered_mpos),
                "flash_mpos": tuple(float(value) for value in flash_mpos),
            }

        def done(payload: dict[str, object]) -> None:
            result = payload["centering"]
            assert isinstance(result, dict)
            error = result["error_px"]
            position1 = payload["position1_mpos"]
            flash_mpos = payload["flash_mpos"]
            saved_origin = payload["aruco_origin"]
            assert isinstance(position1, tuple)
            assert isinstance(flash_mpos, tuple)
            assert isinstance(saved_origin, tuple)
            self.pcb_target_centered = False
            self.flash_sequence_sheet = 1
            self.flash_sequence_aruco_origin = saved_origin
            self.flash_sequence_observations = {
                (0, 0): (float(position1[0]), float(position1[1]))
            }
            self.flash_sequence_actual_positions = {
                (0, 0): (float(flash_mpos[0]), float(flash_mpos[1]), float(flash_mpos[2]))
            }
            self.flash_sequence_index = 0
            self.sensor_flash_record.update(
                {
                    "coordinate_space": "GRBL MPos",
                    "sensor_position_mpos_mm": list(position1),
                    "flash_position_mpos_mm": list(flash_mpos),
                    "sensor_to_flash_xy_mm": list(flash_offset),
                    "status": "at_flash_xy",
                }
            )
            self._save_sensor_flash_record()
            self.sensor_flash_var.set(self._sensor_flash_status_text())
            self.z_reference_var.set(f"Z HOMED — fixed Vision Z {self.VISION_Z_MM:+.3f} mm")
            self.pcb_vision_var.set(
                f"At flash 1/20 — C1/R1 bottom-left pogo XY. "
                f"Lower Z to inspect, raise to {self.VISION_Z_MM:+.1f}, then press Next Flash."
            )
            self.operation_var.set(
                f"At C1/R1 pogo XY — offset X{flash_offset[0]:+.3f}, Y{flash_offset[1]:+.3f} mm"
            )
            self.xy_status_var.set(
                f"ArUco ID {self.ARUCO_MARKER_ID} origin active; manual flash-position sequence 1/20"
            )
            self._save_flash_sequence_map(flash_mpos, checkpoint_reason="start_program")
            self._queue_log(
                f"START complete: C1/R1 sensor error {error}; pogo XY reached at {flash_mpos}"
            )
            self._update_button_states()

        self._run_task(
            "Starting from established ArUco origin: center bottom-left sensor, move to pogo XY",
            operation,
            done,
        )

    def _completed_sheet1_checkpoint(
        self,
    ) -> tuple[dict[str, Any], tuple[float, float, float], tuple[float, float]]:
        saved = self._load_saved_flash_sequence(1)
        if saved is None:
            raise RuntimeError("No valid completed Sheet 1 checkpoint was found.")
        if int(saved.get("sheet_number", 1)) != 1:
            raise RuntimeError("The active checkpoint belongs to Sheet 2, not completed Sheet 1.")
        if int(saved.get("current_sequence_number", 0)) != len(self.flash_sequence_route):
            raise RuntimeError("Finish all 20 Sheet 1 positions before recording the Sheet 2 transition.")
        source = saved.get("last_completed_pogo_mpos_mm")
        if not isinstance(source, list) or len(source) < 2:
            raise RuntimeError("The Sheet 1 checkpoint has no final pogo coordinate.")
        source_z = float(source[2]) if len(source) >= 3 and source[2] is not None else 0.0
        origin = saved.get("aruco_origin_mpos_xy_mm")
        if not isinstance(origin, list) or len(origin) < 2:
            raise RuntimeError("The Sheet 1 checkpoint has no coordinate-frame origin.")
        return (
            saved,
            (float(source[0]), float(source[1]), source_z),
            (float(origin[0]), float(origin[1])),
        )

    def _begin_sheet2_transition(self) -> None:
        """Capture the live GRBL coordinate at Sheet 1's physical final pogo."""
        try:
            saved, historical_pogo, historical_origin = self._completed_sheet1_checkpoint()
        except Exception as exc:
            self._show_error(exc)
            return

        def done(current: tuple[float, float, float]) -> None:
            self.sheet2_transition_start_mpos = current
            self.sheet2_start_record = {
                "coordinate_space": "live GRBL MPos captured at both transition endpoints",
                "same_orientation_as_sheet1": True,
                "transition_start_mpos_mm": list(current),
                "sheet1_checkpoint_last_pogo_mpos_mm": list(historical_pogo),
                "sheet1_checkpoint_aruco_origin_mpos_xy_mm": list(historical_origin),
                "source_checkpoint_saved_at": saved.get("saved_at"),
                "recording_started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "status": "recording",
            }
            self._save_sheet2_start_record()
            self.sheet2_start_var.set(self._sheet2_start_status_text())
            self.operation_var.set(
                f"Sheet 2 move started at X{current[0]:+.3f}, Y{current[1]:+.3f} mm"
            )
            self._queue_log(
                f"SHEET 2 TRANSITION START: live MPos X{current[0]:+.3f} "
                f"Y{current[1]:+.3f}; now jog near Sheet 2 bottom-left sensor"
            )
            self._update_button_states()

        self._run_task("Capturing Sheet 1 final physical position", self._query_idle_mpos, done)

    def _record_sheet2_start(self) -> None:
        """Capture the manually reached approximate bottom-left sensor on Sheet 2."""
        start = self.sheet2_transition_start_mpos
        if start is None:
            messagebox.showerror(
                "Transition not started",
                "At Sheet 1's final pogo, press Begin Sheet 2 Move before jogging toward Sheet 2.",
            )
            return

        def operation() -> tuple[tuple[float, float, float], tuple[float, float]]:
            current = self._query_idle_mpos()
            offset = (
                float(current[0]) - start[0],
                float(current[1]) - start[1],
            )
            distance = float(np.hypot(*offset))
            if distance > 220.0:
                raise RuntimeError(
                    f"The Sheet 1→Sheet 2 transition is {distance:.1f} mm, above the 220 mm safety cap."
                )
            return current, offset

        def done(result: tuple[tuple[float, float, float], tuple[float, float]]) -> None:
            current, offset = result
            self.sheet2_start_record.update(
                {
                    "transition_end_mpos_mm": list(current),
                    "sheet2_start_sensor_estimate_mpos_mm": list(current),
                    "sheet1_last_pogo_to_sheet2_sensor_xy_mm": list(offset),
                    # This is a local software anchor, not an ArUco observation.
                    "sequence_frame_origin_mpos_xy_mm": [float(start[0]), float(start[1])],
                    "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "status": "recorded",
                }
            )
            self.sheet2_transition_start_mpos = None
            self._save_sheet2_start_record()
            self.sheet2_start_var.set(self._sheet2_start_status_text())
            self.operation_var.set(
                f"Sheet 2 start recorded — transition X{offset[0]:+.3f}, Y{offset[1]:+.3f} mm"
            )
            self._queue_log(
                f"SHEET 2 ENDPOINT recorded from the live Sheet 1 final position: "
                f"X{offset[0]:+.3f} Y{offset[1]:+.3f} mm; same orientation"
            )
            self._update_button_states()

        self._run_task("Recording approximate Sheet 2 bottom-left sensor", operation, done)

    def _start_sheet2(self) -> None:
        """Refine Sheet 2's bottom-left sensor and initialize its 20-slot route."""
        if not self.cnc.connected or not self.camera.connected:
            messagebox.showerror(
                "Machine not connected",
                "Connect both GRBL and the USB camera before starting Sheet 2.",
            )
            return
        if not self.z_homed_session or self.xy_motion_calibration is None:
            messagebox.showerror(
                "Initialization required",
                "Home Z and connect the calibrated camera before starting Sheet 2.",
            )
            return
        estimate_raw = self.sheet2_start_record.get("sheet2_start_sensor_estimate_mpos_mm")
        origin = self.sheet2_start_record.get("sequence_frame_origin_mpos_xy_mm")
        if not isinstance(estimate_raw, list) or len(estimate_raw) < 2:
            messagebox.showerror(
                "Sheet 2 start missing",
                "Capture both endpoints with Begin Sheet 2 Move and Record Sheet 2 Endpoint first.",
            )
            return
        if not isinstance(origin, list) or len(origin) < 2:
            messagebox.showerror("Invalid Sheet 2 record", "The live transition coordinate anchor is missing.")
            return
        try:
            _start, flash_offset, _right, _up = self._flash_sequence_geometry()
        except Exception as exc:
            self._show_error(exc)
            return
        estimate = np.asarray(estimate_raw[:2], dtype=float)
        if not messagebox.askyesno(
            "Start Sheet 2",
            "The machine will raise to Vision Z, return to the recorded approximate bottom-left sensor "
            "on Sheet 2, center it with the camera, and move to its pogo XY.\n\n"
            "Sheet 2 uses the same orientation and 20-position route as Sheet 1. No Z contact or flashing "
            "command will occur. Keep the emergency stop accessible. Continue?",
            icon=messagebox.WARNING,
        ):
            return
        self._invalidate_flash_sequence("starting Sheet 2", update_status=False)
        self.pcb_target_centered = False

        def operation() -> dict[str, object]:
            self.cnc.clear_cancel()
            self._ensure_vision_z()
            current = self._query_idle_mpos()
            delta = estimate - np.asarray(current[:2], dtype=float)
            distance = float(np.linalg.norm(delta))
            if distance > 220.0:
                raise RuntimeError(
                    f"Move to the recorded Sheet 2 start is too large ({distance:.1f} mm)."
                )
            self._queue_log(
                f"SHEET 2 START: moving X{delta[0]:+.3f} Y{delta[1]:+.3f} mm "
                "to the recorded bottom-left estimate"
            )
            if distance > 0.01:
                self.cnc.move_relative_xy(
                    float(delta[0]), float(delta[1]), self.config.motion.xy_feed_mm_min
                )
            centering = self._center_pcb_target_operation(
                maximum_total_mm=30.0,
                positive_y_limit_mm=30.0,
                allow_isolated_anywhere=True,
                high_precision=True,
            )
            centered = self._query_idle_mpos()
            self._queue_log(
                f"SHEET 2 START: applying same-orientation sensor→pogo offset "
                f"X{flash_offset[0]:+.3f} Y{flash_offset[1]:+.3f} mm"
            )
            self.cnc.move_relative_xy(
                float(flash_offset[0]), float(flash_offset[1]), self.config.motion.xy_feed_mm_min
            )
            final = self._query_idle_mpos()
            return {
                "centering": centering,
                "sensor_mpos": centered,
                "flash_mpos": final,
            }

        def done(payload: dict[str, object]) -> None:
            sensor = payload["sensor_mpos"]
            flash = payload["flash_mpos"]
            centering = payload["centering"]
            assert isinstance(sensor, tuple)
            assert isinstance(flash, tuple)
            assert isinstance(centering, dict)
            self.flash_sequence_sheet = 2
            self.flash_sequence_aruco_origin = (float(origin[0]), float(origin[1]))
            self.flash_sequence_observations = {(0, 0): (float(sensor[0]), float(sensor[1]))}
            self.flash_sequence_actual_positions = {
                (0, 0): (float(flash[0]), float(flash[1]), float(flash[2]))
            }
            self.flash_sequence_index = 0
            self.pcb_vision_var.set(
                f"Sheet 2 at flash 1/20 — C1/R1 bottom-left pogo XY. "
                f"Lower Z to inspect, then press Next Flash."
            )
            self.operation_var.set(
                f"Sheet 2 C1/R1 pogo XY — offset X{flash_offset[0]:+.3f}, Y{flash_offset[1]:+.3f} mm"
            )
            self.xy_status_var.set("Preserved XY frame active; Sheet 2 sequence 1/20")
            self._save_flash_sequence_map(flash, checkpoint_reason="start_sheet2")
            self._queue_log(
                f"SHEET 2 START complete: sensor error {centering.get('error_px')}; pogo MPos {flash}"
            )
            self._update_button_states()

        self._run_task(
            "Starting Sheet 2: center bottom-left sensor and move to pogo XY",
            operation,
            done,
        )

    def _sheet_start_offset_from_aruco(self, sheet_number: int) -> tuple[float, float]:
        """Return each bottom-left sensor in the calibrated ArUco frame."""
        start, flash, right, _up = self._flash_sequence_geometry()
        historical = self._historical_first_sensor_offset(sheet_number)
        if historical is not None:
            return historical
        if sheet_number == 1:
            return start
        if sheet_number != 2:
            raise ValueError(f"Unsupported sheet number: {sheet_number}")
        transition = self.sheet2_start_record.get(
            "sheet1_last_pogo_to_sheet2_sensor_xy_mm"
        )
        if not isinstance(transition, list) or len(transition) < 2:
            raise RuntimeError("The commissioned Sheet 1→Sheet 2 transition is missing.")
        # Prefer the actual CV-corrected Sheet 1 endpoint captured when the
        # transition was commissioned. The nominal endpoint is only a legacy
        # fallback because it includes no correction for sheet placement.
        historical_pogo = self.sheet2_start_record.get(
            "sheet1_checkpoint_last_pogo_mpos_mm"
        )
        historical_origin = self.sheet2_start_record.get(
            "sheet1_checkpoint_aruco_origin_mpos_xy_mm"
        )
        if (
            isinstance(historical_pogo, list)
            and len(historical_pogo) >= 2
            and isinstance(historical_origin, list)
            and len(historical_origin) >= 2
        ):
            sheet1_final_pogo = (
                np.asarray(historical_pogo[:2], dtype=float)
                - np.asarray(historical_origin[:2], dtype=float)
            )
        else:
            sheet1_final_pogo = np.asarray(start) + np.asarray(right) + np.asarray(flash)
        sheet2_start = sheet1_final_pogo + np.asarray(transition[:2], dtype=float)
        return float(sheet2_start[0]), float(sheet2_start[1])

    def _historical_first_sensor_offset(
        self, sheet_number: int
    ) -> tuple[float, float] | None:
        """Recover the first sensor's ArUco-relative pose from a passed batch.

        The broad commissioned approach offset is useful for the first sheet,
        but after one successful batch this tighter anchor prevents the next
        row from being silently accepted as PCB 1/21.
        """
        if sheet_number not in {1, 2}:
            return None
        config_path = self.__dict__.get("config_path")
        if not isinstance(config_path, Path):
            return None
        logs_dir = config_path.parent / "factory_batch_logs"
        if not logs_dir.exists():
            return None
        first_pcb = 1 if sheet_number == 1 else 21
        candidates = sorted(
            logs_dir.glob("batch_*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in candidates:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            if payload.get("status") != "complete":
                continue
            result = payload.get("results", {}).get(str(first_pcb))
            if not isinstance(result, dict) or result.get("status") != "pass":
                continue
            pogo = result.get("terminal_mpos_mm")
            sheet = payload.get("sheets", {}).get(str(sheet_number), {})
            origin = sheet.get("aruco_origin_mpos_xy_mm") if isinstance(sheet, dict) else None
            flash = payload.get("parameters", {}).get("sensor_to_pogo_xy_mm")
            if not (
                isinstance(pogo, list)
                and len(pogo) >= 2
                and isinstance(origin, list)
                and len(origin) >= 2
                and isinstance(flash, list)
                and len(flash) >= 2
            ):
                continue
            offset = (
                float(pogo[0]) - float(flash[0]) - float(origin[0]),
                float(pogo[1]) - float(flash[1]) - float(origin[1]),
            )
            if np.isfinite(offset).all() and float(np.hypot(*offset)) <= 220.0:
                return offset
        return None

    def _sheet2_frame_ready(self) -> bool:
        return (
            self.cnc.connected
            and self.camera.connected
            and self.xy_motion_calibration is not None
            and self.xy_session_active
            and self.qr1_head_center_xy is not None
            and self.z_homed_session
            and self.z_work_offset_mpos_mm is not None
        )

    def _restore_sheet2_frame_from_clean_close(
        self,
        *,
        stationary_restart_confirmed: bool = False,
        on_ready: Callable[[], None] | None = None,
    ) -> None:
        """Recover a saved XYZ frame without motion or visible ArUco ID 2.

        The saved physical pose is assumed unchanged. GRBL's reset numeric
        frame is rebased in software for XY and with a no-motion work-coordinate
        assignment for Z. Calibrate remains the explicit absolute Z check.
        """
        if self._sheet2_frame_ready():
            if on_ready is not None:
                self.after(0, on_ready)
            return
        anchor = self.clean_close_anchor
        if not isinstance(anchor, dict):
            self._show_error(
                RuntimeError(
                    "No exact graceful-close pose is available. Uncover and calibrate ArUco ID 2 "
                    "before starting Sheet 2."
                )
            )
            return
        saved_anchor = anchor.get("saved_anchor_mpos_mm")
        old_origin = anchor.get("old_aruco_origin_xy_mm")
        old_z_offset = anchor.get("saved_z_work_offset_mpos_mm")
        if not isinstance(saved_anchor, tuple) or len(saved_anchor) < 3:
            self._show_error(RuntimeError("The saved close anchor is malformed."))
            return
        if not isinstance(old_origin, tuple) or len(old_origin) < 2:
            self._show_error(RuntimeError("The saved ArUco frame anchor is malformed."))
            return
        if not isinstance(old_z_offset, (int, float)):
            self._show_error(RuntimeError("The saved Z frame anchor is malformed."))
            return
        if not stationary_restart_confirmed and not messagebox.askyesno(
            "Restore saved coordinate frame",
            "The app has an exact pose saved immediately before it closed. Confirm that the gantry "
            "was not pushed or moved and the controller was not power-cycled after that checkpoint.\n\n"
            "The machine will assume XYZ did not physically move and restore the saved coordinate "
            "frame without homing. ArUco ID 2 does not need to be visible. Continue?",
            icon=messagebox.WARNING,
        ):
            return

        def operation() -> dict[str, object]:
            self.cnc.clear_cancel()
            initial = self.cnc.query_status()
            mpos = initial.get("MPos")
            if str(initial.get("state")) != "Idle" or not isinstance(mpos, tuple) or len(mpos) < 3:
                raise RuntimeError(
                    f"GRBL must be Idle with MPos for saved XYZ restoration; "
                    f"state={initial.get('state')}"
                )
            new_origin = self._rebase_origin_from_stationary_anchor(
                (float(old_origin[0]), float(old_origin[1])),
                (float(saved_anchor[0]), float(saved_anchor[1])),
                (float(mpos[0]), float(mpos[1])),
            )
            saved_work_z = float(saved_anchor[2]) - float(old_z_offset)
            self.cnc.set_work_z(saved_work_z)
            restored = self.cnc.query_status()
            safe = restored.get("MPos")
            wpos = restored.get("WPos")
            if (
                str(restored.get("state")) != "Idle"
                or not isinstance(safe, tuple)
                or len(safe) < 3
            ):
                raise RuntimeError(
                    "GRBL did not report Idle MPos after saved Z restoration"
                )
            z_offset = (
                float(safe[2]) - float(wpos[2])
                if isinstance(wpos, tuple) and len(wpos) >= 3
                else float(safe[2]) - saved_work_z
            )
            return {
                "mpos": safe,
                "new_origin": new_origin,
                "frame_shift": (
                    new_origin[0] - float(old_origin[0]),
                    new_origin[1] - float(old_origin[1]),
                ),
                "z_offset": z_offset,
            }

        def done(result: dict[str, object]) -> None:
            new_origin = result["new_origin"]
            mpos = result["mpos"]
            frame_shift = result["frame_shift"]
            assert isinstance(new_origin, tuple)
            assert isinstance(mpos, tuple)
            assert isinstance(frame_shift, tuple)
            self.qr1_head_center_xy = (float(new_origin[0]), float(new_origin[1]))
            self.xy_session_active = True
            self.z_homed_session = True
            self.z_work_offset_mpos_mm = float(result["z_offset"])
            # Rebase the sequence that supplied the clean-close anchor into this controller session
            # as well as the ArUco origin.  Without an active route frame, a
            # later graceful close would intentionally reject the new MPos as
            # an unrelated reset-frame zero and leave a stale restart anchor.
            anchor_sheet = int(anchor.get("sheet_number", 1))
            saved_sequence = self._load_saved_flash_sequence(anchor_sheet)
            if isinstance(saved_sequence, dict):
                self._activate_saved_sequence_state(
                    saved_sequence,
                    (float(old_origin[0]), float(old_origin[1])),
                    (float(new_origin[0]), float(new_origin[1])),
                )
            self.calibration_status_var.set(
                "Saved XYZ frame restored without homing; run controls enabled"
            )
            self.xy_status_var.set(
                f"Stationary restart frame restored; shift X{frame_shift[0]:+.3f}, "
                f"Y{frame_shift[1]:+.3f} mm"
            )
            self.live_xy_var.set(
                f"ArUco Local XY: X {mpos[0] - new_origin[0]:+.3f} mm   "
                f"Y {mpos[1] - new_origin[1]:+.3f} mm"
            )
            self.z_reference_var.set(
                "Z RESTORED from saved pose — press Calibrate if movement is suspected"
            )
            payload = {
                "session_only": True,
                "restored_from_clean_close": True,
                "restored_without_homing": True,
                "saved_at": anchor.get("saved_at"),
                "aruco_marker_id": self.ARUCO_MARKER_ID,
                "aruco_center_mpos_xy_mm": list(self.qr1_head_center_xy),
                "frame_shift_xy_mm": list(frame_shift),
                "restored_at_mpos_mm": list(mpos),
                "restored_work_z_mm": float(mpos[2]) - self.z_work_offset_mpos_mm,
            }
            (self.config_path.parent / "aruco_session_origin.json").write_text(
                json.dumps(payload, indent=2) + "\n"
            )
            self._queue_log(
                f"FACTORY XYZ FRAME RESTORED without homing: MPos X{mpos[0]:+.3f} "
                f"Y{mpos[1]:+.3f} Z{mpos[2]:+.3f}; ArUco origin "
                f"X{new_origin[0]:+.3f} Y{new_origin[1]:+.3f}"
            )
            self._update_button_states()
            if on_ready is not None:
                self.after(0, on_ready)

        self._run_task("Restoring saved XYZ coordinate frame", operation, done)

    def _preview_sheet2_start(self) -> None:
        """Strictly center PCB 21's sensor at Vision Z without pogo contact."""
        if not self._sheet2_frame_ready():
            self._show_error(
                RuntimeError("Restore the saved Sheet 2 frame or calibrate ArUco ID 2 first.")
            )
            return
        origin = self.qr1_head_center_xy
        assert origin is not None
        try:
            start_offset = self._sheet_start_offset_from_aruco(2)
        except Exception as exc:
            self._show_error(exc)
            return

        def operation() -> dict[str, object]:
            self.cnc.clear_cancel()
            self._ensure_vision_z()
            current = self._query_idle_mpos()
            target = np.asarray(origin, dtype=float) + np.asarray(start_offset, dtype=float)
            delta = target - np.asarray(current[:2], dtype=float)
            distance = float(np.linalg.norm(delta))
            if distance > 220.0:
                raise RuntimeError(
                    f"Sheet 2 preview move is too large ({distance:.1f} mm)."
                )
            if distance > 0.01:
                self.cnc.move_relative_xy(
                    float(delta[0]), float(delta[1]), self.config.motion.xy_feed_mm_min
                )
            nominal = self._query_idle_mpos()
            try:
                centering = self._center_pcb_target_operation(
                    # The recorded Sheet 1→Sheet 2 transition is only an
                    # approximate in-frame approach.  Select the nearest
                    # appearance-verified standalone sensor for this first
                    # registration and retain the commissioned 30 mm
                    # standalone-centering machine-space cap.
                    maximum_total_mm=30.0,
                    positive_y_limit_mm=30.0,
                    allow_isolated_anywhere=True,
                    high_precision=True,
                )
            except Exception:
                live = self._query_idle_mpos()
                rollback = np.asarray(nominal[:2], dtype=float) - np.asarray(
                    live[:2], dtype=float
                )
                if float(np.linalg.norm(rollback)) > 32.0:
                    raise RuntimeError(
                        "Sheet 2 preview rollback exceeded its 32 mm safety cap."
                    )
                if float(np.linalg.norm(rollback)) > 0.01:
                    self.cnc.move_relative_xy(
                        float(rollback[0]),
                        float(rollback[1]),
                        self.config.motion.xy_feed_mm_min,
                    )
                raise
            centered = self._query_idle_mpos()
            return {
                "nominal_mpos": nominal,
                "centered_mpos": centered,
                "centering": centering,
            }

        def done(result: dict[str, object]) -> None:
            nominal = result["nominal_mpos"]
            centered = result["centered_mpos"]
            centering = result["centering"]
            assert isinstance(nominal, tuple)
            assert isinstance(centered, tuple)
            assert isinstance(centering, dict)
            correction = (
                float(centered[0]) - float(nominal[0]),
                float(centered[1]) - float(nominal[1]),
            )
            self.pcb_vision_var.set(
                f"PCB 21 preview centered at Vision Z; correction "
                f"X{correction[0]:+.3f}, Y{correction[1]:+.3f} mm; no contact"
            )
            self.operation_var.set("Sheet 2 PCB 21 preview complete — no contact or programming")
            self._queue_log(
                f"SHEET 2 PREVIEW: PCB 21 sensor centered at MPos "
                f"X{centered[0]:+.3f} Y{centered[1]:+.3f} Z{centered[2]:+.3f}; "
                f"correction X{correction[0]:+.3f} Y{correction[1]:+.3f}; "
                f"error {centering.get('error_px')} px; no contact"
            )
            self._update_button_states()

        self._run_task("Previewing Sheet 2 PCB 21 at Vision Z", operation, done)

    def _preview_or_restore_sheet2_start(self) -> None:
        if self._sheet2_frame_ready():
            self._preview_sheet2_start()
            return
        self._restore_sheet2_frame_from_clean_close(
            on_ready=self._preview_sheet2_start
        )

    def _run_motion_only_sheets(
        self,
        sheet_numbers: tuple[int, ...],
        *,
        motion_confirmed: bool = False,
        stationary_restart_confirmed: bool = False,
    ) -> None:
        if sheet_numbers not in {(1,), (2,), (1, 2)}:
            self._show_error(ValueError("Run Sheet 1, Sheet 2, or both sheets in order."))
            return
        if 2 in sheet_numbers and not self._sheet2_frame_ready():
            self._restore_sheet2_frame_from_clean_close(
                stationary_restart_confirmed=stationary_restart_confirmed,
                on_ready=lambda: self._run_motion_only_sheets(
                    sheet_numbers,
                    motion_confirmed=motion_confirmed,
                    stationary_restart_confirmed=True,
                ),
            )
            return
        origin = self.qr1_head_center_xy
        if (
            not self.cnc.connected
            or not self.camera.connected
            or not self.xy_session_active
            or origin is None
            or not self.z_homed_session
            or self.z_work_offset_mpos_mm is None
        ):
            self._show_error(
                RuntimeError(
                    f"Calibrate ArUco ID {self.ARUCO_MARKER_ID} or restore the saved frame first."
                )
            )
            return
        try:
            flash_record = self.z_level_records["flash"]
            flash_z = self._automatic_flash_z(float(flash_record["work_z_mm"]))
            _start, flash_offset, _right, _up = self._flash_sequence_geometry()
            starts = {
                sheet: self._sheet_start_offset_from_aruco(sheet)
                for sheet in sheet_numbers
            }
        except Exception as exc:
            self._show_error(exc)
            return
        labels = ", ".join(f"Sheet {sheet}" for sheet in sheet_numbers)
        if not motion_confirmed and not messagebox.askyesno(
            f"Run movement test — {labels}",
            f"Traverse {20 * len(sheet_numbers)} positions, descend to Flash Z "
            f"{flash_z:+.3f} mm, dwell {self.AUTOMATIC_FLASH_DWELL_S:.1f} second, and retract.\n\n"
            "No J-Link command, firmware programming, OTP write, or verification will occur. "
            "Keep the full path clear and the emergency stop accessible.",
            icon=messagebox.WARNING,
        ):
            return
        self._invalidate_flash_sequence("starting movement-only run", update_status=False)
        self.automatic_run_sheet_numbers = sheet_numbers
        self.automatic_pause_requested.clear()
        self.automatic_cancel_requested.clear()
        self.automatic_run_in_progress = True
        self.motion_only_run_in_progress = True

        def operation() -> dict[str, object]:
            completed: list[dict[str, object]] = []
            try:
                self.cnc.clear_cancel()
                self._ensure_vision_z()
                for sheet in sheet_numbers:
                    first_pcb = self._global_pcb_number(sheet, 0)
                    self._wait_for_automatic_resume(first_pcb, "before sheet start")
                    completed.extend(
                        self._run_one_automatic_sheet(
                            sheet,
                            origin,
                            starts[sheet],
                            flash_offset,
                            flash_z,
                            program_targets=False,
                        )
                    )
                self._ensure_vision_z()
                return {"status": "complete", "completed": completed}
            except Exception:
                if self.cnc.connected:
                    try:
                        self.cnc.clear_cancel()
                        status = self.cnc.query_status()
                        if str(status.get("state", "")).startswith("Hold"):
                            self.cnc.resume()
                        self.cnc.move_z(
                            self.VISION_Z_MM, self.Z_RETRACT_FEED_MM_MIN
                        )
                    except Exception as retract_error:
                        self._queue_log(
                            f"RUN-ONLY SAFE RETRACT FAILED: {retract_error}"
                        )
                raise

        def done(result: dict[str, object]) -> None:
            self.automatic_run_in_progress = False
            self._invalidate_flash_sequence(
                "movement-only run complete", update_status=False
            )
            self.motion_only_run_in_progress = False
            completed = result.get("completed", [])
            count = len(completed) if isinstance(completed, list) else 0
            self.pcb_vision_var.set(
                f"Movement-only run complete: {count}/{20 * len(sheet_numbers)} positions; "
                "no programming performed"
            )
            self.operation_var.set(f"Run complete — {labels}; no programming")
            self._queue_log(
                f"RUN-ONLY COMPLETE: {labels}; {count} positions; no J-Link commands"
            )
            self._update_button_states()

        self._run_task(f"Running movement test — {labels}", operation, done)

    def _flash_all_sheets(
        self,
        *,
        motion_and_otp_confirmed: bool = False,
        stationary_restart_confirmed: bool = False,
        _start_new_batch: bool = False,
    ) -> None:
        new_button_request = not motion_and_otp_confirmed
        start_new_batch = new_button_request or _start_new_batch
        motion_and_otp_confirmed = True
        self._start_flash_all_timer(reset=new_button_request)
        if not self._sheet2_frame_ready():
            self._restore_sheet2_frame_from_clean_close(
                # Production buttons are explicit authorization to use the
                # exact saved close anchor. Invalid/missing anchors still stop
                # with an error; only the routine confirmation is skipped.
                stationary_restart_confirmed=True,
                on_ready=lambda: self._flash_all_sheets(
                    motion_and_otp_confirmed=True,
                    stationary_restart_confirmed=True,
                    _start_new_batch=start_new_batch,
                )
            )
            return
        if start_new_batch:
            try:
                self._start_factory_batch_log()
            except Exception as exc:
                self._stop_flash_all_timer()
                self._show_error(RuntimeError(f"Could not create the batch log: {exc}"))
                return

        sheet1_failures: list[int] = []

        def finish_all(_result: dict[str, object]) -> None:
            self._stop_flash_all_timer()
            sheet2_failures = self._factory_failed_pcbs()
            failures = sorted(set(sheet1_failures + sheet2_failures))
            passed_count = 40 - len(failures)
            failure_text = (
                "none" if not failures else ", ".join(str(value) for value in failures)
            )
            self.pcb_vision_var.set(
                f"Flash All complete: {passed_count}/40 passed; failed PCB numbers: "
                f"{failure_text}"
            )
            self.operation_var.set(
                f"Flash All complete — {passed_count}/40 passed; failures: {failure_text}"
            )
            self._queue_log(
                f"FACTORY BATCH COMPLETE: {passed_count}/40 passed; failed PCBs: "
                f"{failure_text}"
            )
            self._snapshot_factory_batch_log(
                status="complete",
                note=f"{passed_count}/40 passed; failed PCBs: {failure_text}",
            )
            self.active_factory_batch_id = None
            self._update_button_states()

        def start_sheet2(_result: dict[str, object]) -> None:
            sheet1_failures[:] = self._factory_failed_pcbs()
            self._flash_automatic_sheets(
                (2,),
                motion_and_otp_confirmed=True,
                run_plan=(1, 2),
                on_complete=finish_all,
                journal_restart_prepared=True,
            )

        self._flash_automatic_sheets(
            (1,),
            motion_and_otp_confirmed=True,
            run_plan=(1, 2),
            on_complete=start_sheet2,
            restart_scope=(1, 2),
        )

    @staticmethod
    def _format_batch_elapsed(elapsed_s: float) -> str:
        total_seconds = max(0, int(elapsed_s))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _refresh_flash_all_timer(self) -> None:
        started = self.flash_all_timer_started_monotonic
        if started is None or self.closing_event.is_set():
            self.flash_all_timer_after_id = None
            return
        elapsed = time.monotonic() - started
        self.flash_all_timer_var.set(
            f"Batch time {self._format_batch_elapsed(elapsed)}"
        )
        self.flash_all_timer_after_id = self.after(
            250, self._refresh_flash_all_timer
        )

    def _start_flash_all_timer(self, *, reset: bool) -> None:
        if self.flash_all_timer_started_monotonic is not None and not reset:
            return
        if self.flash_all_timer_after_id is not None:
            try:
                self.after_cancel(self.flash_all_timer_after_id)
            except tk.TclError:
                pass
            self.flash_all_timer_after_id = None
        self.flash_all_timer_started_monotonic = time.monotonic()
        self._refresh_flash_all_timer()

    def _stop_flash_all_timer(self) -> None:
        started = self.flash_all_timer_started_monotonic
        if started is None:
            return
        elapsed = time.monotonic() - started
        self.flash_all_timer_started_monotonic = None
        if self.flash_all_timer_after_id is not None:
            try:
                self.after_cancel(self.flash_all_timer_after_id)
            except tk.TclError:
                pass
            self.flash_all_timer_after_id = None
        self.flash_all_timer_var.set(
            f"Batch time {self._format_batch_elapsed(elapsed)}"
        )

    def _flash_automatic_sheets(
        self,
        sheet_numbers: tuple[int, ...],
        *,
        motion_and_otp_confirmed: bool = False,
        stationary_restart_confirmed: bool = False,
        run_plan: tuple[int, ...] | None = None,
        on_complete: Callable[[dict[str, object]], None] | None = None,
        journal_restart_prepared: bool = False,
        restart_scope: tuple[int, ...] | None = None,
    ) -> None:
        if len(sheet_numbers) != 1 or sheet_numbers[0] not in {1, 2}:
            self._show_error(
                ValueError("Run one commissioned sheet at a time: Sheet 1 or Sheet 2.")
            )
            return
        sheet_number = int(sheet_numbers[0])
        first_pcb_number = self._global_pcb_number(sheet_number, 0)
        last_pcb_number = self._global_pcb_number(
            sheet_number, len(self.flash_sequence_route) - 1
        )
        effective_restart_scope = restart_scope or (sheet_number,)
        if self.factory_startup_conflict and set(effective_restart_scope) != {1, 2}:
            self._show_error(
                RuntimeError(
                    "Both factory journals contain unfinished runs. Resolve the journal conflict "
                    "before moving the machine."
                )
            )
            return
        if not self._sheet2_frame_ready():
            self._restore_sheet2_frame_from_clean_close(
                # Flash Sheet 1/2 follow the same one-press saved-frame restore
                # path as Flash All. Resume retains its separate confirmation.
                stationary_restart_confirmed=True,
                on_ready=lambda: self._flash_automatic_sheets(
                    (sheet_number,),
                    motion_and_otp_confirmed=motion_and_otp_confirmed,
                    stationary_restart_confirmed=True,
                    run_plan=run_plan,
                    on_complete=on_complete,
                    journal_restart_prepared=journal_restart_prepared,
                    restart_scope=restart_scope,
                ),
            )
            return
        aruco_origin = self.qr1_head_center_xy
        if (
            not self.cnc.connected
            or not self.camera.connected
            or not self.xy_session_active
            or aruco_origin is None
        ):
            messagebox.showerror(
                "Calibration required",
                f"Place ArUco ID {self.ARUCO_MARKER_ID} in view and press Calibrate before running "
                f"Sheet {sheet_number}.",
            )
            return
        if not self.z_homed_session or self.z_work_offset_mpos_mm is None:
            messagebox.showerror("Z not homed", "Press Calibrate to home Z and establish the run coordinates.")
            return
        flash_record = self.z_level_records.get("flash")
        if flash_record is None:
            messagebox.showerror("Flash Z missing", "A commissioned Flash Z level is required.")
            return
        try:
            recorded_flash_z = float(flash_record["work_z_mm"])
            flash_z = self._automatic_flash_z(recorded_flash_z)
            start_offset = self._sheet_start_offset_from_aruco(sheet_number)
            _start, flash_offset, _right, _up = self._flash_sequence_geometry()
        except Exception as exc:
            self._show_error(exc)
            return
        total = len(self.flash_sequence_route)
        label = f"Sheet {sheet_number}"
        try:
            initial_mpos = self._query_idle_mpos()
        except Exception as exc:
            self._show_error(exc)
            return
        if (
            sheet_number == 2
            and run_plan == (1, 2)
        ):
            sheet1_state = self.factory_journals[1].load()
            sheet1_terminal = (
                sheet1_state.get("current_machine_mpos_mm")
                if isinstance(sheet1_state, dict)
                else None
            )
            if not isinstance(sheet1_terminal, list) or len(sheet1_terminal) < 2:
                self._show_error(
                    RuntimeError(
                        "Sheet 2 cannot start because Sheet 1 has no terminal XY checkpoint."
                    )
                )
                return
            handoff_error = self._xy_checkpoint_error_mm(
                initial_mpos, sheet1_terminal
            )
            if handoff_error > 0.75:
                message = (
                    "Sheet 1→2 coordinate continuity failed: live XY differs from "
                    f"Sheet 1's terminal checkpoint by {handoff_error:.3f} mm. "
                    "GRBL may have reset its numeric frame or lost connection. "
                    f"Recalibrate ArUco ID {self.ARUCO_MARKER_ID} before restarting."
                )
                self._snapshot_factory_batch_log(
                    status="paused_reference", note=message
                )
                self._stop_flash_all_timer()
                self._show_error(RuntimeError(message))
                return
            self._queue_log(
                f"SHEET 1→2 HANDOFF VERIFIED: live XY matches terminal checkpoint "
                f"within {handoff_error:.3f} mm"
            )
        unfinished_other_sheets = [
            sheet
            for sheet in self._unfinished_factory_sheets()
            if sheet not in effective_restart_scope
        ]
        if unfinished_other_sheets:
            self._show_error(
                RuntimeError(
                    f"Sheet {unfinished_other_sheets[0]} has a paused run. Resume or restart that "
                    "sheet, or use Flash All to replace both saved runs."
                )
            )
            return
        if not journal_restart_prepared:
            try:
                self._prepare_factory_journals_for_restart(effective_restart_scope)
            except Exception as exc:
                self._show_error(
                    RuntimeError(
                        f"Could not prepare {effective_restart_scope} for restart: {exc}"
                    )
                )
                return
        unfinished = self._unfinished_factory_sheets()
        if unfinished:
            self._show_error(
                RuntimeError(
                    f"Sheet {unfinished[0]} still has an unfinished journal after restart preparation."
                )
            )
            return
        self._activate_factory_sheet(sheet_number)
        effective_run_plan = run_plan or (sheet_number,)
        self.automatic_run_sheet_numbers = effective_run_plan
        self._invalidate_flash_sequence("starting automatic run", update_status=False)
        self.pcb_target_centered = False

        # Replace the old simulation checkpoint before the first physical move.
        # The factory journal is authoritative that the first PCB is pending; the route
        # checkpoint supplies the nominal lattice and restart coordinate frame.
        nominal_first_sensor = (
            aruco_origin[0] + start_offset[0],
            aruco_origin[1] + start_offset[1],
        )
        self.flash_sequence_sheet = sheet_number
        self.flash_sequence_aruco_origin = aruco_origin
        self.flash_sequence_observations = {(0, 0): nominal_first_sensor}
        self.flash_sequence_actual_positions = {}
        self.flash_sequence_index = 0
        try:
            self._begin_factory_run_state(
                sheet_number,
                aruco_origin,
                start_offset,
                flash_offset,
                flash_z,
                initial_mpos,
                run_plan=effective_run_plan,
            )
            self._save_flash_sequence_map(
                initial_mpos,
                checkpoint_reason=(
                    f"factory_run_initialized_pcb_{first_pcb_number}_pending"
                ),
            )
        except Exception as exc:
            self._show_error(RuntimeError(f"Could not initialize production checkpoint: {exc}"))
            return
        self.automatic_pause_requested.clear()
        self.automatic_cancel_requested.clear()
        self.automatic_run_in_progress = True
        self.motion_only_run_in_progress = False

        def operation() -> dict[str, object]:
            try:
                self.cnc.clear_cancel()
                self.factory_programmer.clear_cancel()
                release = self.factory_programmer.preflight()
                with self.factory_state_lock:
                    assert self.factory_run_state is not None
                    self.factory_run_state["release"] = release.to_json()
                    self.factory_run_state["status"] = "running"
                    self.factory_journal.save(self.factory_run_state)
                self._wait_for_automatic_resume(
                    first_pcb_number, "after factory preflight"
                )
                self._ensure_vision_z()
                completed = self._run_one_automatic_sheet(
                    sheet_number,
                    aruco_origin,
                    start_offset,
                    flash_offset,
                    flash_z,
                )
                self._park_after_completed_flash_all(sheet_number)
                return {"status": "complete", "completed": completed}
            except FactoryRunPaused as exc:
                return {"status": "paused", "message": str(exc), "completed": []}
            except FactoryInfrastructureError as exc:
                cancelled = self.automatic_cancel_requested.is_set()
                message = f"Production run cancelled: {exc}" if cancelled else str(exc)
                self._pause_factory_run(
                    "interrupted" if cancelled else "paused_infrastructure",
                    message,
                    initial_mpos,
                )
                return {"status": "paused", "message": message, "completed": []}
            except Exception as exc:
                if self.automatic_cancel_requested.is_set():
                    message = f"Production run cancelled: {exc}"
                    self._pause_factory_run("interrupted", message)
                    return {"status": "paused", "message": message, "completed": []}
                reference_invalid = isinstance(exc, PositionReferenceError)
                # Positioning/CV failures are recoverable production pauses,
                # not completed runs.  Always leave the head at Vision Z when
                # possible and persist the exact unfinished PCB before the UI
                # reports the error.  This prevents a stale journal from
                # remaining marked "running" after the worker has stopped.
                message = f"Production positioning paused: {exc}"
                safe_mpos: tuple[float, float, float] | None = None
                if self.cnc.connected:
                    try:
                        self.cnc.clear_cancel()
                        status = self.cnc.query_status()
                        if str(status.get("state", "")).startswith("Hold"):
                            self.cnc.resume()
                        self.cnc.move_z(self.VISION_Z_MM, self.Z_RETRACT_FEED_MM_MIN)
                        safe_mpos = self._query_idle_mpos()
                    except Exception as retract_error:
                        self._queue_log(
                            f"AUTOMATIC SAFE RETRACT FAILED after positioning error: {retract_error}"
                        )
                self._pause_factory_run(
                    "paused_reference" if reference_invalid else "paused_positioning",
                    message,
                    safe_mpos,
                )
                return {
                    "status": "paused",
                    "message": message,
                    "completed": [],
                    "reference_invalid": reference_invalid,
                }

        def done(result: dict[str, object]) -> None:
            self.automatic_run_in_progress = False
            self.pcb_target_centered = False
            if result.get("status") == "paused":
                message = str(result.get("message", "Production run paused"))
                if result.get("reference_invalid") is True:
                    self._invalidate_xy_calibration()
                self.pcb_vision_var.set(f"{label} paused — {message}")
                self.operation_var.set(
                    f"{label} paused — "
                    + (
                        "Calibrate ArUco, then restart the sheet"
                        if result.get("reference_invalid") is True
                        else "Resume Saved Run after recovery"
                    )
                )
                self._queue_log(f"FACTORY RUN PAUSED: {message}")
                self._update_button_states()
                return
            completed = result.get("completed", [])
            assert isinstance(completed, list)
            failed = self._factory_failed_pcbs()
            passed_count = total - len(failed)
            failure_text = "none" if not failed else ", ".join(str(value) for value in failed)
            self.pcb_vision_var.set(
                f"{label} complete: {passed_count}/20 passed; failed PCB numbers: {failure_text}"
            )
            self.operation_var.set(
                f"{label} complete — {passed_count}/20 passed; failures: {failure_text}"
            )
            self._queue_log(
                f"FACTORY RUN COMPLETE: {label}; {passed_count}/20 passed; "
                f"failed PCBs: {failure_text}"
            )
            self._update_button_states()
            if on_complete is not None:
                self.after(0, lambda: on_complete(result))
            else:
                next_sheet = self._next_planned_factory_sheet(sheet_number)
                if next_sheet is not None:
                    self.after(
                        0,
                        lambda: self._flash_automatic_sheets(
                            (next_sheet,),
                            motion_and_otp_confirmed=True,
                            run_plan=effective_run_plan,
                        )
                    )

        self._run_task(
            f"Programming {label} — PCBs {first_pcb_number}–{last_pcb_number}",
            operation,
            done,
        )

    def _poll_local_control(self) -> None:
        """Consume an opt-in, one-shot local development command file.

        This path is inert in normal app launches. It lets the development
        harness operate the camera-authorized app without macOS Accessibility
        privileges; motion and permanent OTP commands require explicit JSON
        acknowledgements in every request.
        """
        path = self.local_control_file
        if path is None or self.close_started:
            return
        if path.exists():
            request_id = "unknown"
            try:
                request = json.loads(path.read_text(encoding="utf-8"))
                path.unlink()
                if not isinstance(request, dict):
                    raise ValueError("Control request must be a JSON object")
                request_id = str(request.get("request_id", "unknown"))
                command = str(request.get("command", ""))
                if request_id in self.processed_local_request_ids:
                    raise ValueError(
                        f"duplicate local control request_id rejected: {request_id}"
                    )
                motion_commands = {
                    "calibrate",
                    "run_sheet1",
                    "run_sheet2",
                    "motion_sheet1",
                    "motion_sheet2",
                    "motion_all",
                    "flash_sheet1",
                    "flash_sheet2",
                    "flash_all",
                    "restore_sheet2_frame",
                    "recover_relative_xy",
                    "preview_sheet1_start",
                    "preview_sheet2_start",
                    "return_aruco",
                    "reflash_pcb",
                }
                if command in motion_commands and request.get("acknowledge_motion") is not True:
                    raise ValueError("acknowledge_motion=true is required")
                if command in {
                    "run_sheet1",
                    "run_sheet2",
                    "flash_sheet1",
                    "flash_sheet2",
                    "flash_all",
                    "reflash_pcb",
                } and request.get(
                    "acknowledge_permanent_otp"
                ) is not True:
                    raise ValueError("acknowledge_permanent_otp=true is required")
                if command == "restore_sheet2_frame" and request.get(
                    "acknowledge_stationary_restart"
                ) is not True:
                    raise ValueError("acknowledge_stationary_restart=true is required")
                if (
                    command
                    in {
                        "run_sheet2",
                        "motion_sheet2",
                        "motion_all",
                        "flash_sheet2",
                        "flash_all",
                    }
                    and not self._sheet2_frame_ready()
                    and request.get("acknowledge_stationary_restart") is not True
                ):
                    raise ValueError(
                        "acknowledge_stationary_restart=true is required when restoring the saved XY frame"
                    )
                if command in {
                    "calibrate",
                    "run_sheet1",
                    "run_sheet2",
                    "motion_sheet1",
                    "motion_sheet2",
                    "motion_all",
                    "flash_sheet1",
                    "flash_sheet2",
                    "flash_all",
                    "restore_sheet2_frame",
                    "preview_sheet2_start",
                    "reflash_pcb",
                } and self.busy:
                    raise RuntimeError("The app is busy")
                # Record the one-shot identifier immediately before dispatch.
                # The command file can otherwise be observed twice if a writer
                # replaces it while the polling loop unlinks the first inode.
                self.processed_local_request_ids.add(request_id)
                if command == "calibrate":
                    self._center_qr1()
                elif command == "run_sheet1":
                    self._flash_automatic_sheets((1,), motion_and_otp_confirmed=True)
                elif command == "run_sheet2":
                    self._flash_automatic_sheets(
                        (2,),
                        motion_and_otp_confirmed=True,
                        stationary_restart_confirmed=(
                            request.get("acknowledge_stationary_restart") is True
                        ),
                    )
                elif command == "reflash_pcb":
                    try:
                        pcb_number = int(request.get("pcb_number"))
                    except (TypeError, ValueError) as exc:
                        raise ValueError("reflash_pcb requires pcb_number 1–40") from exc
                    if not 1 <= pcb_number <= 40:
                        raise ValueError("reflash_pcb requires pcb_number 1–40")
                    self.reflash_pcb_var.set(
                        self._reflash_choice_label(
                            pcb_number,
                            self.pcb_result_statuses.get(pcb_number, "unattempted"),
                        )
                    )
                    self._reflash_selected_pcb(
                        pcb_number=pcb_number,
                        motion_and_otp_confirmed=True,
                    )
                elif command == "motion_sheet1":
                    self._run_motion_only_sheets((1,), motion_confirmed=True)
                elif command == "motion_sheet2":
                    self._run_motion_only_sheets(
                        (2,),
                        motion_confirmed=True,
                        stationary_restart_confirmed=(
                            request.get("acknowledge_stationary_restart") is True
                        ),
                    )
                elif command == "motion_all":
                    self._run_motion_only_sheets(
                        (1, 2),
                        motion_confirmed=True,
                        stationary_restart_confirmed=(
                            request.get("acknowledge_stationary_restart") is True
                        ),
                    )
                elif command == "flash_sheet1":
                    self._flash_automatic_sheets((1,), motion_and_otp_confirmed=True)
                elif command == "flash_sheet2":
                    self._flash_automatic_sheets(
                        (2,),
                        motion_and_otp_confirmed=True,
                        stationary_restart_confirmed=(
                            request.get("acknowledge_stationary_restart") is True
                        ),
                    )
                elif command == "flash_all":
                    self._flash_all_sheets(
                        motion_and_otp_confirmed=True,
                        stationary_restart_confirmed=(
                            request.get("acknowledge_stationary_restart") is True
                        ),
                    )
                elif command == "restore_sheet2_frame":
                    self._restore_sheet2_frame_from_clean_close(
                        stationary_restart_confirmed=True
                    )
                elif command == "recover_relative_xy":
                    x_mm = float(request["x_mm"])
                    y_mm = float(request["y_mm"])
                    if not np.isfinite([x_mm, y_mm]).all():
                        raise ValueError("Recovery XY must be finite")
                    if float(np.hypot(x_mm, y_mm)) > 200.0:
                        raise ValueError("Recovery XY exceeds the 200 mm safety cap")
                    self._development_recover_relative_xy(x_mm, y_mm)
                elif command == "preview_sheet1_start":
                    self._development_preview_sheet1_start()
                elif command == "preview_sheet2_start":
                    self._preview_sheet2_start()
                elif command == "return_aruco":
                    self._development_return_aruco()
                elif command == "diagnose_sensor":
                    self._development_diagnose_sensor()
                elif command == "pause":
                    self._hold()
                elif command == "resume":
                    self._resume()
                elif command == "cancel":
                    self._cancel()
                else:
                    raise ValueError(f"Unsupported local control command: {command!r}")
                response = {"request_id": request_id, "status": "accepted", "command": command}
                self._queue_log(f"LOCAL CONTROL accepted {command} ({request_id})")
            except Exception as exc:
                response = {"request_id": request_id, "status": "error", "error": str(exc)}
                self._queue_log(f"LOCAL CONTROL rejected {request_id}: {exc}")
            response_path = path.with_name(path.name + ".response.json")
            temporary = response_path.with_name(response_path.name + ".tmp")
            temporary.write_text(json.dumps(response, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, response_path)
        self.after(250, self._poll_local_control)

    def _development_recover_relative_xy(self, x_mm: float, y_mm: float) -> None:
        """Opt-in development recovery after a clean process restart.

        The vector must be supplied from a live, previously observed GRBL
        pose.  Z is re-homed and moved to the commissioned vision plane before
        any XY motion; normal app launches expose no command-file interface.
        """

        def operation() -> tuple[float, float, float]:
            self.cnc.clear_cancel()
            self.cnc.home_z()
            homed = self.cnc.query_status()
            mpos = homed.get("MPos")
            wpos = homed.get("WPos")
            if not isinstance(mpos, tuple) or len(mpos) < 3:
                raise RuntimeError("GRBL did not report MPos after recovery Z homing")
            if isinstance(wpos, tuple) and len(wpos) >= 3:
                self.z_work_offset_mpos_mm = float(mpos[2]) - float(wpos[2])
            else:
                self.z_work_offset_mpos_mm = float(mpos[2]) + 1.0
            self.z_homed_session = True
            self.cnc.move_z(self.VISION_Z_MM, self.config.motion.z_feed_mm_min)
            self.cnc.move_relative_xy(x_mm, y_mm, self.config.motion.xy_feed_mm_min)
            return self._query_idle_mpos()

        self._run_task(
            f"Guarded recovery move X{x_mm:+.3f} Y{y_mm:+.3f}",
            operation,
        )

    def _development_preview_sheet1_start(self) -> None:
        """Move to PCB 1's nominal sensor coordinate without CV or contact."""
        origin = self.qr1_head_center_xy
        if not self.xy_session_active or origin is None:
            raise RuntimeError("Calibrate ArUco ID 2 before previewing the Sheet 1 start")
        start_offset = self._sheet_start_offset_from_aruco(1)

        def operation() -> tuple[float, float, float]:
            self.cnc.clear_cancel()
            self._ensure_vision_z()
            live = self._query_idle_mpos()
            target = np.asarray(origin, dtype=float) + np.asarray(start_offset, dtype=float)
            delta = target - np.asarray(live[:2], dtype=float)
            if float(np.linalg.norm(delta)) > 220.0:
                raise RuntimeError("Sheet 1 preview move exceeds the 220 mm safety cap")
            self.cnc.move_relative_xy(
                float(delta[0]), float(delta[1]), self.config.motion.xy_feed_mm_min
            )
            return self._query_idle_mpos()

        self._run_task("Previewing Sheet 1 nominal PCB 1 sensor", operation)

    def _development_return_aruco(self) -> None:
        """Return to the calibrated ArUco center without using vision."""
        origin = self.qr1_head_center_xy
        if not self.xy_session_active or origin is None:
            raise RuntimeError("No active ArUco origin is available")

        def operation() -> tuple[float, float, float]:
            self.cnc.clear_cancel()
            self._ensure_vision_z()
            live = self._query_idle_mpos()
            delta = np.asarray(origin, dtype=float) - np.asarray(live[:2], dtype=float)
            if float(np.linalg.norm(delta)) > 220.0:
                raise RuntimeError("Return-to-ArUco move exceeds the 220 mm safety cap")
            self.cnc.move_relative_xy(
                float(delta[0]), float(delta[1]), self.config.motion.xy_feed_mm_min
            )
            return self._query_idle_mpos()

        self._run_task("Returning to calibrated ArUco origin", operation)

    def _development_diagnose_sensor(self) -> None:
        """Capture a read-only raw-frame diagnostic at the current pose."""

        def rectangle_payload(rectangle: object | None) -> dict[str, object] | None:
            if rectangle is None:
                return None
            return {
                "center_px": [
                    float(rectangle.center_px[0]), float(rectangle.center_px[1])
                ],
                "bbox_xywh": [int(value) for value in rectangle.bbox_xywh],
                "source": str(rectangle.detection_source),
                "score": float(rectangle.appearance_score),
                "fill_ratio": float(rectangle.fill_ratio),
            }

        def operation() -> dict[str, object]:
            frames: list[dict[str, object]] = []
            saved_images: list[str] = []
            for index in range(60):
                frame = self.camera.read()
                reference = np.asarray(
                    self._pcb_reference_px((frame.shape[1], frame.shape[0])), dtype=float
                )
                candidates = detect_white_rectangle_candidates(frame)
                verified = prefer_standalone_sensor_candidates(candidates)
                nearest = nearest_standalone_sensor(verified, reference)
                recovered = detect_exposure_tolerant_sensor_near(frame, reference)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rx, ry = (int(round(reference[0])), int(round(reference[1])))
                local = gray[
                    max(0, ry - 75):min(gray.shape[0], ry + 76),
                    max(0, rx - 75):min(gray.shape[1], rx + 76),
                ]
                frames.append(
                    {
                        "index": index,
                        "reference_px": [float(reference[0]), float(reference[1])],
                        "gray_local_min": int(np.min(local)),
                        "gray_local_median": float(np.median(local)),
                        "gray_local_max": int(np.max(local)),
                        "candidates": [rectangle_payload(value) for value in candidates],
                        "nearest": rectangle_payload(nearest),
                        "near_recovery": rectangle_payload(recovered),
                    }
                )
                if index in {0, 5, 10, 20, 30, 40, 50, 59}:
                    image_path = Path(f"/tmp/cnc_sensor_diag_{index:02d}.png")
                    cv2.imwrite(str(image_path), frame)
                    saved_images.append(str(image_path))
            payload = {
                "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "frame_count": len(frames),
                "saved_images": saved_images,
                "frames": frames,
            }
            output_path = Path("/tmp/cnc_sensor_diagnostic.json")
            temporary = output_path.with_name(output_path.name + ".tmp")
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, output_path)
            return {
                "frames": len(frames),
                "near_recovery_locks": sum(
                    1 for item in frames if item["near_recovery"] is not None
                ),
                "output": str(output_path),
            }

        self._run_task("Capturing read-only sensor diagnostic", operation)

    def _wait_for_automatic_resume(self, pcb_number: int, phase: str) -> None:
        if not self.automatic_pause_requested.is_set():
            return
        # Pause becomes operator-interactive only after the production worker
        # itself has reached this boundary and verified that Z is clear. Merely
        # observing GRBL Idle is insufficient: Idle can also mean probes are
        # still pressed on a PCB while the programmer is running.
        self.cnc.clear_cancel()
        status = self.cnc.query_status()
        if str(status.get("state", "")).startswith("Hold"):
            self.cnc.resume()
        self._ensure_vision_z()
        paused_mpos = self._checkpoint_live_machine_position("pause")
        self.ui_queue.put(("pause_safe_boundary", (phase, paused_mpos)))
        sheet_number = 1 if pcb_number <= 20 else 2
        local_number = pcb_number if sheet_number == 1 else pcb_number - 20
        self._queue_log(f"PCB {pcb_number}/40 PAUSED at safe boundary: {phase}")
        self.ui_queue.put(
            (
                "automatic_run_progress",
                (sheet_number, local_number, 20, pcb_number, f"paused — {phase}"),
            )
        )
        with self.automatic_pause_condition:
            while self.automatic_pause_requested.is_set():
                if self.automatic_cancel_requested.is_set() or self.closing_event.is_set():
                    raise FactoryRunPaused("Production run interrupted while paused")
                self.automatic_pause_condition.wait(timeout=0.2)

    def _retract_factory_contact(self, pcb_number: int) -> tuple[float, float, float]:
        """Retract vertically at unchanged XY and return a verified Vision-Z MPos."""
        self.cnc.clear_cancel()
        status = self.cnc.query_status()
        state = str(status.get("state", ""))
        if state.startswith("Hold"):
            self.cnc.resume()
        self.cnc.move_z(self.VISION_Z_MM, self.Z_RETRACT_FEED_MM_MIN)
        retracted = self._query_idle_mpos()
        self._queue_log(
            f"PCB {pcb_number}/40 RETRACTED at same XY to Vision Z; "
            f"MPos X{retracted[0]:+.3f} Y{retracted[1]:+.3f} Z{retracted[2]:+.3f}"
        )
        return retracted

    def _park_after_completed_flash_all(self, sheet_number: int) -> None:
        """Raise above Vision Z after PCB 40 so both sheets can be replaced."""
        state = self.factory_run_state
        run_plan = state.get("run_plan", []) if isinstance(state, dict) else []
        if sheet_number != 2 or run_plan != [1, 2]:
            return
        if not self.VISION_Z_MM < self.BATCH_END_Z_MM <= 0.0:
            raise RuntimeError(
                f"Batch-end Z {self.BATCH_END_Z_MM:+.3f} must be above Vision Z "
                f"{self.VISION_Z_MM:+.3f} and no higher than the homed Z zero."
            )
        try:
            self.cnc.move_z(self.BATCH_END_Z_MM, self.Z_RETRACT_FEED_MM_MIN)
            parked = self._query_idle_mpos()
            with self.factory_state_lock:
                if self.factory_run_state is not None:
                    self.factory_run_state["current_machine_mpos_mm"] = [
                        float(parked[0]), float(parked[1]), float(parked[2])
                    ]
                    self.factory_journal.save(self.factory_run_state)
            self._save_flash_sequence_map(
                parked, checkpoint_reason="factory_batch_complete_park"
            )
            self._queue_log(
                f"FACTORY BATCH PARKED after PCB 40 at Z {self.BATCH_END_Z_MM:+.3f} mm"
            )
        except Exception as exc:
            # PCB 40 has already been safely retracted and journaled at Vision
            # Z. An optional higher park failure must not turn a completed
            # batch into an unfinished production run.
            self._queue_log(
                f"FACTORY BATCH PARK WARNING: remained at safe Vision Z because "
                f"the higher park move failed: {exc}"
            )

    @classmethod
    def _pcb_sheet_and_route_index(cls, pcb_number: int) -> tuple[int, int]:
        if not 1 <= pcb_number <= 40:
            raise ValueError(f"PCB number must be 1–40, got {pcb_number}")
        return (1 if pcb_number <= 20 else 2), (pcb_number - 1) % 20

    def _resolve_reflash_target(self, pcb_number: int) -> dict[str, object]:
        """Return a saved pogo XY rebased into the active ArUco coordinate frame."""
        sheet_number, route_index = self._pcb_sheet_and_route_index(pcb_number)
        current_origin = self.qr1_head_center_xy
        if current_origin is None or not self.xy_session_active:
            raise RuntimeError("Calibration or exact saved-frame restoration is required first")
        sequence = self._load_saved_flash_sequence(sheet_number)
        if sequence is None:
            raise RuntimeError(f"Sheet {sheet_number} has no valid saved 20-position map")
        old_origin_raw = sequence.get("aruco_origin_mpos_xy_mm")
        if not isinstance(old_origin_raw, list) or len(old_origin_raw) < 2:
            raise RuntimeError(f"Sheet {sheet_number} map has no ArUco origin")
        slots = sequence.get("slots")
        if not isinstance(slots, list) or len(slots) != 20:
            raise RuntimeError(f"Sheet {sheet_number} map has no complete slot list")
        slot = slots[route_index]
        if not isinstance(slot, dict):
            raise RuntimeError(f"PCB {pcb_number} has no saved slot record")
        saved_global = slot.get("global_pcb_number")
        if saved_global is not None and int(saved_global) != pcb_number:
            raise RuntimeError(
                f"PCB {pcb_number} map mismatch: slot identifies PCB {saved_global}"
            )
        saved_target = slot.get("actual_visit_mpos_mm")
        target_source = "actual visit"
        if not isinstance(saved_target, list) or len(saved_target) < 2:
            saved_target = slot.get("pogo_mpos_xy_mm")
            target_source = "commanded pogo"
        if not isinstance(saved_target, list) or len(saved_target) < 2:
            raise RuntimeError(f"PCB {pcb_number} has no saved pogo coordinate")
        old_origin = (float(old_origin_raw[0]), float(old_origin_raw[1]))
        target_xy = rebase_xy(
            (float(saved_target[0]), float(saved_target[1])),
            old_origin,
            current_origin,
        )
        if not np.isfinite(np.asarray(target_xy, dtype=float)).all():
            raise RuntimeError(f"PCB {pcb_number} saved pogo coordinate is invalid")
        return {
            "pcb_number": pcb_number,
            "sheet_number": sheet_number,
            "route_index": route_index,
            "target_xy": target_xy,
            "target_source": target_source,
            "saved_origin": old_origin,
            "current_origin": current_origin,
        }

    def _resolve_reflash_vision_plan(
        self, target: dict[str, object]
    ) -> dict[str, object]:
        """Build a fresh visual registration plan for one selected PCB.

        Reachable rows register directly on their own sensor. For a blind top
        row, register the highest camera-reachable sensor in the same column,
        then apply only the fitted lattice displacement to the selected row.
        Absolute historical pogo coordinates are never used as the flash pose.
        """
        sheet_number = int(target["sheet_number"])
        route_index = int(target["route_index"])
        sequence = self._load_saved_flash_sequence(sheet_number)
        if not isinstance(sequence, dict):
            raise RuntimeError(f"Sheet {sheet_number} has no saved sensor map")
        slots = sequence.get("slots")
        if not isinstance(slots, list) or len(slots) != len(self.flash_sequence_route):
            raise RuntimeError(f"Sheet {sheet_number} has no complete sensor map")

        column, target_row = self.flash_sequence_route[route_index]
        highest_reachable_row = self.SHEET_ROWS - self.CAMERA_UNREACHABLE_TOP_ROWS - 1
        anchor_row = min(target_row, highest_reachable_row)
        anchor_route_index = self.flash_sequence_route.index((column, anchor_row))
        anchor_slot = slots[anchor_route_index]
        if not isinstance(anchor_slot, dict):
            raise RuntimeError("The visual reflash anchor has no saved slot record")

        flash_raw = sequence.get("sensor_to_pogo_xy_mm")
        if not isinstance(flash_raw, list) or len(flash_raw) < 2:
            _start, flash, _right, _up = self._flash_sequence_geometry()
            flash_offset = np.asarray(flash, dtype=float)
        else:
            flash_offset = np.asarray(flash_raw[:2], dtype=float)

        sensor_raw = anchor_slot.get("sensor_mpos_xy_mm")
        if not isinstance(sensor_raw, list) or len(sensor_raw) < 2:
            pogo_raw = anchor_slot.get("pogo_mpos_xy_mm")
            if not isinstance(pogo_raw, list) or len(pogo_raw) < 2:
                raise RuntimeError("The visual reflash anchor has no saved sensor coordinate")
            sensor_raw = list(np.asarray(pogo_raw[:2], dtype=float) - flash_offset)

        old_origin_raw = sequence.get("aruco_origin_mpos_xy_mm")
        current_origin = self.qr1_head_center_xy
        if (
            not isinstance(old_origin_raw, list)
            or len(old_origin_raw) < 2
            or current_origin is None
        ):
            raise RuntimeError("A valid ArUco coordinate frame is required for reflash")
        approach_sensor_xy = rebase_xy(
            (float(sensor_raw[0]), float(sensor_raw[1])),
            (float(old_origin_raw[0]), float(old_origin_raw[1])),
            current_origin,
        )

        up_raw = sequence.get("fitted_up_vector_mm")
        if not isinstance(up_raw, list) or len(up_raw) < 2:
            _start, _flash, _right, up = self._flash_sequence_geometry()
            up_vector = np.asarray(up, dtype=float)
        else:
            up_vector = np.asarray(up_raw[:2], dtype=float)
        anchor_to_target_sensor = (target_row - anchor_row) * up_vector
        if not np.isfinite(
            np.concatenate(
                (
                    np.asarray(approach_sensor_xy, dtype=float),
                    flash_offset,
                    anchor_to_target_sensor,
                )
            )
        ).all():
            raise RuntimeError("The visual reflash plan contains an invalid coordinate")

        return {
            "approach_sensor_xy": approach_sensor_xy,
            "anchor_to_target_sensor_xy": tuple(anchor_to_target_sensor),
            "sensor_to_pogo_xy": tuple(flash_offset),
            "target_row": target_row,
            "anchor_row": anchor_row,
            "column": column,
            "blind_target": target_row != anchor_row,
        }

    def _begin_reflash_round(
        self,
        target: dict[str, object],
        current_mpos: tuple[float, float, float],
    ) -> str:
        pcb_number = int(target["pcb_number"])
        sheet_number = int(target["sheet_number"])
        route_index = int(target["route_index"])
        round_id = uuid.uuid4().hex
        historical = self._load_selected_reflash_batch()
        if historical is not None:
            sheets = historical.get("sheets", {})
            state = sheets.get(str(sheet_number)) if isinstance(sheets, dict) else None
            results = state.get("results", {}) if isinstance(state, dict) else {}
            record = results.get(str(pcb_number)) if isinstance(results, dict) else None
            if not isinstance(record, dict) or record.get("status") not in {"pass", "failed"}:
                raise RuntimeError(
                    f"PCB {pcb_number} has no completed result in the selected previous batch"
                )
            round_record = {
                "round_id": round_id,
                "pcb_number": pcb_number,
                "sheet_number": sheet_number,
                "route_index": route_index,
                "original_status": str(record["status"]),
                "status": "running",
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "target_mpos_xy_mm": list(target["target_xy"]),
                "target_source": target["target_source"],
                "start_mpos_mm": list(current_mpos),
                "attempts": [],
            }
            historical.setdefault("reflash_rounds", []).append(round_record)
            historical.setdefault("reflash_outcomes", {})[str(pcb_number)] = {
                "status": "active",
                "round_id": round_id,
            }
            self._save_selected_reflash_batch(historical)
            self.active_reflash_record_context = {
                "batch_id": str(historical["batch_id"]),
                "round_id": round_id,
            }
            self._queue_pcb_result_status(pcb_number, "active")
            return round_id

        self.active_reflash_record_context = {"batch_id": None, "round_id": round_id}
        self._activate_factory_sheet(sheet_number)
        with self.factory_state_lock:
            state = self.factory_journal.load()
            if not isinstance(state, dict):
                raise RuntimeError(f"Sheet {sheet_number} factory journal is missing")
            if self._factory_state_has_remaining_payload(state):
                raise RuntimeError(
                    f"Sheet {sheet_number} still has an unfinished production route; resume it first"
                )
            if (
                state.get("status") != "complete"
                or int(state.get("next_route_index", -1)) != 20
                or int(state.get("last_terminal_route_index", -1)) != 19
                or state.get("active") is not None
            ):
                raise RuntimeError(
                    f"Sheet {sheet_number} journal is not a completed 20-position route"
                )
            results = state.get("results")
            if not isinstance(results, dict) or not isinstance(results.get(str(pcb_number)), dict):
                raise RuntimeError(f"PCB {pcb_number} has no completed factory result to redo")
            record = results[str(pcb_number)]
            original_status = str(record.get("status", "failed"))
            started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            round_record = {
                "round_id": round_id,
                "pcb_number": pcb_number,
                "sheet_number": sheet_number,
                "route_index": route_index,
                "original_status": original_status,
                "status": "running",
                "started_at": started_at,
                "target_mpos_xy_mm": list(target["target_xy"]),
                "target_source": target["target_source"],
                "attempt_invocations": [],
            }
            state.setdefault("reflash_rounds", []).append(round_record)
            state["reflash_active"] = {
                "round_id": round_id,
                "pcb_number": pcb_number,
                "phase": "registering_sensor_with_camera",
            }
            # Conservatively remove a previous PASS before the destructive attempt.
            record["status"] = "pending"
            failed = {int(value) for value in state.get("failed_pcbs", [])}
            failed.add(pcb_number)
            state["failed_pcbs"] = sorted(failed)
            state["current_machine_mpos_mm"] = list(current_mpos)
            self.factory_run_state = state
            self.factory_journal.save(state)
        self._queue_pcb_result_status(pcb_number, "active")
        return round_id

    def _start_reflash_attempt(
        self,
        pcb_number: int,
        round_id: str,
        target_attempt: int,
    ) -> int:
        context = self.active_reflash_record_context
        if isinstance(context, dict) and context.get("batch_id") is not None:
            payload = self._load_selected_reflash_batch()
            if payload is None or str(payload.get("batch_id")) != str(context["batch_id"]):
                raise RuntimeError("The selected previous-batch reflash record changed")
            rounds = payload.get("reflash_rounds", [])
            round_record = next(
                item
                for item in rounds
                if isinstance(item, dict) and item.get("round_id") == round_id
            )
            attempts = round_record.setdefault("attempts", [])
            invocation = len(attempts) + 1
            attempts.append(
                {
                    "invocation": invocation,
                    "target_attempt": target_attempt,
                    "status": "running",
                    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
            )
            self._save_selected_reflash_batch(payload)
            return invocation
        with self.factory_state_lock:
            if self.factory_run_state is None:
                raise RuntimeError("Factory journal is not loaded")
            record = self.factory_run_state["results"][str(pcb_number)]
            attempts = record.setdefault("attempts", [])
            invocation = len(attempts) + 1
            attempts.append(
                {
                    "invocation": invocation,
                    "target_attempt": target_attempt,
                    "reflash_round_id": round_id,
                    "status": "running",
                    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
            )
            rounds = self.factory_run_state.get("reflash_rounds", [])
            round_record = next(
                item
                for item in rounds
                if isinstance(item, dict) and item.get("round_id") == round_id
            )
            round_record.setdefault("attempt_invocations", []).append(invocation)
            active = self.factory_run_state.get("reflash_active")
            if isinstance(active, dict):
                active["phase"] = f"programming_attempt_{target_attempt}"
            self.factory_journal.save(self.factory_run_state)
            return invocation

    def _finish_reflash_attempt(
        self,
        pcb_number: int,
        round_id: str,
        invocation: int,
        result: ProgramResult,
    ) -> None:
        context = self.active_reflash_record_context
        if not isinstance(context, dict) or context.get("batch_id") is None:
            self._finish_factory_attempt(pcb_number, invocation, result)
            return
        payload = self._load_selected_reflash_batch()
        if payload is None or str(payload.get("batch_id")) != str(context["batch_id"]):
            raise RuntimeError("The selected previous-batch reflash record changed")
        logs_dir = (
            self.config_path.parent
            / "factory_run_logs"
            / str(context["batch_id"])
            / "reflashes"
        )
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / f"pcb_{pcb_number:02d}_{round_id}_attempt_{invocation:02d}.log"
        temporary = log_path.with_name(log_path.name + ".tmp")
        temporary.write_text(result.output, encoding="utf-8")
        os.replace(temporary, log_path)
        rounds = payload.get("reflash_rounds", [])
        round_record = next(
            item
            for item in rounds
            if isinstance(item, dict) and item.get("round_id") == round_id
        )
        attempt = next(
            item
            for item in round_record.get("attempts", [])
            if int(item.get("invocation", -1)) == invocation
        )
        result_payload = result.to_json()
        result_payload.pop("output", None)
        result_payload["output_log"] = str(log_path)
        result_payload["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        attempt.update(result_payload)
        attempt["status"] = result.classification.value
        self._save_selected_reflash_batch(payload)

    def _finish_reflash_round(
        self,
        pcb_number: int,
        round_id: str,
        *,
        outcome: str,
        terminal_mpos: tuple[float, float, float],
        detail: str | None = None,
    ) -> None:
        passed = outcome == "pass"
        context = self.active_reflash_record_context
        if isinstance(context, dict) and context.get("batch_id") is not None:
            payload = self._load_selected_reflash_batch()
            if payload is None or str(payload.get("batch_id")) != str(context["batch_id"]):
                raise RuntimeError("The selected previous-batch reflash record changed")
            rounds = payload.get("reflash_rounds", [])
            round_record = next(
                item
                for item in rounds
                if isinstance(item, dict) and item.get("round_id") == round_id
            )
            round_record["status"] = outcome
            round_record["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            round_record["terminal_mpos_mm"] = list(terminal_mpos)
            if detail:
                round_record["detail"] = detail
            payload.setdefault("reflash_outcomes", {})[str(pcb_number)] = {
                "status": "pass" if passed else "failed",
                "round_id": round_id,
                "finished_at": round_record["finished_at"],
            }
            historical_failures = {
                int(number)
                for number, record in payload["reflash_outcomes"].items()
                if isinstance(record, dict) and record.get("status") == "failed"
            }
            payload["reflash_failed_pcbs"] = sorted(historical_failures)
            self._save_selected_reflash_batch(payload)
            self._queue_pcb_result_status(pcb_number, "pass" if passed else "failed")
            self.active_reflash_record_context = None
            return
        with self.factory_state_lock:
            if self.factory_run_state is None:
                raise RuntimeError("Factory journal is not loaded")
            state = self.factory_run_state
            record = state["results"][str(pcb_number)]
            record["status"] = "pass" if passed else "failed"
            record["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            record["terminal_mpos_mm"] = list(terminal_mpos)
            record["last_reflash_round_id"] = round_id
            failed = {int(value) for value in state.get("failed_pcbs", [])}
            if passed:
                failed.discard(pcb_number)
            else:
                failed.add(pcb_number)
            state["failed_pcbs"] = sorted(failed)
            rounds = state.get("reflash_rounds", [])
            round_record = next(
                item
                for item in rounds
                if isinstance(item, dict) and item.get("round_id") == round_id
            )
            round_record["status"] = outcome
            round_record["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            round_record["terminal_mpos_mm"] = list(terminal_mpos)
            if detail:
                round_record["detail"] = detail
            state["reflash_active"] = None
            state["current_machine_mpos_mm"] = list(terminal_mpos)
            # Deliberately do not change status/active/next_route_index: the
            # original 20-position route remains complete and resumable state
            # must not be fabricated by a one-off reflash.
            self.factory_journal.save(state)
        self._queue_pcb_result_status(pcb_number, "pass" if passed else "failed")
        self.active_reflash_record_context = None

    def _reflash_selected_pcbs(self) -> None:
        selected = self._selected_reflash_numbers()
        if not selected:
            self._show_error(ValueError("Click one or more PCB cells to select them first"))
            return
        self.reflash_batch_queue = deque(selected)
        self.reflash_batch_results = []
        self._run_next_selected_reflash()

    def _run_next_selected_reflash(self) -> None:
        if not self.reflash_batch_queue:
            passed = sorted(
                int(result["pcb_number"])
                for result in self.reflash_batch_results
                if bool(result.get("passed"))
            )
            failed = sorted(
                int(result["pcb_number"])
                for result in self.reflash_batch_results
                if not bool(result.get("passed"))
            )
            passed_text = "none" if not passed else ", ".join(map(str, passed))
            failed_text = "none" if not failed else ", ".join(map(str, failed))
            self.operation_var.set(
                f"Selected reflashes complete — passed: {passed_text}; failed: {failed_text}"
            )
            self.pcb_vision_var.set(
                f"Selected reflashes complete; passed {len(passed)}, failed {len(failed)}; "
                "head at Vision Z"
            )
            self._queue_log(
                f"SELECTED REFLASH COMPLETE: passed [{passed_text}]; failed [{failed_text}]"
            )
            self._update_button_states()
            return
        pcb_number = self.reflash_batch_queue.popleft()
        self._reflash_selected_pcb(
            pcb_number=pcb_number,
            motion_and_otp_confirmed=True,
            on_complete=self._selected_reflash_finished,
        )

    def _selected_reflash_finished(self, result: dict[str, object]) -> None:
        self.reflash_batch_results.append(result)
        pcb_number = int(result["pcb_number"])
        if bool(result.get("passed")):
            self.selected_reflash_pcbs.discard(pcb_number)
        else:
            self.selected_reflash_pcbs.add(pcb_number)
        self._refresh_pcb_result_grid_widgets()
        self.after_idle(self._run_next_selected_reflash)

    def _reflash_selected_pcb(
        self,
        *,
        pcb_number: int | None = None,
        motion_and_otp_confirmed: bool = False,
        on_complete: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        selected = self._selected_reflash_pcb() if pcb_number is None else pcb_number
        if selected is None:
            self._show_error(ValueError("Select a PCB number from 1–40"))
            return
        if self.busy or self.reflash_in_progress:
            self._show_error(RuntimeError("Another operation is already in progress"))
            return
        if not self.cnc.connected or not self.camera.connected or not self.z_homed_session:
            self._show_error(
                RuntimeError(
                    "Connect CNC and camera, then restore/calibrate the coordinate frame first"
                )
            )
            return
        if self._unfinished_factory_sheets():
            self._show_error(RuntimeError("Resume the unfinished production route before reflashing"))
            return
        flash_record = self.z_level_records.get("flash")
        if not isinstance(flash_record, dict):
            self._show_error(RuntimeError("A commissioned Flash Z level is required"))
            return
        try:
            target = self._resolve_reflash_target(selected)
            vision_plan = self._resolve_reflash_vision_plan(target)
            flash_z = self._automatic_flash_z(float(flash_record["work_z_mm"]))
        except Exception as exc:
            self._show_error(exc)
            return
        self.reflash_in_progress = True
        self.automatic_cancel_requested.clear()
        self._update_button_states()

        def operation() -> dict[str, object]:
            round_id: str | None = None
            finished = False
            last_safe: tuple[float, float, float] | None = None
            try:
                self.cnc.clear_cancel()
                self.factory_programmer.clear_cancel()
                release = self.factory_programmer.preflight()
                self._ensure_vision_z()
                before_move = self._query_idle_mpos()
                approach_xy = vision_plan["approach_sensor_xy"]
                assert isinstance(approach_xy, tuple)
                round_target = dict(target)
                round_target["target_xy"] = approach_xy
                round_target["target_source"] = "saved sensor approach; fresh CV final pose"
                round_id = self._begin_reflash_round(round_target, before_move)
                delta_x = float(approach_xy[0]) - before_move[0]
                delta_y = float(approach_xy[1]) - before_move[1]
                distance = float(np.hypot(delta_x, delta_y))
                if distance > 220.0:
                    raise RuntimeError(
                        f"PCB {selected} sensor approach is too large ({distance:.1f} mm)"
                    )
                self._queue_log(
                    f"REFLASH PCB {selected}/40: approaching saved sensor estimate at Vision Z "
                    f"X{approach_xy[0]:+.3f} Y{approach_xy[1]:+.3f}"
                )
                self.cnc.move_relative_xy(
                    delta_x, delta_y, self.config.motion.xy_feed_mm_min
                )
                self._query_idle_mpos()
                anchor_row = int(vision_plan["anchor_row"])
                target_row = int(vision_plan["target_row"])
                if bool(vision_plan["blind_target"]):
                    self._queue_log(
                        f"REFLASH PCB {selected}/40: row {target_row + 1} is camera-blind; "
                        f"centering nearest reachable same-column sensor at row {anchor_row + 1}"
                    )
                else:
                    self._queue_log(
                        f"REFLASH PCB {selected}/40: centering its sensor before contact"
                    )
                center_result = self._center_pcb_target_operation(
                    maximum_total_mm=10.0,
                    positive_y_limit_mm=10.0,
                    allow_isolated_anywhere=True,
                    high_precision=True,
                    maximum_step_mm=5.0,
                )
                centered_sensor = self._query_idle_mpos()
                lattice_delta = vision_plan["anchor_to_target_sensor_xy"]
                flash_offset = vision_plan["sensor_to_pogo_xy"]
                assert isinstance(lattice_delta, tuple)
                assert isinstance(flash_offset, tuple)
                final_delta_x = float(lattice_delta[0]) + float(flash_offset[0])
                final_delta_y = float(lattice_delta[1]) + float(flash_offset[1])
                self._queue_log(
                    f"REFLASH PCB {selected}/40: sensor locked with "
                    f"{center_result['locked_frames']} frames; moving from fresh registration "
                    f"to pogo X{final_delta_x:+.3f} Y{final_delta_y:+.3f}"
                )
                self.cnc.move_relative_xy(
                    final_delta_x,
                    final_delta_y,
                    self.config.motion.xy_feed_mm_min,
                )
                last_safe = self._query_idle_mpos()
                for target_attempt in range(1, self.FACTORY_MAX_TARGET_FAILURES + 1):
                    if self.automatic_cancel_requested.is_set():
                        raise FactoryInfrastructureError("reflash cancelled before contact")
                    self.cnc.move_z(flash_z, self.Z_RETRACT_FEED_MM_MIN)
                    contact = self._query_idle_mpos()
                    invocation = self._start_reflash_attempt(
                        selected, round_id, target_attempt
                    )
                    self._queue_log(
                        f"REFLASH PCB {selected}/40: programming attempt {target_attempt}/2"
                    )
                    self.programmer_active = True
                    try:
                        result = self.factory_programmer.program(selected, target_attempt)
                    finally:
                        self.programmer_active = False
                    self._finish_reflash_attempt(
                        selected, round_id, invocation, result
                    )
                    last_safe = self._retract_factory_contact(selected)
                    if result.passed:
                        self._finish_reflash_round(
                            selected,
                            round_id,
                            outcome="pass",
                            terminal_mpos=last_safe,
                            detail=result.final_line,
                        )
                        finished = True
                        return {
                            "pcb_number": selected,
                            "passed": True,
                            "attempts": target_attempt,
                            "terminal_mpos": last_safe,
                            "release": release.to_json(),
                        }
                    if result.classification is ProgramClassification.TARGET_FAILURE:
                        if target_attempt < self.FACTORY_MAX_TARGET_FAILURES:
                            self.factory_programmer.preflight()
                            continue
                        self._finish_reflash_round(
                            selected,
                            round_id,
                            outcome="failed",
                            terminal_mpos=last_safe,
                            detail=result.final_line or result.reason,
                        )
                        finished = True
                        return {
                            "pcb_number": selected,
                            "passed": False,
                            "attempts": target_attempt,
                            "terminal_mpos": last_safe,
                            "release": release.to_json(),
                        }
                    raise FactoryInfrastructureError(
                        f"PCB {selected} reflash {result.classification.value}: "
                        f"{result.final_line or result.reason}"
                    )
                raise RuntimeError(f"PCB {selected} reflash retry loop ended unexpectedly")
            except Exception as exc:
                if self.cnc.connected:
                    try:
                        self.cnc.clear_cancel()
                        status = self.cnc.query_status()
                        if str(status.get("state", "")).startswith("Hold"):
                            self.cnc.resume()
                        self.cnc.move_z(self.VISION_Z_MM, self.Z_RETRACT_FEED_MM_MIN)
                        last_safe = self._query_idle_mpos()
                    except Exception as retract_error:
                        self._queue_log(f"REFLASH SAFE RETRACT FAILED: {retract_error}")
                if round_id is not None and not finished and last_safe is not None:
                    self._finish_reflash_round(
                        selected,
                        round_id,
                        outcome="interrupted",
                        terminal_mpos=last_safe,
                        detail=str(exc),
                    )
                raise

        def done(result: dict[str, object]) -> None:
            self.reflash_in_progress = False
            self._refresh_pcb_results_from_journals()
            passed = bool(result.get("passed"))
            attempts = int(result.get("attempts", 0))
            outcome = "PASSED" if passed else "FAILED"
            self.operation_var.set(
                f"PCB {selected} reflash {outcome} after {attempts} attempt(s)"
            )
            self.pcb_vision_var.set(
                f"PCB {selected}/40 reflash {outcome}; head retracted to Vision Z"
            )
            self._queue_log(
                f"REFLASH PCB {selected}/40 {outcome}; {attempts} attempt(s); Vision Z safe"
            )
            self._update_button_states()
            if on_complete is not None:
                self.after_idle(lambda: on_complete(result))

        self._run_task(f"Reflashing PCB {selected}/40", operation, done)

    def _program_pcb_with_retry(
        self,
        sheet_number: int,
        route_index: int,
        flash_z: float,
    ) -> dict[str, object]:
        """Program one contacted target, retrying only after a same-XY Z cycle."""
        pcb_number = self._global_pcb_number(sheet_number, route_index)
        target_failures = self._factory_target_failures(pcb_number)
        contact_active = False
        contact_mpos: tuple[float, float, float] | None = None
        if target_failures >= self.FACTORY_MAX_TARGET_FAILURES:
            # Both failures were journaled but the app stopped before the
            # terminal route write. Z recovery is already at Vision height;
            # finalize deterministically without an unintended third attempt.
            current = self._query_idle_mpos()
            return {
                "passed": False,
                "contact_active": False,
                "contact_mpos": current,
                "terminal_mpos": current,
                "pause_after": False,
                "result": None,
            }
        while target_failures < self.FACTORY_MAX_TARGET_FAILURES:
            if self.automatic_cancel_requested.is_set():
                raise FactoryRunPaused(f"PCB {pcb_number} interrupted before programming")
            self._wait_for_automatic_resume(pcb_number, "before contact")
            at_vision = self._query_idle_mpos()
            self._checkpoint_factory_active(
                sheet_number, route_index, "descending_to_flash_z", at_vision
            )
            self.ui_queue.put(
                (
                    "automatic_run_progress",
                    (sheet_number, route_index + 1, 20, pcb_number, "descending to Flash Z"),
                )
            )
            self.cnc.move_z(flash_z, self.Z_RETRACT_FEED_MM_MIN)
            contact_active = True
            contact_mpos = self._query_idle_mpos()

            # A pause arriving between descent and the programmer is honored at
            # safe Z; no write begins while the operator expects a pause.
            if self.automatic_pause_requested.is_set():
                retracted = self._retract_factory_contact(pcb_number)
                contact_active = False
                self._checkpoint_factory_active(
                    sheet_number, route_index, "paused_before_programming", retracted
                )
                self._wait_for_automatic_resume(pcb_number, "before programming")
                continue

            target_attempt = target_failures + 1
            invocation = self._start_factory_attempt(pcb_number, target_attempt)
            self.ui_queue.put(
                (
                    "automatic_run_progress",
                    (
                        sheet_number,
                        route_index + 1,
                        20,
                        pcb_number,
                        f"programming and verifying — attempt {target_attempt}/2",
                    ),
                )
            )
            self.programmer_active = True
            try:
                result = self.factory_programmer.program(pcb_number, target_attempt)
            finally:
                self.programmer_active = False
            self._finish_factory_attempt(pcb_number, invocation, result)

            if result.passed:
                pause_after = self.automatic_pause_requested.is_set()
                if route_index == len(self.flash_sequence_route) - 1 or pause_after:
                    terminal_mpos = self._retract_factory_contact(pcb_number)
                    contact_active = False
                else:
                    terminal_mpos = contact_mpos
                return {
                    "passed": True,
                    "contact_active": contact_active,
                    "contact_mpos": contact_mpos,
                    "terminal_mpos": terminal_mpos,
                    "pause_after": pause_after,
                    "result": result,
                }

            # Whether the failure is target-specific or systemic, clear pogo
            # pressure before inspecting/retrying it.
            if contact_active and self.cnc.connected:
                terminal_mpos = self._retract_factory_contact(pcb_number)
                contact_active = False
            else:
                terminal_mpos = self._query_idle_mpos()

            if result.classification is ProgramClassification.TARGET_FAILURE:
                target_failures += 1
                if target_failures >= self.FACTORY_MAX_TARGET_FAILURES:
                    return {
                        "passed": False,
                        "contact_active": False,
                        "contact_mpos": contact_mpos,
                        "terminal_mpos": terminal_mpos,
                        "pause_after": self.automatic_pause_requested.is_set(),
                        "result": result,
                    }
                self._checkpoint_factory_active(
                    sheet_number, route_index, "retry_retracted_same_xy", terminal_mpos
                )
                try:
                    # A repository/probe check distinguishes a bad target/contact
                    # from a disappeared J-Link before consuming attempt two.
                    self.factory_programmer.preflight()
                except FactoryInfrastructureError as exc:
                    if self.automatic_cancel_requested.is_set():
                        raise FactoryRunPaused(
                            f"PCB {pcb_number} retry interrupted before attempt two"
                        ) from exc
                    message = f"PCB {pcb_number} retry paused: {exc}"
                    self._pause_factory_run("paused_infrastructure", message, terminal_mpos)
                    raise FactoryRunPaused(message, result) from exc
                self._wait_for_automatic_resume(pcb_number, "between attempts")
                continue

            status = (
                "interrupted"
                if result.classification is ProgramClassification.INTERRUPTED
                else "paused_infrastructure"
            )
            message = (
                f"PCB {pcb_number} programming {result.classification.value}: "
                f"{result.final_line or result.reason}"
            )
            self._pause_factory_run(status, message, terminal_mpos)
            raise FactoryRunPaused(message, result)

        raise RuntimeError(f"PCB {pcb_number} retry loop ended unexpectedly")

    def _run_one_automatic_sheet(
        self,
        sheet_number: int,
        aruco_origin: tuple[float, float],
        start_offset: tuple[float, float],
        flash_offset: tuple[float, float],
        flash_z: float,
        *,
        resume_from_index: int | None = None,
        program_targets: bool = True,
    ) -> list[dict[str, object]]:
        """Run one 2×10 sheet, optionally continuing after a saved slot."""
        _start, _flash, nominal_right, nominal_up = self._flash_sequence_geometry()
        continuing = resume_from_index is not None
        first_centering: dict[str, object] | None = None
        first_sensor: tuple[float, float, float] | None = None
        first_fallback_reason: str | None = None
        if continuing:
            if not 0 <= resume_from_index <= len(self.flash_sequence_route):
                raise RuntimeError(f"Invalid automatic resume index {resume_from_index}.")
            if self.flash_sequence_sheet != sheet_number:
                raise RuntimeError("Saved sequence sheet does not match the requested resume sheet.")
            observations = dict(self.flash_sequence_observations)
            actual_positions = dict(self.flash_sequence_actual_positions)
            self._ensure_vision_z()
            first_index = resume_from_index
            self._queue_log(
                f"SHEET {sheet_number}: continuing automatically at PCB "
                f"{self._global_pcb_number(sheet_number, first_index)}/40 "
                f"(position {first_index + 1}/20)"
                if first_index < len(self.flash_sequence_route)
                else f"SHEET {sheet_number}: all 20 saved positions are already complete"
            )
        else:
            current = self._query_idle_mpos()
            start_target = np.asarray(aruco_origin) + np.asarray(start_offset)
            historical_start = self._historical_first_sensor_offset(sheet_number)
            trusted_start_anchor = (
                historical_start is not None
                and float(
                    np.linalg.norm(
                        np.asarray(start_offset, dtype=float)
                        - np.asarray(historical_start, dtype=float)
                    )
                )
                <= 0.05
            )
            first_registration_limit_mm = (
                min(9.0, 0.45 * float(np.hypot(*nominal_up)))
                if trusted_start_anchor
                else 30.0
            )
            delta = start_target - np.asarray(current[:2])
            if float(np.linalg.norm(delta)) > 240.0:
                raise RuntimeError(
                    f"Sheet {sheet_number} start move is too large ({float(np.linalg.norm(delta)):.1f} mm)."
                )
            self._queue_log(
                f"SHEET {sheet_number}: moving X{delta[0]:+.3f} Y{delta[1]:+.3f} "
                "to bottom-left sensor estimate"
            )
            self.cnc.move_relative_xy(
                float(delta[0]), float(delta[1]), self.config.motion.xy_feed_mm_min
            )
            nominal_start_mpos = self._query_idle_mpos()
            initial_sheet2_registration = sheet_number == 2

            def rollback_initial_cv_preview() -> tuple[float, float, float]:
                """Return to the commissioned first-sensor estimate after failed CV."""
                live_after_failure = self._query_idle_mpos()
                rollback = np.asarray(nominal_start_mpos[:2], dtype=float) - np.asarray(
                    live_after_failure[:2], dtype=float
                )
                rollback_cap_mm = 32.0
                if float(np.linalg.norm(rollback)) > rollback_cap_mm:
                    raise RuntimeError(
                        "Initial PCB registration rollback exceeded its "
                        f"{rollback_cap_mm:.0f} mm safety cap"
                    )
                if float(np.linalg.norm(rollback)) > 0.01:
                    self.cnc.move_relative_xy(
                        float(rollback[0]),
                        float(rollback[1]),
                        self.config.motion.xy_feed_mm_min,
                    )
                return self._query_idle_mpos()

            try:
                first_centering = self._center_pcb_target_operation(
                    # The ArUco offset is an approximate in-frame approach, not
                    # a sub-pixel sensor prediction. Select the nearest
                    # appearance-verified sensor anywhere in the first frame;
                    # subsequent corrections use the strict 75 px identity
                    # gate. Machine-space caps prevent an adjacent-row chase.
                    maximum_total_mm=first_registration_limit_mm,
                    positive_y_limit_mm=first_registration_limit_mm,
                    maximum_step_mm=first_registration_limit_mm,
                    allow_isolated_near_reference=False,
                    allow_isolated_anywhere=True,
                    high_precision=True,
                )
            except SensorTravelBudgetError as exc:
                restored = rollback_initial_cv_preview()
                if program_targets:
                    self._checkpoint_factory_active(
                        sheet_number,
                        0,
                        "initial_registration_reference_mismatch",
                        restored,
                    )
                    self._save_flash_sequence_map(
                        restored, checkpoint_reason="initial_registration_reference_mismatch"
                    )
                raise PositionReferenceError(
                    f"Saved XY reference failed Sensor 1 validation: {exc} "
                    f"Place ArUco ID {self.ARUCO_MARKER_ID} in frame and Calibrate before "
                    "restarting this sheet."
                ) from exc
            except SensorDetectionError as exc:
                # A missing, glare-obscured, or exposure-unstable first sensor
                # must not abort a production batch. Roll back any partial CV
                # correction and retain the commissioned ArUco-to-sensor pose;
                # the normal programmer retry/result path will determine whether
                # a PCB is physically present at the resulting pogo position.
                first_sensor = rollback_initial_cv_preview()
                first_fallback_reason = str(exc)
                first_centering = {
                    "center_px": None,
                    "error_px": None,
                    "total_move_mm": (0.0, 0.0),
                    "adaptive_scale": 1.0,
                    "locked_frames": 0,
                    "detected_column_index": -1,
                }
                self._queue_log(
                    f"PCB {self._global_pcb_number(sheet_number, 0)}/40 VISION FALLBACK: "
                    f"{exc} Using the commissioned ArUco-derived first-sensor position and "
                    "continuing to the pogo/programming attempt."
                )
            except Exception:
                # A failed registration is a preview, not a new coordinate
                # anchor. Reverse only the bounded CV correction so Resume can
                # safely retry PCB 1 from the commissioned nominal pose.
                restored = rollback_initial_cv_preview()
                if program_targets:
                    self._checkpoint_factory_active(
                        sheet_number, 0, "initial_registration_failed", restored
                    )
                    self._save_flash_sequence_map(
                        restored, checkpoint_reason="initial_registration_preview"
                    )
                raise
            if first_sensor is None:
                first_sensor = self._query_idle_mpos()
            observations = {(0, 0): (first_sensor[0], first_sensor[1])}
            actual_positions = {}
            self.flash_sequence_sheet = sheet_number
            self.flash_sequence_aruco_origin = aruco_origin
            self.flash_sequence_observations = observations
            self.flash_sequence_actual_positions = actual_positions
            # PCB 1 remains explicitly pending in the factory journal until a
            # strict PASS or two target failures have been recorded.
            self.flash_sequence_index = 0
            first_index = 0
        completed: list[dict[str, object]] = []
        previous_contact_active = False
        consecutive_programming_failures = 0

        for index in range(first_index, len(self.flash_sequence_route)):
            column, row = self.flash_sequence_route[index]
            global_pcb_number = self._global_pcb_number(sheet_number, index)
            if program_targets:
                self._checkpoint_factory_active(
                    sheet_number, index, "positioning", self._query_idle_mpos()
                )
            if self.automatic_cancel_requested.is_set() or self.closing_event.is_set():
                if previous_contact_active:
                    self._retract_factory_contact(global_pcb_number)
                    previous_contact_active = False
                raise FactoryRunPaused(
                    f"PCB {global_pcb_number} remains unfinished after cancellation"
                )
            self._wait_for_automatic_resume(global_pcb_number, "before positioning")
            camera_reachable = self._slot_camera_reachable(row)
            use_cv = self._automatic_slot_uses_cv(index, row)
            centered = False
            fallback_reason: str | None = None
            if index == 0 and not continuing:
                if first_sensor is None or first_centering is None:
                    raise RuntimeError(
                        f"Fresh Sheet {sheet_number} sensor registration is unavailable."
                    )
                sensor_xy = (first_sensor[0], first_sensor[1])
                self.cnc.move_relative_xy(
                    flash_offset[0], flash_offset[1], self.config.motion.xy_feed_mm_min
                )
                centered = first_fallback_reason is None
                fallback_reason = first_fallback_reason
                centering = first_centering
            else:
                fit_origin, fit_right, fit_up = estimate_sheet_lattice(
                    observations, nominal_right, nominal_up
                )
                predicted_sensor = fit_origin + column * fit_right + row * fit_up
                predicted_pogo = predicted_sensor + np.asarray(flash_offset)
                live = self._query_idle_mpos()
                target = predicted_sensor if use_cv else predicted_pogo
                move = target - np.asarray(live[:2])
                if float(np.linalg.norm(move)) > 150.0:
                    raise RuntimeError(
                        f"Sheet {sheet_number} transition {index + 1}/20 exceeds 150 mm."
                    )
                try:
                    if not previous_contact_active:
                        # Resume, a retry/failure, or a user pause already left
                        # Z at Vision height; never apply the contact-retract
                        # path twice.
                        self.cnc.move_relative_xy(
                            float(move[0]),
                            float(move[1]),
                            self.config.motion.xy_feed_mm_min,
                        )
                    else:
                        self._move_from_flash_contact_to_xy(
                            float(move[0]), float(move[1]), flash_z
                        )
                except Exception:
                    # A cancel/error can arrive before the queued overlap has
                    # released the probes. Always attempt a vertical recovery.
                    if self.cnc.connected:
                        try:
                            self.cnc.clear_cancel()
                            self.cnc.resume()
                            self.cnc.move_z(self.VISION_Z_MM, self.Z_RETRACT_FEED_MM_MIN)
                        except Exception as retract_error:
                            self._queue_log(f"AUTOMATIC SAFE RETRACT FAILED: {retract_error}")
                    raise
                centering: dict[str, object] | None = None
                if use_cv:
                    try:
                        centering = self._center_pcb_target_operation(
                            maximum_total_mm=12.0,
                            positive_y_limit_mm=12.0,
                            allow_isolated_near_reference=True,
                            high_precision=True,
                        )
                    except (SensorDetectionError, SensorTravelBudgetError) as exc:
                        fallback_reason = str(exc)
                        at_fallback = self._query_idle_mpos()
                        fallback_move = predicted_pogo - np.asarray(at_fallback[:2])
                        if float(np.linalg.norm(fallback_move)) > 80.0:
                            raise RuntimeError("Missing-sensor pogo fallback exceeded 80 mm.")
                        self.cnc.move_relative_xy(
                            float(fallback_move[0]),
                            float(fallback_move[1]),
                            self.config.motion.xy_feed_mm_min,
                        )
                        sensor_xy = (float(predicted_sensor[0]), float(predicted_sensor[1]))
                    else:
                        observed = self._query_idle_mpos()
                        sensor_xy = (observed[0], observed[1])
                        observations[(column, row)] = sensor_xy
                        self.cnc.move_relative_xy(
                            flash_offset[0], flash_offset[1], self.config.motion.xy_feed_mm_min
                        )
                        centered = True
                else:
                    fallback_reason = (
                        "camera-unreachable top row"
                        if not camera_reachable
                        else "scheduled lattice-only position"
                    )
                    sensor_xy = (float(predicted_sensor[0]), float(predicted_sensor[1]))

            pogo_at_vision = self._query_idle_mpos()
            if program_targets:
                self._queue_log(
                    f"PCB {global_pcb_number}/40 (Sheet {sheet_number}, "
                    f"position {index + 1}/20): starting production programming"
                )
                try:
                    programming = self._program_pcb_with_retry(
                        sheet_number, index, flash_z
                    )
                except Exception as exc:
                    if self.cnc.connected:
                        try:
                            self.cnc.clear_cancel()
                            status = self.cnc.query_status()
                            if str(status.get("state", "")).startswith("Hold"):
                                self.cnc.resume()
                            self.cnc.move_z(
                                self.VISION_Z_MM, self.Z_RETRACT_FEED_MM_MIN
                            )
                            safe = self._query_idle_mpos()
                            self._pause_factory_run("interrupted", str(exc), safe)
                        except Exception as retract_error:
                            self._queue_log(
                                f"AUTOMATIC SAFE RETRACT FAILED: {retract_error}"
                            )
                    self._queue_log(
                        f"PCB {global_pcb_number}/40 interrupted; it remains the next factory target"
                    )
                    raise
            else:
                self._queue_log(
                    f"RUN-ONLY PCB {global_pcb_number}/40: descending to Flash Z, "
                    f"dwelling {self.AUTOMATIC_FLASH_DWELL_S:.1f}s; no programmer"
                )
                self.cnc.move_z(flash_z, self.Z_RETRACT_FEED_MM_MIN)
                contact_mpos = self._query_idle_mpos()
                self.cnc.dwell(self.AUTOMATIC_FLASH_DWELL_S)
                pause_after = self.automatic_pause_requested.is_set()
                if index == len(self.flash_sequence_route) - 1 or pause_after:
                    terminal_mpos = self._retract_factory_contact(global_pcb_number)
                    contact_active = False
                else:
                    terminal_mpos = contact_mpos
                    contact_active = True
                programming = {
                    "passed": True,
                    "contact_active": contact_active,
                    "contact_mpos": contact_mpos,
                    "terminal_mpos": terminal_mpos,
                    "pause_after": pause_after,
                    "result": None,
                }

            contact_mpos = programming["contact_mpos"]
            terminal_mpos = programming["terminal_mpos"]
            assert isinstance(contact_mpos, tuple)
            assert isinstance(terminal_mpos, tuple)
            passed = bool(programming["passed"])
            previous_contact_active = bool(programming["contact_active"])
            actual_positions[(column, row)] = contact_mpos
            self.flash_sequence_observations = dict(observations)
            self.flash_sequence_actual_positions = dict(actual_positions)
            self.flash_sequence_index = index
            if program_targets:
                # Save the route/model first. If power disappears between the two
                # atomic files, the factory journal still calls this PCB active and
                # safely repeats an idempotent program rather than skipping it.
                self._save_flash_sequence_map(
                    terminal_mpos, checkpoint_reason="factory_pcb_terminal"
                )
                self._finish_factory_pcb(
                    sheet_number, index, passed=passed, mpos=terminal_mpos
                )
            if centered:
                source = "CV centered"
            elif fallback_reason == "scheduled lattice-only position":
                source = "scheduled lattice prediction"
            else:
                source = f"grid fallback ({fallback_reason or 'sensor unavailable'})"
            completed.append(
                {
                    "sheet": sheet_number,
                    "sequence_number": index + 1,
                    "global_pcb_number": global_pcb_number,
                    "column": column + 1,
                    "row_from_bottom": row + 1,
                    "sensor_xy": sensor_xy,
                    "pogo_mpos_at_vision": pogo_at_vision,
                    "contact_mpos": contact_mpos,
                    "source": source,
                    "programming_passed": passed,
                }
            )
            outcome = (
                ("PASS" if passed else "FAILED AFTER TWO ATTEMPTS")
                if program_targets
                else "RUN-ONLY CONTACT COMPLETE"
            )
            self._queue_log(
                f"PCB {global_pcb_number}/40 {outcome} (Sheet {sheet_number}, "
                f"position {index + 1}/20) — {source}"
            )
            self.ui_queue.put(
                (
                    "automatic_run_progress",
                    (
                        sheet_number,
                        index + 1,
                        20,
                        global_pcb_number,
                        f"{outcome.lower()} — {source}",
                    ),
                )
            )
            if program_targets:
                consecutive_programming_failures = (
                    0 if passed else consecutive_programming_failures + 1
                )
                if (
                    consecutive_programming_failures
                    >= self.FACTORY_CONSECUTIVE_FAILURE_PAUSE
                    and index + 1 < len(self.flash_sequence_route)
                ):
                    message = (
                        f"{consecutive_programming_failures} consecutive PCBs failed to "
                        "respond; production paused before further XY motion. Inspect the "
                        "pogo alignment or recalibrate, then Resume to override this guard."
                    )
                    self._pause_factory_run(
                        "paused_contact_guard", message, terminal_mpos
                    )
                    self._queue_log(
                        f"FACTORY CONTACT GUARD: stopped after PCB "
                        f"{global_pcb_number}/40; {message}"
                    )
                    raise FactoryRunPaused(message)
            if bool(programming.get("pause_after")):
                if program_targets:
                    self._pause_factory_run(
                        "paused_by_user", "Paused after safe retract", terminal_mpos
                    )
                self._wait_for_automatic_resume(global_pcb_number, "after programming")
                if program_targets:
                    with self.factory_state_lock:
                        if self.factory_run_state is not None:
                            self.factory_run_state["status"] = "running"
                            self.factory_run_state.pop("pause_reason", None)
                            self.factory_journal.save(self.factory_run_state)
        return completed

    def _move_from_flash_contact_to_xy(
        self,
        x_mm: float,
        y_mm: float,
        flash_z: float,
    ) -> None:
        """Release vertically, then overlap the rest of retract with XY.

        The initial 1.5 mm is Z-only so the pogo tips cannot scrape the sheet.
        XY then begins while Z finishes rising to the vision plane. The last
        path block completes the remaining XY at the commissioned traverse
        feed. All blocks are preloaded into GRBL's planner.
        """
        total_lift = self.VISION_Z_MM - flash_z
        if total_lift <= 0:
            raise RuntimeError(
                f"Vision Z {self.VISION_Z_MM:+.3f} must be above Flash Z {flash_z:+.3f}."
            )
        distance = float(np.hypot(x_mm, y_mm))
        z_feed = self.Z_RETRACT_FEED_MM_MIN
        xy_feed = self.config.motion.xy_feed_mm_min
        initial_lift = min(self.Z_INITIAL_RELEASE_MM, total_lift)
        remaining_lift = total_lift - initial_lift
        # Queue the Z-only lead and diagonal segment together. GRBL reaches the
        # first block's exact XYZ endpoint before executing the next block, but
        # can carry nonzero junction speed through it, so XY begins only after
        # the full vertical clearance without an intermediate Idle stop.
        waypoints: list[tuple[float, float, float, float]] = [
            (0.0, 0.0, initial_lift, z_feed)
        ]

        if distance > 1e-6 and remaining_lift > 1e-6:
            # Move as far in XY as the remaining Z retract takes at the two
            # requested axis rates. This normally finishes Z during the first
            # ~15 mm of the inter-PCB traverse.
            z_time_min = remaining_lift / z_feed
            overlap_distance = min(distance, xy_feed * z_time_min)
            fraction = overlap_distance / distance
            overlap_x = x_mm * fraction
            overlap_y = y_mm * fraction
            segment_time_min = max(overlap_distance / xy_feed, z_time_min)
            coordinated_feed = float(
                np.hypot(overlap_distance, remaining_lift) / segment_time_min
            )
            waypoints.append(
                (overlap_x, overlap_y, remaining_lift, coordinated_feed)
            )
            remaining_x = x_mm - overlap_x
            remaining_y = y_mm - overlap_y
            if float(np.hypot(remaining_x, remaining_y)) > 1e-6:
                waypoints.append((remaining_x, remaining_y, 0.0, xy_feed))
        elif remaining_lift > 1e-6:
            waypoints.append((0.0, 0.0, remaining_lift, z_feed))
        elif distance > 1e-6:
            waypoints.append((x_mm, y_mm, 0.0, xy_feed))

        self._queue_log(
            f"OVERLAPPED RETRACT: queued Z-only lead {initial_lift:+.3f}, then traverse "
            f"X{x_mm:+.3f} Y{y_mm:+.3f} while completing Z to {self.VISION_Z_MM:+.3f}"
        )
        self.cnc.move_queued_relative_path(waypoints)

    def _flash_sequence_geometry(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
        start_raw = self.aruco_start_record.get("aruco_to_start_xy_mm")
        flash_raw = self.sensor_flash_record.get("sensor_to_flash_xy_mm")
        if not isinstance(start_raw, list) or len(start_raw) < 2:
            raise RuntimeError("Record the ArUco-to-bottom-left start location first.")
        if not isinstance(flash_raw, list) or len(flash_raw) < 2:
            raise RuntimeError("Record the sensor-to-pogo flash offset first.")
        start = (float(start_raw[0]), float(start_raw[1]))
        flash = (float(flash_raw[0]), float(flash_raw[1]))
        right = self._selected_grid_step("x")
        down = self._selected_grid_step("y")
        up = (-down[0], -down[1])
        if float(np.hypot(*start)) > 220.0:
            raise RuntimeError("The saved ArUco-to-start move exceeds the 220 mm safety cap.")
        if not 50.0 <= float(np.hypot(*right)) <= 85.0:
            raise RuntimeError(f"Saved column pitch is implausible: {float(np.hypot(*right)):.3f} mm")
        if not 10.0 <= float(np.hypot(*up)) <= 30.0:
            raise RuntimeError(f"Saved row pitch is implausible: {float(np.hypot(*up)):.3f} mm")
        return start, flash, right, up

    def _flash_lattice(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _start, _flash, right, up = self._flash_sequence_geometry()
        return estimate_sheet_lattice(self.flash_sequence_observations, right, up)

    def _save_last_machine_position(
        self,
        mpos: tuple[float, float, float],
        reason: str,
    ) -> None:
        with self.checkpoint_lock:
            self._save_last_machine_position_unlocked(mpos, reason)

    def _save_last_machine_position_unlocked(
        self,
        mpos: tuple[float, float, float],
        reason: str,
    ) -> None:
        sequence = self.saved_flash_sequence if isinstance(self.saved_flash_sequence, dict) else {}
        active_number = (
            self.flash_sequence_index + 1
            if self.flash_sequence_index is not None
            and not self.motion_only_run_in_progress
            else sequence.get("last_completed_sequence_number", sequence.get("current_sequence_number"))
        )
        payload = {
            "coordinate_space": "GRBL MPos",
            "mpos_mm": [float(mpos[0]), float(mpos[1]), float(mpos[2])],
            "current_machine_mpos_mm": [float(mpos[0]), float(mpos[1]), float(mpos[2])],
            "z_work_offset_mpos_mm": self.__dict__.get("z_work_offset_mpos_mm"),
            "work_z_mm": (
                None
                if self.__dict__.get("z_work_offset_mpos_mm") is None
                else float(mpos[2]) - float(self.z_work_offset_mpos_mm)
            ),
            "coordinate_frame_preserved": reason in self.FRAME_PRESERVING_CHECKPOINT_REASONS,
            "sheet_number": sequence.get("sheet_number"),
            "coordinate_reference_type": sequence.get("coordinate_reference_type"),
            "aruco_origin_mpos_xy_mm": sequence.get("aruco_origin_mpos_xy_mm"),
            "checkpoint_reason": reason,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "sequence_number": active_number,
            "last_completed_pogo_mpos_mm": sequence.get("last_completed_pogo_mpos_mm"),
            "last_completed_slot": sequence.get("last_completed_slot"),
            "next_sequence_number": sequence.get("next_sequence_number"),
            "next_target": sequence.get("next_target"),
        }
        path = self.config_path.parent / "last_machine_position.json"
        path.write_text(json.dumps(payload, indent=2) + "\n")

    def _checkpoint_live_machine_position(self, reason: str) -> tuple[float, float, float]:
        with self.checkpoint_lock:
            status = self.cnc.query_status()
            if reason == "disconnect" and str(status.get("state")) != "Idle":
                raise RuntimeError(
                    "Disconnect checkpoint requires GRBL Idle; "
                    f"state={status.get('state')}"
                )
            mpos = status.get("MPos")
            if not isinstance(mpos, tuple) or len(mpos) < 3:
                raise RuntimeError("GRBL did not report a complete MPos for checkpointing")
            position = (float(mpos[0]), float(mpos[1]), float(mpos[2]))
            saved_session = (
                self.saved_flash_sequence.get("controller_session_id")
                if isinstance(self.saved_flash_sequence, dict)
                else None
            )
            sequence_frame_is_active = (
                self.flash_sequence_index is not None
                or saved_session is None
                or saved_session == self.controller_session_id
            )
            if reason in self.FRAME_PRESERVING_CHECKPOINT_REASONS and not sequence_frame_is_active:
                # A serial reconnect may have reset numeric MPos before the
                # saved sequence was resumed/rebased. Associating that new
                # zero-based frame with the old sequence origin would destroy
                # the valid recovery anchor.
                self._queue_log(
                    f"POSITION CHECKPOINT ({reason}) skipped: saved sequence frame is not active; "
                    f"live reset-frame MPos X{position[0]:+.3f} Y{position[1]:+.3f} Z{position[2]:+.3f}"
                )
                if reason == "disconnect":
                    raise RuntimeError(
                        "The saved ArUco frame is not active in this controller session; "
                        "disconnect was cancelled rather than saving a misleading coordinate"
                    )
                return position
            self._save_last_machine_position(position, reason)
            if self.flash_sequence_index is not None and not self.motion_only_run_in_progress:
                self._save_flash_sequence_map(position, checkpoint_reason=reason)
            with self.factory_state_lock:
                if self._factory_run_has_remaining(self.factory_run_state):
                    assert self.factory_run_state is not None
                    self.factory_run_state["current_machine_mpos_mm"] = list(position)
                    self.factory_run_state["controller_session_id"] = self.controller_session_id
                    active = self.factory_run_state.get("active")
                    if isinstance(active, dict):
                        active["last_checkpoint_reason"] = reason
                    self.factory_journal.save(self.factory_run_state)
            self._queue_log(
                f"POSITION CHECKPOINT ({reason}): X{position[0]:+.3f} "
                f"Y{position[1]:+.3f} Z{position[2]:+.3f}"
            )
            return position

    def _save_flash_sequence_map(
        self,
        current_mpos: tuple[float, ...] | None = None,
        checkpoint_reason: str = "sequence_progress",
    ) -> None:
        with self.checkpoint_lock:
            self._save_flash_sequence_map_unlocked(current_mpos, checkpoint_reason)

    def _save_flash_sequence_map_unlocked(
        self,
        current_mpos: tuple[float, ...] | None = None,
        checkpoint_reason: str = "sequence_progress",
    ) -> None:
        if self.flash_sequence_index is None or self.flash_sequence_aruco_origin is None:
            return
        actual_mpos: tuple[float, float, float] | None = None
        if current_mpos is not None and len(current_mpos) >= 3:
            actual_mpos = (
                float(current_mpos[0]),
                float(current_mpos[1]),
                float(current_mpos[2]),
            )
        elif self.cnc.connected:
            status = self.cnc.query_status()
            reported = status.get("MPos")
            if isinstance(reported, tuple) and len(reported) >= 3:
                actual_mpos = (float(reported[0]), float(reported[1]), float(reported[2]))
        current_slot = self.flash_sequence_route[self.flash_sequence_index]
        completed_checkpoint = checkpoint_reason in {
            "start_program",
            "start_sheet2",
            "next_flash",
            "resume",
        }
        if actual_mpos is not None and completed_checkpoint:
            self.flash_sequence_actual_positions[current_slot] = actual_mpos
        _start, flash, _nominal_right, _nominal_up = self._flash_sequence_geometry()
        origin, right, up = self._flash_lattice()
        records: list[dict[str, object]] = []
        for route_index, (column, row) in enumerate(self.flash_sequence_route):
            predicted = origin + column * right + row * up
            observed = self.flash_sequence_observations.get((column, row))
            actual_visit = self.flash_sequence_actual_positions.get((column, row))
            sensor = np.asarray(observed, dtype=float) if observed is not None else predicted
            pogo = sensor + np.asarray(flash, dtype=float)
            records.append(
                {
                    "sequence_number": route_index + 1,
                    "global_pcb_number": self._global_pcb_number(
                        self.flash_sequence_sheet, route_index
                    ),
                    "column": column + 1,
                    "row_from_bottom": row + 1,
                    "camera_center_reachable": self._slot_camera_reachable(row),
                    "scheduled_cv_centering": self._automatic_slot_uses_cv(route_index, row),
                    "sensor_center_source": "cv_centered" if observed is not None else "lattice_prediction",
                    "sensor_mpos_xy_mm": [float(sensor[0]), float(sensor[1])],
                    "pogo_mpos_xy_mm": [float(pogo[0]), float(pogo[1])],
                    "actual_visit_mpos_mm": (
                        None if actual_visit is None else list(actual_visit)
                    ),
                }
            )
        current_record = records[self.flash_sequence_index]
        last_completed_pogo = current_record.get("actual_visit_mpos_mm")
        if not isinstance(last_completed_pogo, list):
            predicted_pogo = current_record["pogo_mpos_xy_mm"]
            assert isinstance(predicted_pogo, list)
            pogo_z = float(actual_mpos[2]) if actual_mpos is not None else None
            last_completed_pogo = [
                float(predicted_pogo[0]),
                float(predicted_pogo[1]),
                pogo_z,
            ]
        next_sequence_number: int | None = None
        next_target: dict[str, object] | None = None
        if self.flash_sequence_index + 1 < len(records):
            next_record = records[self.flash_sequence_index + 1]
            next_sequence_number = self.flash_sequence_index + 2
            next_target = {
                "sequence_number": next_sequence_number,
                "global_pcb_number": next_record["global_pcb_number"],
                "column": next_record["column"],
                "row_from_bottom": next_record["row_from_bottom"],
                "camera_center_reachable": next_record["camera_center_reachable"],
                "scheduled_cv_centering": next_record["scheduled_cv_centering"],
                "sensor_mpos_xy_mm": next_record["sensor_mpos_xy_mm"],
                "pogo_mpos_xy_mm": next_record["pogo_mpos_xy_mm"],
            }
        payload = {
            "sheet_number": self.flash_sequence_sheet,
            "automatic_run_sheet_numbers": list(self.automatic_run_sheet_numbers),
            "controller_session_id": self.controller_session_id,
            # Both sheets are expressed in the same ArUco-derived machine
            # frame. Sheet 2's start offset was commissioned from a historical
            # Sheet 1 endpoint, but is normalized back into this common frame.
            "coordinate_reference_type": "aruco_id_2",
            "marker_id": self.ARUCO_MARKER_ID,
            "aruco_origin_mpos_xy_mm": list(self.flash_sequence_aruco_origin),
            "current_sequence_number": self.flash_sequence_index + 1,
            "current_global_pcb_number": current_record["global_pcb_number"],
            "total_slots": len(self.flash_sequence_route),
            "top_rows_camera_centered": False,
            "camera_unreachable_top_rows": self.CAMERA_UNREACHABLE_TOP_ROWS,
            "fitted_right_vector_mm": [float(right[0]), float(right[1])],
            "fitted_up_vector_mm": [float(up[0]), float(up[1])],
            "sensor_to_pogo_xy_mm": list(flash),
            # Compatibility key: this is deliberately the last completed pogo,
            # not an arbitrary current pose recorded during close/reload.
            "last_actual_mpos_mm": last_completed_pogo,
            "current_machine_mpos_mm": None if actual_mpos is None else list(actual_mpos),
            "z_work_offset_mpos_mm": self.__dict__.get("z_work_offset_mpos_mm"),
            "work_z_mm": (
                None
                if actual_mpos is None
                or self.__dict__.get("z_work_offset_mpos_mm") is None
                else float(actual_mpos[2]) - float(self.z_work_offset_mpos_mm)
            ),
            "last_completed_sequence_number": self.flash_sequence_index + 1,
            "last_completed_global_pcb_number": current_record["global_pcb_number"],
            "last_completed_slot": {
                "column": current_record["column"],
                "row_from_bottom": current_record["row_from_bottom"],
            },
            "last_completed_pogo_mpos_mm": last_completed_pogo,
            "next_sequence_number": next_sequence_number,
            "next_global_pcb_number": (
                None if next_target is None else next_target["global_pcb_number"]
            ),
            "next_target": next_target,
            "checkpoint_reason": checkpoint_reason,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "slots": records,
        }
        path = self.config_path.parent / self._sequence_checkpoint_filename(
            self.flash_sequence_sheet
        )
        path.write_text(json.dumps(payload, indent=2) + "\n")
        self.saved_flash_sequence = payload
        if actual_mpos is not None:
            self._save_last_machine_position(actual_mpos, checkpoint_reason)

    def _activate_saved_sequence_state(
        self,
        saved: dict[str, Any],
        old_origin: tuple[float, float],
        new_origin: tuple[float, float],
    ) -> None:
        """Restore route/model state without treating the current pose as a pogo visit."""
        observations: dict[tuple[int, int], tuple[float, float]] = {}
        actual_positions: dict[tuple[int, int], tuple[float, float, float]] = {}
        for slot in saved["slots"]:
            if not isinstance(slot, dict):
                continue
            column = int(slot.get("column", 0)) - 1
            row = int(slot.get("row_from_bottom", 0)) - 1
            sensor = slot.get("sensor_mpos_xy_mm")
            if (
                slot.get("sensor_center_source") == "cv_centered"
                and isinstance(sensor, list)
                and len(sensor) >= 2
            ):
                observations[(column, row)] = rebase_xy(
                    (float(sensor[0]), float(sensor[1])), old_origin, new_origin
                )
            actual = slot.get("actual_visit_mpos_mm")
            if isinstance(actual, list) and len(actual) >= 3:
                rebased = rebase_xy(
                    (float(actual[0]), float(actual[1])), old_origin, new_origin
                )
                actual_positions[(column, row)] = (
                    rebased[0],
                    rebased[1],
                    float(actual[2]),
                )
        self.flash_sequence_aruco_origin = new_origin
        self.flash_sequence_observations = observations
        self.flash_sequence_actual_positions = actual_positions
        self.flash_sequence_index = int(saved["current_sequence_number"]) - 1
        self.flash_sequence_sheet = int(saved.get("sheet_number", 1))
        saved_sheets = saved.get("automatic_run_sheet_numbers", [])
        self.automatic_run_sheet_numbers = tuple(
            int(sheet) for sheet in saved_sheets if sheet in {1, 2}
        ) or (self.flash_sequence_sheet,)
        self.saved_flash_sequence = saved

    def _continue_saved_automatic_run(self, saved: dict[str, Any]) -> None:
        """Continue the active per-sheet factory journal at its pending PCB."""
        if self.flash_sequence_index is None or self.flash_sequence_aruco_origin is None:
            self._show_error(RuntimeError("Saved automatic sequence state was not restored."))
            return
        resume_index = self._factory_resume_route_index()
        if resume_index is None:
            self._show_error(RuntimeError("No unfinished factory PCB was found."))
            return
        sheet_number = self._factory_run_sheet_number()
        if sheet_number not in {1, 2}:
            self._show_error(RuntimeError("The active factory journal has no valid sheet number."))
            return
        if self.flash_sequence_sheet != sheet_number:
            self._show_error(
                RuntimeError(
                    f"The route checkpoint does not match the Sheet {sheet_number} factory journal."
                )
            )
            return
        flash_record = self.z_level_records.get("flash")
        if flash_record is None:
            self._show_error(RuntimeError("A commissioned Flash Z level is required to resume."))
            return
        try:
            flash_z = self._automatic_flash_z(float(flash_record["work_z_mm"]))
            _start, flash_offset, _right, _up = self._flash_sequence_geometry()
            start_offset = self._sheet_start_offset_from_aruco(sheet_number)
        except Exception as exc:
            self._show_error(exc)
            return
        aruco_origin = self.flash_sequence_aruco_origin
        total_remaining = max(0, len(self.flash_sequence_route) - resume_index)
        with self.factory_state_lock:
            pending_pcb_number = self._global_pcb_number(sheet_number, resume_index)
            pending_record = (
                self.factory_run_state.get("results", {}).get(
                    str(pending_pcb_number), {}
                )
                if isinstance(self.factory_run_state, dict)
                else {}
            )
            retry_initial_registration = (
                resume_index == 0
                and pending_record.get("status") == "pending"
                and not pending_record.get("attempts", [])
            )
        self.program_paused = False
        self.automatic_pause_requested.clear()
        self.automatic_cancel_requested.clear()
        self.automatic_run_in_progress = True
        self.motion_only_run_in_progress = False

        def operation() -> dict[str, object]:
            try:
                self.cnc.clear_cancel()
                self.factory_programmer.clear_cancel()
                release = self.factory_programmer.preflight()
                with self.factory_state_lock:
                    assert self.factory_run_state is not None
                    self.factory_run_state["release"] = release.to_json()
                    self.factory_run_state["status"] = "running"
                    self.factory_run_state.pop("pause_reason", None)
                    self.factory_journal.save(self.factory_run_state)
                self._wait_for_automatic_resume(
                    pending_pcb_number, "after factory preflight"
                )
                self._ensure_vision_z()
                completed = self._run_one_automatic_sheet(
                    sheet_number,
                    aruco_origin,
                    start_offset,
                    flash_offset,
                    flash_z,
                    # The first PCB with zero programming attempts has not established
                    # the sheet lattice yet. Retry the fresh-registration path so
                    # vision gets another opportunity before its explicit,
                    # commissioned ArUco-to-first-sensor fallback is used.
                    resume_from_index=(None if retry_initial_registration else resume_index),
                )
                self._park_after_completed_flash_all(sheet_number)
                return {"status": "complete", "completed": completed}
            except FactoryRunPaused as exc:
                return {"status": "paused", "message": str(exc), "completed": []}
            except FactoryInfrastructureError as exc:
                current = self._query_idle_mpos() if self.cnc.connected else None
                cancelled = self.automatic_cancel_requested.is_set()
                message = f"Production run cancelled: {exc}" if cancelled else str(exc)
                self._pause_factory_run(
                    "interrupted" if cancelled else "paused_infrastructure", message, current
                )
                return {"status": "paused", "message": message, "completed": []}
            except Exception as exc:
                if self.automatic_cancel_requested.is_set():
                    message = f"Production run cancelled: {exc}"
                    self._pause_factory_run("interrupted", message)
                    return {"status": "paused", "message": message, "completed": []}
                reference_invalid = isinstance(exc, PositionReferenceError)
                message = f"Production positioning paused: {exc}"
                safe_mpos: tuple[float, float, float] | None = None
                if self.cnc.connected:
                    try:
                        self.cnc.clear_cancel()
                        status = self.cnc.query_status()
                        if str(status.get("state", "")).startswith("Hold"):
                            self.cnc.resume()
                        self.cnc.move_z(self.VISION_Z_MM, self.Z_RETRACT_FEED_MM_MIN)
                        safe_mpos = self._query_idle_mpos()
                    except Exception as retract_error:
                        self._queue_log(
                            f"AUTOMATIC SAFE RETRACT FAILED after resumed positioning error: "
                            f"{retract_error}"
                        )
                self._pause_factory_run(
                    "paused_reference" if reference_invalid else "paused_positioning",
                    message,
                    safe_mpos,
                )
                return {
                    "status": "paused",
                    "message": message,
                    "completed": [],
                    "reference_invalid": reference_invalid,
                }

        def done(result: dict[str, object]) -> None:
            self.automatic_run_in_progress = False
            self.pcb_target_centered = False
            if result.get("status") == "paused":
                message = str(result.get("message", "Production run paused"))
                if result.get("reference_invalid") is True:
                    self._invalidate_xy_calibration()
                self.pcb_vision_var.set(f"Sheet {sheet_number} paused — {message}")
                self.operation_var.set(
                    f"Sheet {sheet_number} paused — "
                    + (
                        "Calibrate ArUco, then restart the sheet"
                        if result.get("reference_invalid") is True
                        else "Resume Saved Run after recovery"
                    )
                )
                self._queue_log(f"FACTORY RESUME PAUSED: {message}")
                self._update_button_states()
                return
            completed = result.get("completed", [])
            assert isinstance(completed, list)
            failed = self._factory_failed_pcbs()
            passed_count = 20 - len(failed)
            failure_text = "none" if not failed else ", ".join(str(value) for value in failed)
            self.pcb_vision_var.set(
                f"Sheet {sheet_number} complete: {passed_count}/20 passed; "
                f"failed PCB numbers: {failure_text}"
            )
            self.operation_var.set(
                f"Sheet {sheet_number} complete — {passed_count}/20 passed; "
                f"failures: {failure_text}"
            )
            self._queue_log(
                f"FACTORY RESUME COMPLETE: Sheet {sheet_number}; {passed_count}/20 passed; "
                f"failed PCBs: {failure_text}"
            )
            self._update_button_states()
            next_sheet = self._next_planned_factory_sheet(sheet_number)
            if next_sheet is not None:
                plan_raw = (
                    self.factory_run_state.get("run_plan", [sheet_number, next_sheet])
                    if isinstance(self.factory_run_state, dict)
                    else [sheet_number, next_sheet]
                )
                run_plan = tuple(
                    int(sheet) for sheet in plan_raw if sheet in {1, 2}
                )
                self.after(
                    0,
                    lambda: self._flash_automatic_sheets(
                        (next_sheet,),
                        motion_and_otp_confirmed=True,
                        run_plan=run_plan,
                    )
                )
            elif sheet_number == 2:
                plan = (
                    self.factory_run_state.get("run_plan", [])
                    if isinstance(self.factory_run_state, dict)
                    else []
                )
                if plan == [1, 2]:
                    self._stop_flash_all_timer()
                    sheet1_state = self.factory_journals[1].load() or {}
                    combined_failures = sorted(
                        {
                            int(value)
                            for value in (
                                list(sheet1_state.get("failed_pcbs", []))
                                + failed
                            )
                        }
                    )
                    combined_text = (
                        "none"
                        if not combined_failures
                        else ", ".join(str(value) for value in combined_failures)
                    )
                    combined_passed = 40 - len(combined_failures)
                    self.pcb_vision_var.set(
                        f"Flash All complete: {combined_passed}/40 passed; "
                        f"failed PCB numbers: {combined_text}"
                    )
                    self.operation_var.set(
                        f"Flash All complete — {combined_passed}/40 passed; "
                        f"failures: {combined_text}"
                    )
                    self._queue_log(
                        f"FACTORY BATCH RESUME COMPLETE: {combined_passed}/40 passed; "
                        f"failed PCBs: {combined_text}"
                    )
                    self._snapshot_factory_batch_log(
                        status="complete",
                        note=(
                            f"{combined_passed}/40 passed after resume; "
                            f"failed PCBs: {combined_text}"
                        ),
                    )
                    self.active_factory_batch_id = None

        if total_remaining == 0:
            self.operation_var.set("Saved sequence is already complete")
            self._update_button_states()
            return
        self._run_task(
            f"Continuing saved automatic run — {total_remaining} positions remaining",
            operation,
            done,
        )

    def _resume_same_controller_session(
        self,
        saved: dict[str, Any],
        old_origin: tuple[float, float],
        live_mpos: tuple[float, ...],
    ) -> None:
        current_number = int(saved["current_sequence_number"])
        next_number = saved.get("next_sequence_number")
        continuation = (
            f"then continue directly to flash {int(next_number)}/20"
            if isinstance(next_number, int)
            else "then restore the completed sequence"
        )
        if not messagebox.askyesno(
            "Resume in current controller session",
            "The controller coordinate frame is still valid. The machine has simply been jogged away "
            f"from saved flash {current_number}/20.\n\nThe saved Z reference will be retained without homing; {continuation}. "
            "It will not return to the previous pogo first. Keep the XY path clear. Continue?",
            icon=messagebox.WARNING,
        ):
            return

        if not self.z_homed_session or self.z_work_offset_mpos_mm is None:
            messagebox.showerror(
                "Saved Z reference unavailable",
                "This controller session has no valid saved Z reference. Press Calibrate, then Resume again.",
            )
            return

        def operation() -> tuple[float, float, float]:
            self.cnc.clear_cancel()
            status = self.cnc.query_status()
            mpos = status.get("MPos")
            if not isinstance(mpos, tuple) or len(mpos) < 3:
                raise RuntimeError("GRBL did not report MPos for saved-frame resume")
            return float(mpos[0]), float(mpos[1]), float(mpos[2])

        def done(homed_mpos: tuple[float, float, float]) -> None:
            self._activate_saved_sequence_state(saved, old_origin, old_origin)
            self.z_reference_var.set("Saved Z reference retained — no homing motion")
            self.xy_status_var.set(
                f"Current controller frame verified; restored Sheet {self.flash_sequence_sheet} "
                f"at flash {current_number}/20"
            )
            self.pcb_vision_var.set(
                f"Sheet {self.flash_sequence_sheet} restored from current pose "
                f"X{homed_mpos[0]:+.3f}, Y{homed_mpos[1]:+.3f}."
            )
            self._queue_log(
                f"SAME-SESSION RESUME: restored Sheet {self.flash_sequence_sheet} at "
                f"{current_number}/20 without returning to the previous pogo"
            )
            self._update_button_states()
            if self._factory_run_has_remaining():
                self.after_idle(lambda: self._continue_saved_automatic_run(saved))

        self._run_task("Restoring same-session sequence without homing", operation, done)

    def _resume_from_clean_restart_anchor(
        self,
        saved: dict[str, Any],
        old_origin: tuple[float, float],
        anchor_mpos: tuple[float, float],
        *,
        exact_close_checkpoint: bool = True,
    ) -> None:
        """Rebase a sequence when reconnect reset MPos but the gantry never moved."""
        current_number = int(saved["current_sequence_number"])
        next_number = saved.get("next_sequence_number")
        if not messagebox.askyesno(
            "Recover clean restart position",
            (
                "The app saved the gantry pose immediately before the serial connection closed. "
                if exact_close_checkpoint
                else "Only the last completed-position checkpoint is available from the previous app version. "
            )
            + "Reopening GRBL reset its numeric MPos.\n\n"
            + (
                "Confirm that the machine was not pushed or moved while the app was closed. "
                if exact_close_checkpoint
                else "Continue only if the gantry was stationary at that last completed position when the app stopped, and has not been moved since. "
            )
            + "The saved XYZ frame will be restored without physical homing, "
            + (
                f"rebase the saved sheet coordinates here, and continue directly to flash {int(next_number)}/20."
                if isinstance(next_number, int)
                else "rebase the completed sequence here."
            ),
            icon=messagebox.WARNING,
        ):
            return
        anchor = self.clean_close_anchor
        saved_offset = (
            anchor.get("saved_z_work_offset_mpos_mm")
            if isinstance(anchor, dict)
            else saved.get("z_work_offset_mpos_mm")
        )
        saved_anchor = (
            anchor.get("saved_anchor_mpos_mm") if isinstance(anchor, dict) else None
        )
        if not isinstance(saved_offset, (int, float)):
            messagebox.showerror(
                "Saved Z reference unavailable",
                "This checkpoint predates XYZ reference persistence. Press Calibrate, then Resume again.",
            )
            return

        def operation() -> tuple[tuple[float, float, float], tuple[float, float]]:
            self.cnc.clear_cancel()
            current = self.cnc.query_status()
            mpos = current.get("MPos")
            if not isinstance(mpos, tuple) or len(mpos) < 3:
                raise RuntimeError("GRBL did not report MPos for saved-frame recovery")
            saved_current = saved.get("current_machine_mpos_mm")
            if isinstance(saved_anchor, (list, tuple)) and len(saved_anchor) >= 3:
                saved_anchor_z = float(saved_anchor[2])
            elif isinstance(saved_current, list) and len(saved_current) >= 3:
                saved_anchor_z = float(saved_current[2])
            else:
                raise RuntimeError("The saved restart anchor has no Z coordinate")
            saved_work_z = saved_anchor_z - float(saved_offset)
            self.cnc.set_work_z(saved_work_z)
            rebased = self.cnc.query_status()
            rebased_mpos = rebased.get("MPos")
            rebased_wpos = rebased.get("WPos")
            if not isinstance(rebased_mpos, tuple) or len(rebased_mpos) < 3:
                raise RuntimeError("GRBL did not report MPos after restoring saved Z")
            if isinstance(rebased_wpos, tuple) and len(rebased_wpos) >= 3:
                self.z_work_offset_mpos_mm = float(rebased_mpos[2]) - float(rebased_wpos[2])
            else:
                self.z_work_offset_mpos_mm = float(rebased_mpos[2]) - saved_work_z
            self.z_homed_session = True
            shift = (
                float(rebased_mpos[0]) - anchor_mpos[0],
                float(rebased_mpos[1]) - anchor_mpos[1],
            )
            return (
                (
                    float(rebased_mpos[0]),
                    float(rebased_mpos[1]),
                    float(rebased_mpos[2]),
                ),
                (old_origin[0] + shift[0], old_origin[1] + shift[1]),
            )

        def done(result: tuple[tuple[float, float, float], tuple[float, float]]) -> None:
            homed_mpos, new_origin = result
            self._activate_saved_sequence_state(saved, old_origin, new_origin)
            # Adopt the new serial session immediately. The next checkpoint
            # writes all rebased coordinates with this session token.
            saved["controller_session_id"] = self.controller_session_id
            self.saved_flash_sequence = saved
            self.z_reference_var.set("Saved Z reference restored — no homing motion")
            self.xy_status_var.set(
                f"Clean restart frame recovered; Sheet {self.flash_sequence_sheet} "
                f"restored at flash {current_number}/20"
            )
            self.pcb_vision_var.set(
                f"Sheet {self.flash_sequence_sheet} recovered at current physical pose; "
                f"MPos X{homed_mpos[0]:+.3f}, Y{homed_mpos[1]:+.3f}."
            )
            self._queue_log(
                f"CLEAN-RESTART RESUME: rebased Sheet {self.flash_sequence_sheet} from anchor "
                f"X{anchor_mpos[0]:+.3f} Y{anchor_mpos[1]:+.3f} to live "
                f"X{homed_mpos[0]:+.3f} Y{homed_mpos[1]:+.3f}"
            )
            self._update_button_states()
            if self._factory_run_has_remaining():
                self.after_idle(lambda: self._continue_saved_automatic_run(saved))

        self._run_task("Recovering saved XYZ coordinates without homing", operation, done)

    def _resume_saved_flash_sequence(self) -> None:
        unfinished = self._unfinished_factory_sheets()
        if len(unfinished) > 1:
            self.factory_startup_conflict = True
            messagebox.showerror(
                "Factory journal conflict",
                "Both Sheet 1 and Sheet 2 contain unfinished runs. Motion is disabled until "
                "the journal conflict is resolved.",
            )
            self._update_button_states()
            return
        if len(unfinished) == 1:
            self._activate_factory_sheet(unfinished[0])
        if not self._factory_run_has_remaining():
            messagebox.showerror(
                "No unfinished factory run",
                "No checkpointed production run with an unfinished PCB was found.",
            )
            self._update_button_states()
            return
        if self._factory_position_reference_invalid(self.factory_run_state):
            messagebox.showerror(
                "Saved XY reference is invalid",
                f"The saved position failed physical Sensor 1 validation. Place ArUco ID "
                f"{self.ARUCO_MARKER_ID} in frame, press Calibrate, then use Flash Sheet or "
                "Flash All to restart. Resume cannot safely use this checkpoint.",
            )
            self._update_button_states()
            return
        active_sheet = self._factory_run_sheet_number()
        if active_sheet not in {1, 2}:
            messagebox.showerror("Invalid factory journal", "The unfinished run has no valid sheet number.")
            return
        saved = self._load_saved_flash_sequence(active_sheet)
        if saved is None:
            messagebox.showerror("No saved sequence", "No valid 20-position sequence checkpoint was found.")
            self.saved_flash_sequence = None
            self._update_button_states()
            return
        slots = saved["slots"]
        current_number = int(saved["current_sequence_number"])
        if saved.get("marker_id") != self.ARUCO_MARKER_ID:
            messagebox.showerror("Invalid checkpoint", "The saved sequence uses a different ArUco marker ID.")
            return
        origin_raw = saved.get("aruco_origin_mpos_xy_mm")
        if not isinstance(origin_raw, list) or len(origin_raw) < 2:
            messagebox.showerror("Invalid checkpoint", "The saved sequence has no ArUco origin.")
            return
        current_slot_record = slots[current_number - 1]
        if not isinstance(current_slot_record, dict):
            messagebox.showerror("Invalid checkpoint", "The current saved slot is invalid.")
            return
        last_actual = saved.get("last_completed_pogo_mpos_mm")
        if not isinstance(last_actual, list) or len(last_actual) < 2:
            last_actual = saved.get("last_actual_mpos_mm")
        if not isinstance(last_actual, list) or len(last_actual) < 2:
            last_actual = current_slot_record.get("actual_visit_mpos_mm")
        if not isinstance(last_actual, list) or len(last_actual) < 2:
            # Legacy checkpoints saved before full XYZ persistence still have
            # an exact commanded pogo XY. ArUco rebasing makes that sufficient;
            # the next checkpoint upgrades the record to full XYZ.
            last_actual = current_slot_record.get("pogo_mpos_xy_mm")
        if not isinstance(last_actual, list) or len(last_actual) < 2:
            messagebox.showerror("Invalid checkpoint", "The saved checkpoint has no current machine position.")
            return
        old_origin = (float(origin_raw[0]), float(origin_raw[1]))
        expected_xy = (float(last_actual[0]), float(last_actual[1]))
        aruco_relative_xy = (
            expected_xy[0] - old_origin[0],
            expected_xy[1] - old_origin[1],
        )
        try:
            initial_live_status = self.cnc.query_status()
            initial_live_mpos = initial_live_status.get("MPos")
            if str(initial_live_status.get("state")) != "Idle" or not isinstance(initial_live_mpos, tuple):
                raise RuntimeError(
                    f"GRBL must be Idle with MPos available; state={initial_live_status.get('state')}"
                )
        except Exception as exc:
            self._show_error(exc)
            return
        if (
            self.controller_session_id is not None
            and saved.get("controller_session_id") == self.controller_session_id
        ):
            self._resume_same_controller_session(saved, old_origin, initial_live_mpos)
            return
        saved_current = saved.get("current_machine_mpos_mm")
        try:
            last_position_payload = json.loads(
                (self.config_path.parent / "last_machine_position.json").read_text()
            )
        except (OSError, ValueError, TypeError):
            last_position_payload = {}
        clean_restart_anchor: tuple[float, float] | None = None
        exact_close_checkpoint = False
        if isinstance(last_position_payload, dict):
            last_origin = last_position_payload.get("aruco_origin_mpos_xy_mm")
            last_current = last_position_payload.get("current_machine_mpos_mm")
            last_sequence = last_position_payload.get("sequence_number")
            same_origin = (
                isinstance(last_origin, list)
                and len(last_origin) >= 2
                and float(np.linalg.norm(np.asarray(last_origin[:2], dtype=float) - np.asarray(old_origin)))
                <= 0.01
            )
            if (
                last_position_payload.get("coordinate_frame_preserved") is True
                and last_sequence == current_number
                and same_origin
                and isinstance(last_current, list)
                and len(last_current) >= 2
            ):
                saved_current = last_current
                if (
                    last_position_payload.get("checkpoint_reason")
                    in self.FRAME_PRESERVING_CHECKPOINT_REASONS
                ):
                    clean_restart_anchor = (float(last_current[0]), float(last_current[1]))
                    exact_close_checkpoint = True
        saved_sheet = int(saved.get("sheet_number", 1))
        if (
            clean_restart_anchor is None
            and saved_sheet == 1
            and isinstance(saved_current, list)
            and len(saved_current) >= 2
        ):
            # Backward-compatible recovery for checkpoints written by builds
            # that did not trap scripted app termination. This path requires a
            # stronger operator confirmation in the recovery dialog.
            clean_restart_anchor = (float(saved_current[0]), float(saved_current[1]))
        direct_continuity = False
        continuity_error_mm: float | None = None
        try:
            live_status = self.cnc.query_status()
            live_mpos = live_status.get("MPos")
            if str(live_status["state"]) != "Idle" or not isinstance(live_mpos, tuple):
                raise RuntimeError(f"GRBL must be Idle with MPos available; state={live_status['state']}")
            if isinstance(saved_current, list) and len(saved_current) >= 2:
                continuity_error_mm = float(
                    np.linalg.norm(
                        np.asarray(live_mpos[:2], dtype=float)
                        - np.asarray(saved_current[:2], dtype=float)
                    )
                )
                direct_continuity = continuity_error_mm <= 0.75
        except Exception as exc:
            self._show_error(exc)
            return
        use_aruco_reference = not direct_continuity
        if use_aruco_reference and clean_restart_anchor is not None:
            self._resume_from_clean_restart_anchor(
                saved,
                old_origin,
                clean_restart_anchor,
                exact_close_checkpoint=exact_close_checkpoint,
            )
            return
        if use_aruco_reference and saved_sheet == 2:
            mismatch_text = (
                "unavailable" if continuity_error_mm is None else f"{continuity_error_mm:.3f} mm"
            )
            messagebox.showerror(
                "Sheet 2 coordinate frame lost",
                "Live XY no longer matches the saved Sheet 2 checkpoint "
                f"(difference {mismatch_text}). Because its local frame began at the recorded Sheet 1→Sheet 2 "
                "transition and ArUco ID 2 is covered, automatic recovery is not safe after a controller reset. "
                "Re-establish the physical start reference before continuing.",
            )
            return
        if use_aruco_reference:
            if not self.camera.connected or self.xy_motion_calibration is None:
                messagebox.showerror(
                    "Coordinate mismatch",
                    "Live XY no longer matches the saved checkpoint, and camera calibration is unavailable. "
                    f"Centering ArUco ID {self.ARUCO_MARKER_ID} is required after a controller reset or power loss.",
                )
                return
            if self.ARUCO_MARKER_ID not in self.visible_marker_ids:
                mismatch_text = (
                    "unavailable"
                    if continuity_error_mm is None
                    else f"{continuity_error_mm:.3f} mm"
                )
                messagebox.showerror(
                    "ArUco reference required",
                    f"Live XY differs from the saved current position by {mismatch_text}. Move the camera so "
                    f"ArUco ID {self.ARUCO_MARKER_ID} is fully visible, then press Resume again.",
                )
                return
        saved_z_text = (
            f", Z {float(last_actual[2]):+.3f}"
            if len(last_actual) >= 3 and isinstance(last_actual[2], (int, float))
            else ""
        )
        if not self.z_homed_session or self.z_work_offset_mpos_mm is None:
            messagebox.showerror(
                "Z reference unavailable",
                "Resume will not home Z automatically. Press Calibrate to establish XYZ, then press Resume again.",
            )
            return
        if direct_continuity:
            resume_description = (
                f"Live XY matches the saved current position within {continuity_error_mm:.3f} mm. "
                "The saved coordinate frame will be used directly; ArUco is not required."
            )
            motion_description = (
                f"The machine will retain saved Z and return at safe Vision Z {self.VISION_Z_MM:+.1f} mm "
                "to the saved pogo XY. No Z contact will occur."
            )
        else:
            resume_description = (
                "Live XY continuity was lost, so the saved coordinate frame will be rebuilt from "
                f"visible ArUco ID {self.ARUCO_MARKER_ID}."
            )
            motion_description = (
                f"The machine will retain saved Z, center ArUco ID {self.ARUCO_MARKER_ID}, then return at safe "
                f"Vision Z {self.VISION_Z_MM:+.1f} mm to the saved pogo XY. No Z contact will occur."
            )
        if not messagebox.askyesno(
            "Resume saved sequence",
            f"Resume after flash position {current_number}/20?\n\n"
            f"Saved ArUco-relative pogo: X {aruco_relative_xy[0]:+.3f}, "
            f"Y {aruco_relative_xy[1]:+.3f}{saved_z_text} mm.\n"
            f"{resume_description}\n\n{motion_description}",
            icon=messagebox.WARNING,
        ):
            return

        def operation() -> dict[str, object]:
            self.cnc.clear_cancel()
            self.cnc.move_z(self.VISION_Z_MM, self.config.motion.z_feed_mm_min)
            tray: TrayCalibration | None = None
            if use_aruco_reference:
                assert self.xy_motion_calibration is not None
                tray = center_marker(
                    self.camera,
                    self.cnc,
                    self.xy_motion_calibration,
                    self.ARUCO_MARKER_ID,
                    self.config.camera.camera_offset_mm,
                    maximum_step_mm=None,
                    maximum_total_mm=None,
                )
                referenced = self.cnc.query_status().get("MPos")
                if not isinstance(referenced, tuple) or len(referenced) < 3:
                    raise RuntimeError("GRBL did not report MPos after centering ArUco")
                new_origin = (float(referenced[0]), float(referenced[1]))
                target_xy = np.asarray(rebase_xy(expected_xy, old_origin, new_origin), dtype=float)
                reference_label = "ArUco re-referenced"
            else:
                referenced = self.cnc.query_status().get("MPos")
                if not isinstance(referenced, tuple) or len(referenced) < 3:
                    raise RuntimeError("GRBL did not report MPos before direct saved-coordinate return")
                new_origin = old_origin
                target_xy = np.asarray(expected_xy, dtype=float)
                reference_label = "saved coordinate continuity verified"
            delta = target_xy - np.asarray(referenced[:2], dtype=float)
            distance = float(np.linalg.norm(delta))
            if distance > 220.0:
                raise RuntimeError(
                    f"Saved ArUco-to-pogo return move is too large ({distance:.1f} mm); resume stopped."
                )
            self._queue_log(
                f"RESUME: {reference_label} at X{new_origin[0]:+.3f} Y{new_origin[1]:+.3f}; "
                f"returning X{delta[0]:+.3f} Y{delta[1]:+.3f} mm to saved pogo {current_number}/20"
            )
            self.cnc.move_relative_xy(
                float(delta[0]), float(delta[1]), self.config.motion.xy_feed_mm_min
            )
            resumed = self.cnc.query_status().get("MPos")
            if not isinstance(resumed, tuple) or len(resumed) < 3:
                raise RuntimeError("GRBL did not report MPos at the resumed pogo position")
            final_error = float(
                np.linalg.norm(np.asarray(resumed[:2], dtype=float) - target_xy)
            )
            if final_error > 0.25:
                raise RuntimeError(
                    f"Resume return ended {final_error:.3f} mm from the saved pogo target."
                )
            return {
                "mpos": tuple(float(value) for value in resumed[:3]),
                "new_origin": new_origin,
                "frame_shift": (
                    new_origin[0] - old_origin[0],
                    new_origin[1] - old_origin[1],
                ),
                "tray": tray,
                "return_error_mm": final_error,
                "reference_mode": "aruco" if use_aruco_reference else "saved_coordinates",
            }

        def done(result: dict[str, object]) -> None:
            frame_shift = result["frame_shift"]
            new_origin = result["new_origin"]
            assert isinstance(frame_shift, tuple)
            assert isinstance(new_origin, tuple)
            observations: dict[tuple[int, int], tuple[float, float]] = {}
            actual_positions: dict[tuple[int, int], tuple[float, float, float]] = {}
            for slot in slots:
                if not isinstance(slot, dict):
                    continue
                column = int(slot.get("column", 0)) - 1
                row = int(slot.get("row_from_bottom", 0)) - 1
                sensor = slot.get("sensor_mpos_xy_mm")
                if (
                    slot.get("sensor_center_source") == "cv_centered"
                    and isinstance(sensor, list)
                    and len(sensor) >= 2
                ):
                    observations[(column, row)] = rebase_xy(
                        (float(sensor[0]), float(sensor[1])), old_origin, new_origin
                    )
                actual = slot.get("actual_visit_mpos_mm")
                if isinstance(actual, list) and len(actual) >= 3:
                    rebased_actual = rebase_xy(
                        (float(actual[0]), float(actual[1])), old_origin, new_origin
                    )
                    actual_positions[(column, row)] = (
                        rebased_actual[0],
                        rebased_actual[1],
                        float(actual[2]),
                    )
            mpos = result["mpos"]
            assert isinstance(mpos, tuple)
            current_slot = self.flash_sequence_route[current_number - 1]
            actual_positions[current_slot] = (float(mpos[0]), float(mpos[1]), float(mpos[2]))
            self.flash_sequence_aruco_origin = (float(new_origin[0]), float(new_origin[1]))
            self.qr1_head_center_xy = self.flash_sequence_aruco_origin
            self.xy_session_active = True
            tray = result.get("tray")
            if isinstance(tray, TrayCalibration):
                self.tray_calibrations = {self.ARUCO_MARKER_ID: tray}
            self.flash_sequence_observations = observations
            self.flash_sequence_actual_positions = actual_positions
            self.flash_sequence_index = current_number - 1
            self.flash_sequence_sheet = int(saved.get("sheet_number", 1))
            self.saved_flash_sequence = saved
            self.z_reference_var.set(
                f"Saved Z reference retained — resumed at Vision Z {self.VISION_Z_MM:+.3f} mm"
            )
            self.xy_status_var.set(
                f"{('ArUco re-referenced' if result['reference_mode'] == 'aruco' else 'Saved XY continuity verified')}; "
                f"resumed at saved pogo {current_number}/20; return error "
                f"{float(result['return_error_mm']):.3f} mm"
            )
            self.pcb_vision_var.set(
                f"Sheet {self.flash_sequence_sheet} resumed at flash {current_number}/20. "
                "Continuing automatically from the next unfinished position."
            )
            self._save_flash_sequence_map(mpos, checkpoint_reason="resume")
            self._queue_log(
                f"SHEET {self.flash_sequence_sheet} SEQUENCE RESUMED at saved pogo "
                f"{current_number}/20; MPos {mpos}; "
                f"return error {float(result['return_error_mm']):.3f} mm"
            )
            self._update_button_states()
            if self._factory_run_has_remaining():
                self.after_idle(lambda: self._continue_saved_automatic_run(saved))

        self._run_task(f"Resuming saved flash sequence at {current_number}/20", operation, done)

    def _next_flash(self) -> None:
        current_index = self.flash_sequence_index
        if current_index is None:
            messagebox.showerror("Sequence not started", "Press Start Program at ArUco ID 2 first.")
            return
        if current_index >= len(self.flash_sequence_route) - 1:
            messagebox.showinfo("Sequence complete", "All 20 flash positions have been visited.")
            return
        try:
            if not self.z_homed_session or self.z_work_offset_mpos_mm is None:
                raise RuntimeError("Home Z in this app session before advancing to the next flash.")
            _start, flash_offset, nominal_right, nominal_up = self._flash_sequence_geometry()
            fit_origin, fit_right, fit_up = self._flash_lattice()
        except Exception as exc:
            self._show_error(exc)
            return
        target_index = current_index + 1
        column, row = self.flash_sequence_route[target_index]
        camera_reachable = self._slot_camera_reachable(row)
        observations = dict(self.flash_sequence_observations)

        def operation() -> dict[str, object]:
            self._ensure_vision_z()
            predicted_sensor = fit_origin + column * fit_right + row * fit_up
            predicted_pogo = predicted_sensor + np.asarray(flash_offset, dtype=float)
            status = self.cnc.query_status()
            current = status.get("MPos")
            if not isinstance(current, tuple):
                raise RuntimeError("GRBL did not report MPos before the next flash move")
            target = predicted_sensor if camera_reachable else predicted_pogo
            delta = target - np.asarray(current[:2], dtype=float)
            distance = float(np.linalg.norm(delta))
            if distance > 150.0:
                raise RuntimeError(
                    f"Next transition is unexpectedly large ({distance:.1f} mm); sequence stopped."
                )
            self.cnc.clear_cancel()
            self._queue_log(
                f"NEXT {target_index + 1}/20 C{column + 1}/R{row + 1}: "
                + (
                    "moving to predicted sensor for CV centering"
                    if camera_reachable
                    else "camera-unreachable top row; moving directly to predicted pogo XY"
                )
            )
            self.cnc.move_relative_xy(
                float(delta[0]), float(delta[1]), self.config.motion.xy_feed_mm_min
            )
            centering: dict[str, object] | None = None
            camera_centered = False
            extrapolation_reason: str | None = None
            if camera_reachable:
                try:
                    centering = self._center_pcb_target_operation(
                        maximum_total_mm=12.0,
                        positive_y_limit_mm=12.0,
                        allow_isolated_near_reference=True,
                        high_precision=True,
                    )
                except (SensorDetectionError, SensorTravelBudgetError) as exc:
                    extrapolation_reason = str(exc)
                    self._queue_log(
                        f"NEXT {target_index + 1}/20: sensor not detected; "
                        "falling back to fitted pogo XY"
                    )
                    fallback_status = self.cnc.query_status()
                    fallback_current = fallback_status.get("MPos")
                    if not isinstance(fallback_current, tuple):
                        raise RuntimeError("GRBL did not report MPos for the sensor-missing fallback")
                    fallback_delta = predicted_pogo - np.asarray(fallback_current[:2], dtype=float)
                    if float(np.linalg.norm(fallback_delta)) > 80.0:
                        raise RuntimeError("Sensor-missing fallback pogo move exceeded 80 mm")
                    self.cnc.move_relative_xy(
                        float(fallback_delta[0]),
                        float(fallback_delta[1]),
                        self.config.motion.xy_feed_mm_min,
                    )
                    sensor_xy = (float(predicted_sensor[0]), float(predicted_sensor[1]))
                    pogo_xy = predicted_pogo
                    fitted_origin, fitted_right, fitted_up = fit_origin, fit_right, fit_up
                else:
                    centered_status = self.cnc.query_status()
                    centered = centered_status.get("MPos")
                    if not isinstance(centered, tuple):
                        raise RuntimeError("GRBL did not report MPos after sensor centering")
                    sensor_xy = (float(centered[0]), float(centered[1]))
                    observations[(column, row)] = sensor_xy
                    fitted_origin, fitted_right, fitted_up = estimate_sheet_lattice(
                        observations, nominal_right, nominal_up
                    )
                    self.cnc.move_relative_xy(
                        flash_offset[0], flash_offset[1], self.config.motion.xy_feed_mm_min
                    )
                    pogo_xy = np.asarray(sensor_xy, dtype=float) + np.asarray(flash_offset, dtype=float)
                    camera_centered = True
            else:
                extrapolation_reason = "camera center is outside the reachable area"
                sensor_xy = (float(predicted_sensor[0]), float(predicted_sensor[1]))
                pogo_xy = predicted_pogo
                fitted_origin, fitted_right, fitted_up = fit_origin, fit_right, fit_up
            final = self.cnc.query_status().get("MPos")
            if not isinstance(final, tuple):
                raise RuntimeError("GRBL did not report MPos at the pogo position")
            return {
                "index": target_index,
                "column": column,
                "row": row,
                "camera_centered": camera_centered,
                "extrapolation_reason": extrapolation_reason,
                "centering": centering,
                "sensor_xy": sensor_xy,
                "pogo_xy": (float(pogo_xy[0]), float(pogo_xy[1])),
                "final_mpos": tuple(float(value) for value in final),
                "observations": observations,
                "fitted_right": (float(fitted_right[0]), float(fitted_right[1])),
                "fitted_up": (float(fitted_up[0]), float(fitted_up[1])),
            }

        def done(result: dict[str, object]) -> None:
            index = int(result["index"])
            slot_column = int(result["column"])
            slot_row = int(result["row"])
            updated = result["observations"]
            assert isinstance(updated, dict)
            self.flash_sequence_observations = updated
            self.flash_sequence_index = index
            final_mpos = result["final_mpos"]
            assert isinstance(final_mpos, tuple)
            self.flash_sequence_actual_positions[(slot_column, slot_row)] = (
                float(final_mpos[0]), float(final_mpos[1]), float(final_mpos[2])
            )
            if result["camera_centered"]:
                centered_label = "CV centered (20-frame verification)"
            elif camera_reachable:
                centered_label = "sensor not detected; fitted-pogo fallback"
            else:
                centered_label = "camera-unreachable fitted-pogo fallback"
            self.pcb_vision_var.set(
                f"Sheet {self.flash_sequence_sheet} at flash {index + 1}/20 — "
                f"C{slot_column + 1}/R{slot_row + 1} pogo XY "
                f"({centered_label}). Lower Z to inspect, raise to {self.VISION_Z_MM:+.1f}, then press Next Flash."
            )
            self.operation_var.set(
                f"At C{slot_column + 1}/R{slot_row + 1} pogo XY — {centered_label}"
            )
            self._save_flash_sequence_map(final_mpos, checkpoint_reason="next_flash")
            self._queue_log(
                f"SHEET {self.flash_sequence_sheet} NEXT complete: flash {index + 1}/20 "
                f"C{slot_column + 1}/R{slot_row + 1}; "
                f"pogo MPos {result['final_mpos']}"
            )
            if index == len(self.flash_sequence_route) - 1:
                self.pcb_vision_var.set(
                    f"Sheet {self.flash_sequence_sheet} sequence complete: all 20 slots visited"
                )
            self._update_button_states()

        mode = "CV center or fitted-pogo fallback" if camera_reachable else "direct extrapolated pogo"
        self._run_task(
            f"Next flash {target_index + 1}/20: C{column + 1}/R{row + 1} ({mode})",
            operation,
            done,
        )

    def _observe_sensor_at_machine_offset(
        self,
        offset_xy_mm: tuple[float, float],
    ) -> bool:
        """Check for one verified sensor at a known offset without moving."""
        if self.xy_motion_calibration is None:
            raise RuntimeError("Camera motion calibration is unavailable")
        frame_size = self.preview_frame_size or (
            int(self.config.camera.width),
            int(self.config.camera.height),
        )
        reference = np.asarray(self._pcb_reference_px(frame_size), dtype=float)
        matrix = np.asarray(self.xy_motion_calibration.pixel_to_head_mm, dtype=float)
        expected = reference - np.linalg.solve(matrix, np.asarray(offset_xy_mm, dtype=float))
        if not (8.0 <= expected[0] <= frame_size[0] - 8.0):
            raise RuntimeError(
                "The next horizontal sensor pitch falls outside the camera frame; "
                "edge walking cannot verify it safely."
            )
        if not (8.0 <= expected[1] <= frame_size[1] - 8.0):
            raise RuntimeError(
                "The next vertical sensor pitch falls outside the camera frame; "
                "edge walking cannot verify it safely."
            )
        try:
            self._observe_stable_pcb_target(
                expected_px=(float(expected[0]), float(expected[1])),
                frame_count=30,
                allow_isolated_near_expected=False,
                fallback_pitch_px=(0.0, 0.0),
                settle_frame_count=8,
                allow_isolated_anywhere=True,
                minimum_locked_frames=6,
            )
            return True
        except RuntimeError as exc:
            message = str(exc)
            if "not stable enough" in message or "identity changed" in message:
                return False
            raise

    def _walk_to_bottom_left_sensor(
        self,
        initial_centering: dict[str, object],
    ) -> dict[str, object]:
        """Walk through visually confirmed neighbors to the 2-column grid's bottom-left."""
        down_step = self._selected_grid_step("y")
        right_step = self._selected_grid_step("x")
        left_step = (-right_step[0], -right_step[1])
        final_centering = initial_centering
        down_moves = 0

        # Ten rows have at most nine downward neighbors. Each neighbor is seen
        # and locked before its nominal move is issued; absence means stop.
        for _ in range(9):
            if not self._observe_sensor_at_machine_offset(down_step):
                break
            self.cnc.clear_cancel()
            self.cnc.move_relative_xy(
                down_step[0], down_step[1], self.config.motion.xy_feed_mm_min
            )
            final_centering = self._center_pcb_target_operation(
                6.0,
                positive_y_limit_mm=6.0,
                allow_isolated_near_reference=True,
            )
            down_moves += 1
            self._queue_log(f"EDGE WALK: confirmed sensor {down_moves} row(s) down")

        moved_left = False
        # The commissioned sheet has exactly two columns. Only cross left when
        # that companion sensor is already verified in the current frame.
        if self._observe_sensor_at_machine_offset(left_step):
            self.cnc.clear_cancel()
            self.cnc.move_relative_xy(
                left_step[0], left_step[1], self.config.motion.xy_feed_mm_min
            )
            final_centering = self._center_pcb_target_operation(
                6.0,
                positive_y_limit_mm=6.0,
                allow_isolated_near_reference=True,
            )
            moved_left = True
            self._queue_log("EDGE WALK: confirmed and centered the left-column sensor")
        else:
            self._queue_log("EDGE WALK: no verified sensor to the left; already in left column")

        return {
            "down_moves": down_moves,
            "moved_left": moved_left,
            "final_centering": final_centering,
        }

    def _query_idle_mpos(self) -> tuple[float, float, float]:
        status = self.cnc.query_status()
        if str(status.get("state")) != "Idle":
            raise RuntimeError(f"GRBL must be Idle to record a position; state={status.get('state')}")
        mpos = status.get("MPos")
        if not isinstance(mpos, tuple) or len(mpos) < 3:
            raise RuntimeError("GRBL did not report a complete machine position")
        return float(mpos[0]), float(mpos[1]), float(mpos[2])

    def _store_sensor_position(self, mpos: tuple[float, float, float]) -> None:
        self.sensor_flash_record = {
            "coordinate_space": "GRBL MPos",
            "sensor_position_mpos_mm": list(mpos),
            "flash_position_mpos_mm": None,
            "sensor_to_flash_xy_mm": None,
            "status": "position_1_recorded",
        }
        self._save_sensor_flash_record()
        self.sensor_flash_var.set(self._sensor_flash_status_text())
        self._update_button_states()
        self._queue_log(
            f"POSITION 1 sensor center recorded at MPos X{mpos[0]:+.3f} Y{mpos[1]:+.3f}"
        )

    def _record_sensor_position(self) -> None:
        self._run_task(
            "Recording sensor Position 1",
            self._query_idle_mpos,
            self._store_sensor_position,
        )

    def _record_flash_position(self) -> None:
        sensor = self.sensor_flash_record.get("sensor_position_mpos_mm")
        if not isinstance(sensor, list) or len(sensor) < 2:
            messagebox.showerror("Position 1 missing", "Record the centered sensor position first.")
            return

        def done(mpos: tuple[float, float, float]) -> None:
            offset = [mpos[0] - float(sensor[0]), mpos[1] - float(sensor[1])]
            self.sensor_flash_record.update(
                {
                    "flash_position_mpos_mm": list(mpos),
                    "sensor_to_flash_xy_mm": offset,
                    "status": "offset_recorded",
                }
            )
            self._save_sensor_flash_record()
            self.sensor_flash_var.set(self._sensor_flash_status_text())
            self._queue_log(
                f"SENSOR→FLASH offset recorded: X{offset[0]:+.3f} Y{offset[1]:+.3f} mm"
            )

        self._run_task(
            "Recording pogo-aligned flash position",
            self._query_idle_mpos,
            done,
        )

    def _test_sensor_to_pogo_offset(self) -> None:
        raw_offset = self.sensor_flash_record.get("sensor_to_flash_xy_mm")
        if not isinstance(raw_offset, list) or len(raw_offset) < 2:
            messagebox.showerror("Flash offset missing", "Record a sensor-to-pogo offset first.")
            return
        offset = (float(raw_offset[0]), float(raw_offset[1]))
        if float(np.hypot(*offset)) > 80.0:
            messagebox.showerror(
                "Flash offset rejected",
                f"The saved XY offset is {float(np.hypot(*offset)):.1f} mm, above the 80 mm safety cap.",
            )
            return
        if not messagebox.askyesno(
            "Test sensor-to-pogo offset",
            f"Place one sensor in the camera view. The machine will move to Vision Z "
            f"{self.VISION_Z_MM:+.1f} mm, precisely center the nearest sensor, then move "
            f"X{offset[0]:+.3f} Y{offset[1]:+.3f} mm to the pogo position.\n\n"
            "No Z contact or flashing command will occur. Continue?",
            icon=messagebox.WARNING,
        ):
            return
        self._invalidate_flash_sequence("standalone sensor-to-pogo test")
        self.pcb_target_centered = False

        def operation() -> dict[str, object]:
            self.cnc.clear_cancel()
            self.cnc.move_z(self.VISION_Z_MM, self.config.motion.z_feed_mm_min)
            centering = self._center_pcb_target_operation(
                maximum_total_mm=30.0,
                positive_y_limit_mm=30.0,
                allow_isolated_anywhere=True,
                high_precision=True,
            )
            sensor_mpos = self.cnc.query_status().get("MPos")
            if not isinstance(sensor_mpos, tuple):
                raise RuntimeError("GRBL did not report MPos after sensor centering")
            self.cnc.move_relative_xy(offset[0], offset[1], self.config.motion.xy_feed_mm_min)
            pogo_mpos = self.cnc.query_status().get("MPos")
            if not isinstance(pogo_mpos, tuple):
                raise RuntimeError("GRBL did not report MPos after the pogo-offset move")
            return {
                "centering": centering,
                "sensor_mpos": tuple(float(value) for value in sensor_mpos),
                "pogo_mpos": tuple(float(value) for value in pogo_mpos),
            }

        def done(result: dict[str, object]) -> None:
            sensor_mpos = result["sensor_mpos"]
            pogo_mpos = result["pogo_mpos"]
            centering = result["centering"]
            assert isinstance(sensor_mpos, tuple)
            assert isinstance(pogo_mpos, tuple)
            assert isinstance(centering, dict)
            self.sensor_flash_record.update(
                {
                    "coordinate_space": "GRBL MPos",
                    "sensor_position_mpos_mm": list(sensor_mpos),
                    "flash_position_mpos_mm": list(pogo_mpos),
                    "sensor_to_flash_xy_mm": list(offset),
                    "status": "offset_test_at_pogo_xy",
                }
            )
            self._save_sensor_flash_record()
            self.sensor_flash_var.set(self._sensor_flash_status_text())
            self.pcb_vision_var.set(
                f"Offset test complete — at pogo XY using X{offset[0]:+.3f}, Y{offset[1]:+.3f} mm"
            )
            self.operation_var.set("Sensor-to-pogo offset test complete; at pogo XY")
            self._queue_log(
                f"OFFSET TEST complete: sensor {sensor_mpos}, pogo {pogo_mpos}, "
                f"centering error {centering['error_px']} px"
            )
            self._update_button_states()

        self._run_task("Testing sensor-to-pogo offset", operation, done)

    def _center_nearest_sensor_precisely(self) -> None:
        if not messagebox.askyesno(
            "Center nearest sensor",
            f"The machine will move to Vision Z {self.VISION_Z_MM:+.1f} mm and precisely center "
            "the nearest visible sensor. It will stop at the sensor center without applying the pogo offset.\n\n"
            "No Z contact or flashing command will occur. Continue?",
            icon=messagebox.WARNING,
        ):
            return
        self._invalidate_flash_sequence("standalone nearest-sensor centering")
        self.pcb_target_centered = False

        def operation() -> dict[str, object]:
            self.cnc.clear_cancel()
            self.cnc.move_z(self.VISION_Z_MM, self.config.motion.z_feed_mm_min)
            centering = self._center_pcb_target_operation(
                maximum_total_mm=30.0,
                positive_y_limit_mm=30.0,
                allow_isolated_anywhere=True,
                high_precision=True,
            )
            sensor_mpos = self.cnc.query_status().get("MPos")
            if not isinstance(sensor_mpos, tuple):
                raise RuntimeError("GRBL did not report MPos after sensor centering")
            return {
                "centering": centering,
                "sensor_mpos": tuple(float(value) for value in sensor_mpos),
            }

        def done(result: dict[str, object]) -> None:
            centering = result["centering"]
            sensor_mpos = result["sensor_mpos"]
            assert isinstance(centering, dict)
            assert isinstance(sensor_mpos, tuple)
            self.pcb_target_centered = True
            self.pcb_vision_var.set(
                f"Nearest sensor centered at MPos X{sensor_mpos[0]:+.3f}, Y{sensor_mpos[1]:+.3f}; "
                f"camera error {centering['error_px']} px"
            )
            self.operation_var.set("Nearest sensor centered; pogo offset not applied")
            self._queue_log(
                f"CENTER NEAREST complete: sensor {sensor_mpos}, error {centering['error_px']} px"
            )
            self._update_button_states()

        self._run_task("Precisely centering nearest sensor", operation, done)

    def _hold(self) -> None:
        try:
            if not self.automatic_run_in_progress:
                return
            self.automatic_pause_requested.set()
            self.program_paused = True
            self.paused_intervention_ready = False
            self.operation_var.set("Pausing at the next safe retracted boundary")
            self._update_button_states()
        except Exception as exc:
            self._show_error(exc)

    def _resume(self) -> None:
        if not self.busy:
            self._resume_saved_flash_sequence()
            return
        try:
            status = self.cnc.query_status()
            if str(status.get("state", "")).startswith("Hold"):
                self.cnc.resume()
            self.automatic_pause_requested.clear()
            with self.automatic_pause_condition:
                self.automatic_pause_condition.notify_all()
            self.program_paused = False
            self.paused_intervention_ready = False
            self.operation_var.set("Automatic run resumed")
            self._update_button_states()
        except Exception as exc:
            self._show_error(exc)

    def _cancel(self) -> None:
        self.program_paused = False
        self.paused_intervention_ready = False
        if self.reflash_in_progress:
            self.reflash_batch_queue.clear()
            self.automatic_cancel_requested.set()
            self.factory_programmer.cancel_active()
            try:
                self.cnc.cancel_motion()
            finally:
                self.operation_var.set(
                    "Cancelling selected-PCB reflash — safe retract and failed status pending"
                )
            return
        if self.automatic_run_in_progress:
            self.automatic_cancel_requested.set()
            self.automatic_pause_requested.clear()
            with self.automatic_pause_condition:
                self.automatic_pause_condition.notify_all()
            self.factory_programmer.cancel_active()
            try:
                self.cnc.cancel_motion()
            finally:
                try:
                    status = self.cnc.query_status()
                    mpos = status.get("MPos")
                    current = (
                        tuple(float(value) for value in mpos[:3])
                        if isinstance(mpos, tuple) and len(mpos) >= 3
                        else None
                    )
                except Exception:
                    current = None
                self._pause_factory_run(
                    "interrupted", "Cancel requested; current PCB remains unfinished", current
                )
                self.operation_var.set("Cancelling production run — current PCB remains unfinished")
            return
        cancelling_keyboard_jog = self.keyboard_jogging
        self.held_jog_key = None
        self._clear_keyboard_input_state()
        try:
            self._publish_keyboard_jog_stop_request(cancel_active=cancelling_keyboard_jog)
            self._invalidate_pcb_target_tracking("motion cancelled")
            self._invalidate_flash_sequence("motion cancelled")
            if cancelling_keyboard_jog:
                self.keyboard_jogging = False
                self.keyboard_enabled = True
                self.operation_var.set("Keyboard jog cancelled — keys remain enabled")
            else:
                self.cnc.cancel_motion()
                self.operation_var.set("Motion cancelled")
            self._refresh_keyboard_focus_status()
        except Exception as exc:
            self._show_error(exc)

    def _cancel_from_key(self, event: tk.Event) -> str | None:
        if not self.cnc.connected:
            return None
        self._cancel()
        return "break"

    def _invalidate_xy_calibration(self) -> None:
        self.xy_session_active = False
        self.calibration_status_var.set(
            f"Calibration needed — place ArUco ID {self.ARUCO_MARKER_ID} in view and press Calibrate"
        )
        self.z_homed_session = False
        self.z_work_offset_mpos_mm = None
        self.z_reference_var.set(
            "XY NOT INITIALIZED — ArUco initialization will home Z automatically"
        )
        self.keyboard_enabled = False
        self.held_jog_key = None
        self._clear_keyboard_input_state()
        self._publish_keyboard_jog_stop_request(cancel_active=False)
        self.keyboard_jogging = False
        self.qr1_head_center_xy = None
        self._invalidate_flash_sequence("XY reference invalidated", update_status=False)
        self.recording_start_mpos = None
        self.recording_axis = None
        self.recording_intervals = None
        self.pcb_target_centered = False
        self.pcb_vision_row_steps = 0
        self.pcb_vision_column_steps = 0
        self.pcb_grid_map = None
        self.pcb_upper_survey = None
        self.pcb_vision_var.set("Sensor vision: ready to start")
        self.pcb_map_var.set("2×10 map: upper survey pose not confirmed")
        self.recording_var.set("Grid recorder ready; ArUco origin is not required")
        self.tray_calibrations.clear()
        self.xy_status_var.set("ArUco origin not recorded")
        self.live_xy_var.set("ArUco Local XY: origin not set")
        self.transform_vars["A"].set("Not centered")
        self.transform_vars["B"].set("Not calibrated")
        if hasattr(self, "residual_tree"):
            for item in self.residual_tree.get_children():
                self.residual_tree.delete(item)
        self._update_button_states()

    def _invalidate_flash_sequence(self, reason: str, update_status: bool = True) -> None:
        was_active = self.flash_sequence_index is not None
        self.flash_sequence_index = None
        self.flash_sequence_aruco_origin = None
        self.flash_sequence_observations = {}
        self.flash_sequence_actual_positions = {}
        if was_active:
            self._queue_log(f"FLASH POSITION SEQUENCE invalidated: {reason}")
            if update_status:
                self.pcb_vision_var.set(f"Flash position sequence invalidated by {reason}; restart at ArUco ID 2")

    def _invalidate_pcb_target_tracking(self, reason: str) -> None:
        if self.pcb_target_centered:
            self.pcb_vision_var.set(f"Sensor vision: tracking invalidated by {reason}")
        self.pcb_target_centered = False
        self.pcb_upper_survey = None
        if self.pcb_grid_map is None:
            self.pcb_map_var.set(f"2×10 map: upper survey invalidated by {reason}")

    def _clear_qr1_origin(self) -> None:
        self._invalidate_xy_calibration()
        self._queue_log("ArUco session origin cleared")

    def _set_current_xy_origin(self) -> None:
        if not self.z_homed_session:
            messagebox.showerror("Z not homed", "Complete Z homing before setting the XY origin.")
            return
        try:
            status = self.cnc.query_status()
            position = status.get("MPos")
            if not isinstance(position, tuple) or str(status["state"]) != "Idle":
                raise RuntimeError(f"GRBL must be Idle with MPos available; state={status['state']}")
        except Exception as exc:
            self._show_error(exc)
            return
        origin = (float(position[0]), float(position[1]))
        self.qr1_head_center_xy = origin
        self.recording_start_mpos = None
        self.recording_axis = None
        self.recording_intervals = None
        self.xy_status_var.set(f"Manual ArUco origin recorded at MPos ({origin[0]:.3f}, {origin[1]:.3f}) mm")
        self.live_xy_var.set("ArUco Local XY: X +0.000 mm   Y +0.000 mm")
        self.transform_vars["A"].set(f"local (0,0) at MPos ({origin[0]:.3f}, {origin[1]:.3f})")
        self.recording_var.set(
            f"Grid recorder ready | saved X trials: {len(self.grid_step_records['x'])}, "
            f"Y trials: {len(self.grid_step_records['y'])}"
        )
        self._queue_log(
            f"Set current MPos X{origin[0]:.3f} Y{origin[1]:.3f} as ArUco origin"
        )
        self._update_button_states()

    def _start_displacement_record(self) -> None:
        origin = self.qr1_head_center_xy
        try:
            status = self.cnc.query_status()
            position = status.get("MPos")
            if not isinstance(position, tuple) or str(status["state"]) != "Idle":
                raise RuntimeError(f"GRBL must be Idle with MPos available; state={status['state']}")
        except Exception as exc:
            self._show_error(exc)
            return
        axis = "x" if self.measurement_axis_var.get().startswith("X") else "y"
        intervals = int(self.measurement_intervals_var.get())
        self.recording_start_mpos = (float(position[0]), float(position[1]))
        self.recording_axis = axis
        self.recording_intervals = intervals
        if origin is None:
            self.recording_var.set(
                f"Recording {axis.upper()} over {intervals} interval(s) from MPos "
                f"({self.recording_start_mpos[0]:+.3f}, {self.recording_start_mpos[1]:+.3f}) mm"
            )
        else:
            local = (self.recording_start_mpos[0] - origin[0], self.recording_start_mpos[1] - origin[1])
            self.recording_var.set(
                f"Recording {axis.upper()} over {intervals} interval(s) from local "
                f"({local[0]:+.3f}, {local[1]:+.3f}) mm"
            )
        self._update_button_states()

    def _end_displacement_record(self) -> None:
        start = self.recording_start_mpos
        axis = self.recording_axis
        recorded_intervals = self.recording_intervals
        origin = self.qr1_head_center_xy
        if start is None or axis is None or recorded_intervals is None:
            return
        try:
            status = self.cnc.query_status()
            position = status.get("MPos")
            if not isinstance(position, tuple) or str(status["state"]) != "Idle":
                raise RuntimeError(f"GRBL must be Idle with MPos available; state={status['state']}")
        except Exception as exc:
            self._show_error(exc)
            return
        end = (float(position[0]), float(position[1]))
        raw_delta = (end[0] - start[0], end[1] - start[1])
        raw_magnitude = (raw_delta[0] ** 2 + raw_delta[1] ** 2) ** 0.5
        if raw_magnitude < 0.05:
            messagebox.showerror("Measurement too small", "Move to an adjacent pad before ending the recording.")
            return
        intervals = recorded_intervals
        delta, reversed_direction = self._canonical_grid_vector(axis, raw_delta, intervals)
        magnitude = (delta[0] ** 2 + delta[1] ** 2) ** 0.5
        record = {
            "axis": axis,
            "interval_count": intervals,
            "start_mpos_xy_mm": start,
            "end_mpos_xy_mm": end,
            "start_local_xy_mm": None if origin is None else (start[0] - origin[0], start[1] - origin[1]),
            "end_local_xy_mm": None if origin is None else (end[0] - origin[0], end[1] - origin[1]),
            "raw_span_vector_machine_xy_mm": raw_delta,
            "raw_span_magnitude_mm": raw_magnitude,
            "step_vector_machine_xy_mm": delta,
            "magnitude_mm": magnitude,
            "reversed_to_canonical_direction": reversed_direction,
            "canonical_direction": "machine-right" if axis == "x" else "machine-down",
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        self.grid_step_records[axis].append(record)
        self.recording_start_mpos = None
        self.recording_axis = None
        self.recording_intervals = None
        x_trials = self.grid_step_records["x"]
        y_trials = self.grid_step_records["y"]
        x_record = self._summarize_grid_trials(x_trials)
        y_record = self._summarize_grid_trials(y_trials)
        payload = {
            "sheet": 1,
            "session_only_qr_origin_mpos_xy_mm": origin,
            "measurement_note": "Raw spans are divided by interval_count and direction-normalized before averaging.",
            "x_grid_trials": x_trials,
            "y_grid_trials": y_trials,
            "x_grid_step": x_record,
            "y_grid_step": y_record,
            "grid_formula": "machine_xy = test_start + column*x_grid_step.selected_step_vector_machine_xy_mm + row*y_grid_step.selected_step_vector_machine_xy_mm",
        }
        plan_path = self.config_path.parent / "sheet1_grid_plan.json"
        plan_path.write_text(json.dumps(payload, indent=2) + "\n")
        counts = f"X trials: {len(x_trials)}, Y trials: {len(y_trials)}"
        self.recording_var.set(
            f"Saved {axis.upper()} per-step Δ({delta[0]:+.3f}, {delta[1]:+.3f}) mm "
            f"from {intervals} interval(s) | {counts}"
        )
        self._queue_log(f"Saved Sheet 1 {axis.upper()} grid step to {plan_path}")
        self._update_button_states()

    @staticmethod
    def _canonical_grid_vector(
        axis: str, raw_delta: tuple[float, float], intervals: int
    ) -> tuple[tuple[float, float], bool]:
        if intervals < 1:
            raise ValueError("Grid measurement interval count must be at least 1")
        vector = (raw_delta[0] / intervals, raw_delta[1] / intervals)
        reverse = (axis == "x" and vector[0] < 0) or (axis == "y" and vector[1] > 0)
        return ((-vector[0], -vector[1]) if reverse else vector), reverse

    @staticmethod
    def _summarize_grid_trials(trials: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not trials:
            return None
        dx_values = [float(trial["step_vector_machine_xy_mm"][0]) for trial in trials]
        dy_values = [float(trial["step_vector_machine_xy_mm"][1]) for trial in trials]
        magnitudes = [float(trial["magnitude_mm"]) for trial in trials]
        average_vector = [fmean(dx_values), fmean(dy_values)]
        return {
            "trial_count": len(trials),
            "average_step_vector_machine_xy_mm": average_vector,
            "average_magnitude_mm": fmean(magnitudes),
            "component_population_stddev_mm": [pstdev(dx_values), pstdev(dy_values)],
            "magnitude_population_stddev_mm": pstdev(magnitudes),
            "selected_step_vector_machine_xy_mm": average_vector,
            "selected_magnitude_mm": (average_vector[0] ** 2 + average_vector[1] ** 2) ** 0.5,
            "selection_reason": "Average of all interval-normalized, direction-normalized trials.",
        }

    def _record_z_level(self, level: str) -> None:
        if not self.z_homed_session or self.z_work_offset_mpos_mm is None:
            messagebox.showerror("Z not homed", "Home Z in this app session before recording Z levels.")
            return
        try:
            status = self.cnc.query_status()
            mpos = status.get("MPos")
            if not isinstance(mpos, tuple) or str(status["state"]) != "Idle":
                raise RuntimeError(f"GRBL must be Idle with MPos available; state={status['state']}")
        except Exception as exc:
            self._show_error(exc)
            return
        work_z = float(mpos[2]) - self.z_work_offset_mpos_mm
        self.z_level_records[level] = {
            "work_z_mm": work_z,
            "mpos_z_mm": float(mpos[2]),
            "recorded_after_z_homing": True,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        payload = {
            "coordinate_reference": "Work Z; the upward limit-switch trigger is Z=0 and positions below it are negative.",
            "levels": self.z_level_records,
        }
        path = self.config_path.parent / "sheet1_z_levels.json"
        path.write_text(json.dumps(payload, indent=2) + "\n")
        self.z_levels_var.set(self._z_levels_status_text())
        label = "Y-Travel Safe" if level == "y_travel_safe" else level.title()
        self.operation_var.set(f"Recorded {label} Z at {work_z:+.3f} mm")
        self._queue_log(f"Saved Sheet 1 {label} Z {work_z:+.3f} mm to {path}")

    def _ensure_vision_z(self) -> None:
        """Raise to the commissioned camera height before any Next Flash XY move."""
        if not self.z_homed_session or self.z_work_offset_mpos_mm is None:
            raise RuntimeError("Home Z in this app session before moving to Vision Z.")
        status = self.cnc.query_status()
        mpos = status.get("MPos")
        if not isinstance(mpos, tuple) or str(status["state"]) != "Idle":
            raise RuntimeError(f"GRBL must be Idle with MPos available; state={status['state']}")
        work_z = float(mpos[2]) - self.z_work_offset_mpos_mm
        if abs(work_z - self.VISION_Z_MM) > 0.35:
            self._queue_log(
                f"NEXT: raising Z from {work_z:+.3f} to Vision Z {self.VISION_Z_MM:+.3f} mm"
            )
            self.cnc.move_z(self.VISION_Z_MM, self.config.motion.z_feed_mm_min)
        else:
            self._queue_log(f"NEXT: Z already at Vision Z ({work_z:+.3f} mm)")
        self._require_vision_z()

    def _move_to_vision_z(self) -> None:
        if not self.z_homed_session:
            messagebox.showerror("Z not homed", "Home Z in this app session before moving to Vision Z.")
            return

        def operation() -> tuple[float, float, float]:
            self.cnc.move_z(self.VISION_Z_MM, self.config.motion.z_feed_mm_min)
            return self._checkpoint_live_machine_position("return_vision_z")

        self._run_task(
            f"Moving to fixed Vision Z {self.VISION_Z_MM:+.3f} mm",
            operation,
        )

    def _require_vision_z(self) -> None:
        if not self.z_homed_session or self.z_work_offset_mpos_mm is None:
            raise RuntimeError("Home Z in this app session before PCB vision motion.")
        status = self.cnc.query_status()
        mpos = status.get("MPos")
        if not isinstance(mpos, tuple) or str(status["state"]) != "Idle":
            raise RuntimeError(f"GRBL must be Idle with MPos available; state={status['state']}")
        work_z = float(mpos[2]) - self.z_work_offset_mpos_mm
        if abs(work_z - self.VISION_Z_MM) > 0.35:
            raise RuntimeError(
                f"Move to Vision Z first. Current work Z is {work_z:+.3f} mm; "
                f"required {self.VISION_Z_MM:+.3f} mm."
            )

    def _selected_grid_step(self, axis: str) -> tuple[float, float]:
        summary = self._summarize_grid_trials(self.grid_step_records[axis])
        if summary is None:
            raise RuntimeError(f"No {axis.upper()} grid step has been recorded.")
        vector = summary["selected_step_vector_machine_xy_mm"]
        return float(vector[0]), float(vector[1])

    @staticmethod
    def _usable_centering_alignment(
        error_px: np.ndarray,
        pixel_to_head_mm: np.ndarray,
        scale: float,
        *,
        high_precision: bool,
    ) -> tuple[bool, float]:
        """Return whether a verified target is close enough to use safely.

        The sub-pixel target remains the normal convergence goal.  This wider
        machine-space tolerance is used only after a correction has already
        been made and the next stable multi-frame observation jitters in the
        wrong direction.  It prevents harmless camera/exposure noise from
        pausing production while retaining the runaway/target-swap guard for
        a materially off-center observation.
        """
        machine_error_mm = float(
            np.linalg.norm((pixel_to_head_mm @ error_px) * scale)
        )
        limit_mm = 0.50 if high_precision else 0.80
        return machine_error_mm <= limit_mm, machine_error_mm

    def _observe_stable_pcb_target(
        self,
        expected_px: tuple[float, float] | None = None,
        frame_count: int = 18,
        allow_isolated_near_expected: bool = False,
        fallback_pitch_px: tuple[float, float] | None = None,
        settle_frame_count: int | None = None,
        expected_sheet_column: int | None = None,
        allow_isolated_anywhere: bool = False,
        minimum_locked_frames: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int], int, int]:
        points: list[tuple[float, float]] = []
        pitch_vectors: list[tuple[float, float]] = []
        column_indices: list[int] = []
        detected_column_counts: list[int] = []
        frame_size: tuple[int, int] | None = None
        settle_frames = (
            max(5, self.config.camera.settle_frames)
            if settle_frame_count is None
            else max(5, settle_frame_count)
        )
        for _ in range(settle_frames):
            self.camera.read()
        for _ in range(frame_count):
            frame = self.camera.read()
            frame_size = (int(frame.shape[1]), int(frame.shape[0]))
            reference = np.asarray(
                expected_px
                if expected_px is not None
                else self._pcb_reference_px((frame.shape[1], frame.shape[0])),
                dtype=float,
            )
            candidates = detect_white_rectangle_candidates(frame)
            # Standalone centering is deliberately independent of grid fitting:
            # verified sensor appearance
            # and distance to the reference are the only selection inputs.
            # Grid fitting is reserved for later mapping/tilt work.
            standalone_selection = allow_isolated_near_expected or allow_isolated_anywhere
            grids = () if standalone_selection else find_vertical_rectangle_grids(candidates, frame.shape)
            choices: list[tuple[object, object | None, int]] = []
            if standalone_selection:
                eligible = prefer_standalone_sensor_candidates(candidates)
                if expected_sheet_column is not None:
                    eligible = tuple(
                        rectangle
                        for rectangle in eligible
                        if candidate_matches_sheet_column(
                            rectangle, candidates, expected_sheet_column, frame.shape
                        )
                    )
                nearest = nearest_standalone_sensor(eligible, reference)
                if nearest is None or float(
                    np.linalg.norm(np.asarray(nearest.center_px, dtype=float) - reference)
                ) > 75.0:
                    if expected_px is not None or allow_isolated_near_expected:
                        recovered = detect_exposure_tolerant_sensor_near(frame, reference)
                        if recovered is not None:
                            nearest = recovered
                if nearest is not None:
                    choices = [(nearest, None, -1)]
            else:
                choices = [
                    (rectangle, grid, column_index)
                    for column_index, grid in enumerate(grids)
                    for rectangle in grid.rectangles
                    if expected_sheet_column is None
                    or candidate_matches_sheet_column(
                        rectangle, candidates, expected_sheet_column, frame.shape
                    )
                ]
            # At the sheet extremes only one or two physical rows remain in
            # frame, so a three-member lattice cannot exist.  An isolated
            # housing is accepted only for an automated map approach, where
            # the nominal machine move has already placed the intended target
            # close to the expected pixel.  The strict housing appearance
            # filter and 75 px proximity gate still reject unrelated features.
            if (
                not choices
                and (allow_isolated_near_expected or allow_isolated_anywhere)
                and fallback_pitch_px is not None
            ):
                isolated_candidates = candidates
                if allow_isolated_anywhere:
                    isolated_candidates = prefer_standalone_sensor_candidates(candidates)
                choices = [
                    (rectangle, None, -1)
                    for rectangle in isolated_candidates
                    if expected_sheet_column is None
                    or candidate_matches_sheet_column(
                        rectangle, candidates, expected_sheet_column, frame.shape
                    )
                ]
            if not choices:
                continue
            rectangle, grid, column_index = min(
                choices,
                key=lambda item: float(np.linalg.norm(np.asarray(item[0].center_px) - reference)),
            )
            distance_from_expected = float(
                np.linalg.norm(np.asarray(rectangle.center_px, dtype=float) - reference)
            )
            gate_first_isolated = allow_isolated_near_expected and not allow_isolated_anywhere
            if (
                expected_px is not None or gate_first_isolated
            ) and distance_from_expected > 75.0:
                continue
            points.append(rectangle.center_px)
            column_indices.append(column_index)
            detected_column_counts.append(len(grids))
            if grid is None:
                pitch_vectors.append(fallback_pitch_px)
            else:
                pitch_vectors.append(
                    (grid.line_dx_per_y * grid.row_pitch_px, grid.row_pitch_px)
                )
        required_locks = (
            max(6, frame_count // 3)
            if minimum_locked_frames is None
            else max(4, minimum_locked_frames)
        )
        if frame_size is None or len(points) < required_locks:
            raise SensorDetectionError(
                f"Standalone sensor was not stable enough ({len(points)}/{frame_count} locked frames)."
            )
        point_array = np.asarray(points, dtype=float)
        median = np.median(point_array, axis=0)
        # If glare temporarily hides the chosen row, nearest-target selection can
        # land one pitch away. Remove those samples before final averaging.
        distances = np.linalg.norm(point_array - median, axis=1)
        inliers = distances <= 45.0
        if int(np.count_nonzero(inliers)) < required_locks:
            raise SensorDetectionError("Sensor identity changed between frames; motion was not started.")
        center = np.median(point_array[inliers], axis=0)
        pitch = np.median(np.asarray(pitch_vectors, dtype=float)[inliers], axis=0)
        inlier_columns = [
            column_indices[index] for index, is_inlier in enumerate(inliers) if is_inlier
        ]
        inlier_column_counts = [
            detected_column_counts[index] for index, is_inlier in enumerate(inliers) if is_inlier
        ]
        visible_column_count = max(set(inlier_column_counts), key=inlier_column_counts.count)
        column_index = max(set(inlier_columns), key=inlier_columns.count) if visible_column_count >= 2 else -1
        return center, pitch, frame_size, int(np.count_nonzero(inliers)), column_index

    def _center_pcb_target_operation(
        self,
        maximum_total_mm: float | None,
        positive_y_limit_mm: float = 0.75,
        allow_isolated_near_reference: bool = False,
        expected_sheet_column: int | None = None,
        allow_isolated_anywhere: bool = False,
        high_precision: bool = False,
        maximum_step_mm: float = 10.0,
    ) -> dict[str, object]:
        self._require_vision_z()
        if self.xy_motion_calibration is None:
            raise RuntimeError("A saved camera-motion matrix is required for PCB centering.")
        base_matrix = np.asarray(self.xy_motion_calibration.pixel_to_head_mm, dtype=float)
        isolated_direct_mode = allow_isolated_near_reference or allow_isolated_anywhere
        if isolated_direct_mode:
            # A standalone target uses the commissioned pixel-to-machine
            # transform directly; no PCB pitch or neighboring row is involved.
            known_pitch_mm: float | None = None
            fallback_pitch = np.zeros(2, dtype=float)
        else:
            down_step = np.asarray(self._selected_grid_step("y"), dtype=float)
            known_pitch_mm = float(np.linalg.norm(down_step))
            fallback_pitch = -np.linalg.solve(base_matrix, down_step)
        total = np.zeros(2, dtype=float)
        final_center = np.zeros(2, dtype=float)
        final_error = np.zeros(2, dtype=float)
        final_locks = 0
        scale = 1.0
        expected: tuple[float, float] | None = None
        previous_error_norm_px: float | None = None
        dynamic_total_limit_mm: float | None = None
        precision_confirmations = 0
        maximum_iterations = 14 if high_precision else (20 if maximum_total_mm is None else 7)

        for iteration in range(1, maximum_iterations + 1):
            observation: tuple[np.ndarray, np.ndarray, tuple[int, int], int, int] | None = None
            acquisition_error: RuntimeError | None = None
            isolated_mode = allow_isolated_near_reference or allow_isolated_anywhere
            acquisition_attempts = 2 if isolated_mode else 1
            for acquisition_attempt in range(1, acquisition_attempts + 1):
                try:
                    observation = self._observe_stable_pcb_target(
                        expected,
                        # Lighting changes from gantry motion make an individual
                        # USB-camera frame unreliable. A 20-frame confirmation
                        # was commissioned for automatic high-precision checks;
                        # the spatial and median/inlier identity gates still
                        # decide which housing may be used.
                        frame_count=20 if high_precision else (36 if isolated_mode else 18),
                        allow_isolated_near_expected=allow_isolated_near_reference,
                        fallback_pitch_px=(float(fallback_pitch[0]), float(fallback_pitch[1])),
                        # Automatic runs need a short exposure-settle window.
                        # Six discarded frames plus twelve measured frames is
                        # normally below one second while retaining a robust
                        # eight-frame lock requirement.
                        settle_frame_count=(
                            # A long XY transition changes the amount of white
                            # tray in view. Give the webcam about one second to
                            # settle autoexposure before judging PCB identity.
                            (30 if high_precision else 60)
                            if isolated_mode and iteration == 1
                            else None
                        ),
                        expected_sheet_column=expected_sheet_column,
                        allow_isolated_anywhere=allow_isolated_anywhere,
                        # Four mutually consistent detections inside the strict
                        # 75 px spatial prior are sufficient over the 20-frame
                        # exposure sample; the 45 px median/inlier gate still
                        # rejects row swaps and transient unrelated geometry.
                        minimum_locked_frames=4 if isolated_mode else None,
                    )
                    break
                except RuntimeError as exc:
                    acquisition_error = exc
                    if acquisition_attempt < acquisition_attempts:
                        self._queue_log(
                            f"PCB VISION: exposure/target reacquisition retry "
                            f"{acquisition_attempt + 1}/{acquisition_attempts}"
                        )
            if observation is None:
                assert acquisition_error is not None
                raise acquisition_error
            center, pitch, frame_size, locks, column_index = observation
            reference = np.asarray(self._pcb_reference_px(frame_size), dtype=float)
            error = reference - center
            if isolated_direct_mode:
                scale = 1.0
            else:
                predicted_pitch_move = base_matrix @ (-pitch)
                predicted_magnitude = float(np.linalg.norm(predicted_pitch_move))
                if predicted_magnitude <= 0 or known_pitch_mm is None:
                    raise RuntimeError("Invalid camera/grid scale while centering sensor.")
                scale = known_pitch_mm / predicted_magnitude
                if not 0.70 <= scale <= 1.30:
                    raise RuntimeError(f"PCB camera scale check failed (adaptive scale {scale:.3f}).")
            correction = (base_matrix @ error) * scale
            usable_alignment, alignment_error_mm = self._usable_centering_alignment(
                error,
                base_matrix,
                scale,
                high_precision=high_precision,
            )
            if high_precision:
                # The camera is closer than it was during the original motion
                # calibration. Conservative corrections avoid overshoot; the
                # closed-loop observations remove the remaining error.
                correction *= 0.65
            distance = float(np.linalg.norm(correction))
            error_norm_px = float(np.linalg.norm(error))
            converged = (
                abs(float(error[0])) <= (0.75 if high_precision else 2.0)
                and abs(float(error[1])) <= (1.0 if high_precision else 3.0)
            )
            if previous_error_norm_px is not None and not converged:
                increase_limit = 4.0 if high_precision else 8.0
                measurement_regressed = (
                    error_norm_px > previous_error_norm_px + increase_limit
                )
                if measurement_regressed:
                    if usable_alignment:
                        converged = True
                        self._queue_log(
                            "PCB VISION: multi-frame error increased after correction, but "
                            f"the verified sensor remains acceptably centered "
                            f"({alignment_error_mm:.3f} mm machine-space error); continuing"
                        )
                    else:
                        self._queue_log(
                            "PCB VISION: multi-frame error increased after correction and "
                            f"remains {alignment_error_mm:.3f} mm off-center; continuing "
                            "under the correction-distance and iteration guards"
                        )
                stalled_iteration = 6 if high_precision else 3
                required_improvement = 0.25 if high_precision else 1.0
                if (
                    not converged
                    and iteration >= stalled_iteration
                    and error_norm_px >= previous_error_norm_px - required_improvement
                ):
                    if usable_alignment:
                        converged = True
                        self._queue_log(
                            "PCB VISION: correction stopped improving, but the verified "
                            f"sensor remains acceptably centered "
                            f"({alignment_error_mm:.3f} mm machine-space error); continuing"
                        )
                    elif not measurement_regressed:
                        self._queue_log(
                            "PCB VISION: correction has temporarily stalled at "
                            f"{alignment_error_mm:.3f} mm machine-space error; continuing "
                            "under the correction-distance and iteration guards"
                        )
            self._queue_log(
                f"PCB VISION {iteration}: target ({center[0]:.2f}, {center[1]:.2f}) px; "
                f"error ({error[0]:+.2f}, {error[1]:+.2f}) px; "
                f"correction X{correction[0]:+.3f} Y{correction[1]:+.3f} mm; locks {locks}"
            )
            final_center, final_error, final_locks = center, error, locks
            if converged:
                precision_confirmations += 1
                # The accepted position is verified by this independent
                # 12-frame median. Repeating a second long verification added
                # latency without improving the machine-space correction.
                break
            precision_confirmations = 0
            previous_error_norm_px = error_norm_px
            # At the commissioned row-1 position +Y is the uninstrumented hard
            # side. The top-image reference avoids needing motion into it.
            if correction[1] > positive_y_limit_mm:
                raise RuntimeError(
                    f"Centering would require Y{correction[1]:+.3f} mm toward the known +Y side; "
                    f"the limit for this target is {positive_y_limit_mm:.3f} mm, so motion was stopped."
                )
            if maximum_step_mm <= 0:
                raise ValueError("PCB centering maximum step must be positive")
            if distance > maximum_step_mm:
                correction *= maximum_step_mm / distance
            if maximum_total_mm is None and dynamic_total_limit_mm is None:
                # The first verified in-frame observation defines the needed
                # travel. Allow calibration margin, while retaining a distant
                # hard guard against a corrupt transform on this uninstrumented
                # XY machine.
                dynamic_total_limit_mm = min(150.0, max(20.0, distance * 1.5 + 10.0))
                self._queue_log(
                    f"PCB VISION: in-frame travel budget {dynamic_total_limit_mm:.1f} mm "
                    f"from initial {distance:.1f} mm correction"
                )
            active_limit = maximum_total_mm if maximum_total_mm is not None else dynamic_total_limit_mm
            if active_limit is not None and float(np.linalg.norm(total + correction)) > active_limit:
                raise SensorTravelBudgetError(
                    f"PCB centering exceeded its verified in-frame travel budget "
                    f"({active_limit:.1f} mm)."
                )
            self.cnc.clear_cancel()
            self.cnc.move_relative_xy(
                float(correction[0]),
                float(correction[1]),
                min(self.CV_CORRECTION_FEED_MM_MIN, self.config.motion.xy_feed_mm_min),
            )
            total += correction
            predicted_pixel_shift = np.linalg.solve(base_matrix * scale, correction)
            predicted_center = center + predicted_pixel_shift
            expected = (float(predicted_center[0]), float(predicted_center[1]))
        else:
            raise SensorDetectionError(
                f"Sensor did not converge after {maximum_iterations} correction passes."
            )

        return {
            "center_px": (float(final_center[0]), float(final_center[1])),
            "error_px": (float(final_error[0]), float(final_error[1])),
            "total_move_mm": (float(total[0]), float(total[1])),
            "adaptive_scale": scale,
            "locked_frames": final_locks,
            "detected_column_index": column_index,
        }

    def _pcb_centering_done(self, result: dict[str, object]) -> None:
        self.pcb_target_centered = True
        self.pcb_vision_column_steps = int(result["detected_column_index"])
        error = result["error_px"]
        move = result["total_move_mm"]
        assert isinstance(error, tuple) and isinstance(move, tuple)
        column_label = (
            "unknown" if self.pcb_vision_column_steps < 0 else str(self.pcb_vision_column_steps + 1)
        )
        self.pcb_vision_var.set(
            f"PCB target centered | error ({error[0]:+.2f}, {error[1]:+.2f}) px | "
            f"correction ({move[0]:+.3f}, {move[1]:+.3f}) mm | "
            f"down steps {self.pcb_vision_row_steps}, detected column {column_label}"
        )

    def _center_nearest_pcb_target(self) -> None:
        try:
            self._require_vision_z()
        except Exception as exc:
            self._show_error(exc)
            return
        if not messagebox.askyesno(
            "Center detected PCB target",
            "The camera will center the nearest standalone sensor at the safe vision reference. "
            "Corrections are capped at 10 mm per pass and 50 mm total. Confirm the XY path is clear.",
            icon=messagebox.WARNING,
        ):
            return
        self.pcb_target_centered = False
        self.pcb_vision_row_steps = 0
        self.pcb_vision_column_steps = 0
        self._run_task(
            "Centering detected PCB target",
            lambda: self._center_pcb_target_operation(50.0),
            self._pcb_centering_done,
        )

    def _advance_pcb_target(self, axis: str) -> None:
        if not self.pcb_target_centered:
            messagebox.showerror("PCB target not centered", "Center a PCB target before advancing the grid.")
            return
        try:
            step = self._selected_grid_step(axis)
            self._require_vision_z()
        except Exception as exc:
            self._show_error(exc)
            return
        label = "down one PCB" if axis == "y" else "right one PCB column"
        if not messagebox.askyesno(
            f"Move {label}",
            f"Move relative X {step[0]:+.4f} mm, Y {step[1]:+.4f} mm, then refine with vision?",
            icon=messagebox.WARNING,
        ):
            return
        self.pcb_target_centered = False

        def operation() -> dict[str, object]:
            self._require_vision_z()
            self.cnc.clear_cancel()
            self.cnc.move_relative_xy(step[0], step[1], self.config.motion.xy_feed_mm_min)
            return self._center_pcb_target_operation(5.0)

        def done(result: dict[str, object]) -> None:
            if axis == "y":
                self.pcb_vision_row_steps += 1
            self._pcb_centering_done(result)

        self._run_task(f"Moving {label} and refining", operation, done)

    def _advance_pcb_target_down(self) -> None:
        self._advance_pcb_target("y")

    def _advance_pcb_target_column(self) -> None:
        self._advance_pcb_target("x")

    def _capture_stable_2x5_grid(self, frame_count: int = 60) -> dict[str, object]:
        samples: list[np.ndarray] = []
        reconstructed_sample_count = 0
        reconstructed_slot_counts: list[int] = []
        frame_size: tuple[int, int] | None = None
        for _ in range(max(8, self.config.camera.settle_frames)):
            self.camera.read()
        for _ in range(frame_count):
            frame = self.camera.read()
            frame_size = (int(frame.shape[1]), int(frame.shape[0]))
            grids = find_vertical_rectangle_grids(
                detect_white_rectangle_candidates(frame), frame.shape
            )
            counts = [len(grid.rectangles) for grid in grids]
            if len(grids) != 2 or min(counts, default=0) < 3:
                continue
            # Both columns can lose one or two housings to glare at the lower
            # survey pose.  Each still has enough real points to establish its
            # own pitch; agreement between those independent fits replaces the
            # old requirement that one column expose all five in one frame.
            reference_pitch = float(np.median([grid.row_pitch_px for grid in grids]))
            if any(abs(grid.row_pitch_px / reference_pitch - 1.0) > 0.15 for grid in grids):
                continue
            try:
                expanded = [expand_vertical_grid_centers(grid, frame.shape) for grid in grids]
            except ValueError:
                continue
            samples.append(np.asarray([item[0] for item in expanded], dtype=float))
            reconstructed_slots = sum(len(item[1]) for item in expanded)
            reconstructed_slot_counts.append(reconstructed_slots)
            if reconstructed_slots:
                reconstructed_sample_count += 1
        minimum_frames = max(12, frame_count // 3)
        if frame_size is None or len(samples) < minimum_frames:
            raise RuntimeError(
                f"A reconstructable 2-column × 5-row grid was present in only "
                f"{len(samples)}/{frame_count} frames; need at least {minimum_frames}."
            )
        sample_array = np.asarray(samples, dtype=float)
        best_evidence = min(reconstructed_slot_counts)
        best_indices = [
            index for index, count in enumerate(reconstructed_slot_counts) if count == best_evidence
        ]
        selected = sample_array[best_indices] if len(best_indices) >= 8 else sample_array
        centers = np.median(selected, axis=0)
        # A minority of frames can expose one more glare-obscured target and
        # therefore use a different extrapolation hypothesis. Median absolute
        # dispersion measures the stable center without letting those inferred
        # outliers masquerade as real camera jitter.
        robust_jitter = np.median(np.abs(selected - centers), axis=0) * 1.4826
        maximum_jitter = float(np.max(robust_jitter))
        # This survey is only a coarse approach map. Every target is visually
        # re-centered at the same reference before use, so lens distortion and
        # reconstructed-row dispersion do not set final alignment accuracy.
        # Retain a generous gate only to catch actual row/column identity swaps.
        if maximum_jitter > 8.0:
            raise RuntimeError(
                f"2×5 coarse-map centers were unstable (maximum dispersion "
                f"{maximum_jitter:.2f} px); row identity may have changed."
            )
        return {
            "centers_px": centers,
            "frame_size": frame_size,
            "locked_frames": len(samples),
            "selected_frames": len(selected),
            "maximum_jitter_px": maximum_jitter,
            "reconstructed_sample_count": reconstructed_sample_count,
        }

    def _confirm_upper_survey_pose(self) -> None:
        try:
            self._require_vision_z()
        except Exception as exc:
            self._show_error(exc)
            return
        if not messagebox.askyesno(
            "Confirm upper 2×10 survey pose",
            "The gantry must be at the known +Y-side survey position, with physical sheet rows 1–5 "
            "visible and row 1 near the cyan PCB reference. The camera cannot distinguish rows 1–5 "
            "from rows 6–10 by appearance alone. Confirm this is the UPPER survey pose?",
            icon=messagebox.WARNING,
        ):
            return

        def operation() -> dict[str, object]:
            self._require_vision_z()
            status = self.cnc.query_status()
            mpos = status.get("MPos")
            if not isinstance(mpos, tuple):
                raise RuntimeError("GRBL did not report MPos for the upper survey pose.")
            result = self._capture_stable_2x5_grid()
            centers = np.asarray(result["centers_px"], dtype=float)
            frame_size = result["frame_size"]
            assert isinstance(frame_size, tuple)
            reference = np.asarray(self._pcb_reference_px(frame_size), dtype=float)
            error = float(np.linalg.norm(centers[0, 0] - reference))
            if error > 20.0:
                raise RuntimeError(
                    f"Column 1 / first visible row is {error:.1f} px from the PCB reference; "
                    "center the upper survey pose before confirming it."
                )
            result["mpos_xy_mm"] = (float(mpos[0]), float(mpos[1]))
            result["reference_error_px"] = error
            return result

        def done(result: dict[str, object]) -> None:
            self.pcb_upper_survey = result
            self.pcb_grid_map = None
            self.pcb_map_var.set(
                f"Upper rows 1–5 confirmed | {result['locked_frames']} frames | "
                f"jitter {float(result['maximum_jitter_px']):.2f} px | "
                f"reconstructed {result['reconstructed_sample_count']} frame(s)"
            )

        self._run_task("Confirming upper 2×5 survey", operation, done)

    def _capture_2x10_map(self) -> None:
        upper = self.pcb_upper_survey
        if upper is None:
            messagebox.showerror("Upper survey missing", "Confirm the upper survey pose first.")
            return
        try:
            down_step = self._selected_grid_step("y")
            right_step = self._selected_grid_step("x")
            self._require_vision_z()
        except Exception as exc:
            self._show_error(exc)
            return
        survey_move = (5.0 * down_step[0], 5.0 * down_step[1])
        if not messagebox.askyesno(
            "Capture complete 2×10 map",
            "The upper rows 1–5 snapshot is locked. The gantry will move five row pitches to capture "
            f"rows 6–10: X {survey_move[0]:+.4f} mm, Y {survey_move[1]:+.4f} mm. "
            "It will remain at the lower survey pose. Continue?",
            icon=messagebox.WARNING,
        ):
            return
        self.pcb_target_centered = False

        def operation() -> tuple[PcbGridMap, Path, dict[str, object]]:
            self._require_vision_z()
            status = self.cnc.query_status()
            current = status.get("MPos")
            upper_xy = upper["mpos_xy_mm"]
            if not isinstance(current, tuple) or not isinstance(upper_xy, tuple):
                raise RuntimeError("Upper survey MPos is unavailable.")
            drift = float(np.hypot(float(current[0]) - upper_xy[0], float(current[1]) - upper_xy[1]))
            if drift > 0.25:
                raise RuntimeError(
                    f"The gantry moved {drift:.3f} mm after upper confirmation; confirm the upper pose again."
                )
            if not 80.0 <= float(np.hypot(*survey_move)) <= 110.0:
                raise RuntimeError(f"Unexpected five-row survey move {survey_move}.")
            self.cnc.clear_cancel()
            self.cnc.move_relative_xy(
                survey_move[0], survey_move[1], self.config.motion.xy_feed_mm_min
            )
            lower = self._capture_stable_2x5_grid()
            lower_status = self.cnc.query_status()
            lower_mpos = lower_status.get("MPos")
            if not isinstance(lower_mpos, tuple):
                raise RuntimeError("GRBL did not report lower survey MPos.")
            upper_centers = np.asarray(upper["centers_px"], dtype=float)
            lower_centers = np.asarray(lower["centers_px"], dtype=float)
            upper_frame_size = upper["frame_size"]
            if not isinstance(upper_frame_size, tuple):
                raise RuntimeError("Upper survey frame size is unavailable.")
            grid_map = build_pcb_grid_map(
                upper_centers,
                lower_centers,
                upper_xy,
                (float(lower_mpos[0]), float(lower_mpos[1])),
                self.xy_motion_calibration.pixel_to_head_mm,
                right_step,
                down_step,
                self._pcb_reference_px(upper_frame_size),
            )
            if grid_map.lower_validation_error_mm > 2.0:
                raise RuntimeError(
                    f"Lower survey disagrees with the upper map by "
                    f"{grid_map.lower_validation_error_mm:.3f} mm; map rejected."
                )
            payload = {
                "session_only": True,
                "coordinate_reference": "GRBL MPos in the current uninterrupted connection",
                "upper_survey_mpos_xy_mm": list(upper_xy),
                "lower_survey_mpos_xy_mm": [float(lower_mpos[0]), float(lower_mpos[1])],
                "right_vector_mm": list(grid_map.right_vector_mm),
                "down_vector_mm": list(grid_map.down_vector_mm),
                "lower_validation_error_mm": grid_map.lower_validation_error_mm,
                "unreachable_camera_center_rows": [
                    row
                    for row in range(1, 11)
                    if not grid_map.target(1, row).camera_reference_reachable
                ],
                "targets": [
                    {
                        "column": target.column,
                        "row": target.row,
                        "machine_reference_xy_mm": list(target.machine_xy_mm),
                        "camera_reference_reachable": target.camera_reference_reachable,
                    }
                    for target in grid_map.targets
                ],
            }
            if self.qr1_head_center_xy is not None:
                payload["qr1_origin_mpos_xy_mm"] = list(self.qr1_head_center_xy)
                for record in payload["targets"]:
                    point = record["machine_reference_xy_mm"]
                    record["qr1_relative_xy_mm"] = [
                        point[0] - self.qr1_head_center_xy[0],
                        point[1] - self.qr1_head_center_xy[1],
                    ]
            path = self.config_path.parent / "sheet1_cv_target_map.json"
            path.write_text(json.dumps(payload, indent=2) + "\n")
            return grid_map, path, lower

        def done(result: tuple[PcbGridMap, Path, dict[str, object]]) -> None:
            grid_map, path, lower = result
            self.pcb_grid_map = grid_map
            self.pcb_target_centered = False
            reachable = sum(target.camera_reference_reachable for target in grid_map.targets)
            self.pcb_map_var.set(
                f"2×10 map valid: 20 located, {reachable} camera-center reachable | "
                f"lower error {grid_map.lower_validation_error_mm:.3f} mm | saved {path.name}"
            )
            self._queue_log(
                f"2×10 CV MAP: right {grid_map.right_vector_mm}, down {grid_map.down_vector_mm}, "
                f"lower validation {grid_map.lower_validation_error_mm:.3f} mm, "
                f"lower jitter {float(lower['maximum_jitter_px']):.2f} px"
            )

        self._run_task("Capturing lower rows 6–10 and building map", operation, done)

    def _return_to_upper_survey(self) -> None:
        upper = self.pcb_upper_survey
        if upper is None:
            messagebox.showerror("Upper survey missing", "No upper survey pose is stored.")
            return
        target = upper.get("mpos_xy_mm")
        if not isinstance(target, tuple):
            messagebox.showerror("Upper survey missing", "Upper survey MPos is unavailable.")
            return

        def operation() -> tuple[float, float]:
            self._require_vision_z()
            status = self.cnc.query_status()
            current = status.get("MPos")
            if not isinstance(current, tuple):
                raise RuntimeError("GRBL did not report MPos.")
            delta = (target[0] - float(current[0]), target[1] - float(current[1]))
            distance = float(np.hypot(*delta))
            if distance > 110.0:
                raise RuntimeError(f"Return-to-upper move is unexpectedly large ({distance:.1f} mm).")
            self.cnc.clear_cancel()
            self.cnc.move_relative_xy(delta[0], delta[1], self.config.motion.xy_feed_mm_min)
            return delta

        def done(delta: tuple[float, float]) -> None:
            self.pcb_target_centered = False
            self.pcb_map_var.set(
                f"Returned to confirmed upper survey pose | move ({delta[0]:+.3f}, {delta[1]:+.3f}) mm"
            )

        self._run_task("Returning to upper survey pose", operation, done)

    @staticmethod
    def _reachable_series_order() -> tuple[tuple[int, int], ...]:
        # Map capture ends near C1/R6.  Sweep to the lower end, cross columns,
        # then sweep to the upper end and finish the remaining left-column
        # rows. Every transition is exactly one row or one column.
        return tuple(
            [(1, row) for row in range(6, 11)]
            + [(2, row) for row in range(10, 0, -1)]
            + [(1, row) for row in range(1, 6)]
        )

    def _run_reachable_pcb_series(self) -> None:
        grid_map = self.pcb_grid_map
        if grid_map is None:
            messagebox.showerror("2×10 map missing", "Capture and validate the 2×10 map first.")
            return
        route = self._reachable_series_order()
        if not messagebox.askyesno(
            "Run full PCB vision series",
            "The camera will center all 20 targets (rows 1–10 in both columns), one at a time. "
            "The upper-left image reference starts with clearance from the uninstrumented top/left "
            "sides. No Z contact or flashing will occur. Continue?",
            icon=messagebox.WARNING,
        ):
            return
        self.pcb_target_centered = False

        def operation() -> list[dict[str, object]]:
            self._require_vision_z()
            completed: list[dict[str, object]] = []
            for number, (column, row) in enumerate(route, start=1):
                target = grid_map.target(column, row)
                if not target.camera_reference_reachable:
                    raise RuntimeError(f"C{column}/R{row} is outside camera-reference reach.")
                status = self.cnc.query_status()
                current = status.get("MPos")
                if not isinstance(current, tuple):
                    raise RuntimeError("GRBL did not report MPos during PCB series.")
                delta = (
                    target.machine_xy_mm[0] - float(current[0]),
                    target.machine_xy_mm[1] - float(current[1]),
                )
                distance = float(np.hypot(*delta))
                if distance > 75.0:
                    raise RuntimeError(
                        f"C{column}/R{row} nominal transition is unexpectedly large ({distance:.1f} mm)."
                    )
                self.cnc.clear_cancel()
                self.cnc.move_relative_xy(delta[0], delta[1], self.config.motion.xy_feed_mm_min)
                refinement = self._center_pcb_target_operation(
                    4.0,
                    positive_y_limit_mm=0.75 if row == 1 else 4.0,
                    allow_isolated_near_reference=True,
                    expected_sheet_column=column,
                )
                final_status = self.cnc.query_status()
                final_mpos = final_status.get("MPos")
                record = {
                    "number": number,
                    "column": column,
                    "row": row,
                    "nominal_delta_mm": delta,
                    "refinement": refinement,
                    "final_mpos": final_mpos,
                }
                completed.append(record)
                self.ui_queue.put(("pcb_series_progress", (number, len(route), column, row)))
            return completed

        def done(completed: list[dict[str, object]]) -> None:
            self.pcb_target_centered = True
            self.pcb_map_var.set(
                f"Full series complete: {len(completed)}/20 targets centered"
            )
            self._queue_log(f"PCB VISION SERIES complete: {len(completed)} targets")

        self._run_task("Running full 20-target PCB vision series", operation, done)

    def _play_installed_2x5_operation(
        self,
        start_column_override: int | None = None,
        skip_missing_slots: bool = True,
    ) -> list[dict[str, object]]:
        """Visibly center the currently installed five-row sheet in a serpentine.

        The machine must begin on either C1/R1 or C2/R1.  With the commissioned
        upper-left reference, C1 has its companion column visible to the right;
        C2 has that companion outside the left edge.  That observation selects
        the safe crossing direction without relying on GRBL absolute XY.
        """
        self._require_vision_z()
        first = self._center_pcb_target_operation(
            10.0,
            positive_y_limit_mm=0.75,
            allow_isolated_near_reference=True,
        )
        detected_index = int(first["detected_column_index"])
        if start_column_override not in (None, 1, 2):
            raise ValueError("start_column_override must be 1, 2, or None")
        start_column = (
            start_column_override
            if start_column_override is not None
            else (1 if detected_index == 0 else 2)
        )
        other_column = 3 - start_column
        right_step = np.asarray(self._selected_grid_step("x"), dtype=float)
        down_step = np.asarray(self._selected_grid_step("y"), dtype=float)
        crossing = right_step if start_column == 1 else -right_step
        route = (
            [(start_column, row) for row in range(1, 6)]
            + [(other_column, row) for row in range(5, 0, -1)]
        )
        completed: list[dict[str, object]] = []
        previous: tuple[int, int] | None = None
        for number, (column, row) in enumerate(route, start=1):
            if previous is None:
                result = first
            else:
                previous_column, previous_row = previous
                if column != previous_column:
                    delta = crossing
                else:
                    delta = down_step if row > previous_row else -down_step
                if float(np.linalg.norm(delta)) > 75.0:
                    raise RuntimeError(
                        f"C{column}/R{row} transition is unexpectedly large "
                        f"({float(np.linalg.norm(delta)):.1f} mm)."
                    )
                self.cnc.clear_cancel()
                self.cnc.move_relative_xy(
                    float(delta[0]), float(delta[1]), self.config.motion.xy_feed_mm_min
                )
                try:
                    result = self._center_pcb_target_operation(
                        4.0,
                        positive_y_limit_mm=0.75 if row == 1 else 4.0,
                        allow_isolated_near_reference=True,
                        # The camera can see columns from both sheets across
                        # the white divider. Do not use a rectangle on the
                        # opposite sheet as companion-column identity evidence;
                        # the strict 75 px local gate preserves slot identity.
                        expected_sheet_column=None,
                    )
                except RuntimeError as exc:
                    if not skip_missing_slots or "not stable enough" not in str(exc):
                        raise
                    result = {
                        "missing": True,
                        "reason": str(exc),
                        "error_px": None,
                        "total_move_mm": (0.0, 0.0),
                        "locked_frames": 0,
                    }
                    self._queue_log(
                        f"PCB VISION: C{column}/R{row} has no local housing lock; "
                        "recorded as an empty PCB slot"
                    )
            completed.append({"number": number, "column": column, "row": row, "result": result})
            self.ui_queue.put(("pcb_series_progress", (number, len(route), column, row)))
            # Keep the verified target visibly parked on the cyan reference
            # before starting the next nominal move.
            time.sleep(0.8 if not result.get("missing") else 0.25)
            previous = (column, row)
        return completed

    def _play_installed_2x5_series(self) -> None:
        try:
            self._require_vision_z()
        except Exception as exc:
            self._show_error(exc)
            return
        if not messagebox.askyesno(
            "Play visible 2×5 series",
            "Begin with either top-row housing near the cyan reference. The camera will center five "
            "rows, cross columns once, then center five rows back to the top. It will dwell briefly "
            "on every crosshair lock. No Z contact or flashing will occur. Continue?",
            icon=messagebox.WARNING,
        ):
            return

        def done(completed: list[dict[str, object]]) -> None:
            self.pcb_target_centered = True
            self.pcb_vision_var.set(f"Visible serpentine complete: {len(completed)}/10 centered")
            self._queue_log(f"PCB VISION visible 2×5 series complete: {len(completed)} targets")

        self._run_task(
            "Playing visible 2×5 PCB vision series",
            self._play_installed_2x5_operation,
            done,
        )

    @staticmethod
    def _grid_2x4_offsets(
        right: tuple[float, float], down: tuple[float, float]
    ) -> tuple[tuple[int, int, float, float], ...]:
        # Complete one X column at a time: down the left, then up the right.
        cells = ((0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (1, 2), (1, 1), (1, 0))
        return tuple(
            (column, row, column * right[0] + row * down[0], column * right[1] + row * down[1])
            for column, row in cells
        )

    def _run_2x4_test(self) -> None:
        if not self.z_homed_session:
            messagebox.showerror("Z not homed", "Home Z in this app session before running the 2×4 test.")
            return
        safe_record = self.z_level_records.get("safe")
        y_safe_record = self.z_level_records.get("y_travel_safe")
        flash_record = self.z_level_records.get("flash")
        if safe_record is None or y_safe_record is None or flash_record is None:
            messagebox.showerror("Z levels missing", "Record Safe Z, Y-Travel Safe Z, and Flash Z first.")
            return
        safe_z = float(safe_record["work_z_mm"])
        y_safe_z = float(y_safe_record["work_z_mm"])
        flash_z = float(flash_record["work_z_mm"])
        if safe_z <= flash_z or y_safe_z <= flash_z:
            messagebox.showerror(
                "Unsafe Z levels",
                f"Both travel heights must be above Flash Z ({flash_z:+.3f}).",
            )
            return
        if not self.grid_step_records["x"] or not self.grid_step_records["y"]:
            messagebox.showerror("Grid missing", "Record both X and Y one-pad grid steps first.")
            return

        x_summary = self._summarize_grid_trials(self.grid_step_records["x"])
        y_summary = self._summarize_grid_trials(self.grid_step_records["y"])
        assert x_summary is not None and y_summary is not None
        selected_x = x_summary["selected_step_vector_machine_xy_mm"]
        selected_y = y_summary["selected_step_vector_machine_xy_mm"]
        right = (float(selected_x[0]), float(selected_x[1]))
        down = (float(selected_y[0]), float(selected_y[1]))
        offsets = self._grid_2x4_offsets(right, down)

        try:
            status = self.cnc.query_status()
            start = status.get("MPos")
            if not isinstance(start, tuple) or str(status["state"]) != "Idle":
                raise RuntimeError(f"GRBL must be Idle with MPos available; state={status['state']}")
        except Exception as exc:
            self._show_error(exc)
            return

        prompt = (
            "MOTION TEST: 8 pogo contacts, with no flashing command.\n\n"
            "Confirm the pogo head is aligned over the UPPER-LEFT pad and the entire 2×4 area is clear.\n\n"
            f"Start MPos XY: ({float(start[0]):+.3f}, {float(start[1]):+.3f}) mm\n"
            f"Right step: ({right[0]:+.3f}, {right[1]:+.3f}) mm\n"
            f"Down step: ({down[0]:+.3f}, {down[1]:+.3f}) mm\n"
            f"X Safe Z: {safe_z:+.3f} mm; Y Safe Z: {y_safe_z:+.3f} mm; "
            f"Flash Z: {flash_z:+.3f} mm\n\n"
            "Keep the emergency stop accessible. Run the test?"
        )
        if not messagebox.askyesno("Run 2×4 Z test", prompt, icon=messagebox.WARNING):
            return

        plan = {
            "test_only": True,
            "actual_flashing_enabled": False,
            "start_definition": "Current XY, manually aligned over the upper-left PCB pogo pad.",
            "right_step_machine_xy_mm": right,
            "down_step_machine_xy_mm": down,
            "x_safe_work_z_mm": safe_z,
            "y_safe_work_z_mm": y_safe_z,
            "flash_work_z_mm": flash_z,
            "visit_order": [
                {"number": index, "column": col, "row": row, "offset_xy_mm": [x, y]}
                for index, (col, row, x, y) in enumerate(offsets, start=1)
            ],
        }
        plan_path = self.config_path.parent / "sheet1_2x4_test_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2) + "\n")

        def operation() -> None:
            self.cnc.clear_cancel()
            previous_x = 0.0
            previous_y = 0.0
            contact_active = False
            try:
                self.cnc.move_z(safe_z, self.config.motion.z_feed_mm_min)
                for number, (column, row, offset_x, offset_y) in enumerate(offsets, start=1):
                    delta_x = offset_x - previous_x
                    delta_y = offset_y - previous_y
                    if delta_x or delta_y:
                        self.cnc.move_relative_xy(delta_x, delta_y, self.config.motion.xy_feed_mm_min)
                    self.ui_queue.put(("test_progress", (number, column, row)))
                    self.cnc.move_z(flash_z, self.config.motion.z_feed_mm_min)
                    contact_active = True
                    self.cnc.dwell(self.config.motion.contact_dwell_s)
                    if number < len(offsets):
                        next_column, _next_row, _next_x, _next_y = offsets[number]
                        retract_z = y_safe_z if next_column == column else safe_z
                    else:
                        retract_z = safe_z
                    self.cnc.move_z(retract_z, self.config.motion.z_feed_mm_min)
                    contact_active = False
                    previous_x = offset_x
                    previous_y = offset_y
            except Exception:
                if contact_active and self.cnc.connected and not self.cnc.cancel_event.is_set():
                    try:
                        self.cnc.move_z(safe_z, self.config.motion.z_feed_mm_min)
                    except Exception as retract_error:
                        self._queue_log(f"2×4 SAFE RETRACT FAILED: {retract_error}")
                raise

        self._run_task("Running 2×4 upper-left Z test", operation)

    def _center_qr1(self) -> None:
        if self.xy_motion_calibration is None:
            messagebox.showerror("No camera matrix", "A saved camera-motion matrix is required.")
            return
        if self.ARUCO_MARKER_ID not in self.visible_marker_ids:
            messagebox.showerror(
                "ArUco not visible",
                f"Position the camera so ArUco ID {self.ARUCO_MARKER_ID} is fully visible.",
            )
            return

        def operation() -> tuple[TrayCalibration, tuple[float, float], tuple[float, float], tuple[float, float]]:
            self.cnc.clear_cancel()
            self.cnc.home_z()
            homed_status = self.cnc.query_status()
            homed_mpos = homed_status.get("MPos")
            homed_wpos = homed_status.get("WPos")
            if not isinstance(homed_mpos, tuple):
                raise RuntimeError("GRBL did not report MPos after Z homing")
            if isinstance(homed_wpos, tuple):
                self.z_work_offset_mpos_mm = float(homed_mpos[2]) - float(homed_wpos[2])
            else:
                self.z_work_offset_mpos_mm = float(homed_mpos[2]) + 1.0
            self.z_homed_session = True
            self.cnc.move_z(self.VISION_Z_MM, self.config.motion.z_feed_mm_min)
            start_status = self.cnc.query_status()
            start = start_status.get("MPos")
            if not isinstance(start, tuple) or str(start_status["state"]) != "Idle":
                raise RuntimeError(f"GRBL must be Idle with MPos available; state={start_status['state']}")
            tray = center_marker(
                self.camera,
                self.cnc,
                self.xy_motion_calibration,
                self.ARUCO_MARKER_ID,
                self.config.camera.camera_offset_mm,
                maximum_step_mm=None,
                maximum_total_mm=None,
            )
            centered = self.cnc.query_status().get("MPos")
            if not isinstance(centered, tuple):
                raise RuntimeError("GRBL did not report centered MPos")
            start_xy = (float(start[0]), float(start[1]))
            center_xy = (float(centered[0]), float(centered[1]))
            displacement = (center_xy[0] - start_xy[0], center_xy[1] - start_xy[1])
            return tray, start_xy, center_xy, displacement

        paused_intervention = self._paused_manual_intervention_available()

        def done(result: tuple[TrayCalibration, tuple[float, float], tuple[float, float], tuple[float, float]]) -> None:
            import json

            tray, start_xy, center_xy, displacement = result
            self.qr1_head_center_xy = center_xy
            self.xy_session_active = True
            self.tray_calibrations = {self.ARUCO_MARKER_ID: tray}
            self.recording_start_mpos = None
            self.recording_axis = None
            self.recording_intervals = None
            self.recording_var.set(
                f"Grid recorder ready | saved X trials: {len(self.grid_step_records['x'])}, "
                f"Y trials: {len(self.grid_step_records['y'])}"
            )
            self.xy_status_var.set(
                f"ArUco ID {self.ARUCO_MARKER_ID} origin recorded | centered MPos ({center_xy[0]:.3f}, {center_xy[1]:.3f}) mm | "
                f"start-to-center Δ({displacement[0]:+.3f}, {displacement[1]:+.3f}) mm"
            )
            self.live_xy_var.set("ArUco Local XY: X +0.000 mm   Y +0.000 mm")
            self.z_reference_var.set(
                f"Z HOMED — ArUco XY initialized at Vision Z {self.VISION_Z_MM:+.3f} mm"
            )
            self.transform_vars["A"].set(
                f"local (0,0) at MPos ({center_xy[0]:.3f}, {center_xy[1]:.3f}) | error {tray.centering_error_mm:.3f} mm"
            )
            self.calibration_status_var.set(
                f"Calibrated — ArUco ID {self.ARUCO_MARKER_ID} origin set; Z homed; run controls enabled"
            )
            for item in self.residual_tree.get_children():
                self.residual_tree.delete(item)
            self.residual_tree.insert(
                "",
                tk.END,
                values=(f"ID {self.ARUCO_MARKER_ID}", f"{center_xy[0]:.3f}, {center_xy[1]:.3f}", "0.000, 0.000", f"{tray.angle_deg:.3f} deg", f"{tray.marker_size_measured_mm:.3f} mm", "SESSION ORIGIN"),
            )
            payload = {
                "session_only": True,
                "start_mpos_xy_mm": start_xy,
                "aruco_marker_id": self.ARUCO_MARKER_ID,
                "aruco_center_mpos_xy_mm": center_xy,
                "start_to_center_displacement_mm": displacement,
                "centering_error_mm": tray.centering_error_mm,
            }
            (self.config_path.parent / "aruco_session_origin.json").write_text(json.dumps(payload, indent=2) + "\n")
            if paused_intervention:
                self.flash_sequence_aruco_origin = center_xy
                with self.factory_state_lock:
                    if self.factory_run_state is not None:
                        self.factory_run_state["aruco_origin_mpos_xy_mm"] = list(center_xy)
                        events = self.factory_run_state.setdefault("operator_events", [])
                        events.append(
                            {
                                "type": "paused_aruco_recalibration",
                                "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                "origin_mpos_xy_mm": list(center_xy),
                                "centering_error_mm": tray.centering_error_mm,
                            }
                        )
                        self.factory_journal.save(self.factory_run_state)
                self._snapshot_factory_batch_log(
                    status="paused_by_user",
                    note="ArUco recalibrated during an operator pause",
                )
                self._checkpoint_live_machine_position("pause")
                self._queue_log(
                    f"PAUSED CALIBRATION: ArUco origin X{center_xy[0]:+.3f} "
                    f"Y{center_xy[1]:+.3f}; production remains paused"
                )
            self._update_button_states()

        label = "Homing Z, centering ArUco, setting XY 0,0"
        if paused_intervention:
            self._run_paused_intervention_task(label, operation, done)
        else:
            self._run_task(label, operation, done)

    def _record_aruco_start_location(self) -> None:
        origin = self.qr1_head_center_xy
        if origin is None:
            messagebox.showerror(
                "ArUco origin missing",
                "Center the ArUco marker and set XY 0,0 before recording the start location.",
            )
            return

        def operation() -> tuple[float, float, float]:
            return self._query_idle_mpos()

        def done(mpos: tuple[float, float, float]) -> None:
            offset = [mpos[0] - origin[0], mpos[1] - origin[1]]
            self.aruco_start_record = {
                "coordinate_space": "ArUco-centered session XY",
                "aruco_origin_mpos_xy_mm": [origin[0], origin[1]],
                "start_mpos_xy_mm": [mpos[0], mpos[1]],
                "aruco_to_start_xy_mm": offset,
                "status": "recorded",
            }
            self._save_aruco_start_record()
            self.aruco_start_var.set(self._aruco_start_status_text())
            self.xy_status_var.set(
                f"Bottom-left approximate start recorded at local "
                f"X {offset[0]:+.3f}, Y {offset[1]:+.3f} mm"
            )
            self._queue_log(
                f"ARUCO→START recorded: X{offset[0]:+.3f} Y{offset[1]:+.3f} mm"
            )

        self._run_task("Recording ArUco-to-bottom-left start vector", operation, done)

    def _return_to_qr1(self) -> None:
        target = self.qr1_head_center_xy
        if target is None:
            messagebox.showerror("No ArUco origin", "Initialize XY from the ArUco marker first.")
            return
        self._invalidate_pcb_target_tracking("return to ArUco origin")

        def operation() -> tuple[float, float]:
            self.cnc.clear_cancel()
            status = self.cnc.query_status()
            current = status.get("MPos")
            if not isinstance(current, tuple) or str(status["state"]) != "Idle":
                raise RuntimeError(f"GRBL must be Idle with MPos available; state={status['state']}")
            delta = (target[0] - float(current[0]), target[1] - float(current[1]))
            self.cnc.log(
                f"RETURN ARUCO: tracked displacement X{delta[0]:+.4f} "
                f"Y{delta[1]:+.4f} mm (no vision)"
            )
            self.cnc.move_relative_xy(delta[0], delta[1], 500.0)
            return delta

        def done(delta: tuple[float, float]) -> None:
            self.xy_status_var.set(
                f"Returned to recorded ArUco origin without vision | moved Δ({delta[0]:+.3f}, {delta[1]:+.3f}) mm"
            )

        self._run_task("Returning to ArUco origin (tracked XY only)", operation, done)

    def _jog_xy(self, x_direction: int, y_direction: int) -> None:
        try:
            step = float(self.jog_step_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Invalid jog step", "Jog step must be a number.")
            return
        if step <= 0 or step > 20:
            messagebox.showerror("Invalid jog step", "Jog step must be greater than 0 and no more than 20 mm.")
            return
        self._invalidate_pcb_target_tracking("manual XY jog")
        self._invalidate_flash_sequence("manual XY jog")

        def operation() -> None:
            self.cnc.clear_cancel()
            self.cnc.move_relative_xy(x_direction * step, y_direction * step, 500.0)

        self._run_task(f"Jogging X{x_direction * step:+.3f} Y{y_direction * step:+.3f}", operation)

    def _set_xy_session_origin(self) -> None:
        if not self.cnc.connected:
            messagebox.showerror("CNC disconnected", "Connect to GRBL first.")
            return
        try:
            status = self.cnc.query_status()
        except Exception as exc:
            self._show_error(exc)
            return
        if str(status["state"]) != "Idle":
            messagebox.showerror("CNC not idle", f"GRBL state is {status['state']}.")
            return
        position = status.get("MPos")
        if not isinstance(position, tuple):
            messagebox.showerror("No position", "GRBL did not report MPos.")
            return
        self.xy_session_active = True
        self.xy_motion_calibration = None
        self.tray_calibrations.clear()
        self.xy_status_var.set(f"XY session active at MPos X={position[0]:.3f}, Y={position[1]:.3f}")
        self._queue_log("XY session origin confirmed; reset/reconnect invalidates calibration")
        self._update_button_states()

    def _calibrate_xy_motion(self) -> None:
        if not self.xy_session_active:
            messagebox.showerror("XY unreferenced", "Position the camera between the tags and set the session XY origin first.")
            return
        if not self.camera.connected:
            messagebox.showerror("Camera disconnected", "Connect the USB camera first.")
            return
        if not messagebox.askyesno(
            "Calibrate camera motion",
            "The head will move +10/-10 mm in X and Y, returning to its starting point. Confirm 20 mm clearance in every direction.",
        ):
            return

        def done(result: CameraMotionCalibration) -> None:
            self.xy_motion_calibration = result
            self.tray_calibrations.clear()
            self.xy_status_var.set(
                f"Camera calibrated | return error {result.return_error_mm:.3f} mm | "
                f"tag size check {result.marker_size_measured_mm:.3f} / 36.750 mm"
            )
            self._queue_log(f"Pixel-to-head matrix: {result.pixel_to_head_mm}")

        self._run_task("Calibrating camera motion", lambda: calibrate_camera_motion(self.camera, self.cnc), done)

    def _capture_tray_origins(self) -> None:
        if not self.xy_session_active or self.xy_motion_calibration is None:
            messagebox.showerror("Motion calibration required", "Set the XY session and calibrate camera motion first.")
            return
        if not self.camera.connected:
            messagebox.showerror("Camera disconnected", "Connect the USB camera first.")
            return

        def operation() -> tuple[dict[int, TrayCalibration], list[int]]:
            trays = center_both_markers(
                self.camera,
                self.cnc,
                self.xy_motion_calibration,
                self.config.camera.camera_offset_mm,
            )
            return trays, sorted(trays)

        def done(result: tuple[dict[int, TrayCalibration], list[int]]) -> None:
            trays, detected_ids = result
            self.tray_calibrations.update(trays)
            for marker_id, tray in trays.items():
                key = "A" if marker_id == 1 else "B"
                self.transform_vars[key].set(
                    f"QR center origin ({tray.origin_xy_mm[0]:.3f}, {tray.origin_xy_mm[1]:.3f}) mm | "
                    f"angle {tray.angle_deg:.3f} deg"
                )
            for item in self.residual_tree.get_children():
                self.residual_tree.delete(item)
            for marker_id in sorted(self.tray_calibrations):
                tray = self.tray_calibrations[marker_id]
                self.residual_tree.insert(
                    "",
                    tk.END,
                    values=(
                        f"ID {marker_id}",
                        f"{tray.marker_center_xy_mm[0]:.3f}, {tray.marker_center_xy_mm[1]:.3f}",
                        f"{tray.origin_xy_mm[0]:.3f}, {tray.origin_xy_mm[1]:.3f}",
                        f"{tray.angle_deg:.3f} deg",
                        f"{tray.marker_size_measured_mm:.3f} mm",
                        f"VALID ({tray.centering_error_mm:.3f} mm)",
                    ),
                )
            save_xy_calibration(self.config_path.parent / "xy_calibration.json", self.xy_motion_calibration, self.tray_calibrations)
            missing = sorted({1, 2} - set(self.tray_calibrations))
            self.xy_status_var.set(
                f"Captured IDs {detected_ids}" + (f"; still need IDs {missing}" if missing else "; both trays calibrated")
            )

        self._run_task("Capturing tray origins", operation, done)

    def _calibrate(self, sheet_name: str) -> None:
        try:
            sheet = self.config.sheet(sheet_name)
            validate_sheet_ready(sheet)
        except Exception as exc:
            self._show_error(exc)
            return
        if not messagebox.askyesno(
            f"Calibrate Sheet {sheet_name}",
            "The head will move across all 20 boards. Confirm the bed is clear and Z values are correct.",
        ):
            return

        def progress(sheet: str, board: str, status: str, detection: object) -> None:
            self.ui_queue.put(("calibration_progress", (sheet, board, status)))

        operation = lambda: calibrate_sheet(
            sheet,
            self.config,
            self.cnc,
            self.camera,
            self._queue_log,
            progress,
        )
        self._run_task(
            f"Calibrating Sheet {sheet_name}",
            operation,
            lambda result: self._show_calibration(result),
        )

    def _show_calibration(self, result: CalibrationResult) -> None:
        self.transforms[result.sheet] = result.transform
        self.transform_vars[result.sheet].set(
            f"theta {result.transform.theta_deg:.5f} deg | tx {result.transform.tx_mm:.4f} mm | "
            f"ty {result.transform.ty_mm:.4f} mm | RMS {result.rms_error_mm:.4f} mm"
        )
        existing = [item for item in self.residual_tree.get_children() if self.residual_tree.set(item, "sheet") == result.sheet]
        for item in existing:
            self.residual_tree.delete(item)
        for residual in result.residuals:
            self.residual_tree.insert(
                "",
                tk.END,
                values=(
                    result.sheet,
                    residual.board_id,
                    f"{residual.nominal_mm[0]:.4f}, {residual.nominal_mm[1]:.4f}",
                    f"{residual.measured_mm[0]:.4f}, {residual.measured_mm[1]:.4f}",
                    f"{residual.error_mm:.4f}",
                    "OK" if residual.inlier else "OUTLIER",
                ),
            )

    def _load_existing_transforms(self) -> None:
        for sheet_name in ("A", "B"):
            self._load_transform(sheet_name, notify=False)

    def _load_transform(self, sheet_name: str, notify: bool) -> None:
        path = self.config.sheet(sheet_name).transform_file
        if not path.exists():
            if notify:
                self._show_error(FileNotFoundError(f"No transform file exists at {path}"))
            return
        try:
            transform = load_transform(path)
        except Exception as exc:
            self._show_error(exc)
            return
        self.transforms[sheet_name] = transform
        self.transform_vars[sheet_name].set(
            f"theta {transform.theta_deg:.5f} deg | tx {transform.tx_mm:.4f} mm | ty {transform.ty_mm:.4f} mm"
        )

    def _generate_selected(self) -> None:
        sheet_name = self.sheet_var.get()
        try:
            moves = self._moves_for_sheet(sheet_name)
        except Exception as exc:
            self._show_error(exc)
            return
        self._show_moves(moves)
        self.operation_var.set(f"Generated {len(moves)} actions for Sheet {sheet_name}")

    def _moves_for_sheet(self, sheet_name: str) -> tuple[FlashMove, ...]:
        if sheet_name not in self.transforms:
            self._load_transform(sheet_name, notify=False)
        if sheet_name not in self.transforms:
            raise RuntimeError(f"Sheet {sheet_name} has no saved calibration transform")
        moves = generate_flash_moves(self.config.sheet(sheet_name), self.transforms[sheet_name], self.config)
        self.generated_moves[sheet_name] = moves
        return moves

    def _show_moves(self, moves: tuple[FlashMove, ...]) -> None:
        for item in self.moves_tree.get_children():
            self.moves_tree.delete(item)
        for move in moves:
            if move.kind != MoveKind.MOVE_XY:
                continue
            self.moves_tree.insert(
                "",
                tk.END,
                values=(
                    move.sheet,
                    move.board_id,
                    f"{move.x_mm:.4f}",
                    f"{move.y_mm:.4f}",
                    f"{self.config.motion.safe_z_mm:.4f}",
                    f"{self.config.motion.contact_z_mm:.4f}",
                ),
            )

    def _run_selected(self) -> None:
        try:
            moves = self._moves_for_sheet(self.sheet_var.get())
        except Exception as exc:
            self._show_error(exc)
            return
        self._start_execution(moves)

    def _run_all(self) -> None:
        try:
            moves = self._moves_for_sheet("A") + self._moves_for_sheet("B")
        except Exception as exc:
            self._show_error(exc)
            return
        self._start_execution(moves)

    def _start_execution(self, moves: tuple[FlashMove, ...]) -> None:
        dry_run = self.dry_run_var.get()
        if not dry_run and not messagebox.askyesno(
            "Execute flashing motion",
            "DRY RUN IS OFF. The CNC will contact every listed board and invoke the flash hook. Continue?",
            icon=messagebox.WARNING,
        ):
            return
        self._show_moves(moves)
        operation = lambda: execute_flash_moves(
            moves,
            self.cnc,
            self.config,
            dry_run,
            self._queue_log,
            lambda move: self.ui_queue.put(("move_progress", move)),
        )
        self._run_task("Dry-run sequence" if dry_run else "Executing flash sequence", operation)

    def _refresh_preview(self) -> None:
        if (
            self.camera.connected
            and not self.preview_worker_active
            and not self.closing_event.is_set()
        ):
            available_width = self.preview_label.winfo_width() - 4
            available_height = self.preview_label.winfo_height() - 4
            self.preview_worker_active = True
            threading.Thread(
                target=self._prepare_preview_frame,
                args=(available_width, available_height),
                name="camera-preview-processor",
                daemon=True,
            ).start()
        self.after(120, self._refresh_preview)

    def _prepare_preview_frame(
        self, available_width: int, available_height: int
    ) -> None:
        """Prepare CV overlays off Tk's event thread so keys remain responsive."""
        try:
            frame = self.camera.read()
            markers = detect_markers(frame)
            white_candidates = detect_white_rectangle_candidates(frame)
            white_grids: tuple[WhiteRectangleGrid, ...] = ()
            sheet_divider_x = detect_vertical_sheet_divider(frame)
            annotated = annotate_white_rectangles(
                frame, white_candidates, None, standalone=True
            )
            annotated = annotate_markers(annotated, markers)
            reference = self._pcb_reference_px((frame.shape[1], frame.shape[0]))
            nearest_sensor = nearest_standalone_sensor(white_candidates, reference)
            if nearest_sensor is not None:
                x, y, width, height = nearest_sensor.bbox_xywh
                cv2.rectangle(
                    annotated,
                    (x - 3, y - 3),
                    (x + width + 3, y + height + 3),
                    (0, 255, 0),
                    3,
                )
                cv2.putText(
                    annotated,
                    "NEAREST SENSOR",
                    (max(8, x), max(24, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
            vision_reference = tuple(int(round(value)) for value in reference)
            cv2.drawMarker(
                annotated, vision_reference, (255, 255, 0), cv2.MARKER_CROSS, 30, 2
            )
            cv2.putText(
                annotated,
                "SENSOR CENTER",
                (vision_reference[0] + 12, vision_reference[1] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )
            if sheet_divider_x is not None:
                divider_x = int(round(sheet_divider_x))
                cv2.line(
                    annotated,
                    (divider_x, 0),
                    (divider_x, frame.shape[0] - 1),
                    (255, 80, 255),
                    3,
                )
                cv2.putText(
                    annotated,
                    "SHEET DIVIDER",
                    (max(8, divider_x - 75), 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 80, 255),
                    2,
                    cv2.LINE_AA,
                )
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            if available_width < 100 or available_height < 100:
                available_width, available_height = image.width, image.height
            scale = min(
                available_width / image.width,
                available_height / image.height,
            )
            display_size = (
                max(1, int(round(image.width * scale))),
                max(1, int(round(image.height * scale))),
            )
            if display_size != image.size:
                image = image.resize(display_size, Image.Resampling.LANCZOS)
            summaries: list[str] = []
            if markers:
                summaries.append(", ".join(
                    f"ID {marker_id} at ({marker.center_px[0]:.1f}, {marker.center_px[1]:.1f}) px"
                    for marker_id, marker in sorted(markers.items())
                ))
            summaries.append(
                f"Sensor grid not locked ({len(white_candidates)} appearance candidate(s))"
            )
            self.ui_queue.put(
                (
                    "preview_ready",
                    (
                        image,
                        (int(frame.shape[1]), int(frame.shape[0])),
                        (int(image.width), int(image.height)),
                        tuple(markers),
                        white_grids,
                        " | ".join(summaries),
                    ),
                )
            )
        except Exception as exc:
            self.ui_queue.put(("preview_error", exc))

    def _position_monitor_loop(self) -> None:
        while not self.closing_event.is_set():
            origin = self.qr1_head_center_xy
            if self.cnc.connected:
                try:
                    status = self.cnc.query_status()
                    position = status.get("MPos")
                    if isinstance(position, tuple) and len(position) >= 3:
                        local_xy = (
                            None
                            if origin is None
                            else (
                                float(position[0]) - origin[0],
                                float(position[1]) - origin[1],
                            )
                        )
                        self.ui_queue.put(
                            (
                                "machine_position",
                                (
                                    float(position[0]),
                                    float(position[1]),
                                    float(position[2]),
                                    str(status["state"]),
                                    local_xy,
                                ),
                            )
                        )
                except Exception:
                    pass
            self.closing_event.wait(0.2)

    def _run_task(
        self,
        label: str,
        operation: Callable[[], Any],
        on_success: Callable[[Any], None] | None = None,
    ) -> None:
        if self.busy:
            messagebox.showinfo("Operation in progress", "Wait for the current operation or press Cancel.")
            return
        keyboard_was_active = self._quiesce_keyboard_input_for_task()
        self.busy = True
        self.operation_var.set(label)
        self._update_button_states()

        def worker() -> None:
            try:
                self._keyboard_task_barrier(keyboard_was_active)
                result = operation()
            except Exception as exc:
                self.ui_queue.put(("task_error", exc))
            else:
                self.ui_queue.put(("task_done", (label, result, on_success)))

        threading.Thread(target=worker, daemon=True).start()

    def _run_paused_intervention_task(
        self,
        label: str,
        operation: Callable[[], Any],
        on_success: Callable[[Any], None] | None = None,
    ) -> None:
        """Run one operator motion while production remains paused in its worker."""
        if not self._paused_manual_intervention_available():
            messagebox.showinfo(
                "Pause not ready",
                "Wait for the pause checkpoint before moving or recalibrating.",
            )
            return
        keyboard_was_active = self._quiesce_keyboard_input_for_task()
        self.paused_intervention_task_active = True
        self.operation_var.set(f"Paused intervention — {label}")
        self._update_button_states()

        def worker() -> None:
            try:
                self._keyboard_task_barrier(keyboard_was_active)
                result = operation()
            except Exception as exc:
                self.ui_queue.put(("intervention_task_error", exc))
            else:
                self.ui_queue.put(
                    ("intervention_task_done", (label, result, on_success))
                )

        threading.Thread(target=worker, daemon=True).start()

    def _drain_ui_queue(self) -> None:
        while True:
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._append_log(str(payload))
            elif kind == "programmer_log":
                self._append_programmer_log(str(payload))
            elif kind == "pcb_result_status":
                pcb_number, status = payload
                self._set_pcb_result_status(int(pcb_number), str(status))
            elif kind == "task_error":
                if self.motion_only_run_in_progress:
                    self._invalidate_flash_sequence(
                        "movement-only run stopped", update_status=False
                    )
                self.busy = False
                self.program_paused = False
                self.paused_intervention_ready = False
                self.paused_intervention_task_active = False
                self.automatic_run_in_progress = False
                self.motion_only_run_in_progress = False
                if self.reflash_in_progress:
                    self.reflash_in_progress = False
                    self.reflash_batch_queue.clear()
                    self._refresh_pcb_results_from_journals()
                self.programmer_active = False
                self._stop_flash_all_timer()
                self.operation_var.set("Operation failed")
                self._show_error(payload)
            elif kind == "task_done":
                label, result, callback = payload
                self.busy = False
                self.program_paused = False
                self.paused_intervention_ready = False
                self.paused_intervention_task_active = False
                self.programmer_active = False
                self.operation_var.set(f"{label} complete")
                if callback:
                    callback(result)
            elif kind == "intervention_task_error":
                self.paused_intervention_task_active = False
                self.operation_var.set("Production remains paused — intervention failed")
                self._show_error(payload)
            elif kind == "intervention_task_done":
                label, result, callback = payload
                self.paused_intervention_task_active = False
                self.operation_var.set(f"Production paused — {label} complete")
                if callback:
                    callback(result)
            elif kind == "pause_checkpoint":
                self.paused_intervention_ready = True
                self.operation_var.set(f"Paused and checkpointed — GRBL {payload}")
                self._append_log(f"PAUSE CHECKPOINT SAVED: GRBL {payload}")
                self._update_button_states()
            elif kind == "pause_checkpoint_error":
                self.paused_intervention_ready = False
                self._append_log(f"PAUSE CHECKPOINT FAILED: {payload}")
                self.operation_var.set("Paused, but checkpoint save failed")
            elif kind == "pause_safe_boundary":
                phase, mpos = payload
                self.paused_intervention_ready = True
                self.operation_var.set(
                    f"Paused safely at Vision Z — {phase}; manual controls available"
                )
                self._append_log(
                    f"PAUSE SAFE BOUNDARY: {phase}; MPos "
                    f"X{mpos[0]:+.3f} Y{mpos[1]:+.3f} Z{mpos[2]:+.3f}"
                )
                self._update_button_states()
            elif kind == "calibration_progress":
                sheet, board, status = payload
                self.operation_var.set(f"Sheet {sheet}: {board} - {status}")
            elif kind == "move_progress":
                move: FlashMove = payload
                self.operation_var.set(f"{move.sheet}/{move.board_id}: {move.kind.value}")
            elif kind == "preview_ready":
                self.preview_worker_active = False
                (
                    image,
                    frame_size,
                    display_size,
                    marker_ids,
                    white_grids,
                    summary,
                ) = payload
                visibility_changed = (
                    self.visible_marker_ids != set(marker_ids)
                    or self.visible_white_grids != white_grids
                )
                self.visible_marker_ids = set(marker_ids)
                self.visible_white_grids = white_grids
                self.visible_white_grid = white_grids[0] if white_grids else None
                self.preview_frame_size = frame_size
                self.preview_display_size = display_size
                self.preview_photo = ImageTk.PhotoImage(image)
                self.preview_label.configure(image=self.preview_photo, text="")
                self.detection_var.set(summary)
                if visibility_changed:
                    self._update_button_states()
            elif kind == "preview_error":
                self.preview_worker_active = False
                self.visible_marker_ids.clear()
                self.visible_white_grid = None
                self.visible_white_grids = ()
                self.camera_status_var.set(f"Camera error: {payload}")
                self._update_button_states()
            elif kind == "machine_position":
                x_mm, y_mm, z_mm, state, local_xy = payload
                if isinstance(local_xy, tuple):
                    work_z = (
                        z_mm - self.z_work_offset_mpos_mm
                        if self.z_work_offset_mpos_mm is not None
                        else z_mm
                    )
                    self.machine_xyz_var.set(
                        f"ArUco XYZ: X {local_xy[0]:+.3f}   Y {local_xy[1]:+.3f}   "
                        f"Z {work_z:+.3f} mm   [{state}]"
                    )
                    self.live_xy_var.set(
                        f"ArUco Local XY: X {local_xy[0]:+.3f} mm   Y {local_xy[1]:+.3f} mm   [{state}]"
                    )
                else:
                    anchor = self.clean_close_anchor
                    saved_anchor = (
                        anchor.get("saved_anchor_mpos_mm")
                        if isinstance(anchor, dict)
                        else None
                    )
                    if isinstance(saved_anchor, tuple) and len(saved_anchor) >= 3:
                        self.machine_xyz_var.set(
                            f"Saved checkpoint XYZ: X {saved_anchor[0]:+.3f}   "
                            f"Y {saved_anchor[1]:+.3f}   Z {saved_anchor[2]:+.3f} mm   "
                            f"[UNRESTORED; GRBL {state}]"
                        )
                    else:
                        self.machine_xyz_var.set(
                            f"Controller XYZ (unreferenced): X {x_mm:+.3f}   "
                            f"Y {y_mm:+.3f}   Z {z_mm:+.3f} mm   [{state}]"
                        )
            elif kind == "keyboard_jog_error":
                generation, error = payload
                if generation == self.keyboard_jog_generation:
                    self.held_jog_key = None
                    self._clear_keyboard_input_state()
                    self._publish_keyboard_jog_stop_request(cancel_active=False)
                    self.keyboard_jogging = False
                    self._show_error(error)
            elif kind == "keyboard_jog_watchdog":
                if payload == self.keyboard_jog_generation:
                    self.held_jog_key = None
                    self._clear_keyboard_input_state()
                    self._publish_keyboard_jog_stop_request(cancel_active=False)
                    self.keyboard_jogging = False
                    self.operation_var.set("Keyboard jog stopped — key heartbeat expired")
                    self._refresh_keyboard_focus_status()
            elif kind == "keyboard_jog_done":
                if payload == self.keyboard_jog_generation:
                    self.held_jog_key = None
                    self.keyboard_jogging = False
                    self.operation_var.set("Keyboard jog stopped")
                    self._refresh_keyboard_focus_status()
            elif kind == "test_progress":
                number, column, row = payload
                self.operation_var.set(f"2×4 test contact {number}/8 — column {column + 1}, row {row + 1}")
            elif kind == "pcb_series_progress":
                number, total, column, row = payload
                self.operation_var.set(
                    f"PCB vision series {number}/{total} — column {column}, row {row}"
                )
            elif kind == "automatic_run_progress":
                sheet, number, total, global_pcb_number, phase = payload
                self.operation_var.set(
                    f"PCB {global_pcb_number}/40 — Sheet {sheet}, position {number}/{total}: {phase}"
                )
                self.pcb_vision_var.set(
                    f"Automatic run: PCB {global_pcb_number}/40 — "
                    f"Sheet {sheet}, position {number}/{total} — {phase}"
                )
        if not self.cnc.connected and not self.cnc_status_var.get().startswith("CNC disconnected"):
            self.cnc_status_var.set("CNC disconnected — press Connect CNC")
            self._invalidate_xy_calibration()
        self._update_button_states()
        self.after(75, self._drain_ui_queue)

    def _queue_log(self, message: str) -> None:
        self._append_factory_batch_event("CNC", message)
        self.ui_queue.put(("log", message))

    def _queue_programmer_log(self, message: str) -> None:
        self._append_factory_batch_event("PROGRAMMER", message)
        self.ui_queue.put(("programmer_log", message))

    def _append_factory_batch_event(self, channel: str, message: str) -> None:
        batch_id = self.__dict__.get("active_factory_batch_id")
        if not batch_id:
            return
        path = self.config_path.parent / "factory_batch_logs" / f"batch_{batch_id}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        line = time.strftime("[%Y-%m-%d %H:%M:%S%z]") + f" {channel}: {message}\n"
        lock = self.__dict__.get("factory_batch_event_lock")
        if lock is None:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
            return
        with lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)

    def _queue_pcb_result_status(self, pcb_number: int, status: str) -> None:
        # Unit-test and recovery helpers may construct the Tk subclass with
        # __new__ only; bypass Tk.__getattr__ so a missing interpreter cannot
        # recurse while this optional UI notification is emitted.
        ui_queue = self.__dict__.get("ui_queue")
        if ui_queue is not None:
            ui_queue.put(("pcb_result_status", (pcb_number, status)))

    def _append_log(self, message: str) -> None:
        self._append_log_widget(self.log_text, message)

    def _append_programmer_log(self, message: str) -> None:
        self._append_log_widget(self.programmer_log_text, message)

    @staticmethod
    def _append_log_widget(widget: tk.Text, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        widget.configure(state=tk.NORMAL)
        widget.insert(tk.END, f"[{timestamp}] {message}\n")
        widget.see(tk.END)
        widget.configure(state=tk.DISABLED)

    def _show_config_status(self) -> None:
        issues = self.config.validation_issues()
        if issues:
            self.config_status_var.set(f"Configuration incomplete: {len(issues)} issue(s)")
            for issue in issues:
                self._append_log(f"CONFIG: {issue}")
        else:
            self.config_status_var.set("Configuration ready")

    def _open_config(self) -> None:
        if sys.platform == "darwin":
            subprocess.run(["open", str(self.config_path)], check=False)
        elif os.name == "nt":
            os.startfile(self.config_path)
        else:
            subprocess.run(["xdg-open", str(self.config_path)], check=False)

    def _toggle_fullscreen(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        self.attributes("-fullscreen", not bool(self.attributes("-fullscreen")))

    def _restart_app(self) -> None:
        """Checkpoint the stationary machine frame and replace this process."""
        if self.busy or self.keyboard_jogging:
            self._show_error(RuntimeError("Pause or finish motion before restarting the app"))
            return
        try:
            if self.cnc.connected:
                self._checkpoint_live_machine_position("app_close")
            self.operation_var.set("Restarting app — machine coordinates checkpointed")
            self.update_idletasks()
            self.closing_event.set()
            self.automatic_cancel_requested.set()
            self.factory_programmer.cancel_active()
            with self.keyboard_jog_condition:
                self.keyboard_jog_condition.notify_all()
            self.cnc.disconnect(reset_controller=False)
            self.camera.disconnect()
            os.execv(sys.executable, [sys.executable, *sys.argv])
        except Exception as exc:
            self.closing_event.clear()
            self._show_error(RuntimeError(f"App restart failed: {exc}"))

    def _reload_config(self) -> None:
        if self.busy:
            messagebox.showinfo("Operation in progress", "Wait for the current operation before reloading.")
            return
        try:
            new_config = load_config(self.config_path)
        except Exception as exc:
            self._show_error(exc)
            return
        if self.cnc.connected:
            try:
                self._checkpoint_live_machine_position("reload")
            except Exception as exc:
                self._show_error(RuntimeError(f"Reload cancelled because position checkpointing failed: {exc}"))
                return
        self.cnc.disconnect()
        self.camera.disconnect()
        self.config = new_config
        self.cnc = GrblController(self.config.cnc, self._queue_log)
        self.camera = CameraDevice(self.config.camera)
        self.xy_motion_calibration = load_motion_calibration(self.config_path.parent / "xy_calibration.json")
        unfinished = self._unfinished_factory_sheets()
        self.factory_startup_conflict = len(unfinished) > 1
        if len(unfinished) == 1:
            self._activate_factory_sheet(unfinished[0])
        else:
            self._activate_factory_sheet(1)
        self.saved_flash_sequence = self._load_saved_flash_sequence(
            self.active_factory_sheet
        )
        self.clean_close_anchor = self._load_clean_close_anchor()
        if isinstance(self.saved_flash_sequence, dict):
            saved_sheets = self.saved_flash_sequence.get("automatic_run_sheet_numbers", [])
            self.automatic_run_sheet_numbers = tuple(
                int(sheet) for sheet in saved_sheets if sheet in {1, 2}
            ) or (int(self.saved_flash_sequence.get("sheet_number", 1)),)
        else:
            self.automatic_run_sheet_numbers = ()
        self.transforms.clear()
        self.generated_moves.clear()
        self._invalidate_xy_calibration()
        self.cnc_status_var.set("CNC disconnected")
        self.camera_status_var.set("Camera disconnected")
        self._show_config_status()
        self._connect_all()

    def _show_error(self, error: object) -> None:
        self._append_log(f"ERROR: {error}")
        if str(error).strip() == "CNC is not connected":
            # Disconnection is an ordinary recoverable state. A modal dialog
            # here blocks the very Connect CNC button needed to recover.
            self.cnc_status_var.set("CNC disconnected — press Connect CNC")
            self.operation_var.set("CNC disconnected — connection available")
            self._update_button_states()
            return
        messagebox.showerror("PCB Flasher", str(error))

    def _on_close(self) -> None:
        if self.close_started:
            return
        self.close_started = True
        motion_active = self.busy or self.keyboard_jogging
        self.closing_event.set()
        self.automatic_cancel_requested.set()
        self.automatic_pause_requested.clear()
        with self.automatic_pause_condition:
            self.automatic_pause_condition.notify_all()
        was_programming = self.programmer_active
        self.factory_programmer.cancel_active()
        with self.keyboard_jog_condition:
            self.keyboard_jog_condition.notify_all()
        try:
            if self.cnc.connected:
                try:
                    if was_programming:
                        # The external command has been terminated. Remove pogo
                        # pressure before closing while leaving this PCB pending.
                        self.cnc.clear_cancel()
                        status = self.cnc.query_status()
                        if str(status.get("state", "")).startswith("Hold"):
                            self.cnc.resume()
                        self.cnc.move_z(self.VISION_Z_MM, self.Z_RETRACT_FEED_MM_MIN)
                    if motion_active:
                        # Freeze the planner first so the persisted XYZ is a
                        # real stationary restart anchor, even when the app is
                        # closed during an automatic transition.
                        self.cnc.feed_hold()
                        deadline = time.monotonic() + 1.5
                        while time.monotonic() < deadline:
                            state = str(self.cnc.query_status().get("state", ""))
                            if state == "Idle" or state.startswith("Hold"):
                                break
                            time.sleep(0.03)
                    self._checkpoint_live_machine_position("app_close")
                except Exception:
                    pass
                if motion_active:
                    self.cnc.cancel_motion()
            self.cnc.disconnect(reset_controller=motion_active)
            self.camera.disconnect()
        finally:
            self.destroy()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vision-calibrated CNC PCB flashing system")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
        help="Path to the machine and panel JSON configuration",
    )
    parser.add_argument("--no-auto-connect", action="store_true", help="Do not connect CNC/camera on startup")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    try:
        app = PcbFlasherApp(args.config, auto_connect=not args.no_auto_connect)
    except Exception as exc:
        messagebox.showerror("PCB Flasher startup failed", str(exc))
        return 1
    # Make scripted development restarts follow the same checkpointing path as
    # closing the window from its title bar.
    for shutdown_signal in (signal.SIGTERM, signal.SIGINT):
        signal.signal(shutdown_signal, lambda _signum, _frame: app.after(0, app._on_close))
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
