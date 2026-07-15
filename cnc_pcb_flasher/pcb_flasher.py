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
    Z_RETRACT_FEED_MM_MIN = 400.0
    Z_INITIAL_RELEASE_MM = 1.5
    CV_CORRECTION_FEED_MM_MIN = 600.0
    AUTOMATIC_FLASH_DWELL_S = 1.0
    AUTOMATIC_FLASH_EXTRA_DEPTH_MM = 0.2
    AUTOMATIC_CV_SEQUENCE_NUMBERS = frozenset({1, 2, 3, 4, 7, 14, 17, 20})
    ARUCO_MARKER_ID = 2
    SHEET_COLUMNS = 2
    SHEET_ROWS = 10
    CAMERA_UNREACHABLE_TOP_ROWS = 3
    # Startup centers the nearest large white sensor on the literal optical
    # center. Later grid/flash stages will build from this registered pose.
    VISION_REFERENCE_X_RATIO = 0.5
    VISION_REFERENCE_Y_RATIO = 0.5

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

        self.config_path = config_path.resolve()
        self.config = load_config(self.config_path)
        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.cnc = GrblController(self.config.cnc, self._queue_log)
        self.camera = CameraDevice(self.config.camera)
        self.transforms: dict[str, RigidTransform] = {}
        self.generated_moves: dict[str, tuple[FlashMove, ...]] = {}
        self.busy = False
        self.action_buttons: dict[str, ttk.Button] = {}
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.preview_display_size: tuple[int, int] | None = None
        self.preview_frame_size: tuple[int, int] | None = None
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
        self.keyboard_jog_generation = 0
        self.keyboard_jog_condition = threading.Condition()
        self.keyboard_jog_request: tuple[int, int, int, float, int, int] = (0, 0, 0, 1.0, 1000, 0)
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
        self.saved_flash_sequence = self._load_saved_flash_sequence()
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
        self.machine_xyz_var = tk.StringVar(value="Machine XYZ: waiting for GRBL status")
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
        self.transform_vars = {
            "A": tk.StringVar(value="Not calibrated"),
            "B": tk.StringVar(value="Not calibrated"),
        }

        self._build_ui()
        self._bind_jog_keys()
        self._update_button_states()
        self._show_config_status()
        # Legacy multi-board transforms are intentionally not loaded while the
        # calibration-only ArUco workflow is being commissioned.
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind_all("<Escape>", self._cancel_from_key)
        self.after(75, self._drain_ui_queue)
        self.after(120, self._refresh_preview)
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
        self.action_buttons["unlock"] = ttk.Button(connection, text="Unlock", command=self._unlock)
        self.action_buttons["unlock"].grid(row=0, column=2, padx=3)
        self.action_buttons["home_z"] = ttk.Button(connection, text="Home Z", command=self._home_z)
        self.action_buttons["home_z"].grid(row=0, column=3, padx=3)
        self.action_buttons["cancel"] = ttk.Button(connection, text="Cancel", command=self._cancel)
        self.action_buttons["cancel"].grid(row=0, column=4, padx=3)
        ttk.Separator(connection, orient=tk.VERTICAL).grid(row=0, column=7, sticky="ns", padx=10)
        ttk.Label(connection, textvariable=self.camera_status_var).grid(row=0, column=8, padx=(0, 10))
        self.action_buttons["connect_camera"] = ttk.Button(connection, text="Connect Camera", command=self._connect_camera)
        self.action_buttons["connect_camera"].grid(row=0, column=9, padx=3)
        ttk.Button(connection, text="Open Config", command=self._open_config).grid(row=0, column=10, padx=3)
        self.action_buttons["reload"] = ttk.Button(connection, text="Reload", command=self._reload_config)
        self.action_buttons["reload"].grid(row=0, column=11, padx=(3, 0))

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
        log_frame.columnconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, height=7, wrap=tk.WORD, state=tk.DISABLED)
        self.log_text.grid(row=0, column=0, sticky="ew")
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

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

    def _load_saved_flash_sequence(self) -> dict[str, Any] | None:
        path = self.config_path.parent / "sheet1_manual_flash_sequence.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(payload, dict):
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
        cnc_connected = self.cnc.connected
        camera_connected = self.camera.connected
        enabled("connect_cnc", idle and not cnc_connected)
        enabled("connect_camera", idle and not camera_connected)
        enabled("unlock", idle and cnc_connected)
        enabled("home_z", idle and cnc_connected)
        enabled(
            "center_qr1",
            idle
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
            and isinstance(
                self.sheet2_start_record.get("sheet1_last_pogo_to_sheet2_sensor_xy_mm"), list
            )
            and "flash" in self.z_level_records
        )
        enabled("run_sheet1", automatic_run_ready)
        enabled("run_sheet2", automatic_run_ready)
        enabled("run_all", automatic_run_ready)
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
        enabled("keyboard_control", idle and cnc_connected)
        enabled("reset_key_signals", cnc_connected and not self.busy)
        enabled("reload", idle)
        # These remain available during a task as safety/recovery controls.
        enabled("hold", cnc_connected and self.busy and not self.program_paused)
        saved_resume_available = (
            idle
            and isinstance(self.saved_flash_sequence, dict)
            and self._saved_run_has_remaining(self.saved_flash_sequence)
        )
        enabled(
            "resume",
            cnc_connected and ((self.busy and self.program_paused) or saved_resume_available),
        )
        resume_button = self.action_buttons.get("resume")
        if resume_button is not None:
            resume_button.configure(text="Resume" if self.busy else "Resume Saved Run")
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
        if self.cnc.connected and not self.busy and not self.keyboard_jogging:
            self.keyboard_enabled = not self.keyboard_enabled
        self._refresh_keyboard_focus_status()
        return "break"

    def _reset_key_signals(self) -> None:
        """Recover keyboard jogging without disconnecting the GRBL session."""
        for timer_id in self.jog_release_after_ids.values():
            self.after_cancel(timer_id)
        self.jog_release_after_ids.clear()
        self.jog_release_times.clear()
        self.pressed_jog_keys.clear()
        self.held_jog_key = None
        try:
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
        available = self.keyboard_enabled and self.cnc.connected and not self.busy
        self.keyboard_focus_var.set("Keys Enabled" if available else "Keys Disabled")

    def _on_keyboard_focus_out(self, _event: tk.Event | None = None) -> None:
        self.after_idle(self._refresh_keyboard_focus_status)

    def _on_jog_key_press(self, event: tk.Event, x: int = 0, y: int = 0, z: int = 0) -> str | None:
        self._refresh_keyboard_focus_status()
        if not self.keyboard_enabled or self.busy or not self.cnc.connected:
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
        if new_key and (x or y):
            self._invalidate_pcb_target_tracking("manual keyboard XY jog")
            self._invalidate_flash_sequence("manual keyboard XY jog")
        self.pressed_jog_keys[key] = (x, y, z)
        # Each real or auto-repeat KeyPress requests one bounded segment.
        # Repeated requests are collapsed by the single serial worker.
        self._restart_keyboard_jog(step, feed)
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
        return "break" if self.focus_get() is self.keyboard_focus_label else None

    def _finalize_jog_key_release(self, key: str) -> None:
        self.jog_release_after_ids.pop(key, None)
        self.jog_release_times.pop(key, None)
        if key not in self.pressed_jog_keys:
            return
        self.pressed_jog_keys.pop(key, None)

    def _restart_keyboard_jog(self, step: float, feed: int) -> None:
        x = max(-1, min(1, sum(vector[0] for vector in self.pressed_jog_keys.values())))
        y = max(-1, min(1, sum(vector[1] for vector in self.pressed_jog_keys.values())))
        z = max(-1, min(1, sum(vector[2] for vector in self.pressed_jog_keys.values())))
        with self.keyboard_jog_condition:
            self.keyboard_jog_generation += 1
            generation = self.keyboard_jog_generation
            self.keyboard_jog_request = (x, y, z, step, feed, generation)
            self.keyboard_jog_condition.notify_all()
        self.keyboard_jogging = True
        self.held_jog_key = next(iter(self.pressed_jog_keys), None)
        if x or y or z:
            self.operation_var.set(
                f"Keyboard jog step X{x:+d} Y{y:+d} Z{z:+d} at {feed} mm/min"
            )
        else:
            self.operation_var.set("Stopping keyboard jog")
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
            self.keyboard_jog_generation += 1
            generation = self.keyboard_jog_generation
            self.keyboard_jog_request = (0, 0, 0, 1.0, int(self.jog_feed_var.get()), generation)
            if cancel_active and self.cnc.connected:
                self.cnc.cancel_jog()
            self.keyboard_jog_condition.notify_all()
            return generation

    def _keyboard_jog_worker_loop(self) -> None:
        """Serialize bounded keyboard jogs and process only the newest request."""
        processed_generation = -1
        while not self.closing_event.is_set():
            with self.keyboard_jog_condition:
                while (
                    self.keyboard_jog_request[5] == processed_generation
                    and not self.closing_event.is_set()
                ):
                    self.keyboard_jog_condition.wait(timeout=0.25)
                if self.closing_event.is_set():
                    return
                x, y, z, step, feed, generation = self.keyboard_jog_request
                processed_generation = generation
            try:
                # A reset may have canceled the prior bounded segment. Recover
                # it once, then issue exactly one command for this generation.
                self.cnc.recover_jog_idle()
                with self.keyboard_jog_condition:
                    if self.keyboard_jog_request[5] != generation:
                        continue
                if not any((x, y, z)):
                    self.ui_queue.put(("keyboard_jog_done", generation))
                    continue
                self.cnc.jog_relative(
                    x_mm=x * step,
                    y_mm=y * step,
                    z_mm=z * step,
                    feed_mm_min=feed,
                )
                with self.keyboard_jog_condition:
                    current = self.keyboard_jog_request[5] == generation
                if current:
                    self.ui_queue.put(("keyboard_jog_done", generation))
            except Exception as exc:
                with self.keyboard_jog_condition:
                    stale = self.keyboard_jog_request[5] != generation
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
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            position_status,
            textvariable=self.machine_xyz_var,
            font=("TkFixedFont", 12),
        ).grid(row=1, column=0, sticky="w", pady=(5, 0))
        summaries = ttk.Frame(self.calibration_tab)
        summaries.grid(row=3, column=0, sticky="ew", pady=(4, 8))
        summaries.columnconfigure(0, weight=1)
        program_controls = ttk.Frame(summaries)
        program_controls.grid(row=0, column=0, sticky="ew", pady=(8, 0))
        self.action_buttons["run_sheet1"] = ttk.Button(
            program_controls,
            text="Run Sheet 1",
            command=lambda: self._run_automatic_sheets((1,)),
            padding=(24, 10),
        )
        self.action_buttons["run_sheet1"].grid(row=0, column=0, sticky="ew", padx=(0, 6), pady=(0, 6))
        self.action_buttons["run_sheet2"] = ttk.Button(
            program_controls,
            text="Run Sheet 2",
            command=lambda: self._run_automatic_sheets((2,)),
            padding=(24, 10),
        )
        self.action_buttons["run_sheet2"].grid(row=0, column=1, sticky="ew", pady=(0, 6))
        self.action_buttons["run_all"] = ttk.Button(
            program_controls,
            text="Run All — Sheet 1 then Sheet 2",
            command=lambda: self._run_automatic_sheets((1, 2)),
            padding=(24, 10),
        )
        self.action_buttons["run_all"].grid(
            row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6)
        )
        self.action_buttons["hold"] = ttk.Button(
            program_controls, text="Pause", command=self._hold, padding=(18, 8)
        )
        self.action_buttons["hold"].grid(row=2, column=0, sticky="ew", padx=(0, 6))
        self.action_buttons["resume"] = ttk.Button(
            program_controls, text="Resume", command=self._resume, padding=(18, 8)
        )
        self.action_buttons["resume"].grid(row=2, column=1, sticky="ew")
        program_controls.columnconfigure(0, weight=1)
        program_controls.columnconfigure(1, weight=1)
        ttk.Label(
            program_controls,
            text=(
                "Calibrate from ArUco ID 2 before running. Each target moves to its pogo position, "
                f"holds at Flash Z for {self.AUTOMATIC_FLASH_DWELL_S:.0f} second, then retracts to Vision Z. "
                "CV centers positions 1–4, 7, 14, 17, and 20; intervening positions use the fitted lattice. "
                f"The top {self.CAMERA_UNREACHABLE_TOP_ROWS} rows use extrapolated XY."
            ),
            wraplength=650,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))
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
        if self.busy or self.keyboard_jogging:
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
        self._invalidate_pcb_target_tracking("camera click-to-move")
        self._invalidate_flash_sequence("camera click-to-move")

        def operation() -> None:
            self.cnc.clear_cancel()
            self.cnc.move_relative_xy(correction[0], correction[1], feed)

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
        saved = self._load_saved_flash_sequence()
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

    def _run_automatic_sheets(self, sheet_numbers: tuple[int, ...]) -> None:
        if not sheet_numbers or any(sheet not in {1, 2} for sheet in sheet_numbers):
            self._show_error(ValueError("Automatic runs support Sheet 1 and Sheet 2 only."))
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
                f"Place ArUco ID {self.ARUCO_MARKER_ID} in view and press Calibrate before running.",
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
            starts = {sheet: self._sheet_start_offset_from_aruco(sheet) for sheet in sheet_numbers}
            _start, flash_offset, _right, _up = self._flash_sequence_geometry()
        except Exception as exc:
            self._show_error(exc)
            return
        total = len(sheet_numbers) * len(self.flash_sequence_route)
        label = " and ".join(f"Sheet {sheet}" for sheet in sheet_numbers)
        start_lines = "\n".join(
            f"Sheet {sheet} (PCBs {self._global_pcb_number(sheet, 0)}-"
            f"{self._global_pcb_number(sheet, len(self.flash_sequence_route) - 1)}) "
            f"bottom-left sensor: ArUco ΔX {starts[sheet][0]:+.3f}, "
            f"ΔY {starts[sheet][1]:+.3f} mm"
            for sheet in sheet_numbers
        )
        if not messagebox.askyesno(
            f"Run {label}",
            f"Run {total} simulated flash positions from the current calibrated coordinates?\n\n"
            f"{start_lines}\n\nAt every pogo position: descend to Flash Z {flash_z:+.3f} mm "
            f"({self.AUTOMATIC_FLASH_EXTRA_DEPTH_MM:.1f} mm deeper than the recorded reference), "
            f"hold for {self.AUTOMATIC_FLASH_DWELL_S:.0f} second, and retract to Vision Z "
            f"{self.VISION_Z_MM:+.3f} mm.\n\n"
            "No programmer command is sent yet. Keep the full XY path clear and the emergency stop accessible.",
            icon=messagebox.WARNING,
        ):
            return
        self.automatic_run_sheet_numbers = sheet_numbers
        self._invalidate_flash_sequence("starting automatic run", update_status=False)
        self.pcb_target_centered = False

        def operation() -> list[dict[str, object]]:
            self.cnc.clear_cancel()
            self._ensure_vision_z()
            completed: list[dict[str, object]] = []
            for sheet in sheet_numbers:
                completed.extend(
                    self._run_one_automatic_sheet(
                        sheet,
                        aruco_origin,
                        starts[sheet],
                        flash_offset,
                        flash_z,
                    )
                )
            return completed

        def done(completed: list[dict[str, object]]) -> None:
            self.pcb_target_centered = False
            self.pcb_vision_var.set(
                f"Automatic run complete: {len(completed)}/{total} simulated flash positions"
            )
            self.operation_var.set(f"{label} complete — {len(completed)} simulated flashes")
            self._queue_log(
                f"AUTOMATIC RUN COMPLETE: {label}; {len(completed)}/{total} positions"
            )
            self._update_button_states()

        self._run_task(f"Running {label} automatically", operation, done)

    def _run_one_automatic_sheet(
        self,
        sheet_number: int,
        aruco_origin: tuple[float, float],
        start_offset: tuple[float, float],
        flash_offset: tuple[float, float],
        flash_z: float,
        *,
        resume_from_index: int | None = None,
    ) -> list[dict[str, object]]:
        """Run one 2×10 sheet, optionally continuing after a saved slot."""
        _start, _flash, nominal_right, nominal_up = self._flash_sequence_geometry()
        continuing = resume_from_index is not None
        first_centering: dict[str, object] | None = None
        first_sensor: tuple[float, float, float] | None = None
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
            first_centering = self._center_pcb_target_operation(
                maximum_total_mm=30.0,
                positive_y_limit_mm=30.0,
                allow_isolated_anywhere=True,
                high_precision=True,
            )
            first_sensor = self._query_idle_mpos()
            observations = {(0, 0): (first_sensor[0], first_sensor[1])}
            actual_positions = {}
            self.flash_sequence_sheet = sheet_number
            self.flash_sequence_aruco_origin = aruco_origin
            self.flash_sequence_observations = observations
            self.flash_sequence_actual_positions = actual_positions
            # No automatic slot is considered complete until its contact and
            # dwell have both finished and the checkpoint below is written.
            self.flash_sequence_index = None
            first_index = 0
        completed: list[dict[str, object]] = []

        for index in range(first_index, len(self.flash_sequence_route)):
            column, row = self.flash_sequence_route[index]
            global_pcb_number = self._global_pcb_number(sheet_number, index)
            camera_reachable = self._slot_camera_reachable(row)
            use_cv = self._automatic_slot_uses_cv(index, row)
            centered = False
            fallback_reason: str | None = None
            if index == 0:
                if first_sensor is None or first_centering is None:
                    raise RuntimeError("Fresh Sheet 1 sensor registration is unavailable.")
                sensor_xy = (first_sensor[0], first_sensor[1])
                self.cnc.move_relative_xy(
                    flash_offset[0], flash_offset[1], self.config.motion.xy_feed_mm_min
                )
                centered = True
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
                    if continuing and index == first_index:
                        # Resume recovery always establishes Vision Z first;
                        # there is no contact-height retract to overlap on this
                        # first restored transition.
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
                            maximum_total_mm=8.0,
                            positive_y_limit_mm=8.0,
                            allow_isolated_near_reference=True,
                            high_precision=True,
                        )
                    except SensorDetectionError as exc:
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
            self._queue_log(
                f"PCB {global_pcb_number}/40 (Sheet {sheet_number}, position {index + 1}/20): "
                "descending to Flash Z"
            )
            self.ui_queue.put(
                (
                    "automatic_run_progress",
                    (sheet_number, index + 1, 20, global_pcb_number, "descending to Flash Z"),
                )
            )
            contact_active = False
            try:
                self.cnc.move_z(flash_z, self.Z_RETRACT_FEED_MM_MIN)
                contact_active = True
                contact_mpos = self._query_idle_mpos()
                self.ui_queue.put(
                    (
                        "automatic_run_progress",
                        (
                            sheet_number,
                            index + 1,
                            20,
                            global_pcb_number,
                            f"simulated flash — {self.AUTOMATIC_FLASH_DWELL_S:.0f} second",
                        ),
                    )
                )
                self.cnc.dwell(self.AUTOMATIC_FLASH_DWELL_S)
                if index == len(self.flash_sequence_route) - 1:
                    self.cnc.move_z(self.VISION_Z_MM, self.Z_RETRACT_FEED_MM_MIN)
                    contact_active = False
            except Exception:
                if contact_active and self.cnc.connected:
                    try:
                        self.cnc.clear_cancel()
                        self.cnc.resume()
                        self.cnc.move_z(self.VISION_Z_MM, self.Z_RETRACT_FEED_MM_MIN)
                    except Exception as retract_error:
                        self._queue_log(f"AUTOMATIC SAFE RETRACT FAILED: {retract_error}")
                self._queue_log(
                    f"PCB {global_pcb_number}/40 FAILED or was interrupted "
                    f"(Sheet {sheet_number}, position {index + 1}/20); it was not checkpointed complete"
                )
                raise

            actual_positions[(column, row)] = contact_mpos
            self.flash_sequence_observations = dict(observations)
            self.flash_sequence_actual_positions = dict(actual_positions)
            self.flash_sequence_index = index
            vision_mpos = self._query_idle_mpos()
            self._save_flash_sequence_map(vision_mpos, checkpoint_reason="automatic_run")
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
                }
            )
            self._queue_log(
                f"PCB {global_pcb_number}/40 COMPLETE (Sheet {sheet_number}, "
                f"position {index + 1}/20) — {source}"
            )
            self.ui_queue.put(
                (
                    "automatic_run_progress",
                    (sheet_number, index + 1, 20, global_pcb_number, f"complete — {source}"),
                )
            )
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
            else sequence.get("last_completed_sequence_number", sequence.get("current_sequence_number"))
        )
        payload = {
            "coordinate_space": "GRBL MPos",
            "mpos_mm": [float(mpos[0]), float(mpos[1]), float(mpos[2])],
            "current_machine_mpos_mm": [float(mpos[0]), float(mpos[1]), float(mpos[2])],
            "coordinate_frame_preserved": reason in {"app_close", "reload"},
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
            if reason in {"app_close", "reload"} and not sequence_frame_is_active:
                # A serial reconnect may have reset numeric MPos before the
                # saved sequence was resumed/rebased. Associating that new
                # zero-based frame with the old sequence origin would destroy
                # the valid recovery anchor.
                self._queue_log(
                    f"POSITION CHECKPOINT ({reason}) skipped: saved sequence frame is not active; "
                    f"live reset-frame MPos X{position[0]:+.3f} Y{position[1]:+.3f} Z{position[2]:+.3f}"
                )
                return position
            self._save_last_machine_position(position, reason)
            if self.flash_sequence_index is not None:
                self._save_flash_sequence_map(position, checkpoint_reason=reason)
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
            "coordinate_reference_type": (
                "aruco_id_2" if self.flash_sequence_sheet == 1 else "sheet2_transition_start"
            ),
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
        path = self.config_path.parent / "sheet1_manual_flash_sequence.json"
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
        """Continue after the last completed checkpoint without repeating it."""
        if self.flash_sequence_index is None or self.flash_sequence_aruco_origin is None:
            self._show_error(RuntimeError("Saved automatic sequence state was not restored."))
            return
        flash_record = self.z_level_records.get("flash")
        if flash_record is None:
            self._show_error(RuntimeError("A commissioned Flash Z level is required to resume."))
            return
        current_sheet = self.flash_sequence_sheet
        requested = self.automatic_run_sheet_numbers or (current_sheet,)
        if current_sheet in requested:
            remaining_sheets = requested[requested.index(current_sheet) :]
        else:
            remaining_sheets = (current_sheet,)
        try:
            flash_z = self._automatic_flash_z(float(flash_record["work_z_mm"]))
            _start, flash_offset, _right, _up = self._flash_sequence_geometry()
            starts = {
                sheet: self._sheet_start_offset_from_aruco(sheet)
                for sheet in remaining_sheets
            }
        except Exception as exc:
            self._show_error(exc)
            return
        resume_index = self.flash_sequence_index + 1
        aruco_origin = self.flash_sequence_aruco_origin
        total_remaining = max(0, len(self.flash_sequence_route) - resume_index)
        total_remaining += max(0, len(remaining_sheets) - 1) * len(self.flash_sequence_route)
        self.program_paused = False

        def operation() -> list[dict[str, object]]:
            self.cnc.clear_cancel()
            self._ensure_vision_z()
            completed: list[dict[str, object]] = []
            for position, sheet in enumerate(remaining_sheets):
                completed.extend(
                    self._run_one_automatic_sheet(
                        sheet,
                        aruco_origin,
                        starts[sheet],
                        flash_offset,
                        flash_z,
                        resume_from_index=(resume_index if position == 0 else None),
                    )
                )
            return completed

        def done(completed: list[dict[str, object]]) -> None:
            self.pcb_target_centered = False
            self.pcb_vision_var.set(
                f"Resumed automatic run complete: {len(completed)}/{total_remaining} remaining positions"
            )
            self.operation_var.set("Saved automatic run complete")
            self._queue_log(
                f"AUTOMATIC RESUME COMPLETE: {len(completed)}/{total_remaining} remaining positions"
            )
            self._update_button_states()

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
            f"from saved flash {current_number}/20.\n\nThe machine will home Z for clearance, {continuation}. "
            "It will not return to the previous pogo first. Keep the XY path clear. Continue?",
            icon=messagebox.WARNING,
        ):
            return

        self.z_homed_session = False
        self.z_work_offset_mpos_mm = None

        def operation() -> tuple[float, float, float]:
            self.cnc.clear_cancel()
            self.cnc.home_z()
            homed = self.cnc.query_status()
            mpos = homed.get("MPos")
            wpos = homed.get("WPos")
            if not isinstance(mpos, tuple) or len(mpos) < 3:
                raise RuntimeError("GRBL did not report MPos after Z homing")
            if isinstance(wpos, tuple):
                self.z_work_offset_mpos_mm = float(mpos[2]) - float(wpos[2])
            else:
                self.z_work_offset_mpos_mm = float(mpos[2]) + 1.0
            self.z_homed_session = True
            return float(mpos[0]), float(mpos[1]), float(mpos[2])

        def done(homed_mpos: tuple[float, float, float]) -> None:
            self._activate_saved_sequence_state(saved, old_origin, old_origin)
            self.z_reference_var.set("Z HOMED — current controller frame retained")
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
            if self._saved_run_has_remaining(saved):
                self.after_idle(lambda: self._continue_saved_automatic_run(saved))

        self._run_task("Homing Z before same-session sequence continuation", operation, done)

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
            + "The machine will home Z, "
            + (
                f"rebase the saved sheet coordinates here, and continue directly to flash {int(next_number)}/20."
                if isinstance(next_number, int)
                else "rebase the completed sequence here."
            ),
            icon=messagebox.WARNING,
        ):
            return
        self.z_homed_session = False
        self.z_work_offset_mpos_mm = None

        def operation() -> tuple[tuple[float, float, float], tuple[float, float]]:
            self.cnc.clear_cancel()
            self.cnc.home_z()
            homed = self.cnc.query_status()
            mpos = homed.get("MPos")
            wpos = homed.get("WPos")
            if not isinstance(mpos, tuple) or len(mpos) < 3:
                raise RuntimeError("GRBL did not report MPos after Z homing")
            if isinstance(wpos, tuple):
                self.z_work_offset_mpos_mm = float(mpos[2]) - float(wpos[2])
            else:
                self.z_work_offset_mpos_mm = float(mpos[2]) + 1.0
            self.z_homed_session = True
            shift = (float(mpos[0]) - anchor_mpos[0], float(mpos[1]) - anchor_mpos[1])
            return (
                (float(mpos[0]), float(mpos[1]), float(mpos[2])),
                (old_origin[0] + shift[0], old_origin[1] + shift[1]),
            )

        def done(result: tuple[tuple[float, float, float], tuple[float, float]]) -> None:
            homed_mpos, new_origin = result
            self._activate_saved_sequence_state(saved, old_origin, new_origin)
            # Adopt the new serial session immediately. The next checkpoint
            # writes all rebased coordinates with this session token.
            saved["controller_session_id"] = self.controller_session_id
            self.saved_flash_sequence = saved
            self.z_reference_var.set("Z HOMED — clean restart coordinate frame recovered")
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
            if self._saved_run_has_remaining(saved):
                self.after_idle(lambda: self._continue_saved_automatic_run(saved))

        self._run_task("Homing Z and recovering clean-restart coordinates", operation, done)

    def _resume_saved_flash_sequence(self) -> None:
        saved = self._load_saved_flash_sequence()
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
                if last_position_payload.get("checkpoint_reason") in {"app_close", "reload"}:
                    clean_restart_anchor = (float(last_current[0]), float(last_current[1]))
                    exact_close_checkpoint = True
        if (
            clean_restart_anchor is None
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
        saved_sheet = int(saved.get("sheet_number", 1))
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
        if direct_continuity:
            resume_description = (
                f"Live XY matches the saved current position within {continuity_error_mm:.3f} mm. "
                "The saved coordinate frame will be used directly; ArUco is not required."
            )
            motion_description = (
                f"The machine will home Z and return at safe Vision Z {self.VISION_Z_MM:+.1f} mm "
                "to the saved pogo XY. No Z contact will occur."
            )
        else:
            resume_description = (
                "Live XY continuity was lost, so the saved coordinate frame will be rebuilt from "
                f"visible ArUco ID {self.ARUCO_MARKER_ID}."
            )
            motion_description = (
                f"The machine will home Z, center ArUco ID {self.ARUCO_MARKER_ID}, then return at safe "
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

        self.z_homed_session = False
        self.z_work_offset_mpos_mm = None

        def operation() -> dict[str, object]:
            self.cnc.clear_cancel()
            self.cnc.home_z()
            homed = self.cnc.query_status()
            mpos = homed.get("MPos")
            wpos = homed.get("WPos")
            if not isinstance(mpos, tuple) or len(mpos) < 3:
                raise RuntimeError("GRBL did not report MPos after Z homing")
            if isinstance(wpos, tuple):
                self.z_work_offset_mpos_mm = float(mpos[2]) - float(wpos[2])
            else:
                self.z_work_offset_mpos_mm = float(mpos[2]) + 1.0
            self.z_homed_session = True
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
            self.z_reference_var.set(f"Z HOMED — resumed at Vision Z {self.VISION_Z_MM:+.3f} mm")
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
            if self._saved_run_has_remaining(saved):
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
                        maximum_total_mm=8.0,
                        positive_y_limit_mm=8.0,
                        allow_isolated_near_reference=True,
                        high_precision=True,
                    )
                except SensorDetectionError as exc:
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
            self.cnc.feed_hold()
            self.program_paused = True
            self.operation_var.set("Pausing — saving current machine position")
            self._update_button_states()

            def checkpoint_pause() -> None:
                try:
                    deadline = time.monotonic() + 4.0
                    last_state = "unknown"
                    while time.monotonic() < deadline:
                        status = self.cnc.query_status()
                        last_state = str(status.get("state", "unknown"))
                        if last_state == "Idle" or last_state.startswith("Hold"):
                            self._checkpoint_live_machine_position("pause")
                            self.ui_queue.put(("pause_checkpoint", last_state))
                            return
                        time.sleep(0.03)
                    raise RuntimeError(
                        f"GRBL did not enter Hold for pause checkpoint; state={last_state}"
                    )
                except Exception as exc:
                    self.ui_queue.put(("pause_checkpoint_error", exc))

            threading.Thread(target=checkpoint_pause, daemon=True).start()
        except Exception as exc:
            self._show_error(exc)

    def _resume(self) -> None:
        if not self.busy:
            self._resume_saved_flash_sequence()
            return
        try:
            self.cnc.resume()
            self.program_paused = False
            self.operation_var.set("Automatic run resumed")
            self._update_button_states()
        except Exception as exc:
            self._show_error(exc)

    def _cancel(self) -> None:
        self.program_paused = False
        cancelling_keyboard_jog = self.keyboard_jogging
        self.held_jog_key = None
        for timer_id in self.jog_release_after_ids.values():
            self.after_cancel(timer_id)
        self.jog_release_after_ids.clear()
        self.jog_release_times.clear()
        self.pressed_jog_keys.clear()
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
        for timer_id in self.jog_release_after_ids.values():
            self.after_cancel(timer_id)
        self.jog_release_after_ids.clear()
        self.jog_release_times.clear()
        self.pressed_jog_keys.clear()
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
                        frame_count=12 if high_precision else (36 if isolated_mode else 18),
                        allow_isolated_near_expected=allow_isolated_near_reference,
                        fallback_pitch_px=(float(fallback_pitch[0]), float(fallback_pitch[1])),
                        # Automatic runs need a short exposure-settle window.
                        # Six discarded frames plus twelve measured frames is
                        # normally below one second while retaining a robust
                        # eight-frame lock requirement.
                        settle_frame_count=(
                            (6 if high_precision else 60)
                            if isolated_mode and iteration == 1
                            else None
                        ),
                        expected_sheet_column=expected_sheet_column,
                        allow_isolated_anywhere=allow_isolated_anywhere,
                        minimum_locked_frames=(8 if high_precision else 6) if isolated_mode else None,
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
                if error_norm_px > previous_error_norm_px + increase_limit:
                    raise RuntimeError(
                        "Sensor error increased after motion; centering stopped before another move."
                    )
                stalled_iteration = 6 if high_precision else 3
                required_improvement = 0.25 if high_precision else 1.0
                if iteration >= stalled_iteration and error_norm_px >= previous_error_norm_px - required_improvement:
                    raise RuntimeError(
                        "Sensor centering was not making progress; motion was stopped."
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
            if distance > 10.0:
                correction *= 10.0 / distance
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
                raise RuntimeError(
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
            raise RuntimeError(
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
            )
            centered = self.cnc.query_status().get("MPos")
            if not isinstance(centered, tuple):
                raise RuntimeError("GRBL did not report centered MPos")
            start_xy = (float(start[0]), float(start[1]))
            center_xy = (float(centered[0]), float(centered[1]))
            displacement = (center_xy[0] - start_xy[0], center_xy[1] - start_xy[1])
            return tray, start_xy, center_xy, displacement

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

        self._run_task("Homing Z, centering ArUco, setting XY 0,0", operation, done)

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
        try:
            if self.camera.connected:
                frame = self.camera.read()
                markers = detect_markers(frame)
                self.visible_marker_ids = set(markers)
                white_candidates = detect_white_rectangle_candidates(frame)
                white_grids = ()
                sheet_divider_x = detect_vertical_sheet_divider(frame)
                self.visible_white_grids = white_grids
                self.visible_white_grid = white_grids[0] if white_grids else None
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
                    cv2.line(annotated, (divider_x, 0), (divider_x, frame.shape[0] - 1), (255, 80, 255), 3)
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
                available_width = self.preview_label.winfo_width() - 4
                available_height = self.preview_label.winfo_height() - 4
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
                self.preview_frame_size = (int(frame.shape[1]), int(frame.shape[0]))
                self.preview_display_size = (int(image.width), int(image.height))
                self.preview_photo = ImageTk.PhotoImage(image)
                self.preview_label.configure(image=self.preview_photo, text="")
                summaries: list[str] = []
                if markers:
                    summaries.append(", ".join(
                        f"ID {marker_id} at ({marker.center_px[0]:.1f}, {marker.center_px[1]:.1f}) px"
                        for marker_id, marker in sorted(markers.items())
                    ))
                if white_grids:
                    side_counts = None
                    if sheet_divider_x is not None:
                        side_counts = (
                            sum(c.center_px[0] < sheet_divider_x for c in white_candidates),
                            sum(c.center_px[0] > sheet_divider_x for c in white_candidates),
                        )
                    summaries.append(
                        f"Sensor grids: {len(white_grids)} column(s), "
                        f"{sum(len(grid.rectangles) for grid in white_grids)} visible rectangle(s) | "
                        + ", ".join(
                            f"C{index} pitch {grid.row_pitch_px:.1f}px RMS {grid.rms_residual_px:.1f}px"
                            for index, grid in enumerate(white_grids, start=1)
                        )
                        + (
                            f" | divider sides L={side_counts[0]} R={side_counts[1]}"
                            if side_counts is not None
                            else ""
                        )
                    )
                else:
                    summaries.append(f"Sensor grid not locked ({len(white_candidates)} appearance candidate(s))")
                self.detection_var.set(" | ".join(summaries))
                self._update_button_states()
        except Exception as exc:
            self.visible_marker_ids.clear()
            self.visible_white_grid = None
            self.visible_white_grids = ()
            self.camera_status_var.set(f"Camera error: {exc}")
        finally:
            self.after(120, self._refresh_preview)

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
        self.busy = True
        self.operation_var.set(label)
        self._update_button_states()

        def worker() -> None:
            try:
                result = operation()
            except Exception as exc:
                self.ui_queue.put(("task_error", exc))
            else:
                self.ui_queue.put(("task_done", (label, result, on_success)))

        threading.Thread(target=worker, daemon=True).start()

    def _drain_ui_queue(self) -> None:
        while True:
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._append_log(str(payload))
            elif kind == "task_error":
                self.busy = False
                self.program_paused = False
                self.operation_var.set("Operation failed")
                self._show_error(payload)
            elif kind == "task_done":
                label, result, callback = payload
                self.busy = False
                self.program_paused = False
                self.operation_var.set(f"{label} complete")
                if callback:
                    callback(result)
            elif kind == "pause_checkpoint":
                self.operation_var.set(f"Paused and checkpointed — GRBL {payload}")
                self._append_log(f"PAUSE CHECKPOINT SAVED: GRBL {payload}")
            elif kind == "pause_checkpoint_error":
                self._append_log(f"PAUSE CHECKPOINT FAILED: {payload}")
                self.operation_var.set("Paused, but checkpoint save failed")
            elif kind == "calibration_progress":
                sheet, board, status = payload
                self.operation_var.set(f"Sheet {sheet}: {board} - {status}")
            elif kind == "move_progress":
                move: FlashMove = payload
                self.operation_var.set(f"{move.sheet}/{move.board_id}: {move.kind.value}")
            elif kind == "machine_position":
                x_mm, y_mm, z_mm, state, local_xy = payload
                self.machine_xyz_var.set(
                    f"Machine XYZ: X {x_mm:+.3f}   Y {y_mm:+.3f}   Z {z_mm:+.3f} mm   [{state}]"
                )
                if isinstance(local_xy, tuple):
                    self.live_xy_var.set(
                        f"ArUco Local XY: X {local_xy[0]:+.3f} mm   Y {local_xy[1]:+.3f} mm   [{state}]"
                    )
            elif kind == "keyboard_jog_error":
                generation, error = payload
                if generation == self.keyboard_jog_generation:
                    self.held_jog_key = None
                    for timer_id in self.jog_release_after_ids.values():
                        self.after_cancel(timer_id)
                    self.jog_release_after_ids.clear()
                    self.jog_release_times.clear()
                    self.pressed_jog_keys.clear()
                    self._publish_keyboard_jog_stop_request(cancel_active=False)
                    self.keyboard_jogging = False
                    self._show_error(error)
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
        self.ui_queue.put(("log", message))

    def _append_log(self, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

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
        self.saved_flash_sequence = self._load_saved_flash_sequence()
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
        messagebox.showerror("PCB Flasher", str(error))

    def _on_close(self) -> None:
        if self.close_started:
            return
        self.close_started = True
        motion_active = self.busy or self.keyboard_jogging
        self.closing_event.set()
        with self.keyboard_jog_condition:
            self.keyboard_jog_condition.notify_all()
        try:
            if self.cnc.connected:
                try:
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
