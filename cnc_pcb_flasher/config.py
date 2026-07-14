from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


Point = tuple[float, float]


@dataclass(frozen=True)
class CncConfig:
    port: str
    baud: int
    coordinate_system: str
    command_timeout_s: float
    idle_timeout_s: float


@dataclass(frozen=True)
class CameraConfig:
    index: int
    width: int
    height: int
    pixel_to_machine_mm: tuple[Point, Point]
    camera_offset_mm: Point
    settle_frames: int


@dataclass(frozen=True)
class FiducialConfig:
    min_area_px: float
    max_area_px: float
    aspect_ratio: float
    aspect_tolerance: float
    threshold_invert: bool


@dataclass(frozen=True)
class CalibrationConfig:
    outlier_threshold_mm: float
    minimum_points: int
    max_refit_iterations: int
    camera_z_mm: float
    capture_retries: int


@dataclass(frozen=True)
class MotionConfig:
    safe_z_mm: float
    contact_z_mm: float
    xy_feed_mm_min: float
    z_feed_mm_min: float
    contact_dwell_s: float


@dataclass(frozen=True)
class FlashConfig:
    mode: str
    command: tuple[str, ...]
    timeout_s: float


@dataclass(frozen=True)
class BoardConfig:
    board_id: str
    nominal_fiducial_mm: Point | None


@dataclass(frozen=True)
class SheetConfig:
    name: str
    transform_file: Path
    fiducial_to_pin_mm: Point | None
    boards: tuple[BoardConfig, ...]

    def validation_issues(self) -> list[str]:
        issues: list[str] = []
        if len(self.boards) != 20:
            issues.append(f"Sheet {self.name} must contain exactly 20 boards; found {len(self.boards)}")
        if self.fiducial_to_pin_mm is None:
            issues.append(f"Sheet {self.name} is missing fiducial_to_pin_mm")
        missing = [board.board_id for board in self.boards if board.nominal_fiducial_mm is None]
        if missing:
            issues.append(f"Sheet {self.name} has missing nominal fiducials: {', '.join(missing)}")
        return issues


@dataclass(frozen=True)
class AppConfig:
    path: Path
    cnc: CncConfig
    camera: CameraConfig
    fiducial: FiducialConfig
    calibration: CalibrationConfig
    motion: MotionConfig
    flash: FlashConfig
    sheets: dict[str, SheetConfig]

    def sheet(self, name: str) -> SheetConfig:
        normalized = name.upper()
        if normalized not in self.sheets:
            raise KeyError(f"Unknown sheet {name!r}")
        return self.sheets[normalized]

    def validation_issues(self) -> list[str]:
        issues: list[str] = []
        for expected in ("A", "B"):
            if expected not in self.sheets:
                issues.append(f"Missing Sheet {expected}")
        for sheet in self.sheets.values():
            issues.extend(sheet.validation_issues())
        matrix = self.camera.pixel_to_machine_mm
        determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
        if abs(determinant) < 1e-12:
            issues.append("camera.pixel_to_machine_mm must be an invertible 2x2 matrix")
        if self.motion.safe_z_mm <= self.motion.contact_z_mm:
            issues.append("motion.safe_z_mm must be greater than motion.contact_z_mm")
        if self.cnc.coordinate_system not in {"work", "machine"}:
            issues.append("cnc.coordinate_system must be 'work' or 'machine'")
        if self.flash.mode not in {"disabled", "command"}:
            issues.append("flash.mode must be 'disabled' or 'command'")
        if self.flash.mode == "command" and not self.flash.command:
            issues.append("flash.command is required when flash.mode is 'command'")
        return issues


def _point(value: Any, field: str, *, optional: bool = False) -> Point | None:
    if value is None and optional:
        return None
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{field} must be a two-number JSON array")
    if value[0] is None or value[1] is None:
        if optional:
            return None
        raise ValueError(f"{field} cannot contain null")
    try:
        return float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must contain numbers") from exc


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    camera_raw = raw["camera"]
    matrix_raw = camera_raw["pixel_to_machine_mm"]
    if not isinstance(matrix_raw, list) or len(matrix_raw) != 2:
        raise ValueError("camera.pixel_to_machine_mm must be a 2x2 array")
    row_0 = _point(matrix_raw[0], "camera.pixel_to_machine_mm[0]")
    row_1 = _point(matrix_raw[1], "camera.pixel_to_machine_mm[1]")
    assert row_0 is not None and row_1 is not None

    cnc_raw = raw["cnc"]
    fiducial_raw = raw["fiducial"]
    calibration_raw = raw["calibration"]
    motion_raw = raw["motion"]
    flash_raw = raw["flash"]

    sheets: dict[str, SheetConfig] = {}
    for name, sheet_raw in raw["sheets"].items():
        normalized = name.upper()
        boards = tuple(
            BoardConfig(
                board_id=str(board["id"]),
                nominal_fiducial_mm=_point(
                    board.get("nominal_fiducial_mm"),
                    f"sheets.{normalized}.{board['id']}.nominal_fiducial_mm",
                    optional=True,
                ),
            )
            for board in sheet_raw["boards"]
        )
        transform_path = Path(sheet_raw["transform_file"])
        if not transform_path.is_absolute():
            transform_path = config_path.parent / transform_path
        sheets[normalized] = SheetConfig(
            name=normalized,
            transform_file=transform_path.resolve(),
            fiducial_to_pin_mm=_point(
                sheet_raw.get("fiducial_to_pin_mm"),
                f"sheets.{normalized}.fiducial_to_pin_mm",
                optional=True,
            ),
            boards=boards,
        )

    camera_offset = _point(camera_raw["camera_offset_mm"], "camera.camera_offset_mm")
    assert camera_offset is not None
    config = AppConfig(
        path=config_path,
        cnc=CncConfig(
            port=str(cnc_raw.get("port", "auto")),
            baud=int(cnc_raw.get("baud", 115200)),
            coordinate_system=str(cnc_raw.get("coordinate_system", "work")),
            command_timeout_s=float(cnc_raw.get("command_timeout_s", 3.0)),
            idle_timeout_s=float(cnc_raw.get("idle_timeout_s", 30.0)),
        ),
        camera=CameraConfig(
            index=int(camera_raw.get("index", 0)),
            width=int(camera_raw.get("width", 1280)),
            height=int(camera_raw.get("height", 720)),
            pixel_to_machine_mm=(row_0, row_1),
            camera_offset_mm=camera_offset,
            settle_frames=int(camera_raw.get("settle_frames", 5)),
        ),
        fiducial=FiducialConfig(
            min_area_px=float(fiducial_raw["min_area_px"]),
            max_area_px=float(fiducial_raw["max_area_px"]),
            aspect_ratio=float(fiducial_raw["aspect_ratio"]),
            aspect_tolerance=float(fiducial_raw["aspect_tolerance"]),
            threshold_invert=bool(fiducial_raw.get("threshold_invert", False)),
        ),
        calibration=CalibrationConfig(
            outlier_threshold_mm=float(calibration_raw.get("outlier_threshold_mm", 0.5)),
            minimum_points=int(calibration_raw.get("minimum_points", 3)),
            max_refit_iterations=int(calibration_raw.get("max_refit_iterations", 3)),
            camera_z_mm=float(calibration_raw.get("camera_z_mm", motion_raw["safe_z_mm"])),
            capture_retries=int(calibration_raw.get("capture_retries", 3)),
        ),
        motion=MotionConfig(
            safe_z_mm=float(motion_raw["safe_z_mm"]),
            contact_z_mm=float(motion_raw["contact_z_mm"]),
            xy_feed_mm_min=float(motion_raw["xy_feed_mm_min"]),
            z_feed_mm_min=float(motion_raw["z_feed_mm_min"]),
            contact_dwell_s=float(motion_raw.get("contact_dwell_s", 0.25)),
        ),
        flash=FlashConfig(
            mode=str(flash_raw.get("mode", "disabled")),
            command=tuple(str(item) for item in flash_raw.get("command", [])),
            timeout_s=float(flash_raw.get("timeout_s", 60.0)),
        ),
        sheets=sheets,
    )
    return config
