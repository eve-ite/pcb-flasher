from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum

from config import AppConfig, FlashConfig, Point, SheetConfig
from geometry import CalibrationResult, RigidTransform, fit_rigid_transform
from grbl import GrblController
from vision import CameraDevice, FiducialDetection, detect_fiducial, pixel_to_machine


LogCallback = Callable[[str], None]
ProgressCallback = Callable[[str, str, str, FiducialDetection | None], None]


class MoveKind(str, Enum):
    MOVE_Z = "move_z"
    MOVE_XY = "move_xy"
    DWELL = "dwell"
    FLASH = "flash"


@dataclass(frozen=True)
class FlashMove:
    kind: MoveKind
    sheet: str
    board_id: str
    x_mm: float | None = None
    y_mm: float | None = None
    z_mm: float | None = None
    seconds: float | None = None


def validate_sheet_ready(sheet: SheetConfig) -> None:
    issues = sheet.validation_issues()
    if issues:
        raise ValueError("; ".join(issues))


def generate_flash_moves(
    sheet: SheetConfig,
    transform: RigidTransform,
    config: AppConfig,
) -> tuple[FlashMove, ...]:
    validate_sheet_ready(sheet)
    assert sheet.fiducial_to_pin_mm is not None
    moves: list[FlashMove] = []
    for board in sheet.boards:
        assert board.nominal_fiducial_mm is not None
        nominal_pin = (
            board.nominal_fiducial_mm[0] + sheet.fiducial_to_pin_mm[0],
            board.nominal_fiducial_mm[1] + sheet.fiducial_to_pin_mm[1],
        )
        actual_pin = transform.apply(nominal_pin)
        common = {"sheet": sheet.name, "board_id": board.board_id}
        moves.extend(
            [
                FlashMove(MoveKind.MOVE_Z, z_mm=config.motion.safe_z_mm, **common),
                FlashMove(MoveKind.MOVE_XY, x_mm=actual_pin[0], y_mm=actual_pin[1], **common),
                FlashMove(MoveKind.MOVE_Z, z_mm=config.motion.contact_z_mm, **common),
                FlashMove(MoveKind.DWELL, seconds=config.motion.contact_dwell_s, **common),
                FlashMove(MoveKind.FLASH, x_mm=actual_pin[0], y_mm=actual_pin[1], **common),
                FlashMove(MoveKind.MOVE_Z, z_mm=config.motion.safe_z_mm, **common),
            ]
        )
    return tuple(moves)


class FlashHook:
    def __init__(self, settings: FlashConfig, log: LogCallback) -> None:
        self.settings = settings
        self.log = log

    def validate_enabled(self) -> None:
        if self.settings.mode == "disabled":
            raise RuntimeError("Flashing hook is disabled in config.json")

    def build_command(self, move: FlashMove) -> list[str]:
        self.validate_enabled()
        replacements = {
            "sheet": move.sheet,
            "board_id": move.board_id,
            "x_mm": f"{move.x_mm:.4f}" if move.x_mm is not None else "",
            "y_mm": f"{move.y_mm:.4f}" if move.y_mm is not None else "",
        }
        try:
            return [part.format(**replacements) for part in self.settings.command]
        except KeyError as exc:
            raise RuntimeError(f"Unknown flash command placeholder: {exc}") from exc

    def trigger(self, move: FlashMove) -> None:
        command = self.build_command(move)
        self.log(f"FLASH {move.sheet}/{move.board_id}: {command[0]}")
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=self.settings.timeout_s,
        )
        if completed.stdout.strip():
            self.log(completed.stdout.strip())
        if completed.returncode != 0:
            detail = completed.stderr.strip() or f"exit code {completed.returncode}"
            raise RuntimeError(f"Flash failed for {move.board_id}: {detail}")


def execute_flash_moves(
    moves: Iterable[FlashMove],
    cnc: GrblController,
    config: AppConfig,
    dry_run: bool,
    log: LogCallback,
    progress: Callable[[FlashMove], None] | None = None,
) -> None:
    sequence = tuple(moves)
    hook = FlashHook(config.flash, log)
    if not dry_run and any(move.kind == MoveKind.FLASH for move in sequence):
        hook.validate_enabled()
        for move in sequence:
            if move.kind == MoveKind.FLASH:
                hook.build_command(move)
    if not dry_run and not cnc.connected:
        raise RuntimeError("CNC is not connected")
    cnc.clear_cancel()

    contact_active = False
    try:
        for move in sequence:
            if progress:
                progress(move)
            if dry_run:
                log(_describe_move(move, dry_run=True))
                continue
            log(_describe_move(move, dry_run=False))
            if move.kind == MoveKind.MOVE_Z:
                assert move.z_mm is not None
                cnc.move_z(move.z_mm, config.motion.z_feed_mm_min)
                contact_active = move.z_mm == config.motion.contact_z_mm
            elif move.kind == MoveKind.MOVE_XY:
                assert move.x_mm is not None and move.y_mm is not None
                cnc.move_xy(move.x_mm, move.y_mm, config.motion.xy_feed_mm_min)
            elif move.kind == MoveKind.DWELL:
                assert move.seconds is not None
                cnc.dwell(move.seconds)
            elif move.kind == MoveKind.FLASH:
                hook.trigger(move)
    except Exception:
        if contact_active and cnc.connected and not cnc.cancel_event.is_set():
            try:
                log("Operation failed at contact Z; retracting to safe Z")
                cnc.move_z(config.motion.safe_z_mm, config.motion.z_feed_mm_min)
            except Exception as retract_error:
                log(f"SAFE RETRACT FAILED: {retract_error}")
        raise


def calibrate_sheet(
    sheet: SheetConfig,
    config: AppConfig,
    cnc: GrblController,
    camera: CameraDevice,
    log: LogCallback,
    progress: ProgressCallback | None = None,
) -> CalibrationResult:
    validate_sheet_ready(sheet)
    if not cnc.connected:
        raise RuntimeError("CNC is not connected")
    if not camera.connected:
        raise RuntimeError("Camera is not connected")
    cnc.clear_cancel()
    pairs: list[tuple[str, Point, Point]] = []
    cnc.move_z(config.motion.safe_z_mm, config.motion.z_feed_mm_min)

    try:
        for board in sheet.boards:
            assert board.nominal_fiducial_mm is not None
            commanded_head = (
                board.nominal_fiducial_mm[0] - config.camera.camera_offset_mm[0],
                board.nominal_fiducial_mm[1] - config.camera.camera_offset_mm[1],
            )
            if progress:
                progress(sheet.name, board.board_id, "moving", None)
            cnc.move_z(config.motion.safe_z_mm, config.motion.z_feed_mm_min)
            cnc.move_xy(commanded_head[0], commanded_head[1], config.motion.xy_feed_mm_min)
            cnc.move_z(config.calibration.camera_z_mm, config.motion.z_feed_mm_min)

            detection: FiducialDetection | None = None
            frame = None
            for _ in range(max(1, config.calibration.capture_retries)):
                frame = camera.read(settle=True)
                detection = detect_fiducial(frame, config.fiducial)
                if detection is not None:
                    break
            if detection is None or frame is None:
                log(f"{sheet.name}/{board.board_id}: fiducial not found; skipped")
                if progress:
                    progress(sheet.name, board.board_id, "not found", None)
                continue
            measured = pixel_to_machine(
                detection.center_px,
                frame.shape,
                commanded_head,
                config.camera,
            )
            pairs.append((board.board_id, board.nominal_fiducial_mm, measured))
            log(
                f"{sheet.name}/{board.board_id}: measured X{measured[0]:.4f} "
                f"Y{measured[1]:.4f}, confidence {detection.confidence:.2f}"
            )
            if progress:
                progress(sheet.name, board.board_id, "detected", detection)
    finally:
        if cnc.connected and not cnc.cancel_event.is_set():
            try:
                cnc.move_z(config.motion.safe_z_mm, config.motion.z_feed_mm_min)
            except Exception as retract_error:
                log(f"SAFE RETRACT FAILED: {retract_error}")
    result = fit_rigid_transform(
        sheet=sheet.name,
        pairs=pairs,
        outlier_threshold_mm=config.calibration.outlier_threshold_mm,
        minimum_points=config.calibration.minimum_points,
        max_refit_iterations=config.calibration.max_refit_iterations,
    )
    result.save(sheet.transform_file)
    log(
        f"Sheet {sheet.name}: theta={result.transform.theta_deg:.5f} deg, "
        f"tx={result.transform.tx_mm:.4f}, ty={result.transform.ty_mm:.4f}, "
        f"RMS={result.rms_error_mm:.4f} mm"
    )
    return result


def _describe_move(move: FlashMove, dry_run: bool) -> str:
    prefix = "DRY RUN" if dry_run else "EXEC"
    if move.kind == MoveKind.MOVE_XY:
        return f"{prefix} {move.board_id}: XY X{move.x_mm:.4f} Y{move.y_mm:.4f}"
    if move.kind == MoveKind.MOVE_Z:
        return f"{prefix} {move.board_id}: Z {move.z_mm:.4f}"
    if move.kind == MoveKind.DWELL:
        return f"{prefix} {move.board_id}: dwell {move.seconds:.3f}s"
    return f"{prefix} {move.board_id}: flash"
