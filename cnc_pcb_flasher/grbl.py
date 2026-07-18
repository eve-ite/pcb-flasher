from __future__ import annotations

import re
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import serial
from serial.tools import list_ports

from config import CncConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnc_common.z_homing import home_z as run_z_homing


LogCallback = Callable[[str], None]


def choose_serial_port(configured_port: str) -> str | None:
    ports = list(list_ports.comports())
    if configured_port.lower() != "auto":
        return configured_port

    def identity(port: object) -> str:
        fields = (
            getattr(port, "device", ""),
            getattr(port, "description", ""),
            getattr(port, "manufacturer", ""),
            getattr(port, "product", ""),
            getattr(port, "hwid", ""),
        )
        return " ".join(str(field or "") for field in fields).lower()

    # SEGGER J-Link exposes a USB CDC/ACM serial interface whose macOS name
    # looks more attractive than the CH340 CNC port (usbmodem sorts before
    # usbserial). It is a debug-probe channel, not GRBL, and echoes status
    # query bytes as literal '?' plus binary data.
    excluded_identity_tokens = (
        "bluetooth",
        "debug-console",
        "j-link",
        "jlink",
        "segger",
    )
    usable = [
        port
        for port in ports
        if not any(token in identity(port) for token in excluded_identity_tokens)
    ]
    usable.sort(
        key=lambda port: (
            not any(token in port.device.lower() for token in ("usbserial", "usbmodem")),
            port.device,
        )
    )
    return usable[0].device if usable else None


class GrblError(RuntimeError):
    pass


class GrblController:
    STATUS_PATTERN = re.compile(r"^<([^|>]+)(?:\|(.*))?>$")

    def __init__(self, settings: CncConfig, log: LogCallback | None = None) -> None:
        self.settings = settings
        self.log = log or (lambda message: None)
        self.serial_port: serial.Serial | None = None
        self.command_lock = threading.RLock()
        self.cancel_event = threading.Event()
        self.port_name: str | None = None

    @property
    def connected(self) -> bool:
        return self.serial_port is not None and self.serial_port.is_open

    def connect(self) -> str:
        self.disconnect()
        port = choose_serial_port(self.settings.port)
        if port is None:
            raise GrblError("No serial ports were found")
        serial_port = serial.Serial(
            port,
            baudrate=self.settings.baud,
            timeout=0.1,
            write_timeout=1.0,
        )
        self.serial_port = serial_port
        self.port_name = port
        self.cancel_event.clear()
        serial_port.write(b"\r\n\r\n")
        serial_port.flush()
        time.sleep(1.5)
        self._drain_input()
        try:
            status = self.query_status()
        except Exception as exc:
            self.disconnect()
            raise GrblError(
                f"Port {port} opened at {self.settings.baud} baud, but did not return "
                "a valid GRBL status report"
            ) from exc
        self.log(
            f"Connected to {port} at {self.settings.baud} baud; "
            f"verified GRBL state {status['state']}"
        )
        return port

    def disconnect(self, *, reset_controller: bool = False) -> None:
        """Close serial while preserving coordinates unless a reset is required.

        A GRBL soft reset clears the volatile machine-position frame. Clean,
        idle app reloads and closes therefore only cancel any jog before
        releasing the port. Active/unsafe shutdowns may request a reset to
        purge all queued motion.
        """
        self.cancel_event.set()
        serial_port = self.serial_port
        self.serial_port = None
        self.port_name = None
        if serial_port is not None:
            try:
                if serial_port.is_open:
                    serial_port.write(b"\x85")
                    if reset_controller:
                        serial_port.write(b"!")
                        serial_port.write(b"\x18")
                    serial_port.flush()
                    serial_port.close()
            except (serial.SerialException, OSError):
                pass

    def unlock(self) -> None:
        self.send_line("$X")

    def home_z(self) -> None:
        with self.command_lock:
            self.clear_cancel()
            run_z_homing(self)

    def z_limit_active(self) -> bool:
        return "Z" in str(self.query_status().get("Pn", ""))

    def approach_z_limit(self, distance_mm: float, feed_mm_min: float, label: str) -> None:
        self._check_cancelled()
        self.log(f"Z HOME: {label} upward {distance_mm:.3f} mm at {feed_mm_min:.1f} mm/min")
        self.send_line(f"$J=G91 G21 Z{distance_mm:.4f} F{feed_mm_min:.1f}")
        deadline = time.monotonic() + distance_mm / feed_mm_min * 60.0 + 5.0
        while time.monotonic() < deadline:
            self._check_cancelled()
            status = self.query_status()
            if "Z" in str(status.get("Pn", "")):
                self._write_realtime(b"\x85", "jog cancel at Z limit")
                self.wait_for_idle()
                self.log(f"Z HOME: {label} contacted Z limit")
                return
            if str(status["state"]) == "Idle":
                raise GrblError(f"Z limit was not reached during {label}")
            time.sleep(0.02)
        self._write_realtime(b"\x85", "jog cancel after Z homing timeout")
        raise GrblError(f"Timed out waiting for Z limit during {label}")

    def move_relative_z(self, distance_mm: float, feed_mm_min: float, label: str) -> None:
        self._check_cancelled()
        self.log(f"Z HOME: {label} {distance_mm:+.3f} mm at {feed_mm_min:.1f} mm/min")
        self.send_line(f"$J=G91 G21 Z{distance_mm:.4f} F{feed_mm_min:.1f}")
        self.wait_for_idle()
        if distance_mm < 0 and self.z_limit_active():
            raise GrblError(f"Z limit stayed active after {label}")

    def set_work_z_zero(self) -> None:
        self.send_line("G10 L20 P1 Z0")

    def set_work_z(self, z_mm: float) -> None:
        """Assign the current physical Z pose a work coordinate without motion."""
        self.send_line(f"G10 L20 P1 Z{z_mm:.4f}")

    def log_homing(self, message: str) -> None:
        self.log(message)

    def feed_hold(self) -> None:
        self._write_realtime(b"!", "feed hold")

    def resume(self) -> None:
        self._write_realtime(b"~", "cycle start / resume")

    def cancel_motion(self) -> None:
        self.cancel_event.set()
        self._write_realtime(b"!", "feed hold")
        self._write_realtime(b"\x85", "jog cancel")

    def cancel_jog(self) -> None:
        """Cancel an active $J jog without putting GRBL into feed-hold state."""
        # Keyboard direction changes issue 0x85 frequently. They must not use
        # the operation-wide cancel token: an older recovery thread could then
        # clear a newer cancellation or poison the next tap.
        self._write_realtime(b"\x85", "jog cancel")

    def recover_jog_idle(self, timeout_s: float = 4.0) -> None:
        """Finish a canceled keyboard jog and return GRBL to a verified Idle.

        Rapid cancel/revector input can be observed briefly as Jog or Hold.
        Jog-cancel purges the jog planner; cycle-start then releases a completed
        Hold transition without restoring any canceled jog blocks.
        """
        deadline = time.monotonic() + timeout_s
        last_state = "unknown"
        while time.monotonic() < deadline:
            status = self.query_status()
            state = str(status["state"])
            last_state = state
            if state == "Idle":
                return
            if state == "Jog":
                self._write_realtime(b"\x85", "jog cancel recovery")
            elif state.startswith("Hold"):
                self._write_realtime(b"~", "release canceled jog hold")
            elif state.startswith("Alarm") or state in {"Door", "Sleep"}:
                raise GrblError(f"Cannot recover keyboard jogging while GRBL is {state}")
            elif state not in {"Run"}:
                self.log(f"KEY JOG RECOVERY: waiting for GRBL state {state}")
            time.sleep(0.03)
        raise GrblError(f"Keyboard jog recovery timed out; GRBL state is {last_state}")

    def soft_reset(self) -> None:
        self.cancel_event.set()
        self._write_realtime(b"\x18", "soft reset")

    def clear_cancel(self) -> None:
        self.cancel_event.clear()

    def send_line(self, command: str) -> None:
        with self.command_lock:
            serial_port = self._require_connection()
            self.log(f"> {command}")
            try:
                serial_port.write((command.strip() + "\n").encode("ascii"))
                serial_port.flush()
            except (serial.SerialException, serial.SerialTimeoutException, OSError) as exc:
                self._invalidate_transport(f"write failed: {exc}")
                raise GrblError(f"Serial write failed: {exc}") from exc

            deadline = time.monotonic() + self.settings.command_timeout_s
            while time.monotonic() < deadline:
                line = self._read_line()
                if line is None:
                    continue
                self.log(f"< {line}")
                if line == "ok":
                    return
                if line.startswith("error:") or line.startswith("ALARM:"):
                    raise GrblError(f"GRBL rejected {command!r}: {line}")
            raise GrblError(f"Timed out waiting for GRBL acknowledgement: {command}")

    def move_xy(self, x_mm: float, y_mm: float, feed_mm_min: float) -> None:
        self._check_cancelled()
        prefix = "G53 " if self.settings.coordinate_system == "machine" else ""
        self.send_line(f"G90 G21 {prefix}G1 X{x_mm:.4f} Y{y_mm:.4f} F{feed_mm_min:.1f}")
        self.wait_for_idle()

    def move_relative_xy(self, x_mm: float, y_mm: float, feed_mm_min: float) -> None:
        self._check_cancelled()
        if not x_mm and not y_mm:
            return
        words = ["$J=G91", "G21"]
        if x_mm:
            words.append(f"X{x_mm:.4f}")
        if y_mm:
            words.append(f"Y{y_mm:.4f}")
        words.append(f"F{feed_mm_min:.1f}")
        self.send_line(" ".join(words))
        time.sleep(0.05)
        self.wait_for_idle()

    def move_queued_relative_path(
        self,
        waypoints: list[tuple[float, float, float, float]],
    ) -> None:
        """Queue incremental XYZ path segments and wait once at the end.

        These are normal G1 blocks rather than $J jogs. GRBL's ``ok`` means a
        block has entered its parser/planner, so sending the short path without
        an Idle wait between blocks lets the planner join consecutive motion.
        Each tuple is ``(dx_mm, dy_mm, dz_mm, feed_mm_min)``.
        """
        self._check_cancelled()
        queued = False
        for x_mm, y_mm, z_mm, feed_mm_min in waypoints:
            if not any((x_mm, y_mm, z_mm)):
                continue
            if feed_mm_min <= 0:
                raise ValueError("Queued path feed must be positive")
            words = ["G91", "G21", "G1"]
            if x_mm:
                words.append(f"X{x_mm:.4f}")
            if y_mm:
                words.append(f"Y{y_mm:.4f}")
            if z_mm:
                words.append(f"Z{z_mm:.4f}")
            words.append(f"F{feed_mm_min:.1f}")
            self.send_line(" ".join(words))
            queued = True
        if queued:
            self.wait_for_idle()

    def jog_relative(
        self,
        x_mm: float = 0.0,
        y_mm: float = 0.0,
        z_mm: float = 0.0,
        feed_mm_min: float = 500.0,
    ) -> None:
        self.send_jog_relative(
            x_mm=x_mm,
            y_mm=y_mm,
            z_mm=z_mm,
            feed_mm_min=feed_mm_min,
        )
        time.sleep(0.05)
        self.wait_for_idle()

    def send_jog_relative(
        self,
        x_mm: float = 0.0,
        y_mm: float = 0.0,
        z_mm: float = 0.0,
        feed_mm_min: float = 500.0,
    ) -> None:
        """Queue one finite jog and return after GRBL acknowledges it."""
        self._check_cancelled()
        if not any((x_mm, y_mm, z_mm)):
            return
        words = ["$J=G91", "G21"]
        if x_mm:
            words.append(f"X{x_mm:.4f}")
        if y_mm:
            words.append(f"Y{y_mm:.4f}")
        if z_mm:
            words.append(f"Z{z_mm:.4f}")
        words.append(f"F{feed_mm_min:.1f}")
        self.send_line(" ".join(words))

    def start_continuous_jog(
        self,
        x_direction: int = 0,
        y_direction: int = 0,
        z_direction: int = 0,
        travel_mm: float = 100.0,
        feed_mm_min: float = 1000.0,
    ) -> None:
        """Start one cancellable GRBL jog segment without waiting for Idle.

        The caller may cancel with the real-time jog-cancel byte when keys are
        released or the direction changes. Long XY segments avoid the stop at
        every manual-jog step; Z callers should supply a short travel limit.
        """
        self._check_cancelled()
        if not any((x_direction, y_direction, z_direction)):
            return
        if travel_mm <= 0:
            raise ValueError("Continuous jog travel must be positive")
        words = ["$J=G91", "G21"]
        if x_direction:
            words.append(f"X{x_direction * travel_mm:.4f}")
        if y_direction:
            words.append(f"Y{y_direction * travel_mm:.4f}")
        if z_direction:
            words.append(f"Z{z_direction * travel_mm:.4f}")
        words.append(f"F{feed_mm_min:.1f}")
        self.send_line(" ".join(words))
        # Let GRBL enter Jog before the caller begins polling for completion;
        # otherwise an immediate status query can still report the preceding
        # Idle state and enqueue a duplicate long segment.
        time.sleep(0.01)

    def move_z(self, z_mm: float, feed_mm_min: float) -> None:
        self._check_cancelled()
        prefix = "G53 " if self.settings.coordinate_system == "machine" else ""
        self.send_line(f"G90 G21 {prefix}G1 Z{z_mm:.4f} F{feed_mm_min:.1f}")
        self.wait_for_idle()

    def dwell(self, seconds: float) -> None:
        self._check_cancelled()
        self.send_line(f"G4 P{seconds:.3f}")
        self.wait_for_idle()

    def query_status(self) -> dict[str, object]:
        with self.command_lock:
            self._write_realtime(b"?", "status", log_write=False)
            deadline = time.monotonic() + self.settings.command_timeout_s
            while time.monotonic() < deadline:
                line = self._read_line()
                if line is None:
                    continue
                match = self.STATUS_PATTERN.match(line)
                if not match:
                    self.log(f"< {line}")
                    continue
                result: dict[str, object] = {"state": match.group(1)}
                for field in (match.group(2) or "").split("|"):
                    if ":" not in field:
                        continue
                    key, value = field.split(":", 1)
                    if key in {"MPos", "WPos"}:
                        result[key] = tuple(float(item) for item in value.split(",")[:3])
                    else:
                        result[key] = value
                return result
            raise GrblError("Timed out waiting for GRBL status")

    def wait_for_idle(self) -> None:
        deadline = time.monotonic() + self.settings.idle_timeout_s
        while time.monotonic() < deadline:
            self._check_cancelled()
            status = self.query_status()
            state = str(status["state"])
            if state == "Idle":
                return
            if state.startswith("Alarm") or state in {"Door", "Sleep"}:
                raise GrblError(f"GRBL entered {state} state")
            time.sleep(0.05)
        raise GrblError("Timed out waiting for motion to finish")

    def _write_realtime(self, payload: bytes, description: str, *, log_write: bool = True) -> None:
        serial_port = self._require_connection()
        try:
            serial_port.write(payload)
            serial_port.flush()
        except (serial.SerialException, serial.SerialTimeoutException, OSError) as exc:
            self._invalidate_transport(f"write failed: {exc}")
            raise GrblError(f"Serial write failed: {exc}") from exc
        if log_write:
            self.log(f"> {description}")

    def _read_line(self) -> str | None:
        serial_port = self._require_connection()
        try:
            raw = serial_port.readline()
        except (serial.SerialException, OSError) as exc:
            self._invalidate_transport(f"read failed: {exc}")
            raise GrblError(f"Serial read failed: {exc}") from exc
        if not raw:
            return None
        decoded = raw.decode("ascii", errors="replace").strip()
        return decoded or None

    def _drain_input(self) -> None:
        serial_port = self._require_connection()
        try:
            while serial_port.in_waiting:
                line = self._read_line()
                if line:
                    self.log(f"< {line}")
        except (serial.SerialException, OSError) as exc:
            self._invalidate_transport(f"read failed: {exc}")
            raise GrblError(f"Serial read failed: {exc}") from exc

    def _invalidate_transport(self, reason: str) -> None:
        """Drop a pyserial object whose OS device has disappeared.

        macOS can leave ``is_open`` true after a USB reconnect even though all
        I/O fails with ENXIO/EIO. Clearing the object immediately makes the UI
        expose Connect again instead of treating that dead descriptor as a
        valid connection.
        """
        serial_port = self.serial_port
        self.serial_port = None
        self.port_name = None
        self.cancel_event.set()
        if serial_port is not None:
            try:
                serial_port.close()
            except (serial.SerialException, OSError):
                pass
        self.log(f"CNC CONNECTION LOST: {reason}; reconnect required")

    def _require_connection(self) -> serial.Serial:
        if not self.connected or self.serial_port is None:
            raise GrblError("CNC is not connected")
        return self.serial_port

    def _check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise GrblError("Operation cancelled")
