"""
Arrow-key CNC jog controller for GRBL-compatible machines.

This program opens a small Tkinter window, connects to a serial CNC controller,
and sends GRBL jog commands when arrow keys are pressed.

Default keys:
  Arrow keys  - jog X/Y
  Space       - jog Z up
  Shift       - jog Z down
  Esc         - cancel jog / soft reset
"""

from __future__ import annotations

import argparse
import math
import queue
import re
import sys
import threading
import time
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import messagebox, ttk

try:
    import serial
    from serial.tools import list_ports
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: pyserial\n"
        "Install it with: python -m pip install -r requirements.txt"
    ) from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cnc_common.z_homing import home_z as run_z_homing


BAUD_RATES = (115200, 57600, 38400, 19200, 9600)
DEFAULT_BAUD = 115200
DEFAULT_STEP_MM = 1.0
DEFAULT_FEED_MM_MIN = 500
STATUS_POLL_INTERVAL_SECONDS = 0.1
PIN_STATE_PATTERN = re.compile(r"(?:^|\|)Pn:([^|>]+)")


def preferred_serial_device(port_info: list) -> str:
    usable = [
        port
        for port in port_info
        if "bluetooth" not in port.device.lower()
        and "debug-console" not in port.device.lower()
    ]
    usable.sort(
        key=lambda port: (
            not any(token in port.device.lower() for token in ("usbserial", "usbmodem")),
            port.device,
        )
    )
    return usable[0].device if usable else ""


class GrblConnection:
    def __init__(self, log_queue: queue.Queue[str]) -> None:
        self.serial_port: serial.Serial | None = None
        self.reader_thread: threading.Thread | None = None
        self.stop_reader = threading.Event()
        self.write_lock = threading.Lock()
        self.log_queue = log_queue
        self.active_limit_pins: set[str] = set()
        self.status_received = threading.Event()
        self.last_status: str | None = None
        self.status_condition = threading.Condition()
        self.ok_count = 0
        self.homing_lock = threading.Lock()

    @property
    def connected(self) -> bool:
        return self.serial_port is not None and self.serial_port.is_open

    def connect(self, port: str, baud: int) -> None:
        if self.connected:
            self.disconnect()

        self.serial_port = serial.Serial(port, baudrate=baud, timeout=0.1, write_timeout=1)
        self.stop_reader.clear()
        self.active_limit_pins.clear()
        self.status_received.clear()
        self.last_status = None
        self.reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.reader_thread.start()

        # Wake GRBL without discarding its startup banner or blocking the UI.
        self._write_bytes(b"\r\n\r\n", "wake")
        # Opening many CH340-based GRBL boards toggles DTR and reboots the MCU.
        # Keep verification strict, but allow enough time for that cold start.
        if not self.status_received.wait(timeout=6.0):
            self.disconnect()
            raise serial.SerialException(
                f"Port {port} opened at {baud} baud, but GRBL did not return a valid status report within 6 seconds"
            )
        self.log(f"GRBL VERIFIED on {port} at {baud} baud: {self.last_status}")

    def disconnect(self) -> None:
        self.stop_reader.set()
        serial_port = self.serial_port
        self.serial_port = None
        if serial_port is not None:
            try:
                if serial_port.is_open:
                    with self.write_lock:
                        serial_port.write(b"\x85")
                        serial_port.flush()
                    serial_port.close()
            except (serial.SerialException, OSError) as exc:
                self.log(f"Disconnect error: {exc}")
        if self.reader_thread is not None and self.reader_thread is not threading.current_thread():
            self.reader_thread.join(timeout=0.5)
        self.reader_thread = None
        self.log("Disconnected")

    def send(self, command: str, label: str | None = None) -> bool:
        line = command.strip() + "\n"
        description = command + (f" ({label})" if label else "")
        return self._write_bytes(line.encode("ascii"), description)

    def jog(self, x: float = 0, y: float = 0, z: float = 0, feed: int = DEFAULT_FEED_MM_MIN) -> bool:
        if not any((x, y, z)):
            return False
        words = ["$J=G91", "G21"]
        if x:
            words.append(f"X{x:.4f}")
        if y:
            words.append(f"Y{y:.4f}")
        if z:
            words.append(f"Z{z:.4f}")
        words.append(f"F{feed}")
        return self.send(" ".join(words), label="jog")

    def home_z(self) -> None:
        with self.homing_lock:
            run_z_homing(self)

    def z_limit_active(self) -> bool:
        with self.status_condition:
            return "Z" in self.active_limit_pins

    def _send_and_wait_ok(self, command: str, label: str, timeout: float = 3.0) -> None:
        with self.status_condition:
            starting_ok_count = self.ok_count
        if not self.send(command, label=label):
            raise RuntimeError(f"Could not send {label}")
        deadline = time.monotonic() + timeout
        with self.status_condition:
            while self.ok_count == starting_ok_count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f"GRBL did not acknowledge {label}")
                self.status_condition.wait(remaining)

    def _wait_for_status(self, predicate: Callable[[], bool], timeout: float, failure: str) -> None:
        deadline = time.monotonic() + timeout
        with self.status_condition:
            while not predicate():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(failure)
                self.status_condition.wait(remaining)

    def approach_z_limit(self, distance_mm: float, feed_mm_min: float, label: str) -> None:
        self.log(f"Z HOME: {label} upward {distance_mm:.3f} mm at {feed_mm_min:.1f} mm/min")
        self._send_and_wait_ok(
            f"$J=G91 G21 Z{distance_mm:.4f} F{feed_mm_min:.1f}", label
        )
        timeout = distance_mm / feed_mm_min * 60.0 + 5.0
        try:
            self._wait_for_status(
                lambda: "Z" in self.active_limit_pins,
                timeout,
                f"Z limit was not reached during {label}",
            )
        except Exception:
            self.cancel_jog()
            raise
        self.cancel_jog()
        self._wait_for_status(
            lambda: self.last_status is not None and self.last_status.startswith("<Idle"),
            3.0,
            f"GRBL did not become idle after {label}",
        )
        self.log(f"Z HOME: {label} contacted Z limit")

    def move_relative_z(self, distance_mm: float, feed_mm_min: float, label: str) -> None:
        self.log(f"Z HOME: {label} {distance_mm:+.3f} mm at {feed_mm_min:.1f} mm/min")
        self._send_and_wait_ok(
            f"$J=G91 G21 Z{distance_mm:.4f} F{feed_mm_min:.1f}", label
        )
        time.sleep(abs(distance_mm) / feed_mm_min * 60.0 + 0.15)
        self._wait_for_status(
            lambda: self.last_status is not None and self.last_status.startswith("<Idle"),
            3.0,
            f"GRBL did not become idle after {label}",
        )
        if distance_mm < 0 and self.z_limit_active():
            raise RuntimeError(f"Z limit stayed active after {label}")

    def set_work_z_zero(self) -> None:
        self._send_and_wait_ok("G10 L20 P1 Z0", "set work Z zero")

    def log_homing(self, message: str) -> None:
        self.log(message)

    def feed_hold(self) -> bool:
        return self._write_bytes(b"!", "! (feed hold)")

    def cancel_jog(self) -> bool:
        # GRBL real-time jog cancel character.
        return self._write_bytes(b"\x85", "jog cancel")

    def soft_reset(self) -> bool:
        return self._write_bytes(b"\x18", "soft reset")

    def _write_bytes(self, payload: bytes, description: str) -> bool:
        serial_port = self.serial_port
        if serial_port is None or not serial_port.is_open:
            self.log("Not connected")
            return False
        try:
            with self.write_lock:
                serial_port.write(payload)
                serial_port.flush()
        except (serial.SerialException, serial.SerialTimeoutException, OSError) as exc:
            self.log(f"Serial write error: {exc}")
            return False
        self.log(f"> {description}")
        return True

    def log(self, message: str) -> None:
        print(message, flush=True)
        self.log_queue.put(message)

    def _read_loop(self) -> None:
        next_status_poll = time.monotonic()
        while not self.stop_reader.is_set():
            serial_port = self.serial_port
            if serial_port is None or not serial_port.is_open:
                break
            if time.monotonic() >= next_status_poll:
                try:
                    with self.write_lock:
                        serial_port.write(b"?")
                        serial_port.flush()
                except (serial.SerialException, serial.SerialTimeoutException, OSError) as exc:
                    if not self.stop_reader.is_set():
                        self.log(f"Serial write error: {exc}")
                    break
                next_status_poll = time.monotonic() + STATUS_POLL_INTERVAL_SECONDS
            try:
                raw = serial_port.readline()
            except serial.SerialException as exc:
                if not self.stop_reader.is_set():
                    self.log(f"Serial read error: {exc}")
                break
            if raw:
                text = raw.decode(errors="replace").strip()
                if text:
                    self._handle_grbl_line(text)

    def _handle_grbl_line(self, text: str) -> None:
        if text.startswith("<") and text.endswith(">"):
            match = PIN_STATE_PATTERN.search(text)
            active_pins = set(match.group(1)) if match else set()
            with self.status_condition:
                newly_pressed = active_pins - self.active_limit_pins
                self.last_status = text
                self.active_limit_pins = active_pins
                self.status_received.set()
                self.status_condition.notify_all()
            for pin in sorted(newly_pressed):
                message = f"LIMIT SWITCH PRESSED: {pin}"
                self.log(message)
            return
        if text == "ok":
            with self.status_condition:
                self.ok_count += 1
                self.status_condition.notify_all()
        self.log(f"< {text}")


class ControllerApp(tk.Tk):
    def __init__(
        self,
        default_port: str | None,
        default_baud: int,
        auto_connect: bool = True,
    ) -> None:
        super().__init__()
        self.title("CNC Arrow Control")
        self.geometry("1180x600")
        self.minsize(900, 500)

        self.log_queue: queue.Queue[str] = queue.Queue()
        self.grbl = GrblConnection(self.log_queue)
        self.active_realtime_keys: set[str] = set()
        self.keyboard_enabled = False
        self.z_homing = False

        self.port_var = tk.StringVar(value=default_port or "")
        self.baud_var = tk.IntVar(value=default_baud)
        self.step_var = tk.DoubleVar(value=DEFAULT_STEP_MM)
        self.feed_var = tk.IntVar(value=DEFAULT_FEED_MM_MIN)
        self.status_var = tk.StringVar(value="Disconnected")

        self._build_ui()
        self._bind_keys()
        self._refresh_ports(select_default=default_port)
        self.after(100, self._drain_log_queue)
        if auto_connect and self.port_var.get():
            self.after(150, self._connect)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=12)
        root.pack(fill=tk.BOTH, expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)

        connection = ttk.LabelFrame(root, text="Connection", padding=10)
        connection.grid(row=0, column=0, sticky="ew")
        connection.columnconfigure(1, weight=1)

        ttk.Label(connection, text="Port").grid(row=0, column=0, padx=(0, 6))
        self.port_menu = ttk.Combobox(connection, textvariable=self.port_var, width=32)
        self.port_menu.grid(row=0, column=1, sticky="ew", padx=(0, 6))
        ttk.Button(connection, text="Refresh", command=self._refresh_ports).grid(row=0, column=2, padx=(0, 6))
        ttk.Label(connection, text="Baud").grid(row=0, column=3, padx=(0, 6))
        ttk.Combobox(connection, textvariable=self.baud_var, values=BAUD_RATES, width=10).grid(
            row=0, column=4, padx=(0, 6)
        )
        ttk.Button(connection, text="Connect", command=self._connect).grid(row=0, column=5, padx=(0, 6))
        ttk.Button(connection, text="Disconnect", command=self._disconnect).grid(row=0, column=6)

        controls = ttk.LabelFrame(root, text="Jog Controls", padding=10)
        controls.grid(row=1, column=0, sticky="ew", pady=(10, 10))
        controls.columnconfigure(9, weight=1)

        ttk.Label(controls, text="Step mm").grid(row=0, column=0, padx=(0, 6))
        ttk.Spinbox(controls, from_=0.01, to=100.0, increment=0.1, textvariable=self.step_var, width=8).grid(
            row=0, column=1, padx=(0, 14)
        )
        ttk.Label(controls, text="Feed mm/min").grid(row=0, column=2, padx=(0, 6))
        ttk.Spinbox(controls, from_=1, to=10000, increment=50, textvariable=self.feed_var, width=8).grid(
            row=0, column=3, padx=(0, 14)
        )
        ttk.Button(controls, text="Unlock", command=lambda: self.grbl.send("$X", label="unlock")).grid(
            row=0, column=4, padx=(0, 6)
        )
        ttk.Button(controls, text="Home Z", command=self._home_z).grid(row=0, column=5, padx=(0, 6))
        ttk.Button(controls, text="Hold", command=self.grbl.feed_hold).grid(row=0, column=6, padx=(0, 6))
        ttk.Button(controls, text="Cancel Jog", command=self.grbl.cancel_jog).grid(row=0, column=7, padx=(0, 6))
        ttk.Button(controls, text="Soft Reset", command=self.grbl.soft_reset).grid(row=0, column=8)
        self.enable_keys_button = ttk.Button(controls, text="Enable Keys", command=self._enable_keys)
        self.enable_keys_button.grid(row=0, column=9, sticky="e", padx=(14, 0))

        help_text = (
            "Select Enable Keys, then use arrow keys for X/Y. "
            "Space jogs Z up and Shift jogs Z down. Esc cancels jog."
        )
        ttk.Label(root, text=help_text).grid(row=3, column=0, sticky="w")

        self.log_text = tk.Text(root, height=16, wrap=tk.WORD, state=tk.DISABLED)
        self.log_text.grid(row=2, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(root, orient=tk.VERTICAL, command=self.log_text.yview)
        scrollbar.grid(row=2, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

        status = ttk.Label(root, textvariable=self.status_var, anchor="w")
        status.grid(row=4, column=0, sticky="ew", pady=(8, 0))

    def _bind_keys(self) -> None:
        # This custom bindtag is installed before each widget's class bindings,
        # so buttons cannot consume Space before it reaches the jog handler.
        self.bind_class("CncSafetyKeys", "<Up>", lambda event: self._on_jog_key(event, y=1))
        self.bind_class("CncSafetyKeys", "<Down>", lambda event: self._on_jog_key(event, y=-1))
        self.bind_class("CncSafetyKeys", "<Left>", lambda event: self._on_jog_key(event, x=-1))
        self.bind_class("CncSafetyKeys", "<Right>", lambda event: self._on_jog_key(event, x=1))
        self.bind_class("CncSafetyKeys", "<space>", lambda event: self._on_jog_key(event, z=1))
        self.bind_class("CncSafetyKeys", "<Shift_L>", lambda event: self._on_jog_key(event, z=-1))
        self.bind_class("CncSafetyKeys", "<Shift_R>", lambda event: self._on_jog_key(event, z=-1))
        self.bind_class(
            "CncSafetyKeys",
            "<KeyPress-Escape>",
            lambda event: self._on_realtime_press(event, "escape", self.grbl.cancel_jog),
        )
        self.bind_class(
            "CncSafetyKeys",
            "<KeyRelease-Escape>",
            lambda event: self._on_realtime_release(event, "escape"),
        )
        self._add_safety_bindtag(self)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _add_safety_bindtag(self, widget: tk.Misc) -> None:
        # Put jog cancel ahead of normal widget bindings so it remains available
        # regardless of which control has focus.
        tags = widget.bindtags()
        if "CncSafetyKeys" not in tags:
            widget.bindtags(("CncSafetyKeys", *tags))
        for child in widget.winfo_children():
            self._add_safety_bindtag(child)

    def _keys_are_enabled(self, event: tk.Event) -> bool:
        if not self.grbl.connected or not self.keyboard_enabled:
            return False
        # Keep navigation/editing inside input controls from moving the CNC.
        focused = self.focus_get()
        if focused is not None and focused.winfo_class() in {
            "Entry",
            "TEntry",
            "Spinbox",
            "TSpinbox",
            "Combobox",
            "TCombobox",
            "Text",
        }:
            return False
        return True

    def _on_jog_key(self, event: tk.Event, x: int = 0, y: int = 0, z: int = 0) -> str | None:
        if not self._keys_are_enabled(event):
            self.grbl.log(f"KEY RECEIVED BUT JOG BLOCKED: {event.keysym}")
            return None
        self.grbl.log(f"KEY RECEIVED: {event.keysym}; sending jog")
        self._jog(x=x, y=y, z=z)
        return "break"

    def _on_realtime_press(
        self,
        event: tk.Event,
        key: str,
        action: Callable[[], bool],
    ) -> str | None:
        if not self.grbl.connected:
            return None
        if key not in self.active_realtime_keys:
            self.active_realtime_keys.add(key)
            action()
        return "break"

    def _on_realtime_release(
        self,
        event: tk.Event,
        key: str,
        action: Callable[[], bool] | None = None,
    ) -> str | None:
        if key not in self.active_realtime_keys:
            return None
        self.active_realtime_keys.remove(key)
        if action is not None and self.grbl.connected:
            action()
        return "break"

    def _enable_keys(self) -> None:
        if not self.grbl.connected or not self.grbl.status_received.is_set():
            messagebox.showinfo("Not connected", "A verified GRBL connection is required before enabling keys.")
            return
        self.keyboard_enabled = False
        self.enable_keys_button.focus_force()
        self.after(100, self._confirm_keyboard_focus)

    def _confirm_keyboard_focus(self) -> None:
        focused = self.focus_get()
        if focused is not self.enable_keys_button:
            self.grbl.log("KEYBOARD NOT ENABLED: macOS focus confirmation failed")
            self.status_var.set("GRBL verified - keyboard focus failed")
            return
        self.keyboard_enabled = True
        self.grbl.log("KEYBOARD VERIFIED: key events focused on Enable Keys control")
        self.status_var.set(f"GRBL verified: {self.port_var.get().strip()} - keyboard enabled")

    def _refresh_ports(self, select_default: str | None = None) -> None:
        port_info = list(list_ports.comports())
        devices = [port.device for port in port_info]
        self.port_menu["values"] = devices
        if select_default and select_default in devices:
            self.port_var.set(select_default)
        elif self.port_var.get() not in devices:
            self.port_var.set(preferred_serial_device(port_info))

        if port_info:
            self._append_log(
                "Available ports: "
                + ", ".join(f"{port.device} ({port.description})" for port in port_info)
            )
        else:
            self._append_log("Available ports: none found")

    def _connect(self) -> None:
        port = self.port_var.get().strip()
        if not port:
            messagebox.showerror("No serial port", "Choose a CNC serial port first.")
            return
        try:
            self.grbl.connect(port, int(self.baud_var.get()))
        except serial.SerialException as exc:
            messagebox.showerror("Connection failed", str(exc))
            self._append_log(f"Connection failed: {exc}")
            return
        self.status_var.set(f"Connected: {port}")
        self._enable_keys()

    def _disconnect(self) -> None:
        self.active_realtime_keys.clear()
        self.keyboard_enabled = False
        self.grbl.disconnect()
        self.status_var.set("Disconnected")

    def _home_z(self) -> None:
        if not self.grbl.connected or not self.grbl.status_received.is_set():
            messagebox.showerror("CNC disconnected", "Connect to verified GRBL before homing Z.")
            return
        if self.z_homing:
            messagebox.showinfo("Z homing", "Z homing is already running.")
            return
        if not messagebox.askyesno(
            "Home Z upward",
            "Z will move UP to the limit switch, pull off, and touch slowly twice. Keep the emergency stop accessible. Continue?",
        ):
            return
        self.z_homing = True
        self.keyboard_enabled = False
        self.status_var.set("Homing Z upward...")

        def worker() -> None:
            try:
                self.grbl.home_z()
            except Exception as exc:
                self.grbl.cancel_jog()
                self.grbl.log(f"Z HOME FAILED: {exc}")
            finally:
                self.z_homing = False
                self.grbl.log("Select Enable Keys to resume manual jogging")

        threading.Thread(target=worker, name="z-homing", daemon=True).start()

    def _jog(self, x: int = 0, y: int = 0, z: int = 0) -> None:
        try:
            step = float(self.step_var.get())
            feed = int(self.feed_var.get())
        except (tk.TclError, ValueError):
            self._append_log("Invalid step or feed value")
            return
        if not math.isfinite(step) or step <= 0 or feed <= 0:
            self._append_log("Step and feed must be positive numbers")
            return
        self.grbl.jog(x=x * step, y=y * step, z=z * step, feed=feed)

    def _append_log(self, text: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{timestamp}] {text}\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _drain_log_queue(self) -> None:
        while True:
            try:
                message = self.log_queue.get_nowait()
            except queue.Empty:
                break
            self._append_log(message)
        self.after(100, self._drain_log_queue)

    def _on_close(self) -> None:
        self._disconnect()
        self.destroy()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Control a GRBL CNC with arrow keys.")
    parser.add_argument("--port", help="Serial port, for example COM3")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Serial baud rate")
    parser.add_argument(
        "--no-auto-connect",
        action="store_true",
        help="Open the window without connecting to the selected serial port",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    app = ControllerApp(
        default_port=args.port,
        default_baud=args.baud,
        auto_connect=not args.no_auto_connect,
    )
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
