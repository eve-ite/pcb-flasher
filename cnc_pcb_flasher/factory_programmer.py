from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable


LogCallback = Callable[[str], None]


class ProgramClassification(str, Enum):
    PASS = "pass"
    TARGET_FAILURE = "target_failure"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class ProgramResult:
    classification: ProgramClassification
    return_code: int | None
    final_line: str | None
    step: str | None
    reason: str | None
    image_sha256_prefix: str | None
    otp_state: str | None
    output: str
    duration_s: float

    @property
    def passed(self) -> bool:
        return self.classification is ProgramClassification.PASS

    @property
    def infrastructure_failure(self) -> bool:
        return self.classification is ProgramClassification.INFRASTRUCTURE_FAILURE

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["classification"] = self.classification.value
        return payload


@dataclass(frozen=True)
class FactoryRelease:
    repository: str
    commit: str
    image_sha256: str
    product: str
    version: str
    jlink_serial: str

    def to_json(self) -> dict[str, str]:
        return asdict(self)


class FactoryInfrastructureError(RuntimeError):
    pass


_PASS_RE = re.compile(
    r"^PROVISION PASS image_sha256=([0-9a-fA-F]{8,64}) otp=(burned|resumed|skipped)$"
)
_FAIL_RE = re.compile(r"^PROVISION FAIL step=([^\s]+) reason=(.+)$")


def parse_program_result(
    return_code: int | None,
    output: str,
    expected_image_sha256: str,
    duration_s: float,
    *,
    cancelled: bool = False,
    timed_out: bool = False,
) -> ProgramResult:
    """Strictly interpret the factory tool's final machine-readable line.

    A zero exit status alone is never enough: the final line and packaged image
    hash must agree. Conversely, malformed/missing output is an infrastructure
    failure rather than evidence that a particular PCB is bad.
    """
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    result_lines = [line for line in lines if line.startswith("PROVISION ")]
    final_line = result_lines[-1] if result_lines else None
    result_is_last_line = bool(lines and final_line == lines[-1])
    if cancelled or timed_out:
        reason = "cancelled" if cancelled else "factory-command-timeout"
        return ProgramResult(
            ProgramClassification.INTERRUPTED,
            return_code,
            final_line,
            None,
            reason,
            None,
            None,
            output,
            duration_s,
        )

    if return_code == 0 and len(result_lines) == 1 and result_is_last_line:
        match = _PASS_RE.fullmatch(final_line or "")
        if match and match.group(1).lower() == expected_image_sha256[: len(match.group(1))].lower():
            return ProgramResult(
                ProgramClassification.PASS,
                return_code,
                final_line,
                None,
                None,
                match.group(1).lower(),
                match.group(2),
                output,
                duration_s,
            )

    if return_code == 1 and len(result_lines) == 1 and result_is_last_line:
        match = _FAIL_RE.fullmatch(final_line or "")
        if match:
            return ProgramResult(
                ProgramClassification.TARGET_FAILURE,
                return_code,
                final_line,
                match.group(1),
                match.group(2),
                None,
                None,
                output,
                duration_s,
            )

    reason = (
        "factory-tool-preflight-failed"
        if return_code == 2
        else "missing-or-invalid-provision-result"
    )
    return ProgramResult(
        ProgramClassification.INFRASTRUCTURE_FAILURE,
        return_code,
        final_line,
        None,
        reason,
        None,
        None,
        output,
        duration_s,
    )


class FactoryProgrammer:
    """Pinned, cancellable adapter around chargerless5-factory/production.py."""

    def __init__(
        self,
        repository: Path,
        *,
        expected_commit: str,
        expected_image_sha256: str,
        jlink_serial: str,
        command_timeout_s: float = 1200.0,
        log: LogCallback | None = None,
    ) -> None:
        self.repository = repository.resolve()
        self.expected_commit = expected_commit.lower()
        self.expected_image_sha256 = expected_image_sha256.lower()
        self.jlink_serial = str(jlink_serial)
        self.command_timeout_s = float(command_timeout_s)
        self.log = log or (lambda _message: None)
        self._command_lock = threading.Lock()
        self._process_lock = threading.Lock()
        self._active_process: subprocess.Popen[str] | None = None
        self._cancel_event = threading.Event()

    def preflight(self) -> FactoryRelease:
        """Validate the immutable release and the selected J-Link without a DUT write."""
        production = self.repository / "production.py"
        manifest_path = self.repository / "manifest.json"
        if not production.is_file() or not manifest_path.is_file():
            raise FactoryInfrastructureError(
                f"Factory repository is incomplete: {self.repository}"
            )
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self.repository,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout.strip().lower()
        except (OSError, subprocess.SubprocessError) as exc:
            raise FactoryInfrastructureError(f"Cannot read factory repository commit: {exc}") from exc
        if commit != self.expected_commit:
            raise FactoryInfrastructureError(
                f"Factory repository commit {commit} does not match commissioned {self.expected_commit}"
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            artifact = manifest["artifacts"]["firmware/final_image.bin"]
            expected_manifest_hash = str(artifact["sha256"]).lower()
            image_path = self.repository / "firmware" / "final_image.bin"
            actual_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise FactoryInfrastructureError(f"Invalid factory release manifest: {exc}") from exc
        if expected_manifest_hash != self.expected_image_sha256 or actual_hash != self.expected_image_sha256:
            raise FactoryInfrastructureError(
                "Factory firmware hash does not match the commissioned image"
            )

        info = self._run_command([sys.executable, str(production), "info"], timeout_s=30.0)
        if info[0] != 0:
            raise FactoryInfrastructureError(
                f"Factory release preflight failed (rc={info[0]}): {self._tail(info[1])}"
            )
        probes = self._run_command([sys.executable, str(production), "list"], timeout_s=60.0)
        if probes[0] != 0 or self.jlink_serial not in probes[1]:
            raise FactoryInfrastructureError(
                f"J-Link {self.jlink_serial} was not found: {self._tail(probes[1])}"
            )
        release = FactoryRelease(
            repository=str(self.repository),
            commit=commit,
            image_sha256=actual_hash,
            product=str(manifest.get("product", "unknown")),
            version=str(manifest.get("version", "unknown")),
            jlink_serial=self.jlink_serial,
        )
        self.log(
            f"FACTORY PREFLIGHT PASS: {release.product} {release.version}; "
            f"image {release.image_sha256[:8]}; J-Link {release.jlink_serial}"
        )
        return release

    def program(self, pcb_number: int, attempt: int) -> ProgramResult:
        self.log(f"PCB {pcb_number}/40 PROGRAM ATTEMPT {attempt}: starting production.py program")
        started = time.monotonic()
        rc, output, cancelled, timed_out = self._run_command(
            [
                sys.executable,
                str(self.repository / "production.py"),
                "program",
                "--yes-otp",
                "--jlink",
                self.jlink_serial,
            ],
            timeout_s=self.command_timeout_s,
            stream_prefix=f"PCB {pcb_number}/40 programmer",
        )
        result = parse_program_result(
            rc,
            output,
            self.expected_image_sha256,
            time.monotonic() - started,
            cancelled=cancelled,
            timed_out=timed_out,
        )
        self.log(
            f"PCB {pcb_number}/40 PROGRAM ATTEMPT {attempt}: "
            f"{result.classification.value}; {result.final_line or result.reason}"
        )
        return result

    def cancel_active(self) -> None:
        self._cancel_event.set()
        with self._process_lock:
            process = self._active_process
        if process is not None and process.poll() is None:
            self._terminate_process(process)

    def clear_cancel(self) -> None:
        self._cancel_event.clear()

    def _run_command(
        self,
        command: list[str],
        *,
        timeout_s: float,
        stream_prefix: str | None = None,
    ) -> tuple[int | None, str, bool, bool]:
        with self._command_lock:
            if self._cancel_event.is_set():
                return None, "", True, False
            env = os.environ.copy()
            env["NO_COLOR"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            try:
                process = subprocess.Popen(
                    command,
                    cwd=self.repository,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except OSError as exc:
                return 2, f"factory-command-launch-failed:{exc}\n", False, False
            with self._process_lock:
                self._active_process = process
            line_queue: queue.Queue[str | None] = queue.Queue()

            def read_output() -> None:
                assert process.stdout is not None
                try:
                    for line in process.stdout:
                        line_queue.put(line)
                finally:
                    line_queue.put(None)

            reader = threading.Thread(target=read_output, name="factory-output-reader", daemon=True)
            reader.start()
            deadline = time.monotonic() + timeout_s
            output_parts: list[str] = []
            reader_done = False
            cancelled = False
            timed_out = False
            try:
                while True:
                    if self._cancel_event.is_set() and process.poll() is None:
                        cancelled = True
                        self._terminate_process(process)
                    if time.monotonic() >= deadline and process.poll() is None:
                        timed_out = True
                        self._terminate_process(process)
                    try:
                        item = line_queue.get(timeout=0.05)
                    except queue.Empty:
                        item = ""
                    if item is None:
                        reader_done = True
                    elif item:
                        output_parts.append(item)
                        if stream_prefix:
                            self.log(f"{stream_prefix}: {item.rstrip()}")
                    if process.poll() is not None and reader_done:
                        break
                return process.returncode, "".join(output_parts), cancelled, timed_out
            finally:
                with self._process_lock:
                    if self._active_process is process:
                        self._active_process = None

    @staticmethod
    def _terminate_process(process: subprocess.Popen[str]) -> None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            return
        try:
            process.wait(timeout=2.0)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass

    @staticmethod
    def _tail(output: str, length: int = 400) -> str:
        compact = " ".join(output.split())
        return compact[-length:] if compact else "no output"


class FactoryRunJournal:
    """Atomic JSON checkpoint for per-PCB production outcomes and active work."""

    SCHEMA_VERSION = 1

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self._lock = threading.RLock()

    def load(self) -> dict[str, Any] | None:
        with self._lock:
            if not self.path.exists():
                return None
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                return None
            if not isinstance(payload, dict) or payload.get("schema_version") != self.SCHEMA_VERSION:
                return None
            return payload

    def save(self, payload: dict[str, Any]) -> None:
        with self._lock:
            data = dict(payload)
            data["schema_version"] = self.SCHEMA_VERSION
            data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temporary, self.path)
