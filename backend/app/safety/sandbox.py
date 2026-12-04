"""Run model-written Python in a separate, limited process.

``PythonSandbox`` is the extension point: the default ``SubprocessSandbox`` runs
code in a child Python process; a container- or VM-based sandbox can implement
the same interface.

What the subprocess sandbox enforces:
- Wall-clock timeout for the analysis code (interpreter start-up and imports have
  their own allowance); the whole process tree is killed when either expires.
- Memory and CPU time: a Windows Job Object (process memory limit, CPU time limit,
  one active process so no child processes can start) or POSIX rlimits
  (address space, CPU seconds, file size, open files).
- A fresh temp working directory, deleted afterwards, and a scrubbed environment
  (no API keys, database URLs or other secrets are passed in). Data arrives as
  Parquet files, never as credentials.
- Output size caps on stdout and stderr.
- Inside the child, a best-effort audit hook blocks sockets, new processes,
  native-library loading and file access outside the work dir (see
  ``sandbox_runner``). On Linux there is no OS-level network block unless the
  process runs in a network-less container.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import site
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

RUNNER = Path(__file__).with_name("sandbox_runner.py")
RESULT_FILE = "__result__.json"
READY_FILE = "__ready__"


@dataclass
class SandboxResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    result: dict[str, Any] | None = None
    timed_out: bool = False
    memory_exceeded: bool = False
    exit_code: int | None = None
    duration_ms: int = 0
    truncated_output: bool = False
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class PythonSandbox(ABC):
    """Interface for running analysis code with input data frames."""

    @abstractmethod
    def run(self, code: str, inputs: dict[str, pd.DataFrame] | None = None) -> SandboxResult: ...


class _CappedReader(threading.Thread):
    """Drain a pipe, keeping at most ``limit`` bytes so a print loop can't exhaust memory."""

    def __init__(self, stream: Any, limit: int) -> None:
        super().__init__(daemon=True)
        self.stream = stream
        self.limit = limit
        self.buffer = bytearray()
        self.truncated = False

    def run(self) -> None:
        try:
            while chunk := self.stream.read(65536):
                room = self.limit - len(self.buffer)
                if room > 0:
                    self.buffer += chunk[:room]
                if len(chunk) > max(room, 0):
                    self.truncated = True
        except (OSError, ValueError):
            pass

    def text(self) -> str:
        out = self.buffer.decode("utf-8", errors="replace")
        return out + ("\n... [output truncated]" if self.truncated else "")


def _scrubbed_env(work_dir: str) -> dict[str, str]:
    env = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": work_dir,
        "TMPDIR": work_dir,
        "TEMP": work_dir,
        "TMP": work_dir,
        "MPLCONFIGDIR": work_dir,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PATH": os.path.dirname(sys.executable),
    }
    if os.name == "nt":
        # Needed by the CRT and numpy on Windows; contains no secrets.
        for key in ("SYSTEMROOT", "WINDIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"):
            if key in os.environ:
                env[key] = os.environ[key]
        env["USERPROFILE"] = work_dir
    return env


class _WindowsJob:
    """Minimal Job Object wrapper (ctypes) for memory, CPU and process-count limits."""

    def __init__(self, memory_mb: int, cpu_seconds: float) -> None:
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        k32.SetInformationJobObject.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        )
        k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        self._k32 = k32

        class IoCounters(ctypes.Structure):
            _fields_ = [
                (n, ctypes.c_ulonglong)
                for n in (
                    "ReadOperationCount",
                    "WriteOperationCount",
                    "OtherOperationCount",
                    "ReadTransferCount",
                    "WriteTransferCount",
                    "OtherTransferCount",
                )
            ]

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        limit_process_time = 0x2
        limit_active_process = 0x8
        limit_process_memory = 0x100
        limit_die_on_unhandled_exception = 0x400
        limit_kill_on_job_close = 0x2000
        extended_limit_information = 9

        self.handle = k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        info = ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = (
            limit_process_time
            | limit_active_process
            | limit_process_memory
            | limit_die_on_unhandled_exception
            | limit_kill_on_job_close
        )
        info.BasicLimitInformation.PerProcessUserTimeLimit = int(cpu_seconds * 10_000_000)
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.ProcessMemoryLimit = memory_mb * 1024 * 1024
        ok = k32.SetInformationJobObject(
            self.handle, extended_limit_information, ctypes.byref(info), ctypes.sizeof(info)
        )
        if not ok:
            err = ctypes.get_last_error()
            k32.CloseHandle(self.handle)
            raise OSError(err, "SetInformationJobObject failed")

    def assign(self, process: subprocess.Popen[bytes]) -> None:
        handle = int(process._handle)  # type: ignore[attr-defined]
        if not self._k32.AssignProcessToJobObject(self.handle, handle):
            raise OSError(self._ctypes.get_last_error(), "AssignProcessToJobObject failed")

    def terminate(self) -> None:
        self._k32.TerminateJobObject(self.handle, 1)

    def close(self) -> None:
        if self.handle:
            self._k32.CloseHandle(self.handle)
            self.handle = None


class SubprocessSandbox(PythonSandbox):
    def __init__(
        self,
        *,
        timeout_seconds: float = 20,
        startup_timeout_seconds: float = 60,
        memory_mb: int = 1024,
        max_output_bytes: int = 20_000,
        base_dir: Path | None = None,
    ) -> None:
        self.timeout = timeout_seconds
        self.startup_timeout = startup_timeout_seconds
        self.memory_mb = memory_mb
        self.max_output_bytes = max_output_bytes
        self.base_dir = base_dir
        if base_dir is not None:
            base_dir.mkdir(parents=True, exist_ok=True)

    def _posix_limits(self) -> None:  # runs in the child before exec (POSIX only)
        import resource

        mem = self.memory_mb * 1024 * 1024
        cpu = math.ceil(self.timeout + self.startup_timeout) + 1
        for limit, value in (
            (resource.RLIMIT_AS, mem),
            (resource.RLIMIT_CPU, cpu),
            (resource.RLIMIT_FSIZE, 64 * 1024 * 1024),
            (resource.RLIMIT_NOFILE, 256),
            (resource.RLIMIT_CORE, 0),
        ):
            with contextlib.suppress(ValueError, OSError):
                resource.setrlimit(limit, (value, value))

    def run(self, code: str, inputs: dict[str, pd.DataFrame] | None = None) -> SandboxResult:
        work_dir = tempfile.mkdtemp(prefix="run-", dir=self.base_dir)
        start = time.monotonic()
        job: _WindowsJob | None = None
        try:
            input_files = {}
            for var, frame in (inputs or {}).items():
                filename = f"{var}.parquet"
                frame.to_parquet(os.path.join(work_dir, filename), index=False)
                input_files[var] = filename

            # On Windows a venv's python.exe is a launcher that starts the base interpreter
            # as a child process, which the one-process job limit forbids. Start the base
            # interpreter directly and hand it the venv's site-packages instead.
            exe = (
                getattr(sys, "_base_executable", sys.executable)
                if os.name == "nt"
                else sys.executable
            )
            cmd = [exe, "-I", "-B", "-X", "utf8", str(RUNNER)]
            kwargs: dict[str, Any] = {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "cwd": work_dir,
                "env": _scrubbed_env(work_dir),
            }
            if os.name == "nt":
                kwargs["creationflags"] = (
                    subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                )
                job = _WindowsJob(self.memory_mb, self.timeout + self.startup_timeout + 1)
            else:
                kwargs["start_new_session"] = True
                kwargs["preexec_fn"] = self._posix_limits

            proc = subprocess.Popen(cmd, **kwargs)
            if job is not None:
                try:
                    job.assign(proc)
                except OSError:
                    proc.kill()
                    raise
            out = _CappedReader(proc.stdout, self.max_output_bytes)
            err = _CappedReader(proc.stderr, self.max_output_bytes)
            out.start()
            err.start()
            assert proc.stdin is not None
            try:
                job_spec = {
                    "code": code,
                    "inputs": input_files,
                    "site_dirs": site.getsitepackages(),
                }
                proc.stdin.write(json.dumps(job_spec).encode("utf-8"))
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass

            timed_out, startup_failed = self._wait(proc, work_dir, start)
            if timed_out or startup_failed:
                self._kill(proc, job)
                proc.wait(timeout=5)
            out.join(timeout=5)
            err.join(timeout=5)

            stderr = err.text()
            memory_exceeded = "MemoryError" in stderr
            result = None
            result_path = os.path.join(work_dir, RESULT_FILE)
            if not timed_out and proc.returncode == 0 and os.path.exists(result_path):
                with open(result_path, encoding="utf-8") as fh:
                    result = json.load(fh)

            error = ""
            if startup_failed:
                error = f"The Python worker did not start within {self.startup_timeout:g} seconds."
            elif timed_out:
                error = f"Timed out after {self.timeout:g} seconds and was stopped."
            elif memory_exceeded:
                error = f"Ran out of memory (limit {self.memory_mb} MB)."
            elif proc.returncode != 0:
                lines = [ln for ln in stderr.strip().splitlines() if ln.strip()]
                error = lines[-1] if lines else f"Exited with code {proc.returncode}."
            return SandboxResult(
                ok=not error,
                stdout=out.text(),
                stderr=stderr,
                result=result,
                timed_out=timed_out,
                memory_exceeded=memory_exceeded,
                exit_code=proc.returncode,
                duration_ms=int((time.monotonic() - start) * 1000),
                truncated_output=out.truncated or err.truncated,
                error=error,
            )
        finally:
            if job is not None:
                job.close()
            shutil.rmtree(work_dir, ignore_errors=True)

    def _wait(
        self, proc: subprocess.Popen[bytes], work_dir: str, start: float
    ) -> tuple[bool, bool]:
        """Wait for the child. Returns (analysis timed out, start-up timed out)."""
        ready_path = os.path.join(work_dir, READY_FILE)
        ready_at: float | None = None
        while proc.poll() is None:
            now = time.monotonic()
            if ready_at is None and os.path.exists(ready_path):
                ready_at = now
            if ready_at is not None and now - ready_at > self.timeout:
                return True, False
            if ready_at is None and now - start > self.startup_timeout:
                return False, True
            time.sleep(0.02)
        return False, False

    @staticmethod
    def _kill(proc: subprocess.Popen[bytes], job: _WindowsJob | None) -> None:
        if job is not None:
            job.terminate()
            return
        if os.name == "posix":
            import signal

            try:
                os.killpg(proc.pid, signal.SIGKILL)
                return
            except (ProcessLookupError, PermissionError):
                pass
        proc.kill()
