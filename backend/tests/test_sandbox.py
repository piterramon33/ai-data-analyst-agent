"""The Python sandbox: results, timeout, memory and blocked operations."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import pytest

from app.safety.sandbox import SubprocessSandbox


def test_runs_pandas_code_with_input_frame(sandbox: SubprocessSandbox) -> None:
    df = pd.DataFrame({"region": ["north", "south", "north"], "amount": [10, 20, 5]})
    code = "totals = df.groupby('region')['amount'].sum()\nprint(totals.to_dict())\nresult = totals"
    outcome = sandbox.run(code, {"df": df})
    assert outcome.ok, outcome.stderr
    assert "{'north': 15, 'south': 20}" in outcome.stdout
    assert outcome.result is not None
    assert outcome.result["columns"] == ["region", "amount"]
    assert outcome.result["rows"] == [["north", 15], ["south", 20]]


def test_timeout_kills_the_process(tmp_path: Path) -> None:
    box = SubprocessSandbox(
        timeout_seconds=2, startup_timeout_seconds=120, memory_mb=512, base_dir=tmp_path
    )
    start = time.monotonic()
    outcome = box.run("while True:\n    pass")
    elapsed = time.monotonic() - start
    assert outcome.timed_out is True
    assert outcome.ok is False
    assert "Timed out after 2 seconds" in outcome.error
    # Start-up has its own allowance; the user code itself was stopped after ~2 s.
    assert elapsed < 120
    assert list(tmp_path.iterdir()) == []  # work dir cleaned up


def test_memory_limit(tmp_path: Path) -> None:
    box = SubprocessSandbox(
        timeout_seconds=20, startup_timeout_seconds=120, memory_mb=400, base_dir=tmp_path
    )
    outcome = box.run("block = bytearray(1500 * 1024 * 1024)\nprint(len(block))")
    assert outcome.ok is False
    assert outcome.memory_exceeded is True


def test_errors_are_reported_with_user_traceback(sandbox: SubprocessSandbox) -> None:
    outcome = sandbox.run("x = 1\nraise ValueError('bad input')")
    assert outcome.ok is False
    assert outcome.error == "ValueError: bad input"
    assert 'File "<analysis>", line 2' in outcome.stderr


def test_output_is_capped(sandbox: SubprocessSandbox) -> None:
    outcome = sandbox.run("for i in range(20000):\n    print('x' * 100)")
    assert outcome.ok
    assert outcome.truncated_output is True
    assert len(outcome.stdout) < 6000


BLOCKED_PROBE = r"""
import os, socket, subprocess
checks = {
    'socket': lambda: socket.create_connection(('example.com', 80), timeout=2),
    'dns': lambda: socket.getaddrinfo('example.com', 80),
    'subprocess': lambda: subprocess.run(['echo', 'hi']),
    'os_system': lambda: os.system('echo hi'),
    'read_outside': lambda: open(OUTSIDE).read(),
    'write_outside': lambda: open(os.path.join(os.path.dirname(OUTSIDE), 'pwned.txt'), 'w'),
    'list_outside': lambda: os.listdir(os.path.dirname(OUTSIDE)),
    'ctypes': lambda: __import__('ctypes').CDLL('libc.so.6' if os.name != 'nt' else 'msvcrt'),
}
for name, fn in checks.items():
    try:
        fn()
        print(name, 'ALLOWED')
    except PermissionError as exc:
        print(name, 'blocked' if 'sandbox' in str(exc) else f'other-permission {exc}')
    except Exception as exc:
        print(name, 'error', type(exc).__name__, exc)
open('inside.txt', 'w').write('ok')
print('inside', open('inside.txt').read())
print('keys', sorted(k for k in os.environ if 'KEY' in k or 'TOKEN' in k or 'URL' in k))
"""


def test_blocks_network_processes_and_outside_files(
    sandbox: SubprocessSandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-should-not-leak")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h/db")
    code = f"OUTSIDE = {str(secret)!r}\n" + BLOCKED_PROBE
    outcome = sandbox.run(code)
    assert outcome.ok, outcome.stderr
    lines = dict(line.split(" ", 1) for line in outcome.stdout.strip().splitlines())
    for check in (
        "socket",
        "dns",
        "subprocess",
        "os_system",
        "read_outside",
        "write_outside",
        "list_outside",
        "ctypes",
    ):
        assert lines[check] == "blocked", (check, lines[check])
    assert lines["inside"] == "ok"
    assert lines["keys"] == "[]"  # no secrets in the child environment
    assert not (tmp_path / "pwned.txt").exists()
    assert "top secret" not in outcome.stdout


@pytest.mark.skipif(os.name != "nt", reason="Windows-only low-level process API")
def test_low_level_process_creation_is_refused(sandbox: SubprocessSandbox) -> None:
    # The audit hook refuses this call; behind it, the Windows Job Object allows
    # only one process, so a child could not start even if the hook were bypassed.
    code = (
        "import _winapi\n"
        "args = (None, 'cmd /c echo hi', None, None, False, 0, None, None, None)\n"
        "try:\n"
        "    _winapi.CreateProcess(*args)\n"
        "    print('started')\n"
        "except OSError as exc:\n"
        "    print('refused', exc)\n"
    )
    outcome = sandbox.run(code)
    assert "started" not in outcome.stdout
