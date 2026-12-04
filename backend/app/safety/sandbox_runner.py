"""Child-process entry point for ``run_python``. Runs as a standalone script.

Reads a JSON job from stdin:
``{"code": str, "inputs": {var: parquet file}, "site_dirs": [paths]}``.
The working directory is a fresh temp dir. Input data frames are loaded first,
then an audit hook is installed that refuses network access, new processes,
native-library loading and file access outside the allowed paths, and finally
the user code runs. A variable named ``result`` (DataFrame, Series or scalar) is
written to ``__result__.json`` for the parent to pick up.

The audit hook is in-process and best-effort: it raises the bar against
accidents and prompt-injected code, but it is not a security boundary on its own.
Hard limits (time, memory, child processes) are applied by the parent process
through OS mechanisms.
"""

from __future__ import annotations

import json
import os
import sys
import traceback

RESULT_FILE = "__result__.json"
READY_FILE = "__ready__"
MAX_RESULT_ROWS = 1000

_BLOCKED_EXACT = {
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.spawn",
    "os.posix_spawn",
    "os.fork",
    "os.forkpty",
    "os.startfile",
    "os.kill",
    "os.killpg",
    "pty.spawn",
    "ctypes.dlopen",
    "ctypes.dlsym",
    "ctypes.dlsym/handle",
    "ctypes.call_function",
    "urllib.Request",
    "http.client.connect",
    "ftplib.connect",
    "smtplib.connect",
    "poplib.connect",
    "imaplib.open",
    "nntplib.connect",
    "telnetlib.Telnet.open",
    "webbrowser.open",
    "gc.get_objects",
    "gc.get_referrers",
    "gc.get_referents",
    "sys.addaudithook",
    "winreg.ConnectRegistry",
    "winreg.OpenKey",
    "winreg.CreateKey",
}
_WRITE_PATH_EVENTS = {
    "os.remove",
    "os.rename",
    "os.rmdir",
    "os.mkdir",
    "os.chmod",
    "os.chown",
    "os.link",
    "os.symlink",
    "os.truncate",
    "os.utime",
    "shutil.rmtree",
    "shutil.copyfile",
    "shutil.copytree",
    "shutil.move",
    "shutil.copymode",
    "shutil.copystat",
    "os.chdir",
}
_READ_PATH_EVENTS = {"os.listdir", "os.scandir", "glob.glob", "glob.glob/2"}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


def _install_hook(work_dir: str, read_roots: tuple[str, ...]) -> None:
    norm = os.path.normcase
    abspath = os.path.abspath
    sep = os.sep
    work = norm(abspath(work_dir))

    def under(path: object, bases: tuple[str, ...]) -> bool:
        if isinstance(path, int):
            return True  # an already-open file descriptor
        try:
            p = os.fsdecode(path)  # type: ignore[arg-type]
        except TypeError:
            return False
        full = norm(abspath(os.path.join(work, p)))
        return any(full == b or full.startswith(b.rstrip(sep) + sep) for b in bases)

    writable = (work,)
    readable = (work, *read_roots)

    def hook(event: str, args: tuple) -> None:
        if event in _BLOCKED_EXACT or event.startswith("socket."):
            raise PermissionError(f"Blocked in the analysis sandbox: {event}")
        if event == "open":
            path, mode, flags = [*args, None, None, None][:3]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and bool(flags & _WRITE_FLAGS)
            )
            if not under(path, writable if writing else readable):
                raise PermissionError(f"Blocked in the analysis sandbox: access to {path!r}")
        elif event in _WRITE_PATH_EVENTS:
            for arg in args[:2]:
                if isinstance(arg, (str, bytes, os.PathLike)) and not under(arg, writable):
                    raise PermissionError(f"Blocked in the analysis sandbox: {event} {arg!r}")
        elif event in _READ_PATH_EVENTS and args:
            target = args[0] if args[0] is not None else "."
            if isinstance(target, (str, bytes, os.PathLike)) and not under(target, readable):
                raise PermissionError(f"Blocked in the analysis sandbox: listing {target!r}")

    sys.addaudithook(hook)


def _serialize(value: object) -> dict | None:
    import pandas as pd

    if value is None:
        return None
    if isinstance(value, pd.Series):
        value = value.to_frame()
    if isinstance(value, pd.DataFrame):
        frame = value
        if not isinstance(frame.index, pd.RangeIndex):
            frame = frame.reset_index()
        frame.columns = [str(c) for c in frame.columns]
        total = len(frame)
        data = json.loads(
            frame.head(MAX_RESULT_ROWS).to_json(
                orient="split", index=False, date_format="iso", default_handler=str
            )
        )
        return {
            "columns": data["columns"],
            "rows": data["data"],
            "row_count": total,
            "truncated": total > MAX_RESULT_ROWS,
        }
    return {"value": repr(value)[:2000]}


def main() -> int:
    job = json.loads(sys.stdin.read())
    work_dir = os.getcwd()
    import site

    for directory in job.get("site_dirs") or []:
        if os.path.isdir(directory):
            site.addsitedir(directory)

    import numpy as np
    import pandas as pd

    namespace: dict[str, object] = {"__name__": "__analysis__", "pd": pd, "np": np}
    for var, filename in (job.get("inputs") or {}).items():
        namespace[var] = pd.read_parquet(os.path.join(work_dir, filename))

    roots = {os.path.normcase(os.path.abspath(p)) for p in sys.path if p and os.path.isdir(p)}
    roots |= {
        os.path.normcase(os.path.abspath(p)) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)
    }
    if os.name == "posix":
        roots |= {
            "/usr/share/zoneinfo",
            "/etc/localtime",
            "/dev/null",
            "/dev/urandom",
            "/proc/self",
        }
    _install_hook(work_dir, tuple(sorted(roots)))
    # Tell the parent that start-up is done: the analysis timeout starts now.
    with open(os.path.join(work_dir, READY_FILE), "w", encoding="utf-8") as fh:
        fh.write("1")

    try:
        exec(compile(job["code"], "<analysis>", "exec"), namespace)
    except SystemExit:
        pass
    except BaseException:
        etype, evalue, tb = sys.exc_info()
        # Show only the frames of the user's code, not the runner's.
        while tb is not None and tb.tb_frame.f_code.co_filename != "<analysis>":
            tb = tb.tb_next
        lines = traceback.format_exception(etype, evalue, tb)
        sys.stderr.write("".join(lines))
        return 1

    payload = _serialize(namespace.get("result"))
    if payload is not None:
        with open(os.path.join(work_dir, RESULT_FILE), "w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=str)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.exit(main())
