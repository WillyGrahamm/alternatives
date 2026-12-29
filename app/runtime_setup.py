"""Shared helper for locating system Python and creating isolated per-plugin venv runtimes in AppData."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


_ORIG_SUBPROCESS_RUN = subprocess.run
_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_SUBPROCS: set[subprocess.Popen[Any]] = set()
_SHUTDOWN_EVENT = threading.Event()


def _run_cancellable_or_patched(cmd: list[str], *, timeout_sec: float) -> subprocess.CompletedProcess[str]:
    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return run_subprocess_cancellable(
        cmd,
        timeout_sec=timeout_sec,
        cancel_check=lambda: _SHUTDOWN_EVENT.is_set(),
    )


def _register_active_proc(proc: subprocess.Popen[Any]) -> None:
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_SUBPROCS.add(proc)


def _unregister_active_proc(proc: subprocess.Popen[Any]) -> None:
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_SUBPROCS.discard(proc)


def kill_proc_tree(proc: subprocess.Popen[Any] | None, *, wait_timeout: float = 1.5) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        _unregister_active_proc(proc)
        return
    pid = getattr(proc, "pid", None)
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=wait_timeout)
        _unregister_active_proc(proc)
        return
    except Exception:
        pass
    if os.name == "nt" and pid:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass
    _unregister_active_proc(proc)


def kill_all_active_subprocesses() -> None:
    _SHUTDOWN_EVENT.set()
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_SUBPROCS)
    for proc in procs:
        kill_proc_tree(proc, wait_timeout=0.35)


def reset_shutdown_flag() -> None:
    _SHUTDOWN_EVENT.clear()


def run_cancellable_call(
    fn: Any,
    *,
    timeout_sec: float = 120.0,
    cancel_check: Any = None,
) -> Any:
    """Execute a blocking call with cooperative cancellation & timeout polling."""
    if cancel_check is None:
        return fn()
    if cancel_check():
        raise InterruptedError("Stopped by user.")

    result_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

    def _runner() -> None:
        try:
            result_q.put(("ok", fn()))
        except Exception as exc:
            result_q.put(("err", exc))

    threading.Thread(target=_runner, daemon=True).start()
    deadline = time.time() + max(0.5, float(timeout_sec))
    while True:
        if cancel_check():
            raise InterruptedError("Stopped by user.")
        remaining = deadline - time.time()
        if remaining <= 0:
            raise TimeoutError(f"Operation timed out after {int(timeout_sec)}s.")
        try:
            kind, payload = result_q.get(timeout=min(0.15, remaining))
            if kind == "err":
                raise payload
            return payload
        except queue.Empty:
            continue


def run_subprocess_cancellable(
    cmd: list[str],
    *,
    input_text: str | None = None,
    timeout_sec: float = 120.0,
    cancel_check: Any = None,
) -> subprocess.CompletedProcess[str]:
    """Run a child process while polling cancel_check so Stop/Pause kills it immediately."""
    if cancel_check and cancel_check():
        raise InterruptedError("Stopped by user.")

    cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=cflags,
    )
    _register_active_proc(proc)
    out_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

    def _comm() -> None:
        try:
            out, err = proc.communicate(input=input_text)
            out_q.put(("ok", (out or "", err or "", int(proc.returncode or 0))))
        except Exception as exc:
            out_q.put(("err", exc))
        finally:
            _unregister_active_proc(proc)

    threading.Thread(target=_comm, daemon=True).start()
    deadline = time.time() + max(0.5, float(timeout_sec))
    while True:
        if _SHUTDOWN_EVENT.is_set() or (cancel_check and cancel_check()):
            kill_proc_tree(proc, wait_timeout=0.25)
            raise InterruptedError("Stopped by user.")
        remaining = deadline - time.time()
        if remaining <= 0:
            kill_proc_tree(proc, wait_timeout=0.25)
            raise subprocess.TimeoutExpired(cmd, timeout_sec)
        try:
            kind, payload = out_q.get(timeout=min(0.15, remaining))
            if kind == "err":
                raise payload
            out_s, err_s, rc = payload
            return subprocess.CompletedProcess(cmd, rc, out_s, err_s)
        except queue.Empty:
            continue


def find_base_python() -> str:
    """Locate a standard Python interpreter on the host capable of creating virtualenvs."""
    candidates: list[str] = []
    if not getattr(sys, "frozen", False):
        candidates.append(sys.executable)
    for cmd_name in ("python", "python3"):
        found = shutil.which(cmd_name)
        if found:
            candidates.append(found)

    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA") or ""
        if local_app:
            py_root = Path(local_app) / "Programs" / "Python"
            if py_root.exists():
                for py_exe in sorted(py_root.glob("Python*/python.exe"), reverse=True):
                    candidates.append(str(py_exe))

    for cand in candidates:
        p = Path(cand)
        if p.exists() and p.is_file() and "WindowsApps" not in str(p):
            return str(p.resolve())
    return ""


class IsolatedRuntimeInstaller:
    """Manage background venv creation and optional pip installs for a plugin runtime directory."""

    def __init__(self, label: str) -> None:
        self.label = label
        self._lock = threading.Lock()
        self._state: str = "idle"  # idle | creating | ready | error
        self._message: str = ""
        self._worker: threading.Thread | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "message": self._message,
                "base_python": find_base_python(),
                "python_download_url": "https://www.python.org/downloads/windows/",
            }

    def start_install(self, runtime_dir: Path, packages: list[str] | None = None) -> dict[str, Any]:
        base_py = find_base_python()
        if not base_py:
            raise RuntimeError(
                "No base Python interpreter found on this PC. Install Python 3.11+ or browse an existing Python folder."
            )

        with self._lock:
            if self._state == "creating":
                return self.snapshot()
            self._state = "creating"
            self._message = f"Creating isolated venv in {runtime_dir}..."

        clean_pkgs = [str(x).strip() for x in (packages or []) if str(x).strip()]

        def _worker() -> None:
            try:
                runtime_dir.mkdir(parents=True, exist_ok=True)
                venv_dir = runtime_dir / "venv"
                venv_py = (
                    venv_dir / "Scripts" / "python.exe"
                    if os.name == "nt"
                    else venv_dir / "bin" / "python"
                )
                if not venv_py.exists():
                    proc = _run_cancellable_or_patched(
                        [base_py, "-m", "venv", str(venv_dir)],
                        timeout_sec=180.0,
                    )
                    if proc.returncode != 0 or not venv_py.exists():
                        raise RuntimeError((proc.stderr or proc.stdout or "Failed to create venv")[:350])

                if clean_pkgs:
                    with self._lock:
                        self._message = f"Installing packages: {', '.join(clean_pkgs)}..."
                    pip_proc = _run_cancellable_or_patched(
                        [str(venv_py), "-m", "pip", "install", "--upgrade", *clean_pkgs],
                        timeout_sec=600.0,
                    )
                    if pip_proc.returncode != 0:
                        raise RuntimeError((pip_proc.stderr or pip_proc.stdout or "pip install failed")[:350])

                with self._lock:
                    self._message = "Verifying isolated runtime & installed packages..."
                pkg_alias_map = {
                    "chatterbox-tts": "chatterbox",
                    "faster-whisper": "faster_whisper",
                    "chronos-forecasting": "chronos",
                    "pillow": "PIL",
                    "pyyaml": "yaml",
                    "beautifulsoup4": "bs4",
                    "scikit-learn": "sklearn",
                }
                check_mods: list[str] = []
                for raw_pkg in clean_pkgs:
                    base_name = raw_pkg.split("[", 1)[0].split("=", 1)[0].split("<", 1)[0].split(">", 1)[0].strip().lower()
                    if not base_name:
                        continue
                    mod_name = pkg_alias_map.get(base_name, base_name.replace("-", "_"))
                    if mod_name not in check_mods:
                        check_mods.append(mod_name)
                verify_code = (
                    "import importlib, json, sys\n"
                    "mods = json.loads(sys.argv[1])\n"
                    "info = []\n"
                    "for m in mods:\n"
                    "    mod = importlib.import_module(m)\n"
                    "    if m == 'torch':\n"
                    "        cuda = False\n"
                    "        try: cuda = bool(mod.cuda.is_available())\n"
                    "        except Exception: pass\n"
                    "        info.append(f\"torch {getattr(mod, '__version__', '')} ({'CUDA' if cuda else 'CPU'})\")\n"
                    "    else:\n"
                    "        info.append(m)\n"
                    "print(', '.join(info) if info else 'python OK')\n"
                )
                v_proc = _run_cancellable_or_patched(
                    [str(venv_py), "-c", verify_code, json.dumps(check_mods)],
                    timeout_sec=90.0,
                )
                if v_proc.returncode != 0:
                    err_txt = (v_proc.stderr or v_proc.stdout or "Package import test failed")[:350]
                    raise RuntimeError(f"Runtime verification failed: {err_txt}")
                verified_note = (v_proc.stdout or "").strip() or "python OK"

                with self._lock:
                    self._state = "ready"
                    self._message = f"Verified & ready ({verified_note}) at {venv_py}"
            except Exception as exc:
                with self._lock:
                    self._state = "error"
                    self._message = str(exc)

        t = threading.Thread(target=_worker, daemon=True)
        with self._lock:
            self._worker = t
        t.start()
        return self.snapshot()
