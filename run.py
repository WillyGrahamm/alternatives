"""Entry point for Alternatives desktop app / local web UI."""

from __future__ import annotations

import argparse
import atexit
import ctypes
import ctypes.wintypes
import io
import json
import logging
import os
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

from app.config import AppPaths, ConfigManager, get_bundle_root

_SINGLE_INSTANCE_MUTEX = "AlternativesSingleInstanceMutex"
_ERROR_ALREADY_EXISTS = 183


def _ensure_safe_stdio(paths: AppPaths) -> None:
    """Prevent crashes in PyInstaller console=False builds where sys.stdout/stderr are None."""
    log_file = paths.logs_dir / "app.log"
    if sys.stdout is None:
        try:
            sys.stdout = log_file.open("a", encoding="utf-8", errors="replace")
        except OSError:
            sys.stdout = io.StringIO()
    if sys.stderr is None:
        try:
            sys.stderr = log_file.open("a", encoding="utf-8", errors="replace")
        except OSError:
            sys.stderr = io.StringIO()


def _pick_available_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    return 8420


def _write_instance_state(paths: AppPaths, payload: dict[str, Any]) -> None:
    try:
        paths.instance_path.parent.mkdir(parents=True, exist_ok=True)
        paths.instance_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass


def _read_instance_state(paths: AppPaths) -> dict[str, Any] | None:
    try:
        if not paths.instance_path.is_file():
            return None
        raw = json.loads(paths.instance_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _clear_instance_state(paths: AppPaths, pid: int) -> None:
    try:
        cur = _read_instance_state(paths)
        if cur is not None and int(cur.get("pid") or 0) not in (0, int(pid)):
            return
        if paths.instance_path.exists():
            paths.instance_path.unlink()
    except OSError:
        pass


def _focus_hwnd_win32(hwnd: int) -> bool:
    if os.name != "nt" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        if not user32.IsWindow(int(hwnd)):
            return False
        if user32.IsIconic(int(hwnd)):
            user32.ShowWindow(int(hwnd), 9)  # SW_RESTORE
        else:
            user32.ShowWindow(int(hwnd), 5)  # SW_SHOW
        fg = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
        attached = False
        if fg_tid and fg_tid != cur_tid:
            try:
                attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
            except Exception:
                attached = False
        try:
            user32.BringWindowToTop(int(hwnd))
            user32.SetForegroundWindow(int(hwnd))
        finally:
            if attached:
                try:
                    user32.AttachThreadInput(fg_tid, cur_tid, False)
                except Exception:
                    pass
        return True
    except Exception:
        return False


def _focus_process_window_win32(pid: int) -> bool:
    if os.name != "nt" or pid <= 0:
        return False
    matched: list[int] = []
    enum_proc_t = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

    def _cb(hwnd: int, _lparam: int) -> bool:
        proc_id = ctypes.wintypes.DWORD(0)
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(proc_id))
        if int(proc_id.value) == int(pid) and ctypes.windll.user32.IsWindowVisible(hwnd):
            matched.append(int(hwnd))
            return False
        return True

    try:
        ctypes.windll.user32.EnumWindows(enum_proc_t(_cb), 0)
    except Exception:
        return False
    if not matched:
        return False
    return _focus_hwnd_win32(matched[0])


def _activate_existing_instance(
    paths: AppPaths,
    *,
    fallback_browser: bool = False,
    retries: int = 25,
    delay_s: float = 0.1,
) -> bool:
    """Silently direct focus to the running instance without showing notifications."""
    deadline = time.monotonic() + max(0.2, retries * delay_s)
    while True:
        info = _read_instance_state(paths)
        if info:
            url = str(info.get("url") or "").strip().rstrip("/")
            pid = int(info.get("pid") or 0)
            hwnd = int(info.get("hwnd") or 0)
            mode = str(info.get("mode") or "desktop").strip().lower()

            if os.name == "nt":
                try:
                    ctypes.windll.user32.AllowSetForegroundWindow(pid if pid > 0 else -1)
                except Exception:
                    pass

            if url:
                try:
                    req = urllib.request.Request(
                        f"{url}/api/window/focus",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=1.0) as resp:
                        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
                        if isinstance(raw, dict) and raw.get("focused"):
                            return True
                        if mode == "browser" or fallback_browser:
                            webbrowser.open(url)
                            return True
                except (OSError, urllib.error.URLError, ValueError, json.JSONDecodeError):
                    pass

            if hwnd and _focus_hwnd_win32(hwnd):
                return True
            if pid > 0 and _focus_process_window_win32(pid):
                return True

        if time.monotonic() >= deadline:
            break
        time.sleep(max(0.02, delay_s))

    if os.name == "nt":
        try:
            existing_hwnd = int(ctypes.windll.user32.FindWindowW(None, "alternatives") or 0)
            if existing_hwnd and _focus_hwnd_win32(existing_hwnd):
                return True
        except Exception:
            pass
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Alternatives — Local Model Studio & Project Agent")
    parser.add_argument("--browser", action="store_true", help="Open in default web browser instead of desktop window")
    parser.add_argument("--headless", action="store_true", help="Run HTTP server only without opening UI")
    parser.add_argument("--port", type=int, default=0, help="Port override")
    args = parser.parse_args()

    paths = AppPaths()
    _ensure_safe_stdio(paths)

    mutex_handle = None
    if os.name == "nt" and not args.headless:
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Alternatives.Desktop")
        except Exception:
            pass
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            ctypes.set_last_error(0)
            mutex_handle = kernel32.CreateMutexW(None, False, _SINGLE_INSTANCE_MUTEX)
            last_err = ctypes.get_last_error()
            if last_err == _ERROR_ALREADY_EXISTS:
                if mutex_handle:
                    try:
                        kernel32.CloseHandle(mutex_handle)
                    except Exception:
                        pass
                _activate_existing_instance(paths, fallback_browser=bool(args.browser))
                return
        except Exception:
            mutex_handle = None

    logging.basicConfig(
        filename=str(paths.logs_dir / "app.log"),
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    import uvicorn

    from app.server import create_app
    from app.window_control import DesktopWindowController

    cfg = ConfigManager(paths).get()
    port = args.port or _pick_available_port(int(cfg.get("port", 8420)))
    url = f"http://127.0.0.1:{port}"
    launch_mode = "headless" if args.headless else ("browser" if args.browser else "desktop")

    fastapi_app = create_app(paths.root)
    server = uvicorn.Server(
        uvicorn.Config(
            fastapi_app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            log_config=None,
        )
    )

    atexit.register(fastapi_app.state.ctx.shutdown)

    def _on_signal(_signum: int, _frame: object) -> None:
        fastapi_app.state.ctx.shutdown()
        server.should_exit = True

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except Exception:
                pass

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    for _ in range(40):
        if server.started:
            break
        time.sleep(0.1)

    instance_payload: dict[str, Any] = {
        "pid": os.getpid(),
        "port": port,
        "url": url,
        "mode": launch_mode,
        "hwnd": 0,
    }
    if not args.headless:
        _write_instance_state(paths, instance_payload)

    win_ctrl: DesktopWindowController | None = None
    try:
        if args.headless:
            print(f"Alternatives server running at {url}")
            while server_thread.is_alive():
                time.sleep(0.5)
        elif args.browser:
            webbrowser.open(url)
            print(f"Alternatives opened in browser at {url}")
            while server_thread.is_alive():
                time.sleep(0.5)
        else:
            try:
                import webview

                icon_path = get_bundle_root() / "ui" / "alternatives.ico"
                window = webview.create_window(
                    "alternatives",
                    url,
                    width=1280,
                    height=840,
                    min_size=(960, 640),
                    frameless=True,
                    easy_drag=False,
                )
                fastapi_app.state.webview_window = window
                win_ctrl = DesktopWindowController(
                    window,
                    frameless=True,
                    min_width=960,
                    min_height=640,
                    icon_path=icon_path if icon_path.exists() else None,
                )
                fastapi_app.state.window_controller = win_ctrl
                fastapi_app.state.ctx.window_controller = win_ctrl

                def _on_shown() -> None:
                    assert win_ctrl is not None
                    win_ctrl.ensure_dwm_animations()
                    hwnd = win_ctrl.get_hwnd()
                    if hwnd:
                        instance_payload["hwnd"] = hwnd
                        _write_instance_state(paths, instance_payload)

                def _on_closing() -> None:
                    if win_ctrl is not None:
                        win_ctrl.dispose_tray()
                    fastapi_app.state.ctx.agent.shutdown_all_runs()

                try:
                    window.events.shown += _on_shown
                except Exception:
                    pass
                try:
                    window.events.closing += _on_closing
                except Exception:
                    pass
                webview.start(debug=False, icon=str(icon_path) if icon_path.exists() else None)
                del window
            except Exception as exc:
                logging.warning("Desktop webview unavailable (%s); falling back to browser at %s", exc, url)
                instance_payload["mode"] = "browser"
                _write_instance_state(paths, instance_payload)
                webbrowser.open(url)
                while server_thread.is_alive():
                    time.sleep(0.5)
    finally:
        if win_ctrl is not None:
            win_ctrl.dispose_tray()
        if not args.headless:
            _clear_instance_state(paths, os.getpid())
        fastapi_app.state.ctx.shutdown()
        server.should_exit = True
        server_thread.join(timeout=3)
        if mutex_handle:
            try:
                ctypes.windll.kernel32.CloseHandle(mutex_handle)
            except Exception:
                pass


if __name__ == "__main__":
    main()
