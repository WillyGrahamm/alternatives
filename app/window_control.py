"""Window management helpers for the frameless PyWebView desktop window."""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from .config import get_bundle_root

_TOAST_AUMID = "Alternatives.Desktop"


class _FLASHWINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.wintypes.UINT),
        ("hwnd", ctypes.wintypes.HWND),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("uCount", ctypes.wintypes.UINT),
        ("dwTimeout", ctypes.wintypes.DWORD),
    ]


def _xml_escape(text: str) -> str:
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def query_windows_notification_state() -> int:
    """Return Windows SHQueryUserNotificationState value (5=accepts, 6=quiet time)."""
    if os.name != "nt":
        return 0
    try:
        st = ctypes.c_int(0)
        rc = ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(st))
        return int(st.value) if rc == 0 else 0
    except Exception:
        return 0


class DesktopWindowController:
    """Bridges custom HTML titlebar controls, focus redirect, and native Windows notifications."""

    def __init__(
        self,
        window: Any = None,
        *,
        frameless: bool = True,
        min_width: int = 960,
        min_height: int = 640,
        icon_path: Path | None = None,
    ) -> None:
        self.window = window
        self.frameless = frameless
        self.min_width = int(min_width)
        self.min_height = int(min_height)
        self.icon_path = icon_path or (get_bundle_root() / "ui" / "alternatives.ico")
        self._dwm_patched = False
        self._tray_icon: Any = None
        self._tray_icon_res: Any = None
        self._hwnd_cached: int = 0
        self._active_toasts: list[Any] = []

    def get_hwnd(self) -> int:
        if self._hwnd_cached:
            return self._hwnd_cached
        win = self.window
        if win is None:
            return 0

        def _read_hwnd(native: Any) -> int:
            return int(native.Handle.ToInt32())

        try:
            hwnd = int(self._run_on_ui(_read_hwnd) or 0)
            if hwnd:
                self._hwnd_cached = hwnd
            return hwnd
        except Exception:
            return 0

    def is_foreground(self) -> bool:
        if os.name != "nt" or self.window is None:
            return False

        def _check(native: Any) -> bool:
            import System.Windows.Forms as WinForms  # type: ignore

            hwnd = int(native.Handle.ToInt32())
            self._hwnd_cached = hwnd
            if native.WindowState == WinForms.FormWindowState.Minimized:
                return False
            if bool(ctypes.windll.user32.IsIconic(hwnd)):
                return False
            return int(ctypes.windll.user32.GetForegroundWindow()) == hwnd

        try:
            return bool(self._run_on_ui(_check))
        except Exception:
            return False

    def bring_to_front(self) -> dict[str, Any]:
        win = self.window
        if win is None:
            return {"ok": False, "focused": False}
        if os.name != "nt":
            try:
                win.restore()
            except Exception:
                pass
            return {"ok": True, "focused": True}

        def _focus(native: Any) -> bool:
            import System.Windows.Forms as WinForms  # type: ignore

            if not self._dwm_patched and self.frameless:
                self._apply_dwm_frameless_styles(native)
                self._dwm_patched = True
            hwnd = int(native.Handle.ToInt32())
            self._hwnd_cached = hwnd
            user32 = ctypes.windll.user32
            if native.WindowState == WinForms.FormWindowState.Minimized or user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            else:
                user32.ShowWindow(hwnd, 5)  # SW_SHOW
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
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
            finally:
                if attached:
                    try:
                        user32.AttachThreadInput(fg_tid, cur_tid, False)
                    except Exception:
                        pass
            try:
                native.Activate()
            except Exception:
                pass
            return True

        try:
            ok = bool(self._run_on_ui(_focus))
            return {"ok": ok, "focused": ok}
        except Exception:
            return {"ok": False, "focused": False}

    def _ensure_tray_icon(self) -> Any:
        if self._tray_icon is not None:
            return self._tray_icon
        import System.Windows.Forms as WinForms  # type: ignore

        tray = WinForms.NotifyIcon()
        tray.Text = "alternatives"
        if self.icon_path and Path(self.icon_path).is_file():
            try:
                import System.Drawing as SD  # type: ignore

                self._tray_icon_res = SD.Icon(str(self.icon_path))
                tray.Icon = self._tray_icon_res
            except Exception:
                try:
                    import System.Drawing as SD  # type: ignore

                    tray.Icon = SD.SystemIcons.Application
                except Exception:
                    pass
        else:
            try:
                import System.Drawing as SD  # type: ignore

                tray.Icon = SD.SystemIcons.Application
            except Exception:
                pass

        def _on_activate(_sender: Any, _args: Any) -> None:
            threading.Thread(target=self.bring_to_front, daemon=True).start()

        try:
            tray.BalloonTipClicked += _on_activate
            tray.DoubleClick += _on_activate
        except Exception:
            pass
        tray.Visible = True
        self._tray_icon = tray
        return tray

    def _ensure_toast_aumid(self) -> Path | None:
        """Register per-user HKCU AppUserModelId & PNG icon so WinRT toasts work even in portable mode."""
        if os.name != "nt":
            return None
        png_path: Path | None = None
        try:
            cache_dir = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "Alternatives"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cand_png = cache_dir / "toast_icon.png"
            if self.icon_path and Path(self.icon_path).is_file():
                need_gen = (
                    not cand_png.is_file()
                    or cand_png.stat().st_size == 0
                    or Path(self.icon_path).stat().st_mtime > cand_png.stat().st_mtime
                )
                if need_gen:
                    from PIL import Image

                    with Image.open(self.icon_path) as img:
                        img.convert("RGBA").save(cand_png, "PNG")
                png_path = cand_png
            elif cand_png.is_file():
                png_path = cand_png
        except Exception:
            png_path = None

        try:
            import winreg

            with winreg.CreateKey(
                winreg.HKEY_CURRENT_USER,
                rf"Software\Classes\AppUserModelId\{_TOAST_AUMID}",
            ) as k:
                winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, "alternatives")
                if png_path is not None and png_path.is_file():
                    winreg.SetValueEx(k, "IconUri", 0, winreg.REG_SZ, str(png_path))
                elif self.icon_path and Path(self.icon_path).is_file():
                    winreg.SetValueEx(k, "IconUri", 0, winreg.REG_SZ, str(self.icon_path))
                winreg.SetValueEx(k, "IconBackgroundColor", 0, winreg.REG_SZ, "FF18181B")
                winreg.SetValueEx(k, "ShowInSettings", 0, winreg.REG_DWORD, 1)

            with winreg.CreateKey(
                winreg.HKEY_CURRENT_USER,
                rf"Software\Microsoft\Windows\CurrentVersion\Notifications\Settings\{_TOAST_AUMID}",
            ) as ks:
                try:
                    winreg.QueryValueEx(ks, "Enabled")
                except FileNotFoundError:
                    winreg.SetValueEx(ks, "Enabled", 0, winreg.REG_DWORD, 1)
                winreg.SetValueEx(ks, "ShowInActionCenter", 0, winreg.REG_DWORD, 1)
        except Exception:
            pass
        return png_path

    @staticmethod
    def _build_toast_xml(title: str, message: str, icon_path: Path | None = None) -> str:
        safe_title = _xml_escape(title)
        safe_msg = _xml_escape(message)
        logo_tag = ""
        if icon_path is not None and icon_path.is_file():
            try:
                logo_uri = _xml_escape(icon_path.resolve().as_uri())
                logo_tag = f'<image placement="appLogoOverride" hint-crop="circle" src="{logo_uri}"/>'
            except Exception:
                logo_tag = ""
        return (
            '<toast><visual><binding template="ToastGeneric">'
            f"<text>{safe_title}</text>"
            f"<text>{safe_msg}</text>"
            f"{logo_tag}"
            "</binding></visual>"
            '<audio src="ms-winsoundevent:Notification.Default"/>'
            "</toast>"
        )

    @staticmethod
    def is_windows_banner_likely_active() -> bool:
        """Check if OS-wide Windows push toast banners are enabled (often off on AtlasOS/custom Windows)."""
        if os.name != "nt":
            return False
        if query_windows_notification_state() != 5:
            return False
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\PushNotifications",
            ) as k:
                toast_en, _ = winreg.QueryValueEx(k, "ToastEnabled")
                if int(toast_en) != 1:
                    return False
        except OSError:
            return False
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Notifications\Settings",
            ) as ks:
                try:
                    g_en, _ = winreg.QueryValueEx(ks, "NOC_GLOBAL_SETTING_TOASTS_ENABLED")
                    if int(g_en) == 0:
                        return False
                except OSError:
                    pass
        except OSError:
            pass
        return True

    def flash_window(self, count: int = 3) -> None:
        if os.name != "nt" or self.window is None:
            return
        try:
            hwnd = self.get_hwnd()
            if not hwnd or self.is_foreground():
                return
            info = _FLASHWINFO(
                ctypes.sizeof(_FLASHWINFO),
                hwnd,
                0x00000002 | 0x0000000C,  # FLASHW_TRAY | FLASHW_TIMERNOFG
                max(1, int(count)),
                0,
            )
            ctypes.windll.user32.FlashWindowEx(ctypes.byref(info))
        except Exception:
            pass

    def _show_floating_toast(
        self,
        clean_title: str,
        clean_msg: str,
        *,
        level: str = "info",
        duration_ms: int = 4600,
    ) -> bool:
        if os.name != "nt" or self.window is None:
            return False

        def _popup(native: Any) -> bool:
            import System.Drawing as SD  # type: ignore
            import System.Windows.Forms as WF  # type: ignore

            for prev in list(self._active_toasts):
                try:
                    prev.Close()
                    prev.Dispose()
                except Exception:
                    pass
            self._active_toasts.clear()

            scale = float(getattr(native, "_scale", 1.0) or 1.0)
            w = int(round(344 * scale))
            h = int(round(82 * scale))
            scr = WF.Screen.FromControl(native)
            wa = scr.WorkingArea
            pos_x = int(wa.Right - w - round(16 * scale))
            pos_y = int(wa.Bottom - h - round(16 * scale))

            form = WF.Form()
            form.FormBorderStyle = getattr(WF.FormBorderStyle, "None")
            form.StartPosition = WF.FormStartPosition.Manual
            form.ShowInTaskbar = False
            form.TopMost = True
            form.BackColor = SD.Color.FromArgb(255, 255, 255)
            form.Size = SD.Size(w, h)
            form.Location = SD.Point(pos_x, pos_y)

            accent = SD.Color.FromArgb(24, 24, 27)
            if str(level).lower() == "error":
                accent = SD.Color.FromArgb(185, 28, 28)
            elif str(level).lower() == "warning":
                accent = SD.Color.FromArgb(180, 83, 9)

            bar = WF.Panel()
            bar.BackColor = accent
            bar.Location = SD.Point(0, 0)
            bar.Size = SD.Size(max(3, int(round(4 * scale))), h)
            form.Controls.Add(bar)

            def _on_paint(_sender: Any, e: Any) -> None:
                pen = SD.Pen(SD.Color.FromArgb(218, 218, 224), 1.0)
                e.Graphics.DrawRectangle(pen, 0, 0, w - 1, h - 1)
                pen.Dispose()

            form.Paint += _on_paint

            pad = int(round(12 * scale))
            text_x = pad + int(round(6 * scale))
            if self.icon_path and Path(self.icon_path).is_file():
                try:
                    pic = WF.PictureBox()
                    pic.SizeMode = WF.PictureBoxSizeMode.Zoom
                    pic.Size = SD.Size(int(round(20 * scale)), int(round(20 * scale)))
                    pic.Location = SD.Point(text_x, int(round(14 * scale)))
                    ico = SD.Icon(str(self.icon_path))
                    pic.Image = ico.ToBitmap()
                    ico.Dispose()
                    form.Controls.Add(pic)
                    text_x += int(round(28 * scale))
                except Exception:
                    pass

            lbl_title = WF.Label()
            lbl_title.Text = clean_title
            lbl_title.Font = SD.Font("Segoe UI", 9.5, SD.FontStyle.Bold)
            lbl_title.ForeColor = SD.Color.FromArgb(24, 24, 27)
            lbl_title.Location = SD.Point(text_x, int(round(12 * scale)))
            lbl_title.Size = SD.Size(w - text_x - int(round(30 * scale)), int(round(20 * scale)))
            lbl_title.AutoEllipsis = True
            form.Controls.Add(lbl_title)

            lbl_body = WF.Label()
            lbl_body.Text = clean_msg
            lbl_body.Font = SD.Font("Segoe UI", 8.75, SD.FontStyle.Regular)
            lbl_body.ForeColor = SD.Color.FromArgb(82, 82, 91)
            lbl_body.Location = SD.Point(text_x, int(round(34 * scale)))
            lbl_body.Size = SD.Size(w - text_x - int(round(14 * scale)), int(round(38 * scale)))
            lbl_body.AutoEllipsis = True
            form.Controls.Add(lbl_body)

            btn_x = WF.Label()
            btn_x.Text = "×"
            btn_x.Font = SD.Font("Segoe UI", 10.5, SD.FontStyle.Regular)
            btn_x.ForeColor = SD.Color.FromArgb(113, 113, 122)
            btn_x.TextAlign = SD.ContentAlignment.MiddleCenter
            btn_x.Location = SD.Point(w - int(round(26 * scale)), int(round(6 * scale)))
            btn_x.Size = SD.Size(int(round(20 * scale)), int(round(20 * scale)))
            form.Controls.Add(btn_x)

            timer = WF.Timer()
            timer.Interval = max(1800, int(duration_ms))

            def _close_toast(_s: Any = None, _a: Any = None) -> None:
                try:
                    timer.Stop()
                    timer.Dispose()
                except Exception:
                    pass
                try:
                    if form in self._active_toasts:
                        self._active_toasts.remove(form)
                    form.Close()
                    form.Dispose()
                except Exception:
                    pass

            def _click_focus(_s: Any, _a: Any) -> None:
                _close_toast()
                threading.Thread(target=self.bring_to_front, daemon=True).start()

            timer.Tick += _close_toast
            btn_x.Click += lambda _s, _a: _close_toast()
            for ctrl in (form, lbl_title, lbl_body):
                ctrl.Click += _click_focus

            self._active_toasts.append(form)
            hwnd_t = int(form.Handle.ToInt32())
            # SW_SHOWNA (8) + HWND_TOPMOST (-1) | SWP_NOACTIVATE (0x0010) | SWP_SHOWWINDOW (0x0040)
            ctypes.windll.user32.ShowWindow(hwnd_t, 8)
            ctypes.windll.user32.SetWindowPos(hwnd_t, -1, pos_x, pos_y, w, h, 0x0053)
            timer.Start()
            return True

        try:
            return bool(self._run_on_ui(_popup))
        except Exception:
            return False

    @staticmethod
    def _build_toast_ps_command(xml_payload: str) -> str:
        xml_b64 = base64.b64encode(xml_payload.encode("utf-8")).decode("ascii")
        ps_script = (
            "$ProgressPreference = 'SilentlyContinue'\n"
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null\n"
            "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom, ContentType = WindowsRuntime] | Out-Null\n"
            f"$xmlText = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{xml_b64}'))\n"
            "$doc = New-Object Windows.Data.Xml.Dom.XmlDocument\n"
            "$doc.LoadXml($xmlText)\n"
            f"$notifier = [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{_TOAST_AUMID}')\n"
            "$setting = [int]$notifier.Setting\n"
            "Write-Output ('Setting=' + $setting)\n"
            "if ($setting -eq 0) {\n"
            "  $toast = [Windows.UI.Notifications.ToastNotification]::new($doc)\n"
            "  $notifier.Show($toast)\n"
            "}\n"
        )
        return base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")

    def _send_winrt_toast(self, title: str, message: str, *, timeout_sec: float = 10.0) -> dict[str, Any]:
        png_path = self._ensure_toast_aumid()
        xml_payload = self._build_toast_xml(title, message, icon_path=png_path)
        enc_cmd = self._build_toast_ps_command(xml_payload)
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-EncodedCommand",
                enc_cmd,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        setting_val = -1
        for line in (proc.stdout or "").splitlines():
            if line.startswith("Setting="):
                try:
                    setting_val = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass
        if proc.returncode == 0 and setting_val == 0:
            quns = query_windows_notification_state()
            note = ""
            if quns == 6:
                note = "Windows Do Not Disturb / Quiet Hours is on (saved in Notification Center)."
            elif quns in (3, 4):
                note = "Fullscreen or presentation mode active on Windows (banner may stay in Notification Center)."
            return {"ok": True, "sent": True, "channel": "winrt_toast", "setting": 0, "quns": quns, "note": note}
        if setting_val > 0:
            return {
                "ok": False,
                "sent": False,
                "channel": "winrt_toast",
                "setting": setting_val,
                "reason": "windows_disabled",
                "note": "Notifications for Alternatives or Windows are disabled in Windows Settings -> Notifications.",
            }
        return {"ok": False, "sent": False, "channel": "winrt_toast", "reason": "winrt_failed"}

    def _send_balloon_fallback(
        self,
        clean_title: str,
        clean_msg: str,
        *,
        level: str = "info",
        timeout_ms: int = 5000,
    ) -> dict[str, Any]:
        def _show(_native: Any) -> bool:
            import System.Windows.Forms as WinForms  # type: ignore

            tray = self._ensure_tray_icon()
            lvl = str(level or "info").strip().lower()
            tip_icon = WinForms.ToolTipIcon.Info
            if lvl == "warning":
                tip_icon = WinForms.ToolTipIcon.Warning
            elif lvl == "error":
                tip_icon = WinForms.ToolTipIcon.Error
            tray.ShowBalloonTip(max(1500, int(timeout_ms)), clean_title, clean_msg, tip_icon)
            return True

        try:
            sent = bool(self._run_on_ui(_show))
            return {"ok": sent, "sent": sent, "channel": "balloon_fallback"}
        except Exception:
            return {"ok": False, "sent": False}

    def send_notification(
        self,
        title: str,
        message: str,
        *,
        level: str = "info",
        timeout_ms: int = 5000,
        wait: bool = False,
    ) -> dict[str, Any]:
        clean_title = str(title or "alternatives").strip()[:120] or "alternatives"
        clean_msg = str(message or "").strip()[:300] or "Update ready."
        if os.name != "nt" or self.window is None:
            return {"ok": False, "sent": False}

        self.flash_window(3)

        def _dispatch() -> dict[str, Any]:
            winrt_res: dict[str, Any] = {"ok": False, "sent": False}
            try:
                winrt_res = self._send_winrt_toast(clean_title, clean_msg)
            except Exception:
                pass
            if not self.is_windows_banner_likely_active() or not winrt_res.get("sent"):
                if self._show_floating_toast(clean_title, clean_msg, level=level, duration_ms=timeout_ms):
                    return {"ok": True, "sent": True, "channel": "floating_toast", "winrt_sent": bool(winrt_res.get("sent"))}
            if winrt_res.get("sent") or winrt_res.get("reason") == "windows_disabled":
                return winrt_res
            return self._send_balloon_fallback(
                clean_title[:63],
                clean_msg[:255],
                level=level,
                timeout_ms=timeout_ms,
            )

        if wait:
            return _dispatch()
        threading.Thread(target=_dispatch, daemon=True).start()
        return {"ok": True, "sent": True, "queued": True, "channel": "winrt_toast"}

    def dispose_tray(self) -> None:
        tray = self._tray_icon
        res = self._tray_icon_res
        toasts = list(self._active_toasts)
        self._tray_icon = None
        self._tray_icon_res = None
        self._active_toasts.clear()
        if tray is None and res is None and not toasts:
            return

        def _dispose(_native: Any = None) -> bool:
            for t in toasts:
                try:
                    t.Close()
                except Exception:
                    pass
                try:
                    t.Dispose()
                except Exception:
                    pass
            if tray is not None:
                try:
                    tray.Visible = False
                except Exception:
                    pass
                try:
                    tray.Dispose()
                except Exception:
                    pass
            if res is not None:
                try:
                    res.Dispose()
                except Exception:
                    pass
            return True

        try:
            if self.window is not None and getattr(self.window, "native", None) is not None:
                self._run_on_ui(_dispose)
            else:
                _dispose()
        except Exception:
            pass

    @staticmethod
    def _apply_dwm_frameless_styles(native: Any) -> None:
        """Restore WS_MINIMIZEBOX | WS_SYSMENU & DWM transitions on borderless WinForms windows."""
        try:
            hwnd = native.Handle.ToInt32()
            GWL_STYLE = -16
            WS_MINIMIZEBOX = 0x00020000
            WS_MAXIMIZEBOX = 0x00010000
            WS_SYSMENU = 0x00080000
            cur = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_STYLE)
            desired = cur | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU
            if desired != cur:
                ctypes.windll.user32.SetWindowLongW(hwnd, GWL_STYLE, desired)
            # DWMWA_TRANSITIONS_FORCEDISABLED = 3 -> 0 allows native Windows minimize/restore animation
            val = ctypes.c_int(0)
            try:
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, 3, ctypes.byref(val), ctypes.sizeof(val)
                )
            except Exception:
                pass
            # SWP_NOSIZE (0x0001) | SWP_NOMOVE (0x0002) | SWP_NOZORDER (0x0004) | SWP_NOACTIVATE (0x0010) | SWP_FRAMECHANGED (0x0020)
            ctypes.windll.user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0037)
        except Exception:
            pass

    def ensure_dwm_animations(self) -> None:
        if self._dwm_patched or self.window is None or not self.frameless:
            return
        try:
            self._run_on_ui(self._apply_dwm_frameless_styles)
            self._dwm_patched = True
        except Exception:
            pass

    def _run_on_ui(self, fn: Any) -> Any:
        win = self.window
        native = getattr(win, "native", None) if win is not None else None
        if native is None:
            return None
        if getattr(native, "InvokeRequired", False):
            from System import Action  # type: ignore

            result_box: dict[str, Any] = {}

            def _wrapper() -> None:
                result_box["value"] = fn(native)

            native.Invoke(Action(_wrapper))
            return result_box.get("value")
        return fn(native)

    @staticmethod
    def _sync_maximized_bounds(native: Any) -> None:
        try:
            import System.Windows.Forms as WinForms  # type: ignore
            from System.Drawing import Rectangle  # type: ignore

            scr = WinForms.Screen.FromControl(native)
            wa = scr.WorkingArea
            sb = scr.Bounds
            native.MaximizedBounds = Rectangle(
                int(wa.X - sb.X),
                int(wa.Y - sb.Y),
                int(wa.Width),
                int(wa.Height),
            )
        except Exception:
            pass

    def get_state(self) -> dict[str, Any]:
        win = self.window
        if win is None:
            return {"frameless": False, "maximized": False, "bounds": None}

        def _read(native: Any) -> dict[str, Any]:
            import System.Windows.Forms as WinForms  # type: ignore

            scale = float(getattr(native, "_scale", 1.0) or 1.0)
            maximized = native.WindowState == WinForms.FormWindowState.Maximized
            return {
                "frameless": self.frameless,
                "maximized": bool(maximized),
                "bounds": {
                    "x": int(round(native.Location.X / scale)),
                    "y": int(round(native.Location.Y / scale)),
                    "width": int(round(native.Width / scale)),
                    "height": int(round(native.Height / scale)),
                },
            }

        try:
            info = self._run_on_ui(_read)
            if isinstance(info, dict):
                return info
        except Exception:
            pass
        return {"frameless": self.frameless, "maximized": False, "bounds": None}

    def minimize(self) -> dict[str, Any]:
        win = self.window
        if win is None:
            return {"ok": False}

        def _smooth_min(native: Any) -> bool:
            if not self._dwm_patched and self.frameless:
                self._apply_dwm_frameless_styles(native)
                self._dwm_patched = True
            hwnd = native.Handle.ToInt32()
            # WM_SYSCOMMAND = 0x0112, SC_MINIMIZE = 0xF020 triggers native smooth DWM taskbar animation
            ctypes.windll.user32.PostMessageW(hwnd, 0x0112, 0xF020, 0)
            return True

        try:
            if self._run_on_ui(_smooth_min):
                return {"ok": True}
        except Exception:
            pass
        win.minimize()
        return {"ok": True}

    def toggle_maximize(self) -> dict[str, Any]:
        win = self.window
        if win is None:
            return {"ok": False, "maximized": False}

        def _toggle(native: Any) -> bool:
            import System.Windows.Forms as WinForms  # type: ignore

            if native.WindowState == WinForms.FormWindowState.Maximized:
                native.WindowState = WinForms.FormWindowState.Normal
                return False
            self._sync_maximized_bounds(native)
            native.WindowState = WinForms.FormWindowState.Maximized
            return True

        try:
            is_max = bool(self._run_on_ui(_toggle))
            return {"ok": True, "maximized": is_max}
        except Exception:
            return {"ok": False, "maximized": False}

    def set_bounds(self, x: int, y: int, width: int, height: int) -> dict[str, Any]:
        win = self.window
        if win is None:
            return {"ok": False}

        def _apply(native: Any) -> bool:
            import System.Windows.Forms as WinForms  # type: ignore

            if native.WindowState == WinForms.FormWindowState.Maximized:
                return False
            scale = float(getattr(native, "_scale", 1.0) or 1.0)
            w = max(self.min_width, int(width))
            h = max(self.min_height, int(height))
            phys_x = int(round(x * scale))
            phys_y = int(round(y * scale))
            phys_w = int(round(w * scale))
            phys_h = int(round(h * scale))
            hwnd = native.Handle.ToInt32()
            # SWP_NOZORDER (0x0004) | SWP_NOACTIVATE (0x0010)
            ctypes.windll.user32.SetWindowPos(hwnd, 0, phys_x, phys_y, phys_w, phys_h, 0x0014)
            return True

        try:
            ok = bool(self._run_on_ui(_apply))
            return {"ok": ok}
        except Exception:
            return {"ok": False}

    def close(self) -> dict[str, Any]:
        win = self.window
        self.dispose_tray()
        if win is None:
            return {"ok": False}
        threading.Timer(0.02, win.destroy).start()
        return {"ok": True}
