"""Local & Remote Time-Series Forecasting plugin (targeted local model folder or remote HTTP API)."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import queue
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont

from .config import AppPaths, ConfigManager
from .runtime_setup import IsolatedRuntimeInstaller, kill_proc_tree, run_cancellable_call


def _normalize_url(raw: str) -> str:
    s = (raw or "").strip().rstrip("/")
    return re.sub(r"/(forecast|v1)/?$", "", s, flags=re.IGNORECASE) if s else ""


def _remote_kwargs(url: str) -> dict[str, Any]:
    low = (url or "").lower()
    if "ngrok" in low:
        return {"headers": {"ngrok-skip-browser-warning": "1"}}
    return {}


def _find_forecast_python(runtime_dir: Path) -> str:
    cands = [
        runtime_dir / "venv" / "Scripts" / "python.exe",
        runtime_dir / ".venv" / "Scripts" / "python.exe",
        runtime_dir / "venv" / "bin" / "python",
        runtime_dir / "python_embeded" / "python.exe",
        runtime_dir / "Scripts" / "python.exe",
        runtime_dir / "python.exe",
    ]
    for c in cands:
        if c.exists() and c.is_file():
            return str(c.resolve())
    return ""


def _scan_local_forecast_models(raw_entries: list[str]) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_entries:
        s = str(raw or "").strip().strip('"')
        if not s:
            continue
        p = Path(s)
        if not p.exists() or not p.is_dir():
            continue
        res = str(p.resolve())
        if res.lower() in seen:
            continue
        cfg_file = p / "config.json"
        has_config = cfg_file.is_file()
        has_weights = any(
            (p / fname).exists() or any(p.glob(pat)) or any(p.glob(f"checkpoints/{pat}"))
            for fname, pat in (
                ("model.safetensors", "*.safetensors"),
                ("pytorch_model.bin", "*.bin"),
                ("checkpoint.pt", "*.pt"),
                ("model.ckpt", "*.ckpt"),
                ("model.pth", "*.pth"),
            )
        )
        cfg_hint = ""
        if has_config:
            try:
                cfg_obj = json.loads(cfg_file.read_text(encoding="utf-8", errors="replace"))
                if isinstance(cfg_obj, dict):
                    arches = " ".join(str(x) for x in (cfg_obj.get("architectures") or []))
                    keys_blob = " ".join(str(k) for k in cfg_obj.keys())
                    cfg_hint = (
                        f"{cfg_obj.get('model_type', '')} {arches} "
                        f"{cfg_obj.get('_name_or_path', '')} {keys_blob}"
                    ).lower()
            except Exception:
                pass
        name_low = f"{p.name.lower()} {cfg_hint}".strip()
        if "chronos" in name_low or ("t5" in name_low and "tokenizer_class" in cfg_hint):
            kind = "chronos"
        elif "timesfm" in name_low or (
            "patch_len" in cfg_hint and ("horizon_len" in cfg_hint or "context_len" in cfg_hint)
        ):
            kind = "timesfm"
        else:
            kind = "unknown"
        missing: list[str] = []
        if not has_config:
            missing.append("config.json")
        if not has_weights:
            missing.append("weights (.safetensors/.bin/.pt/.ckpt)")
        valid = bool(has_config and has_weights and kind in ("timesfm", "chronos"))
        if valid:
            detail = f"Detected {kind} (config.json + weights)"
        elif missing:
            detail = f"Missing {', '.join(missing)}"
        else:
            detail = "Unrecognized model config (requires TimesFM or Chronos weights)"
        seen.add(res.lower())
        models.append(
            {
                "name": p.name,
                "path": res,
                "kind": kind,
                "valid": valid,
                "has_config": has_config,
                "has_weights": has_weights,
                "missing": missing,
                "detail": detail,
            }
        )
    return models


def _parse_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        v = float(raw)
        return v if math.isfinite(v) else None
    s = str(raw).strip()
    if not s:
        return None
    s = s.replace("$", "").replace("€", "").replace("%", "").strip()
    # Handle 1,234.56 cleanly
    if re.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$", s):
        s = s.replace(",", "")
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def parse_series_from_file(
    file_path: Path,
    *,
    target_column: str | None = None,
) -> tuple[list[float], str]:
    target = Path(file_path)
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    ext = target.suffix.lower()
    if ext == ".json":
        obj = json.loads(target.read_text(encoding="utf-8", errors="replace"))
        if isinstance(obj, dict):
            for k in ("values", "series", "data", "y", "target"):
                if isinstance(obj.get(k), list):
                    obj = obj[k]
                    break
        if isinstance(obj, list):
            if obj and all(isinstance(x, dict) for x in obj):
                keys = list(obj[0].keys())
                chosen_col = ""
                if target_column:
                    chosen_col = next((k for k in keys if str(k).lower() == target_column.strip().lower()), "")
                if not chosen_col:
                    for k in keys:
                        kl = str(k).lower()
                        if kl in ("date", "time", "timestamp", "ds", "id", "index"):
                            continue
                        vals = [_parse_float(r.get(k)) for r in obj]
                        if sum(v is not None for v in vals) >= max(2, len(obj) // 2):
                            chosen_col = k
                            break
                if not chosen_col and keys:
                    chosen_col = keys[-1]
                out = [v for v in (_parse_float(r.get(chosen_col)) for r in obj) if v is not None]
                if not out:
                    raise ValueError(f"No numeric series values found in column '{chosen_col}'.")
                return out, f"{target.name} ({chosen_col})"
            out = [v for v in (_parse_float(x) for x in obj) if v is not None]
            if not out:
                raise ValueError(f"No numeric values found in {target.name}.")
            return out, target.name

    raw_txt = target.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in raw_txt.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"File '{target.name}' is empty.")

    sample = "\n".join(lines[:10])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        rows = list(csv.reader(lines, dialect))
    except csv.Error:
        rows = list(csv.reader(lines))

    if not rows:
        raise ValueError(f"No rows parsed in {target.name}.")

    header = rows[0]
    has_header = any(_parse_float(c) is None and str(c).strip() for c in header)
    data_rows = rows[1:] if has_header else rows
    col_names = [str(c).strip() or f"col_{i}" for i, c in enumerate(header)] if has_header else [
        f"col_{i}" for i in range(len(rows[0]))
    ]

    chosen_idx = -1
    if target_column:
        want = target_column.strip().lower()
        for idx, cname in enumerate(col_names):
            if cname.lower() == want:
                chosen_idx = idx
                break
        if chosen_idx < 0:
            raise ValueError(f"Column '{target_column}' not found in {target.name} (columns: {', '.join(col_names)}).")
    else:
        best_score = -1
        for idx, cname in enumerate(col_names):
            col_vals = [_parse_float(r[idx]) for r in data_rows if idx < len(r)]
            valid_count = sum(v is not None for v in col_vals)
            if valid_count < 2:
                continue
            low = cname.lower()
            penalty = 100 if low in ("id", "index", "idx", "row", "year") else 0
            score = valid_count - penalty + idx
            if score > best_score:
                best_score = score
                chosen_idx = idx

    if chosen_idx < 0:
        raise ValueError(f"No numeric columns found in {target.name}.")

    out = [
        v
        for v in (_parse_float(r[chosen_idx]) for r in data_rows if chosen_idx < len(r))
        if v is not None
    ]
    if len(out) < 2:
        raise ValueError(f"Need at least 2 numeric values in '{col_names[chosen_idx]}' to forecast.")
    return out, f"{target.name} ({col_names[chosen_idx]})"


def parse_forecast_prompt(raw_text: str, default_horizon: int = 16) -> tuple[list[float], int, str]:
    """Extract optional horizon=N, col=Name, and numeric time-series list from free text."""
    txt = str(raw_text or "")
    horizon = max(1, min(256, int(default_horizon or 16)))
    h_match = re.search(r"\b(?:horizon|steps?|h)\s*[=:]\s*(\d{1,3})\b", txt, re.IGNORECASE)
    if h_match:
        horizon = max(1, min(256, int(h_match.group(1))))
        txt = txt[: h_match.start()] + " " + txt[h_match.end() :]

    col_hint = ""
    c_match = re.search(r"\b(?:col|column|target)\s*[=:]\s*([A-Za-z0-9_.-]+)", txt, re.IGNORECASE)
    if c_match:
        col_hint = c_match.group(1)
        txt = txt[: c_match.start()] + " " + txt[c_match.end() :]

    nums = [
        float(tok)
        for tok in re.findall(r"(?<![A-Za-z0-9_.-])-?\d+(?:\.\d+)?(?![A-Za-z0-9_.-])", txt)
    ]
    return nums, horizon, col_hint


def render_forecast_chart_png(
    history: list[float],
    point: list[float],
    q10: list[float] | None = None,
    q90: list[float] | None = None,
    *,
    title: str = "Time-Series Forecast",
) -> bytes:
    """Render a clean minimalist PNG chart with historical values, point forecast, and quantile band."""
    width, height = 920, 420
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    hist_tail = [float(x) for x in history[-160:]]
    pts = [float(x) for x in point]
    lows = [float(x) for x in (q10 if q10 and len(q10) == len(pts) else pts)]
    highs = [float(x) for x in (q90 if q90 and len(q90) == len(pts) else pts)]

    all_vals = hist_tail + pts + lows + highs
    vmin = min(all_vals)
    vmax = max(all_vals)
    if math.isclose(vmin, vmax):
        vmin -= 1.0
        vmax += 1.0
    pad = (vmax - vmin) * 0.12
    ymin, ymax = vmin - pad, vmax + pad

    ml, mr, mt, mb = 74, 28, 44, 48
    pw = width - ml - mr
    ph = height - mt - mb
    total_pts = max(2, len(hist_tail) + len(pts))

    def _xy(idx: int, val: float) -> tuple[float, float]:
        x = ml + (idx / max(1, total_pts - 1)) * pw
        y = mt + (1.0 - (val - ymin) / max(1e-9, ymax - ymin)) * ph
        return (x, y)

    # Title & subtle border
    draw.text((ml, 14), title[:80], fill=(17, 24, 39), font=font)
    draw.rectangle([ml, mt, ml + pw, mt + ph], outline=(229, 231, 235), width=1)

    # Horizontal gridlines + Y labels
    for i in range(5):
        frac = i / 4.0
        gy = mt + frac * ph
        gval = ymax - frac * (ymax - ymin)
        draw.line([(ml, gy), (ml + pw, gy)], fill=(243, 244, 246), width=1)
        lbl = f"{gval:.2f}" if abs(gval) < 1000 else f"{gval:,.0f}"
        draw.text((8, max(mt, gy - 6)), lbl[:10], fill=(107, 114, 128), font=font)

    split_idx = max(0, len(hist_tail) - 1)
    split_x = _xy(split_idx, hist_tail[-1] if hist_tail else pts[0])[0]
    for dy in range(mt, mt + ph, 10):
        draw.line([(split_x, dy), (split_x, min(mt + ph, dy + 5))], fill=(209, 213, 219), width=1)

    # P10-P90 uncertainty band polygon
    if hist_tail and pts:
        anchor_x, anchor_y = _xy(split_idx, hist_tail[-1])
        upper_poly = [(anchor_x, anchor_y)] + [_xy(len(hist_tail) + i, highs[i]) for i in range(len(pts))]
        lower_poly = [_xy(len(hist_tail) + i, lows[i]) for i in range(len(pts) - 1, -1, -1)]
        draw.polygon(upper_poly + lower_poly, fill=(219, 234, 254))

    # Historical curve (charcoal)
    if len(hist_tail) >= 2:
        h_coords = [_xy(i, hist_tail[i]) for i in range(len(hist_tail))]
        draw.line(h_coords, fill=(17, 24, 39), width=2)

    # Forecast curve (blue) connected seamlessly from last observed point
    if pts:
        f_coords = ([_xy(split_idx, hist_tail[-1])] if hist_tail else []) + [
            _xy(len(hist_tail) + i, pts[i]) for i in range(len(pts))
        ]
        draw.line(f_coords, fill=(37, 99, 235), width=3)

    # Footer / Legend
    leg_y = height - 26
    draw.line([(ml, leg_y + 5), (ml + 18, leg_y + 5)], fill=(17, 24, 39), width=2)
    draw.text((ml + 24, leg_y), f"History ({len(history)} pts)", fill=(55, 65, 81), font=font)
    fx = ml + 170
    draw.line([(fx, leg_y + 5), (fx + 18, leg_y + 5)], fill=(37, 99, 235), width=3)
    draw.text((fx + 24, leg_y), f"Forecast (+{len(pts)})", fill=(37, 99, 235), font=font)
    bx = fx + 165
    draw.rectangle([bx, leg_y, bx + 14, leg_y + 10], fill=(219, 234, 254), outline=(147, 197, 253))
    draw.text((bx + 20, leg_y), "P10 - P90 Band", fill=(107, 114, 128), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def format_forecast_markdown(res: dict[str, Any]) -> str:
    pts: list[float] = list(res.get("point_forecast") or [])
    q10: list[float] = list(res.get("q10") or pts)
    q90: list[float] = list(res.get("q90") or pts)
    src = res.get("source_label") or "input series"
    hist_len = int(res.get("history_count") or 0)
    last_val = res.get("last_observed")
    lines = [
        f"**Time-Series Forecast (`{res.get('backend', '')}` · `{src}`)**",
        f"- **History:** `{hist_len}` points (last `{last_val}`) · **Horizon:** `{len(pts)}` steps",
    ]
    if res.get("fallback_reason"):
        lines.append(f"- **Fallback note:** {res['fallback_reason']}")
    lines.append("")
    lines.append("| Step | Forecast | Low (P10) | High (P90) |")
    lines.append("| --- | --- | --- | --- |")
    max_rows = min(len(pts), 16)
    for i in range(max_rows):
        lines.append(f"| +{i + 1} | `{pts[i]}` | `{q10[i]}` | `{q90[i]}` |")
    if len(pts) > max_rows:
        lines.append(f"| ... | ... | ... | `{len(pts) - max_rows}` more steps in chart |")
    return "\n".join(lines)


class TimeSeriesForecastManager:
    """Manages user-targeted local forecasting model folders and remote HTTP endpoints."""

    def __init__(self, paths: AppPaths, config: ConfigManager) -> None:
        self.paths = paths
        self.config = config
        self.installer = IsolatedRuntimeInstaller("Forecast Runtime")
        self._worker_lock = threading.Lock()
        self._worker_proc: subprocess.Popen[str] | None = None
        self._worker_log_fh: Any = None
        self._worker_key: tuple[str, str, str] | None = None
        self._jobs_lock = threading.Lock()
        self._active_jobs = 0
        self._probe_cache: dict[str, tuple[float, bool]] = {}

    def _active_runtime_dir(self, cfg: dict[str, Any]) -> Path:
        custom = str(cfg.get("ts_runtime_dir") or "").strip().strip('"')
        return Path(custom) if custom else self.paths.forecast_dir

    def _probe_http(self, base_url: str) -> bool:
        url = _normalize_url(base_url)
        if not url:
            return False
        now = time.time()
        cached = self._probe_cache.get(url)
        if cached and (now - cached[0]) < 8.0:
            return cached[1]
        ok = False
        rkw = _remote_kwargs(url)
        timeout = httpx.Timeout(2.5, connect=1.0) if rkw else httpx.Timeout(0.9, connect=0.35)
        for suffix in ("/health", "/v1/models"):
            try:
                r = httpx.get(f"{url}{suffix}", timeout=timeout, **rkw)
                if r.status_code < 400:
                    ok = True
                    break
            except Exception:
                continue
        self._probe_cache[url] = (now, ok)
        return ok

    def unload_worker(self) -> None:
        with self._worker_lock:
            self._close_worker_unlocked()

    def kill_active_worker(self) -> None:
        proc = self._worker_proc
        self._worker_proc = None
        if proc is not None:
            kill_proc_tree(proc, wait_timeout=0.35)

    def _close_worker_unlocked(self) -> None:
        proc = self._worker_proc
        log_fh = self._worker_log_fh
        self._worker_proc = None
        self._worker_log_fh = None
        self._worker_key = None
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if log_fh is not None:
            try:
                log_fh.close()
            except OSError:
                pass

    def _read_worker_tail(self, max_lines: int = 8) -> str:
        lp = self.paths.logs_dir / "forecast_worker.log"
        if not lp.exists():
            return ""
        try:
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            return " | ".join(lines[-max_lines:])[-350:]
        except OSError:
            return ""

    def _readline_with_cancel(
        self,
        proc: subprocess.Popen[str],
        *,
        timeout_sec: float = 240.0,
        cancel_check: Any = None,
    ) -> str:
        if not proc.stdout:
            return ""
        line_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def _reader() -> None:
            try:
                ln = proc.stdout.readline()  # type: ignore[union-attr]
                line_q.put(("line", ln))
            except Exception as exc:
                line_q.put(("err", exc))

        threading.Thread(target=_reader, daemon=True).start()
        deadline = time.time() + timeout_sec
        while True:
            if cancel_check and cancel_check():
                self._close_worker_unlocked()
                raise InterruptedError("Forecast stopped by user.")
            remaining = deadline - time.time()
            if remaining <= 0:
                self._close_worker_unlocked()
                tail = self._read_worker_tail()
                raise TimeoutError(f"Forecast worker timed out after {int(timeout_sec)}s." + (f" Log: {tail}" if tail else ""))
            try:
                kind, payload = line_q.get(timeout=min(0.2, remaining))
                if kind == "err":
                    raise payload
                return str(payload or "")
            except queue.Empty:
                continue

    def setup_runtime(self, packages: list[str] | None = None) -> dict[str, Any]:
        cfg = self.config.get()
        pkgs = [str(p).strip() for p in (packages or []) if str(p).strip()]
        if not pkgs:
            st = self.status()
            detected_kind = ""
            for m in st.get("local_models") or []:
                if m.get("path", "").lower() == str(st.get("model_id") or "").lower():
                    detected_kind = str(m.get("kind") or "")
                    break
            if not detected_kind and st.get("local_models"):
                detected_kind = str(st["local_models"][0].get("kind") or "")
            if detected_kind == "chronos":
                pkgs = ["torch", "chronos-forecasting"]
            elif detected_kind == "timesfm":
                pkgs = ["torch", "timesfm"]
            else:
                raise ValueError("Target a valid local model folder first or specify packages explicitly.")
        return self.installer.start_install(self._active_runtime_dir(cfg), packages=pkgs)

    def status(self) -> dict[str, Any]:
        cfg = self.config.get()
        enabled = bool(cfg.get("ts_enabled", False))
        raw_backend = str(cfg.get("ts_backend") or "auto").strip().lower()
        if raw_backend in ("timesfm", "chronos"):
            backend = "local"
        elif raw_backend in ("auto", "local", "http"):
            backend = raw_backend
        else:
            backend = "auto"

        model_id = str(cfg.get("ts_model_id") or "").strip()
        ts_url = _normalize_url(str(cfg.get("ts_url") or ""))
        runtime_dir = self._active_runtime_dir(cfg)
        self.paths.forecast_dir.mkdir(parents=True, exist_ok=True)

        local_models = _scan_local_forecast_models(list(cfg.get("ts_models") or []))
        valid_local_models = [m for m in local_models if m.get("valid")]
        py_exe = _find_forecast_python(runtime_dir)

        has_torch = False
        has_timesfm = False
        has_chronos = False
        if py_exe:
            py_p = Path(py_exe)
            sp_cands = [py_p.parent.parent / "Lib" / "site-packages", py_p.parent / "Lib" / "site-packages"]
            existing_sp = [d for d in sp_cands if d.exists() and d.is_dir()]
            if existing_sp:
                has_torch = any((d / "torch").exists() for d in existing_sp)
                has_timesfm = any((d / "timesfm").exists() for d in existing_sp)
                has_chronos = any((d / "chronos").exists() for d in existing_sp)
            else:
                has_torch = True
                has_timesfm = True

        timesfm_ready = bool(py_exe and has_torch and has_timesfm)
        chronos_ready = bool(py_exe and has_torch and has_chronos)
        http_running = self._probe_http(ts_url) if (enabled and ts_url and backend in ("auto", "http")) else False

        selected_local = next(
            (m for m in local_models if m["path"].lower() == model_id.lower()),
            local_models[0] if local_models else None,
        )
        selected_valid = (
            selected_local
            if (selected_local and selected_local.get("valid"))
            else (valid_local_models[0] if not model_id and valid_local_models else None)
        )
        detected_kind = str(selected_valid.get("kind") or "") if selected_valid else ""
        if detected_kind == "chronos":
            local_runtime_ready = chronos_ready
        elif detected_kind == "timesfm":
            local_runtime_ready = timesfm_ready
        else:
            local_runtime_ready = False

        if backend == "http":
            active_backend = "http"
            ready = http_running
        elif backend == "local":
            active_backend = detected_kind or "unconfigured"
            ready = bool(selected_valid and local_runtime_ready)
        else:
            if http_running:
                active_backend = "http"
                ready = True
            elif selected_valid and local_runtime_ready:
                active_backend = detected_kind
                ready = True
            else:
                active_backend = detected_kind or "unconfigured"
                ready = False

        missing_packages: list[str] = []
        if py_exe and selected_valid:
            if not has_torch:
                missing_packages.append("torch")
            if detected_kind == "chronos" and not has_chronos:
                missing_packages.append("chronos-forecasting")
            elif detected_kind == "timesfm" and not has_timesfm:
                missing_packages.append("timesfm")

        setup_snap = self.installer.snapshot()
        with self._jobs_lock:
            is_busy = self._active_jobs > 0 or setup_snap.get("state") == "creating"

        if backend == "http":
            requirements = {
                "http_url": {
                    "ok": bool(http_running),
                    "label": "Remote / Colab Forecast URL reachable (/health)",
                    "path": ts_url,
                },
            }
        else:
            if selected_local:
                folder_label = f"Targeted Model Folder ({selected_local.get('detail') or 'checked'})"
            else:
                folder_label = "Target a local model folder first (+ Target Folder)"
            if detected_kind == "chronos":
                rt_label = "Isolated Python Runtime (torch + chronos-forecasting)"
            elif detected_kind == "timesfm":
                rt_label = "Isolated Python Runtime (torch + timesfm)"
            else:
                rt_label = "Isolated Python Runtime (checked after folder is targeted)"

            requirements = {
                "target_folder": {
                    "ok": bool(selected_valid),
                    "optional": bool(backend == "auto" and http_running),
                    "label": folder_label,
                    "path": selected_local["path"] if selected_local else "",
                },
                "neural_runtime": {
                    "ok": bool(local_runtime_ready),
                    "optional": bool(backend == "auto" and http_running),
                    "label": rt_label,
                    "path": py_exe,
                },
            }
            if backend == "auto":
                requirements["http_url"] = {
                    "ok": bool(http_running),
                    "optional": True,
                    "label": "Or connect a Remote / Colab Forecast URL (/health)",
                    "path": ts_url,
                }

        return {
            "enabled": enabled,
            "busy": is_busy,
            "backend": backend,
            "active_backend": active_backend,
            "ready": ready,
            "http_running": http_running,
            "timesfm_ready": timesfm_ready,
            "chronos_ready": chronos_ready,
            "local_python_path": py_exe,
            "missing_packages": missing_packages,
            "cache_dir": str(self.paths.forecast_dir),
            "runtime_dir": str(runtime_dir),
            "url": ts_url,
            "model_id": (selected_valid["path"] if (backend != "http" and selected_valid) else model_id),
            "detected_kind": detected_kind,
            "horizon": int(cfg.get("ts_horizon") or 16),
            "context_len": int(cfg.get("ts_context_len") or 512),
            "local_models": local_models,
            "valid_local_count": len(valid_local_models),
            "setup_runtime": setup_snap,
            "requirements": requirements,
        }

    def forecast(
        self,
        values: list[float],
        *,
        horizon: int | None = None,
        source_label: str = "input series",
        phase_callback: Any = None,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        with self._jobs_lock:
            self._active_jobs += 1
        try:
            return self._forecast_inner(
                values,
                horizon=horizon,
                source_label=source_label,
                phase_callback=phase_callback,
                cancel_check=cancel_check,
            )
        finally:
            with self._jobs_lock:
                self._active_jobs = max(0, self._active_jobs - 1)

    def _forecast_inner(
        self,
        values: list[float],
        *,
        horizon: int | None = None,
        source_label: str = "input series",
        phase_callback: Any = None,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        if cancel_check and cancel_check():
            raise InterruptedError("Forecast stopped by user.")
        clean = [float(v) for v in values if math.isfinite(float(v))]
        if not clean:
            raise ValueError("Time series input must contain numeric values.")

        cfg = self.config.get()
        st = self.status()
        chosen_backend = st["active_backend"]
        h = max(1, min(256, int(horizon if horizon is not None else (cfg.get("ts_horizon") or 16))))
        ctx_len = max(16, min(16384, int(cfg.get("ts_context_len") or 512)))
        model_id = st["model_id"]

        if chosen_backend == "http":
            url = st["url"]
            if not url or not st["http_running"]:
                raise RuntimeError(
                    "Remote / Colab Forecast API URL is not reachable. Check the URL in Plugins -> Time-Series Prediction."
                )
            payload: dict[str, Any] = {"values": clean[-ctx_len:], "horizon": h}
            if model_id:
                payload["model"] = model_id
            resp = run_cancellable_call(
                lambda: httpx.post(
                    f"{url}/forecast",
                    json=payload,
                    timeout=120.0,
                    **_remote_kwargs(url),
                ),
                timeout_sec=125.0,
                cancel_check=cancel_check,
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"Forecast server error ({resp.status_code}): {resp.text[:300]}")
            body = resp.json()
            pts = [round(float(x), 4) for x in (body.get("point_forecast") or body.get("forecast") or [])]
            if not pts:
                raise RuntimeError("Forecast HTTP endpoint returned an empty prediction.")
            q10 = [round(float(x), 4) for x in (body.get("q10") or pts)]
            q90 = [round(float(x), 4) for x in (body.get("q90") or pts)]
            core = {
                "backend": f"http ({model_id})" if model_id else "http",
                "point_forecast": pts[:h],
                "q10": q10[:h],
                "q90": q90[:h],
            }
        elif chosen_backend in ("timesfm", "chronos") and st.get("ready"):
            core = self._run_neural_worker(
                kind=chosen_backend,
                py_exe=st["local_python_path"],
                model_ref=model_id,
                values=clean[-ctx_len:],
                horizon=h,
                context_len=ctx_len,
                runtime_dir=Path(st["runtime_dir"]),
                phase_callback=phase_callback,
                cancel_check=cancel_check,
            )
        else:
            local_list = st.get("local_models") or []
            if not local_list:
                raise RuntimeError(
                    "No Time-Series model configured. Target a local model folder or connect a Remote / Colab URL in Plugins -> Time-Series Prediction."
                )
            first_invalid = next((m for m in local_list if not m.get("valid")), None)
            if first_invalid and st.get("valid_local_count", 0) == 0:
                raise RuntimeError(
                    f"Targeted model folder is invalid ({first_invalid.get('detail') or 'missing required files'})."
                )
            raise RuntimeError(
                f"Isolated Python runtime for {chosen_backend} is not ready. Create the isolated venv in Plugins -> Time-Series Prediction."
            )

        chart_bytes = render_forecast_chart_png(
            clean,
            core["point_forecast"],
            core.get("q10"),
            core.get("q90"),
            title=f"{source_label} ({core['backend']})",
        )
        return {
            **core,
            "source_label": source_label,
            "history_count": len(clean),
            "last_observed": round(clean[-1], 4),
            "chart_bytes": chart_bytes,
            "chart_filename": f"forecast_{uuid.uuid4().hex[:6]}.png",
            "fallback_reason": "",
        }

    def _run_neural_worker(
        self,
        *,
        kind: str,
        py_exe: str,
        model_ref: str,
        values: list[float],
        horizon: int,
        context_len: int,
        runtime_dir: Path,
        phase_callback: Any = None,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        if not py_exe or not Path(py_exe).is_file():
            raise FileNotFoundError("Forecast isolated Python runtime not found.")

        with self._worker_lock:
            desired_key = (py_exe, kind, model_ref)
            proc = self._worker_proc
            if proc is None or proc.poll() is not None or self._worker_key != desired_key:
                self._close_worker_unlocked()
                if phase_callback:
                    phase_callback(f"Loading {kind} model ({Path(model_ref).name})…")

                worker_code = (
                    "import json, sys, torch\n"
                    "import numpy as np\n"
                    "_proto_out = sys.stdout\n"
                    "sys.stdout = sys.stderr\n"
                    "kind, model_ref, ctx_len_s = sys.argv[1], sys.argv[2], int(sys.argv[3])\n"
                    "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
                    "model_obj = None\n"
                    "mode_tag = kind\n"
                    "if kind == 'chronos':\n"
                    "    from chronos import BaseChronosPipeline\n"
                    "    model_obj = BaseChronosPipeline.from_pretrained(model_ref, device_map=device)\n"
                    "else:\n"
                    "    import os, timesfm\n"
                    "    if hasattr(timesfm, 'TimesFM_2p5_200M_torch'):\n"
                    "        model_obj = timesfm.TimesFM_2p5_200M_torch.from_pretrained(model_ref, torch_compile=False)\n"
                    "        mode_tag = 'timesfm25'\n"
                    "    else:\n"
                    "        ckpt = timesfm.TimesFmCheckpoint(path=model_ref) if os.path.isdir(model_ref) else timesfm.TimesFmCheckpoint(huggingface_repo_id=model_ref)\n"
                    "        model_obj = timesfm.TimesFm(\n"
                    "            hparams=timesfm.TimesFmHparams(backend=('gpu' if device=='cuda' else 'cpu'), context_len=ctx_len_s, horizon_len=128),\n"
                    "            checkpoint=ckpt,\n"
                    "        )\n"
                    "        mode_tag = 'timesfm20'\n"
                    "_proto_out.write(json.dumps({'status': 'ready', 'mode': mode_tag, 'device': device}) + '\\n')\n"
                    "_proto_out.flush()\n"
                    "compiled_h = 0\n"
                    "for raw in sys.stdin:\n"
                    "    line = raw.strip()\n"
                    "    if not line: continue\n"
                    "    try:\n"
                    "        req = json.loads(line)\n"
                    "        if req.get('cmd') == 'quit': break\n"
                    "        vals = np.array(req['values'], dtype=np.float32)\n"
                    "        h = int(req['horizon'])\n"
                    "        if mode_tag == 'timesfm25':\n"
                    "            import timesfm\n"
                    "            if h > compiled_h:\n"
                    "                model_obj.compile(timesfm.ForecastConfig(max_context=ctx_len_s, max_horizon=max(h, 128), normalize_inputs=True, use_continuous_quantile_head=True, fix_quantile_crossing=True))\n"
                    "                compiled_h = max(h, 128)\n"
                    "            pt, qf = model_obj.forecast(horizon=h, inputs=[vals])\n"
                    "            point = [round(float(x), 4) for x in pt[0][:h]]\n"
                    "            if qf is not None and qf.ndim >= 3 and qf.shape[2] >= 9:\n"
                    "                q10 = [round(float(x), 4) for x in qf[0][:h, 1]]\n"
                    "                q90 = [round(float(x), 4) for x in qf[0][:h, -1]]\n"
                    "            else:\n"
                    "                q10, q90 = list(point), list(point)\n"
                    "        elif mode_tag == 'timesfm20':\n"
                    "            pt, qf = model_obj.forecast(inputs=[vals])\n"
                    "            point = [round(float(x), 4) for x in pt[0][:h]]\n"
                    "            q10, q90 = list(point), list(point)\n"
                    "        else:\n"
                    "            q_vals, mean_vals = model_obj.predict_quantiles(context=torch.tensor(vals).unsqueeze(0), prediction_length=h, quantile_levels=[0.1, 0.5, 0.9])\n"
                    "            point = [round(float(x), 4) for x in mean_vals[0][:h].tolist()]\n"
                    "            q10 = [round(float(x), 4) for x in q_vals[0][:h, 0].tolist()]\n"
                    "            q90 = [round(float(x), 4) for x in q_vals[0][:h, 2].tolist()]\n"
                    "        _proto_out.write(json.dumps({'ok': True, 'point': point, 'q10': q10, 'q90': q90}) + '\\n')\n"
                    "        _proto_out.flush()\n"
                    "    except Exception as exc:\n"
                    "        _proto_out.write(json.dumps({'ok': False, 'error': str(exc)}) + '\\n')\n"
                    "        _proto_out.flush()\n"
                )
                log_path = self.paths.logs_dir / "forecast_worker.log"
                if log_path.exists() and log_path.stat().st_size > 2 * 1024 * 1024:
                    log_path.unlink(missing_ok=True)
                log_fh = log_path.open("w", encoding="utf-8", errors="replace")
                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                env["HF_HOME"] = str(runtime_dir / "hf_cache")
                if os.path.isdir(model_ref):
                    env["HF_HUB_OFFLINE"] = "1"
                try:
                    proc = subprocess.Popen(
                        [py_exe, "-u", "-c", worker_code, kind, model_ref, str(context_len)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=log_fh,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=env,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except Exception:
                    try:
                        log_fh.close()
                    except OSError:
                        pass
                    raise
                self._worker_proc = proc
                self._worker_log_fh = log_fh
                self._worker_key = desired_key

                try:
                    ready_line = self._readline_with_cancel(proc, timeout_sec=300.0, cancel_check=cancel_check)
                except Exception:
                    self._close_worker_unlocked()
                    raise
                if not ready_line:
                    tail = self._read_worker_tail()
                    self._close_worker_unlocked()
                    raise RuntimeError(f"Forecast worker init error: {(tail or 'exited early')[:350]}")
                ready_obj = json.loads(ready_line.strip())
                if ready_obj.get("status") != "ready":
                    self._close_worker_unlocked()
                    raise RuntimeError(str(ready_obj.get("error") or ready_line)[:350])

            if phase_callback:
                phase_callback(f"Predicting {horizon} steps with {kind}…")
            assert proc.stdin is not None
            proc.stdin.write(json.dumps({"values": values, "horizon": horizon}) + "\n")
            proc.stdin.flush()
            resp_line = self._readline_with_cancel(proc, timeout_sec=180.0, cancel_check=cancel_check)
            if not resp_line:
                tail = self._read_worker_tail()
                self._close_worker_unlocked()
                raise RuntimeError(f"Forecast worker closed unexpectedly. {tail}")
            resp = json.loads(resp_line.strip())
            if not resp.get("ok"):
                raise RuntimeError(str(resp.get("error") or "Forecast generation failed")[:350])
            return {
                "backend": f"{kind} ({Path(model_ref).name})",
                "point_forecast": list(resp.get("point") or []),
                "q10": list(resp.get("q10") or resp.get("point") or []),
                "q90": list(resp.get("q90") or resp.get("point") or []),
            }
