"""Local & Remote Audio to Text (STT) engine (faster-whisper external runtime, whisper.cpp CLI, & Colab/HTTP API)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from .config import AppPaths, ConfigManager
from .runtime_setup import (
    IsolatedRuntimeInstaller,
    run_cancellable_call,
    run_subprocess_cancellable,
)


def _normalize_url(raw: str) -> str:
    s = (raw or "").strip().rstrip("/")
    return re.sub(r"/v1/?$", "", s, flags=re.IGNORECASE) if s else ""


def _remote_kwargs(url: str) -> dict[str, Any]:
    low = (url or "").lower()
    if "ngrok" in low:
        return {"headers": {"ngrok-skip-browser-warning": "1"}}
    return {}


def _scan_stt_models(raw_entries: list[str]) -> list[dict[str, Any]]:
    """Scan manually registered Whisper / faster-whisper / whisper.cpp folders or model files without copying."""
    models: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(path_obj: Path, kind: str, detail: str, registered_path: str, origin: str) -> None:
        res = str(path_obj.resolve())
        if res.lower() in seen:
            return
        seen.add(res.lower())
        name = path_obj.parent.name if path_obj.is_file() and path_obj.name.lower() == "model.bin" else (path_obj.name or "whisper")
        models.append(
            {
                "name": name,
                "path": res,
                "folder": str((path_obj.parent if path_obj.is_file() else path_obj).resolve()),
                "kind": kind,
                "detail": detail,
                "registered_path": registered_path,
                "origin": origin,
            }
        )

    for raw in raw_entries:
        s = str(raw or "").strip().strip('"')
        if not s:
            continue
        p = Path(s)
        if not p.exists():
            continue

        if p.is_file():
            low = p.name.lower()
            if low == "model.bin" and (p.parent / "config.json").is_file():
                _add(p.parent, "faster_whisper", "model.bin + config.json (CTranslate2)", str(p.resolve()), "file")
            elif low.endswith((".bin", ".gguf")):
                _add(p, "whisper_cpp", p.name, str(p.resolve()), "file")
            elif low in ("config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json") and (p.parent / "model.bin").is_file():
                _add(p.parent, "faster_whisper", "model.bin + config.json (CTranslate2)", str(p.resolve()), "file")
            continue

        if not p.is_dir():
            continue

        check_dirs = [p] + [d for d in sorted(p.iterdir(), key=lambda x: x.name.lower()) if d.is_dir()]
        for d in check_dirs:
            if (d / "model.bin").is_file():
                parts = [f for f in ("model.bin", "config.json", "tokenizer.json") if (d / f).is_file()]
                _add(d, "faster_whisper", ", ".join(parts), str(p.resolve()), "folder")
            try:
                for item in sorted(d.iterdir(), key=lambda x: x.name.lower()):
                    if item.is_file() and item.name.lower() != "model.bin" and item.suffix.lower() in (".bin", ".gguf"):
                        _add(item, "whisper_cpp", item.name, str(p.resolve()), "folder")
            except OSError:
                continue

    return models


class SpeechToTextManager:
    """Transcribe speech clips into text via isolated external runtime, whisper.cpp CLI, or remote Colab API."""

    def __init__(self, paths: AppPaths, config: ConfigManager) -> None:
        self.paths = paths
        self.config = config
        self.installer = IsolatedRuntimeInstaller("Speech Runtime")
        self._jobs_lock = threading.Lock()
        self._active_jobs = 0
        self._probe_cache: dict[str, tuple[float, bool]] = {}

    def setup_runtime(self, packages: list[str] | None = None) -> dict[str, Any]:
        cfg = self.config.get()
        return self.installer.start_install(
            self._active_runtime_dir(cfg),
            packages=packages if packages is not None else ["faster-whisper"],
        )

    def _active_runtime_dir(self, cfg: dict[str, Any]) -> Path:
        custom = str(cfg.get("stt_runtime_dir") or "").strip().strip('"')
        if custom:
            return Path(custom)
        return self.paths.stt_dir

    def _find_python(self, runtime_dir: Path) -> str:
        cands = [
            runtime_dir / "venv" / "Scripts" / "python.exe",
            runtime_dir / ".venv" / "Scripts" / "python.exe",
            runtime_dir / "python_embeded" / "python.exe",
            runtime_dir / "Scripts" / "python.exe",
            runtime_dir / "python.exe",
        ]
        for c in cands:
            if c.exists() and c.is_file():
                return str(c.resolve())
        return ""

    def _find_whisper_cli(self, runtime_dir: Path) -> str:
        names = ("whisper-cli.exe", "main.exe", "whisper.exe") if os.name == "nt" else ("whisper-cli", "whisper")
        for base in (runtime_dir, runtime_dir / "bin"):
            for nm in names:
                cand = base / nm
                if cand.exists() and cand.is_file():
                    return str(cand.resolve())
        for nm in names:
            found = shutil.which(nm)
            if found:
                return found
        return ""

    def _probe_http(self, base_url: str) -> bool:
        url = _normalize_url(base_url)
        if not url:
            return False
        now = time.time()
        cached = self._probe_cache.get(url)
        if cached and (now - cached[0]) < 2.0:
            return cached[1]
        rkw = _remote_kwargs(url)
        timeout = httpx.Timeout(2.5, connect=1.0) if rkw else httpx.Timeout(0.9, connect=0.35)
        ok = False
        for suffix in ("/health", "/v1/models", ""):
            try:
                r = httpx.get(f"{url}{suffix}", timeout=timeout, **rkw)
                if 200 <= r.status_code < 300:
                    ok = True
                    break
            except (httpx.ConnectError, httpx.ConnectTimeout):
                break
            except httpx.HTTPError:
                continue
        self._probe_cache[url] = (now, ok)
        return ok

    def status(self) -> dict[str, Any]:
        cfg = self.config.get()
        enabled = bool(cfg.get("stt_enabled", False))
        backend = str(cfg.get("stt_backend") or "auto").strip().lower()
        stt_url = _normalize_url(str(cfg.get("stt_url") or "http://127.0.0.1:8881"))
        runtime_dir = self._active_runtime_dir(cfg)
        self.paths.stt_dir.mkdir(parents=True, exist_ok=True)

        models = _scan_stt_models(list(cfg.get("stt_models") or []))
        selected_model = str(cfg.get("stt_selected_model") or "").strip()
        if models and (not selected_model or not any(m["path"].lower() == selected_model.lower() for m in models)):
            selected_model = models[0]["path"]
        elif not models:
            selected_model = ""

        py_exe = self._find_python(runtime_dir)
        whisper_cli = self._find_whisper_cli(runtime_dir)
        has_fw_model = any(m["kind"] == "faster_whisper" for m in models)
        has_cpp_model = any(m["kind"] == "whisper_cpp" for m in models)

        fw_ready = bool(py_exe and has_fw_model)
        cpp_ready = bool(whisper_cli and has_cpp_model)
        http_running = self._probe_http(stt_url) if (enabled and stt_url and backend in ("auto", "http")) else False

        if backend == "http":
            active_backend = "http"
            ready = http_running
        elif backend == "faster_whisper":
            active_backend = "faster_whisper"
            ready = fw_ready
        elif backend == "whisper_cpp":
            active_backend = "whisper_cpp"
            ready = cpp_ready
        else:
            if http_running:
                active_backend = "http"
                ready = True
            elif fw_ready:
                active_backend = "faster_whisper"
                ready = True
            elif cpp_ready:
                active_backend = "whisper_cpp"
                ready = True
            else:
                active_backend = "faster_whisper" if has_fw_model else ("whisper_cpp" if has_cpp_model else "none")
                ready = False

        requirements = {
            "model": {
                "ok": len(models) > 0,
                "label": "Speech Model (folder with model.bin, or .bin file)",
                "path": selected_model,
            },
            "runtime": {
                "ok": bool(py_exe or whisper_cli or http_running),
                "label": "Local Speech Python (stt_runtime\\venv\\Scripts\\python.exe), whisper-cli.exe, or Colab URL",
                "path": py_exe or whisper_cli or (stt_url if http_running else ""),
            },
        }

        setup_snap = self.installer.snapshot()
        with self._jobs_lock:
            is_busy = self._active_jobs > 0 or setup_snap.get("state") == "creating"

        return {
            "enabled": enabled,
            "busy": is_busy,
            "backend": backend,
            "active_backend": active_backend,
            "ready": ready,
            "http_running": http_running,
            "fw_ready": fw_ready,
            "cpp_ready": cpp_ready,
            "python_path": py_exe,
            "whisper_cli": whisper_cli,
            "cache_dir": str(self.paths.stt_dir),
            "runtime_dir": str(runtime_dir),
            "url": stt_url,
            "language": str(cfg.get("stt_language") or "auto"),
            "auto_transcribe_uploads": bool(cfg.get("stt_auto_transcribe_uploads", True)),
            "models": models,
            "selected_model": selected_model,
            "setup_runtime": self.installer.snapshot(),
            "requirements": requirements,
        }

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        with self._jobs_lock:
            self._active_jobs += 1
        try:
            return self._transcribe_file_inner(audio_path, language=language, cancel_check=cancel_check)
        finally:
            with self._jobs_lock:
                self._active_jobs = max(0, self._active_jobs - 1)

    def _transcribe_file_inner(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        target = Path(audio_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        st = self.status()
        cfg = self.config.get()
        chosen_lang = (language or str(cfg.get("stt_language") or "auto")).strip().lower()
        backend = st["active_backend"]

        if backend == "http" and st["http_running"]:
            url = st["url"]
            data_form: dict[str, str] = {"model": "whisper-1"}
            if chosen_lang and chosen_lang != "auto":
                data_form["language"] = chosen_lang

            def _do_http() -> httpx.Response:
                with target.open("rb") as fh:
                    return httpx.post(
                        f"{url}/v1/audio/transcriptions",
                        data=data_form,
                        files={"file": (target.name, fh, "application/octet-stream")},
                        timeout=180.0,
                        **_remote_kwargs(url),
                    )

            resp = run_cancellable_call(_do_http, timeout_sec=185.0, cancel_check=cancel_check)
            if resp.status_code >= 400:
                raise RuntimeError(f"STT server error ({resp.status_code}): {resp.text[:300]}")
            body = resp.json() if "json" in (resp.headers.get("content-type") or "").lower() else {"text": resp.text}
            return {
                "text": str(body.get("text") or "").strip(),
                "language": str(body.get("language") or chosen_lang),
                "backend": "http",
                "model": st["url"],
            }

        if backend == "faster_whisper" and st["fw_ready"]:
            return self._transcribe_faster_whisper(target, st, chosen_lang, cancel_check=cancel_check)

        if backend == "whisper_cpp" and st["cpp_ready"]:
            return self._transcribe_whisper_cpp(target, st, chosen_lang, cancel_check=cancel_check)

        raise RuntimeError(
            "Audio to Text runtime is not ready. Add an isolated faster-whisper venv in stt_runtime (venv\\Scripts\\python.exe), whisper-cli.exe, or a remote Colab /v1/audio/transcriptions URL."
        )

    def _transcribe_faster_whisper(
        self,
        target: Path,
        st: dict[str, Any],
        language: str,
        *,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        py_exe = str(st.get("python_path") or "")
        model_path = str(st.get("selected_model") or "")
        if not py_exe or not Path(py_exe).is_file():
            raise FileNotFoundError(f"No external Python runtime found in {st.get('runtime_dir')}.")
        if not model_path or not Path(model_path).exists():
            raise FileNotFoundError("Select an Audio to Text model folder containing model.bin.")

        with tempfile.TemporaryDirectory() as tmp:
            runner = Path(tmp) / "run_stt.py"
            runner.write_text(
                "import json, sys\n"
                "from faster_whisper import WhisperModel\n"
                "audio_path, model_dir, lang = sys.argv[1], sys.argv[2], sys.argv[3]\n"
                "device = 'cpu'\n"
                "compute = 'int8'\n"
                "try:\n"
                "    import torch\n"
                "    if torch.cuda.is_available():\n"
                "        device, compute = 'cuda', 'float16'\n"
                "except Exception:\n"
                "    pass\n"
                "model = WhisperModel(model_dir, device=device, compute_type=compute)\n"
                "kw = {} if (not lang or lang == 'auto') else {'language': lang}\n"
                "segs, info = model.transcribe(audio_path, vad_filter=True, **kw)\n"
                "text = ' '.join((s.text or '').strip() for s in segs).strip()\n"
                "print(json.dumps({'text': text, 'language': getattr(info, 'language', lang or 'auto'), 'device': device}, ensure_ascii=False))\n",
                encoding="utf-8",
            )
            proc = run_subprocess_cancellable(
                [py_exe, str(runner), str(target), model_path, language or "auto"],
                timeout_sec=300.0,
                cancel_check=cancel_check,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"faster-whisper error: {(proc.stderr or proc.stdout)[:350]}")
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            payload = {}
            for ln in reversed(lines):
                if ln.startswith("{"):
                    import json

                    payload = json.loads(ln)
                    break
            return {
                "text": str(payload.get("text") or "").strip(),
                "language": str(payload.get("language") or language or "auto"),
                "backend": f"faster-whisper ({Path(model_path).name})",
                "model": Path(model_path).name,
            }

    def _transcribe_whisper_cpp(
        self,
        target: Path,
        st: dict[str, Any],
        language: str,
        *,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        cli_exe = str(st.get("whisper_cli") or "")
        cpp_models = [m for m in (st.get("models") or []) if m["kind"] == "whisper_cpp"]
        model_path = str(st.get("selected_model") or "")
        if not model_path or Path(model_path).is_dir():
            model_path = cpp_models[0]["path"] if cpp_models else ""
        if not cli_exe or not model_path:
            raise FileNotFoundError("whisper-cli.exe or .bin model file not found.")

        cmd = [cli_exe, "-m", model_path, "-f", str(target), "-nt"]
        if language and language != "auto":
            cmd.extend(["-l", language])
        proc = run_subprocess_cancellable(
            cmd,
            timeout_sec=300.0,
            cancel_check=cancel_check,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"whisper.cpp error: {(proc.stderr or proc.stdout)[:350]}")
        return {
            "text": (proc.stdout or "").strip(),
            "language": language or "auto",
            "backend": f"whisper.cpp ({Path(model_path).name})",
            "model": Path(model_path).name,
        }
