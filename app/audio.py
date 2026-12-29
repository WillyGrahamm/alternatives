"""Local & Remote Text to Audio engine (ComfyUI-style AppData runtime, Chatterbox bundles, Piper, HTTP/Colab API, & Windows SAPI)."""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from .config import AppPaths, ConfigManager
from .runtime_setup import (
    IsolatedRuntimeInstaller,
    kill_proc_tree,
    run_cancellable_call,
    run_subprocess_cancellable,
)


def _normalize_url(raw: str) -> str:
    s = (raw or "").strip().rstrip("/")
    return re.sub(r"/v1/?$", "", s, flags=re.IGNORECASE) if s else ""


_EMOTION_PROFILES: dict[str, dict[str, Any]] = {
    "excited": {"exaggeration": 0.85, "cfg_weight": 0.35, "speed_mult": 1.08, "sapi_delta": 2},
    "happy": {"exaggeration": 0.72, "cfg_weight": 0.42, "speed_mult": 1.04, "sapi_delta": 1},
    "cheerful": {"exaggeration": 0.75, "cfg_weight": 0.40, "speed_mult": 1.05, "sapi_delta": 1},
    "flirty": {"exaggeration": 0.68, "cfg_weight": 0.45, "speed_mult": 0.94, "sapi_delta": -1},
    "playful": {"exaggeration": 0.70, "cfg_weight": 0.42, "speed_mult": 1.02, "sapi_delta": 1},
    "warm": {"exaggeration": 0.60, "cfg_weight": 0.48, "speed_mult": 0.96, "sapi_delta": 0},
    "whisper": {"exaggeration": 0.35, "cfg_weight": 0.62, "speed_mult": 0.88, "sapi_delta": -2},
    "calm": {"exaggeration": 0.38, "cfg_weight": 0.58, "speed_mult": 0.93, "sapi_delta": -1},
    "sad": {"exaggeration": 0.65, "cfg_weight": 0.60, "speed_mult": 0.88, "sapi_delta": -2},
    "angry": {"exaggeration": 0.95, "cfg_weight": 0.38, "speed_mult": 1.08, "sapi_delta": 2},
    "dramatic": {"exaggeration": 0.90, "cfg_weight": 0.45, "speed_mult": 0.95, "sapi_delta": 0},
    "neutral": {"exaggeration": 0.50, "cfg_weight": 0.50, "speed_mult": 1.00, "sapi_delta": 0},
}


def _resolve_expression_profile(
    emotion: str | None,
    exaggeration: float | None,
    cfg_weight: float | None,
) -> tuple[str, float, float, dict[str, Any]]:
    key = re.sub(r"[^a-z]+", "", (emotion or "").strip().lower())
    prof = _EMOTION_PROFILES.get(key) or _EMOTION_PROFILES["neutral"]
    resolved_emotion = key if key in _EMOTION_PROFILES else (emotion.strip().lower() if emotion and emotion.strip() else "neutral")
    exag = float(exaggeration) if exaggeration is not None else float(prof["exaggeration"])
    cfgw = float(cfg_weight) if cfg_weight is not None else float(prof["cfg_weight"])
    exag = max(0.0, min(2.0, round(exag, 2)))
    cfgw = max(0.1, min(1.0, round(cfgw, 2)))
    return resolved_emotion, exag, cfgw, prof


def _scan_voice_bundles(raw_folders: list[str]) -> list[dict[str, Any]]:
    """Inspect user-registered audio folders in place without copying any weights."""
    bundles: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_bundle(bdir: Path, kind: str, detail: str, file_path: Path | None = None) -> None:
        key = str((file_path or bdir).resolve()).lower()
        if key in seen:
            return
        seen.add(key)
        bundles.append(
            {
                "name": (file_path.stem if file_path else bdir.name) or "voice",
                "path": str((file_path or bdir).resolve()),
                "folder": str(bdir.resolve()),
                "kind": kind,
                "detail": detail,
            }
        )

    for raw in raw_folders:
        s = str(raw or "").strip().strip('"')
        if not s:
            continue
        p = Path(s)
        if not p.exists():
            continue
        if p.is_file():
            if p.suffix.lower() == ".onnx":
                _add_bundle(p.parent, "piper", p.name, file_path=p)
                continue
            if p.suffix.lower() in (".safetensors", ".pt", ".json"):
                p = p.parent
            else:
                continue
        if not p.is_dir():
            continue

        # Check current folder and immediate subfolders for Chatterbox weights or Piper ONNX
        check_dirs = [p] + [d for d in p.iterdir() if d.is_dir()]
        for d in check_dirs:
            try:
                files = {f.name.lower(): f for f in d.iterdir() if f.is_file()}
            except OSError:
                continue
            has_s3 = any(n.startswith("s3gen") and n.endswith((".safetensors", ".pt")) for n in files)
            has_t3 = any(n.startswith("t3") and n.endswith((".safetensors", ".pt")) for n in files)
            if has_s3 and has_t3:
                parts = [k for k in sorted(files.keys()) if k.endswith((".safetensors", ".pt", ".json"))]
                _add_bundle(d, "chatterbox", ", ".join(parts[:4]))
            for fname, fpath in files.items():
                if fname.endswith(".onnx"):
                    _add_bundle(d, "piper", fpath.name, file_path=fpath)

    return bundles


def _scan_ref_audios(raw_files: list[str]) -> list[dict[str, Any]]:
    """List user-registered reference voice audio clips without copying files."""
    clips: list[dict[str, Any]] = []
    seen: set[str] = set()
    allowed = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus"}
    for raw in raw_files:
        s = str(raw or "").strip().strip('"')
        if not s:
            continue
        p = Path(s)
        if not p.exists() or not p.is_file() or p.suffix.lower() not in allowed:
            continue
        res = str(p.resolve())
        if res.lower() in seen:
            continue
        seen.add(res.lower())
        size_kb = max(1, round(p.stat().st_size / 1024))
        clips.append(
            {
                "name": p.name,
                "path": res,
                "size_kb": size_kb,
                "detail": f"{size_kb} KB · {res}",
            }
        )
    return clips


def _remote_kwargs(url: str) -> dict[str, Any]:
    low = (url or "").lower()
    if "ngrok" in low:
        return {"headers": {"ngrok-skip-browser-warning": "1"}}
    return {}


class TextToAudioManager:
    """Synthesize speech/audio cleanly via isolated external runtimes, remote Colab tunnels, or Windows Voice."""

    def __init__(self, paths: AppPaths, config: ConfigManager) -> None:
        self.paths = paths
        self.config = config
        self._sapi_voices_cache: list[str] | None = None
        self.installer = IsolatedRuntimeInstaller("Audio Runtime")
        self._jobs_lock = threading.Lock()
        self._active_jobs = 0
        self._probe_cache: dict[str, tuple[float, bool]] = {}
        self._worker_lock = threading.Lock()
        self._worker_proc: subprocess.Popen[str] | None = None
        self._worker_log_fh: Any = None
        self._worker_key: tuple[str, str] | None = None

    def setup_runtime(self, packages: list[str] | None = None) -> dict[str, Any]:
        cfg = self.config.get()
        return self.installer.start_install(self._active_runtime_dir(cfg), packages=packages)

    def _active_runtime_dir(self, cfg: dict[str, Any]) -> Path:
        custom = str(cfg.get("t2a_runtime_dir") or "").strip().strip('"')
        if custom:
            return Path(custom)
        return self.paths.audio_dir

    def _find_chatterbox_python(self, runtime_dir: Path) -> str:
        candidates = [
            runtime_dir / "venv" / "Scripts" / "python.exe",
            runtime_dir / ".venv" / "Scripts" / "python.exe",
            runtime_dir / "python_embeded" / "python.exe",
            runtime_dir / "Scripts" / "python.exe",
            runtime_dir / "python.exe",
        ]
        for cand in candidates:
            if cand.exists() and cand.is_file():
                return str(cand)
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
                resp = httpx.get(f"{url}{suffix}", timeout=timeout, **rkw)
                if 200 <= resp.status_code < 300:
                    ok = True
                    break
            except (httpx.ConnectError, httpx.ConnectTimeout):
                break
            except httpx.HTTPError:
                continue
        self._probe_cache[url] = (now, ok)
        return ok

    def unload_worker(self) -> None:
        """Stop the persistent warm local TTS worker to free RAM/VRAM when needed."""
        with self._worker_lock:
            self._close_worker_unlocked()

    def kill_active_worker(self) -> None:
        """Force-terminate active TTS subprocess immediately without blocking on lock."""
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
        lp = self.paths.logs_dir / "audio_worker.log"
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
                raise RuntimeError("Audio synthesis stopped by user.")
            remaining = deadline - time.time()
            if remaining <= 0:
                self._close_worker_unlocked()
                tail = self._read_worker_tail()
                raise TimeoutError(
                    f"Audio worker timed out after {int(timeout_sec)}s."
                    + (f" Log: {tail}" if tail else "")
                )
            try:
                kind, payload = line_q.get(timeout=min(0.25, remaining))
                if kind == "err":
                    raise payload
                return str(payload or "")
            except queue.Empty:
                continue

    def list_sapi_voices(self) -> list[str]:
        if self._sapi_voices_cache is not None:
            return list(self._sapi_voices_cache)
        if os.name != "nt":
            self._sapi_voices_cache = []
            return []
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True,
                text=True,
                timeout=2.5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            voices = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
            self._sapi_voices_cache = voices
        except Exception:
            self._sapi_voices_cache = []
        return list(self._sapi_voices_cache)

    def status(self) -> dict[str, Any]:
        cfg = self.config.get()
        enabled = bool(cfg.get("t2a_enabled", False))
        backend = str(cfg.get("t2a_backend") or "auto").strip().lower()
        t2a_url = _normalize_url(str(cfg.get("t2a_url") or "http://127.0.0.1:8880"))
        piper_path = str(cfg.get("t2a_piper_path") or "").strip().strip('"')
        piper_model = str(cfg.get("t2a_piper_model") or "").strip().strip('"')
        runtime_dir = self._active_runtime_dir(cfg)
        self.paths.audio_dir.mkdir(parents=True, exist_ok=True)
        bundles = _scan_voice_bundles(list(cfg.get("t2a_voice_folders") or []))
        ref_audios = _scan_ref_audios(list(cfg.get("t2a_ref_audios") or []))
        selected_ref = str(cfg.get("t2a_selected_ref_audio") or "").strip()
        if ref_audios and (not selected_ref or not any(r["path"].lower() == selected_ref.lower() for r in ref_audios)):
            selected_ref = ref_audios[0]["path"]
        elif not ref_audios:
            selected_ref = ""
        chatterbox_py = self._find_chatterbox_python(runtime_dir)
        has_chatterbox_bundle = any(b["kind"] == "chatterbox" for b in bundles)

        missing_packages: list[str] = []
        packages_ok = bool(chatterbox_py)
        if chatterbox_py:
            py_p = Path(chatterbox_py)
            sp_cands = [
                py_p.parent.parent / "Lib" / "site-packages",
                py_p.parent / "Lib" / "site-packages",
            ]
            existing_sp = [d for d in sp_cands if d.exists() and d.is_dir()]
            if existing_sp:
                for pkg, pip_name in (("torch", "torch"), ("chatterbox", "chatterbox-tts")):
                    if not any((d / pkg).exists() for d in existing_sp):
                        missing_packages.append(pip_name)
                packages_ok = len(missing_packages) == 0

        piper_ready = bool(
            piper_path and piper_model and Path(piper_path).is_file() and Path(piper_model).is_file()
        )
        http_running = self._probe_http(t2a_url) if (enabled and t2a_url and backend in ("auto", "http")) else False
        sapi_available = os.name == "nt"
        chatterbox_ready = bool(chatterbox_py and packages_ok and has_chatterbox_bundle)

        if backend == "http":
            active_backend = "http"
            ready = http_running
        elif backend in ("chatterbox", "local_python"):
            active_backend = "local_python"
            ready = chatterbox_ready
        elif backend == "piper":
            active_backend = "piper"
            ready = piper_ready
        elif backend == "sapi":
            active_backend = "sapi"
            ready = sapi_available
        else:
            if http_running:
                active_backend = "http"
                ready = True
            elif chatterbox_ready:
                active_backend = "local_python"
                ready = True
            elif piper_ready:
                active_backend = "piper"
                ready = True
            else:
                active_backend = "sapi" if sapi_available else "none"
                ready = sapi_available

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
            "piper_ready": piper_ready,
            "local_python_ready": chatterbox_ready,
            "local_python_path": chatterbox_py,
            "packages_ok": packages_ok,
            "missing_packages": missing_packages,
            "chatterbox_ready": chatterbox_ready,
            "chatterbox_python": chatterbox_py,
            "sapi_available": sapi_available,
            "cache_dir": str(self.paths.audio_dir),
            "runtime_dir": str(runtime_dir),
            "voice_bundles": bundles,
            "selected_bundle": str(cfg.get("t2a_selected_bundle") or (bundles[0]["path"] if bundles else "")),
            "ref_audios": ref_audios,
            "selected_ref_audio": selected_ref,
            "url": t2a_url,
            "model": str(cfg.get("t2a_model") or "kokoro"),
            "voice": str(cfg.get("t2a_voice") or "af_alloy"),
            "speed": float(cfg.get("t2a_speed") or 1.0),
            "sapi_voices": self.list_sapi_voices() if enabled else [],
            "setup_runtime": self.installer.snapshot(),
            "requirements": {
                "voice_bundle": {
                    "ok": len(bundles) > 0,
                    "optional": backend in ("auto", "sapi") and sapi_available,
                    "label": "Voice Folder (.safetensors, .pt, or .onnx)",
                },
                "local_python_runtime": {
                    "ok": bool(chatterbox_py and packages_ok),
                    "optional": backend in ("auto", "sapi") and sapi_available and not (chatterbox_py and missing_packages),
                    "label": (
                        "Isolated Audio Python incomplete (install packages below or pick Windows Voice)"
                        if (chatterbox_py and missing_packages)
                        else "Isolated Audio Python (audio_runtime\\venv\\Scripts\\python.exe)"
                    ),
                    "path": chatterbox_py,
                },
                "sapi_or_http": {
                    "ok": bool(http_running or (sapi_available and backend != "http")),
                    "optional": backend in ("local_python", "chatterbox", "piper"),
                    "label": "Windows Built-in Voice (SAPI5) or Colab/Local TTS HTTP URL",
                },
            },
        }

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        emotion: str | None = None,
        exaggeration: float | None = None,
        cfg_weight: float | None = None,
        style_instruction: str | None = None,
        ref_audio: str | None = None,
        phase_callback: Any = None,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        with self._jobs_lock:
            self._active_jobs += 1
        try:
            return self._synthesize_inner(
                text,
                voice=voice,
                speed=speed,
                emotion=emotion,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                style_instruction=style_instruction,
                ref_audio=ref_audio,
                phase_callback=phase_callback,
                cancel_check=cancel_check,
            )
        finally:
            with self._jobs_lock:
                self._active_jobs = max(0, self._active_jobs - 1)

    def _synthesize_inner(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        emotion: str | None = None,
        exaggeration: float | None = None,
        cfg_weight: float | None = None,
        style_instruction: str | None = None,
        ref_audio: str | None = None,
        phase_callback: Any = None,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Audio text input cannot be empty.")
        if cancel_check and cancel_check():
            raise RuntimeError("Audio synthesis stopped by user.")

        cfg = self.config.get()
        st = self.status()
        pref_backend = str(cfg.get("t2a_backend") or "auto").strip().lower()
        chosen_backend = st["active_backend"]
        chosen_voice = (voice or str(cfg.get("t2a_voice") or "")).strip()
        resolved_emotion, exag_val, cfg_val, emo_prof = _resolve_expression_profile(
            emotion, exaggeration, cfg_weight
        )
        base_speed = float(speed if speed is not None else (cfg.get("t2a_speed") or 1.0))
        if speed is None and resolved_emotion != "neutral":
            base_speed *= float(emo_prof.get("speed_mult", 1.0))
        chosen_speed = max(0.5, min(2.0, round(base_speed, 2)))

        # Optionally let AI pick a matching registered reference audio clip by name/emotion
        override_ref = ""
        ref_hint = (ref_audio or "").strip().lower()
        reg_refs: list[dict[str, Any]] = list(st.get("ref_audios") or [])
        if ref_hint and reg_refs:
            matched_ref = next(
                (
                    r for r in reg_refs
                    if r["name"].lower() == ref_hint
                    or Path(r["path"]).stem.lower() == ref_hint
                    or ref_hint in r["name"].lower()
                ),
                None,
            )
            if matched_ref:
                override_ref = matched_ref["path"]
        elif not ref_hint and resolved_emotion != "neutral" and len(reg_refs) > 1:
            matched_emo = next((r for r in reg_refs if resolved_emotion in r["name"].lower()), None)
            if matched_emo:
                override_ref = matched_emo["path"]

        def _run_chosen(target_backend: str) -> dict[str, Any]:
            if target_backend == "http":
                url = st["url"]
                model_name = str(cfg.get("t2a_model") or "kokoro")
                payload: dict[str, Any] = {
                    "model": model_name,
                    "input": clean_text,
                    "voice": chosen_voice or "af_alloy",
                    "speed": chosen_speed,
                    "response_format": "wav",
                }
                if style_instruction or resolved_emotion != "neutral":
                    hint_str = (style_instruction or f"Speak in a {resolved_emotion} tone").strip()
                    payload_ext = {**payload, "instructions": hint_str}
                else:
                    payload_ext = payload

                def _post_http(body: dict[str, Any]) -> httpx.Response:
                    return run_cancellable_call(
                        lambda: httpx.post(
                            f"{url}/v1/audio/speech",
                            json=body,
                            timeout=120.0,
                            **_remote_kwargs(url),
                        ),
                        timeout_sec=125.0,
                        cancel_check=cancel_check,
                    )

                resp = _post_http(payload_ext)
                if resp.status_code == 422 and payload_ext is not payload:
                    resp = _post_http(payload)
                if resp.status_code >= 400:
                    raise RuntimeError(f"Audio server error ({resp.status_code}): {resp.text[:300]}")
                ctype = (resp.headers.get("content-type") or "").lower()
                ext = ".mp3" if "mpeg" in ctype or "mp3" in ctype else ".wav"
                return {
                    "bytes": resp.content,
                    "filename": f"audio_{uuid.uuid4().hex[:6]}{ext}",
                    "backend": "http",
                    "voice": payload["voice"],
                    "emotion": resolved_emotion,
                }

            if target_backend in ("chatterbox", "local_python"):
                return self._synthesize_chatterbox(
                    clean_text,
                    st,
                    cfg,
                    exaggeration=exag_val,
                    cfg_weight=cfg_val,
                    emotion=resolved_emotion,
                    ref_audio_override=override_ref or None,
                    phase_callback=phase_callback,
                    cancel_check=cancel_check,
                )

            if target_backend == "piper":
                piper_exe = str(cfg.get("t2a_piper_path") or "").strip().strip('"')
                piper_onnx = str(cfg.get("t2a_piper_model") or "").strip().strip('"')
                if not piper_exe or not piper_onnx or not Path(piper_exe).is_file() or not Path(piper_onnx).is_file():
                    raise FileNotFoundError("Piper executable or .onnx voice file not found.")
                with tempfile.TemporaryDirectory() as tmp:
                    out_wav = Path(tmp) / "speech.wav"
                    cmd = [piper_exe, "--model", piper_onnx, "--output_file", str(out_wav)]
                    proc = run_subprocess_cancellable(
                        cmd,
                        input_text=clean_text,
                        timeout_sec=90.0,
                        cancel_check=cancel_check,
                    )
                    if proc.returncode != 0 or not out_wav.exists():
                        raise RuntimeError(f"Piper TTS failed: {(proc.stderr or proc.stdout)[:300]}")
                    return {
                        "bytes": out_wav.read_bytes(),
                        "filename": f"audio_{uuid.uuid4().hex[:6]}.wav",
                        "backend": "piper",
                        "voice": Path(piper_onnx).stem,
                        "emotion": resolved_emotion,
                    }

            if target_backend == "sapi":
                out_sapi = self._synthesize_windows_sapi(
                    clean_text,
                    chosen_voice,
                    chosen_speed,
                    cancel_check=cancel_check,
                )
                out_sapi["emotion"] = resolved_emotion
                return out_sapi

            raise RuntimeError("No Text to Audio backend available on this system.")

        try:
            return _run_chosen(chosen_backend)
        except Exception as primary_exc:
            if (
                pref_backend == "auto"
                and chosen_backend != "sapi"
                and st.get("sapi_available")
                and not isinstance(primary_exc, InterruptedError)
                and not (cancel_check and cancel_check())
            ):
                if phase_callback:
                    phase_callback("Audio runtime failed, falling back to Windows Voice…")
                fb = self._synthesize_windows_sapi(
                    clean_text,
                    chosen_voice,
                    chosen_speed,
                    cancel_check=cancel_check,
                )
                fb["backend"] = f"{fb['backend']} (fallback from {chosen_backend})"
                fb["fallback_reason"] = str(primary_exc)[:220]
                fb["emotion"] = resolved_emotion
                return fb
            raise

    def _ensure_chatterbox_worker(
        self,
        py_exe: str,
        bundle_path: str,
        *,
        phase_callback: Any = None,
        cancel_check: Any = None,
    ) -> subprocess.Popen[str]:
        desired_key = (py_exe, bundle_path)
        proc = self._worker_proc
        if proc is not None and proc.poll() is None and self._worker_key == desired_key:
            return proc
        self._close_worker_unlocked()

        if phase_callback:
            phase_callback("Loading local audio model into memory…")

        worker_code = (
            "import inspect, json, sys, torch, torchaudio\n"
            "from pathlib import Path\n"
            "_proto_out = sys.stdout\n"
            "sys.stdout = sys.stderr\n"
            "from chatterbox.tts import ChatterboxTTS\n"
            "model_dir = Path(sys.argv[1])\n"
            "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "tts = ChatterboxTTS.from_local(model_dir, device=device)\n"
            "_gen_params = set(inspect.signature(tts.generate).parameters.keys())\n"
            "_proto_out.write(json.dumps({'status': 'ready', 'device': device}) + '\\n')\n"
            "_proto_out.flush()\n"
            "for raw in sys.stdin:\n"
            "    line = raw.strip()\n"
            "    if not line:\n"
            "        continue\n"
            "    try:\n"
            "        req = json.loads(line)\n"
            "        if req.get('cmd') == 'quit':\n"
            "            break\n"
            "        text = str(req.get('text') or '')\n"
            "        out_wav = str(req.get('out_wav') or '')\n"
            "        ref_audio = str(req.get('ref_audio') or '') or None\n"
            "        kw = {}\n"
            "        if ref_audio and 'audio_prompt_path' in _gen_params:\n"
            "            kw['audio_prompt_path'] = ref_audio\n"
            "        if req.get('exaggeration') is not None and 'exaggeration' in _gen_params:\n"
            "            kw['exaggeration'] = float(req['exaggeration'])\n"
            "        if req.get('cfg_weight') is not None and 'cfg_weight' in _gen_params:\n"
            "            kw['cfg_weight'] = float(req['cfg_weight'])\n"
            "        wav = tts.generate(text, **kw)\n"
            "        torchaudio.save(out_wav, wav, tts.sr)\n"
            "        _proto_out.write(json.dumps({'ok': True}) + '\\n')\n"
            "        _proto_out.flush()\n"
            "    except Exception as exc:\n"
            "        _proto_out.write(json.dumps({'ok': False, 'error': str(exc)}) + '\\n')\n"
            "        _proto_out.flush()\n"
        )
        log_path = self.paths.logs_dir / "audio_worker.log"
        if log_path.exists() and log_path.stat().st_size > 2 * 1024 * 1024:
            log_path.unlink(missing_ok=True)
        log_fh = log_path.open("w", encoding="utf-8", errors="replace")
        child_env = os.environ.copy()
        child_env["PYTHONUNBUFFERED"] = "1"
        child_env["TQDM_DISABLE"] = "1"
        child_env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

        try:
            proc = subprocess.Popen(
                [py_exe, "-u", "-c", worker_code, bundle_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log_fh,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=child_env,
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
            ready_line = self._readline_with_cancel(proc, timeout_sec=240.0, cancel_check=cancel_check)
        except Exception:
            self._close_worker_unlocked()
            raise

        if not ready_line:
            tail = self._read_worker_tail()
            self._close_worker_unlocked()
            raise RuntimeError(
                f"External Chatterbox runtime error: {(tail or 'worker failed to initialize')[:350]}"
            )
        try:
            ready_obj = json.loads(ready_line.strip())
            if ready_obj.get("status") != "ready":
                raise RuntimeError(ready_obj.get("error") or ready_line)
        except Exception as exc:
            tail = self._read_worker_tail()
            self._close_worker_unlocked()
            raise RuntimeError(
                f"External Chatterbox runtime error: {(tail or str(exc))[:350]}"
            ) from exc

        return proc

    def _synthesize_chatterbox(
        self,
        text: str,
        st: dict[str, Any],
        cfg: dict[str, Any],
        *,
        exaggeration: float | None = None,
        cfg_weight: float | None = None,
        emotion: str = "neutral",
        ref_audio_override: str | None = None,
        phase_callback: Any = None,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        py_exe = str(st.get("local_python_path") or st.get("chatterbox_python") or "")
        bundle_path = str(st.get("selected_bundle") or "")
        ref_audio = str(ref_audio_override or st.get("selected_ref_audio") or "")
        if not py_exe or not Path(py_exe).is_file():
            raise FileNotFoundError(
                f"No Isolated Audio Python runtime found in {st.get('runtime_dir')}."
            )
        if not bundle_path or not Path(bundle_path).exists():
            raise FileNotFoundError("Select a Voice Model folder first in Plugins -> Text to Audio.")

        with tempfile.TemporaryDirectory() as tmp:
            wav_out = Path(tmp) / "chatterbox.wav"
            valid_ref = ref_audio if (ref_audio and Path(ref_audio).is_file()) else ""
            with self._worker_lock:
                proc = self._ensure_chatterbox_worker(
                    py_exe,
                    bundle_path,
                    phase_callback=phase_callback,
                    cancel_check=cancel_check,
                )
                if phase_callback:
                    phase_callback("Synthesizing audio via Text to Audio…")
                req_payload: dict[str, Any] = {
                    "text": text,
                    "out_wav": str(wav_out),
                    "ref_audio": valid_ref,
                }
                if exaggeration is not None:
                    req_payload["exaggeration"] = exaggeration
                if cfg_weight is not None:
                    req_payload["cfg_weight"] = cfg_weight
                req_line = json.dumps(req_payload, ensure_ascii=False)
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    proc.stdin.write(req_line + "\n")
                    proc.stdin.flush()
                    resp_line = self._readline_with_cancel(proc, timeout_sec=240.0, cancel_check=cancel_check)
                except OSError:
                    self._close_worker_unlocked()
                    proc = self._ensure_chatterbox_worker(
                        py_exe,
                        bundle_path,
                        phase_callback=phase_callback,
                        cancel_check=cancel_check,
                    )
                    if phase_callback:
                        phase_callback("Synthesizing audio via Text to Audio…")
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(req_line + "\n")
                    proc.stdin.flush()
                    resp_line = self._readline_with_cancel(proc, timeout_sec=240.0, cancel_check=cancel_check)

            if not resp_line:
                tail = self._read_worker_tail()
                self.unload_worker()
                raise RuntimeError(
                    "External Chatterbox worker closed unexpectedly."
                    + (f" Log: {tail}" if tail else "")
                )
            resp_obj = json.loads(resp_line.strip())
            if not resp_obj.get("ok") or not wav_out.exists():
                raise RuntimeError(f"External Chatterbox runtime error: {str(resp_obj.get('error') or 'no wav output')[:350]}")
            return {
                "bytes": wav_out.read_bytes(),
                "filename": f"chatterbox_{uuid.uuid4().hex[:6]}.wav",
                "backend": f"chatterbox ({Path(bundle_path).name})",
                "voice": Path(bundle_path).name,
                "emotion": emotion,
            }

    def _synthesize_windows_sapi(
        self,
        text: str,
        voice_hint: str,
        speed: float,
        *,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        if os.name != "nt":
            raise RuntimeError("Windows SAPI speech synthesis is only available on Windows.")
        rate = max(-6, min(6, int(round((speed - 1.0) * 6))))
        with tempfile.TemporaryDirectory() as tmp:
            txt_path = Path(tmp) / "input.txt"
            wav_path = Path(tmp) / "output.wav"
            txt_path.write_text(text, encoding="utf-8")

            ps_script = (
                "param([string]$TxtPath, [string]$WavPath, [string]$VoiceHint, [int]$Rate)\n"
                "Add-Type -AssemblyName System.Speech\n"
                "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
                "$synth.Rate = $Rate\n"
                "if ($VoiceHint) {\n"
                "  $match = $synth.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Name -like ('*' + $VoiceHint + '*') } | Select-Object -First 1\n"
                "  if ($match) { $synth.SelectVoice($match.VoiceInfo.Name) }\n"
                "}\n"
                "$synth.SetOutputToWaveFile($WavPath)\n"
                "$content = [System.IO.File]::ReadAllText($TxtPath, [System.Text.Encoding]::UTF8)\n"
                "$synth.Speak($content)\n"
                "$synth.SetOutputToNull()\n"
                "$synth.Dispose()\n"
            )
            ps_file = Path(tmp) / "tts.ps1"
            ps_file.write_text(ps_script, encoding="utf-8")

            proc = run_subprocess_cancellable(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(ps_file),
                    "-TxtPath",
                    str(txt_path),
                    "-WavPath",
                    str(wav_path),
                    "-VoiceHint",
                    voice_hint,
                    "-Rate",
                    str(rate),
                ],
                timeout_sec=90.0,
                cancel_check=cancel_check,
            )
            if proc.returncode != 0 or not wav_path.exists():
                raise RuntimeError(f"Windows Speech synthesis failed: {(proc.stderr or proc.stdout)[:300]}")
            return {
                "bytes": wav_path.read_bytes(),
                "filename": f"speech_{uuid.uuid4().hex[:6]}.wav",
                "backend": "windows-sapi",
                "voice": voice_hint or "System Default",
            }
