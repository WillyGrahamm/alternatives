"""Lifecycle manager for llama-server.exe and optional release download."""

from __future__ import annotations

import atexit
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx

from .config import AppPaths, ConfigManager, get_bundle_root
from .runtime_setup import kill_proc_tree


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def discover_llama_server(configured_path: str | None, paths: AppPaths) -> str | None:
    """Locate llama-server.exe from config, AppData runtime, bundle dir, or PATH."""
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    candidates: list[Path] = []
    if configured_path:
        candidates.append(Path(configured_path))
    candidates.append(paths.runtime_dir / exe_name)
    for sub in paths.runtime_dir.glob("*"):
        if sub.is_dir():
            candidates.append(sub / exe_name)
    bundle = get_bundle_root()
    candidates.append(bundle / "runtime" / exe_name)
    candidates.append(bundle / exe_name)

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return str(cand.resolve())

    on_path = shutil.which(exe_name)
    if on_path:
        return str(Path(on_path).resolve())
    return None


class LlamaEngineManager:
    """Start, health-check, and cleanly stop llama-server processes."""

    def __init__(self, paths: AppPaths, config: ConfigManager) -> None:
        self.paths = paths
        self.config = config
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self._port: int | None = None
        self._active_model_path: str | None = None
        self._active_mmproj_path: str | None = None
        self._active_context: int | None = None
        self._active_gpu_layers: int | None = None
        self._active_kv_quant: str = "q8_0"
        self._active_flash_attn: bool = True
        self._active_preset_id: str = ""
        self._active_preset_name: str = ""
        self._active_sampling: dict[str, Any] = {}
        self._fa_mode_cache: dict[str, str] = {}
        self._ready: bool = False
        self._loading: bool = False
        self._unloading: bool = False
        self._loading_target: str | None = None
        self._last_error: str = ""
        atexit.register(self.stop)

    def get_binary_path(self) -> str | None:
        return discover_llama_server(self.config.get().get("llama_server_path"), self.paths)

    def get_base_url(self) -> str | None:
        ext = (self.config.get().get("external_base_url") or "").strip().rstrip("/")
        if ext:
            return re.sub(r"/v1/?$", "", ext, flags=re.IGNORECASE)
        if self._proc and self._proc.poll() is None and self._port and self._ready:
            return f"http://127.0.0.1:{self._port}"
        return None

    def status(self) -> dict[str, Any]:
        raw_ext = (self.config.get().get("external_base_url") or "").strip().rstrip("/")
        ext = re.sub(r"/v1/?$", "", raw_ext, flags=re.IGNORECASE) if raw_ext else ""
        bin_path = self.get_binary_path()
        running = bool(self._proc and self._proc.poll() is None)
        if self._proc and self._proc.poll() is not None:
            # Process crashed/exited unexpectedly
            self._last_error = f"llama-server exited with code {self._proc.returncode}"
            self._cleanup_handles()

        return {
            "binary_found": bin_path is not None,
            "binary_path": bin_path,
            "external_base_url": ext or None,
            "running": running or bool(ext),
            "ready": (self._ready and running) or bool(ext),
            "loading": False if ((self._ready and running) or bool(ext)) else bool(self._loading or (running and not self._ready)),
            "unloading": bool(self._unloading),
            "mode": "external" if ext else ("managed" if running else "stopped"),
            "base_url": self.get_base_url(),
            "port": self._port if running else None,
            "active_model_path": (
                self._active_model_path
                if running
                else (self._loading_target if self._loading else None)
            ),
            "active_mmproj_path": self._active_mmproj_path if running else None,
            "active_context": self._active_context if running else None,
            "active_gpu_layers": self._active_gpu_layers if running else None,
            "active_kv_quant": self._active_kv_quant if running else None,
            "active_flash_attn": self._active_flash_attn if running else None,
            "active_preset_id": self._active_preset_id if (running or ext) else "",
            "active_preset_name": self._active_preset_name if (running or ext) else "",
            "active_sampling": dict(self._active_sampling) if (running or ext) else {},
            "last_error": self._last_error,
        }

    def _cleanup_handles(self) -> None:
        if self._log_fh:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
        self._proc = None
        self._port = None
        self._ready = False

    def stop(self) -> None:
        with self._lock:
            self._unloading = True
            self._loading = False
            self._loading_target = None
            try:
                kill_proc_tree(self._proc, wait_timeout=1.5)
                self._cleanup_handles()
                self._active_model_path = None
                self._active_mmproj_path = None
                self._active_context = None
                self._active_gpu_layers = None
                self._active_kv_quant = "q8_0"
                self._active_flash_attn = True
                self._active_preset_id = ""
                self._active_preset_name = ""
                self._active_sampling = {}
            finally:
                self._unloading = False

    def _detect_flash_attn_cli_style(self, bin_path: str) -> str:
        cached = self._fa_mode_cache.get(bin_path)
        if cached:
            return cached
        style = "arg"
        try:
            proc = subprocess.run(
                [bin_path, "--help"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            txt = ((proc.stdout or "") + "\n" + (proc.stderr or "")).lower()
            if "-fa" in txt or "--flash-attn" in txt:
                if "on|off|auto" in txt or "[on|off" in txt or "--flash-attn [" in txt:
                    style = "arg"
                else:
                    style = "bool"
        except Exception:
            style = "arg"
        self._fa_mode_cache[bin_path] = style
        return style

    def capture_active_spec(self) -> dict[str, Any] | None:
        with self._lock:
            if (
                self._proc
                and self._proc.poll() is None
                and self._ready
                and self._active_model_path
            ):
                return {
                    "model_path": self._active_model_path,
                    "mmproj_path": self._active_mmproj_path,
                    "context_size": int(self._active_context or 16384),
                    "gpu_layers": int(self._active_gpu_layers if self._active_gpu_layers is not None else 999),
                    "kv_quant": self._active_kv_quant or "q8_0",
                    "flash_attn": self._active_flash_attn,
                    "active_preset_id": self._active_preset_id,
                    "active_preset_name": self._active_preset_name,
                    "sampling": dict(self._active_sampling),
                }
        return None

    def restore_spec(self, spec: dict[str, Any] | None) -> dict[str, Any] | None:
        if not spec or not spec.get("model_path"):
            return None
        return self.start_model(
            model_path=str(spec["model_path"]),
            mmproj_path=spec.get("mmproj_path"),
            context_size=int(spec.get("context_size") or 16384),
            gpu_layers=int(spec.get("gpu_layers") if spec.get("gpu_layers") is not None else 999),
            kv_quant=str(spec.get("kv_quant") or "q8_0"),
            flash_attn=bool(spec.get("flash_attn", True)),
            active_preset_id=str(spec.get("active_preset_id") or ""),
            active_preset_name=str(spec.get("active_preset_name") or ""),
            sampling=dict(spec.get("sampling") or {}),
        )

    def update_active_preset_runtime(
        self,
        *,
        preset_id: str = "",
        preset_name: str = "",
        sampling: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._active_preset_id = preset_id
            self._active_preset_name = preset_name
            self._active_sampling = dict(sampling or {})

    def start_model(
        self,
        *,
        model_path: str,
        mmproj_path: str | None = None,
        context_size: int = 16384,
        gpu_layers: int = 999,
        kv_quant: str = "q8_0",
        flash_attn: bool = True,
        active_preset_id: str = "",
        active_preset_name: str = "",
        sampling: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ext = (self.config.get().get("external_base_url") or "").strip().rstrip("/")
        if ext:
            self._active_model_path = model_path
            self._active_mmproj_path = mmproj_path
            self._active_preset_id = active_preset_id
            self._active_preset_name = active_preset_name
            self._active_sampling = dict(sampling or {})
            return self.status()

        bin_path = self.get_binary_path()
        if not bin_path:
            raise FileNotFoundError(
                "Engine binary not found. Download and extract it in Settings -> GPU & Engine."
            )

        model = Path(model_path)
        if not model.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        mmproj_file: Path | None = None
        if mmproj_path:
            cand = Path(mmproj_path)
            if cand.exists():
                mmproj_file = cand

        with self._lock:
            # Reuse if exact same engine & memory configuration is already healthy (update sampling preset immediately!)
            if (
                self._proc
                and self._proc.poll() is None
                and self._active_model_path == str(model)
                and self._active_mmproj_path == (str(mmproj_file) if mmproj_file else None)
                and self._active_context == context_size
                and self._active_gpu_layers == gpu_layers
                and self._active_kv_quant == (kv_quant or "q8_0")
                and self._active_flash_attn == bool(flash_attn)
            ):
                self._active_preset_id = active_preset_id
                self._active_preset_name = active_preset_name
                self._active_sampling = dict(sampling or {})
                self._loading = False
                self._loading_target = None
                return self.status()
            self._loading = True
            self._loading_target = str(model)

        try:
            return self._start_model_process(
                bin_path=bin_path,
                model=model,
                mmproj_file=mmproj_file,
                context_size=context_size,
                gpu_layers=gpu_layers,
                kv_quant=kv_quant,
                flash_attn=flash_attn,
                active_preset_id=active_preset_id,
                active_preset_name=active_preset_name,
                sampling=sampling,
            )
        finally:
            with self._lock:
                self._loading = False
                self._loading_target = None

    def _start_model_process(
        self,
        *,
        bin_path: str,
        model: Path,
        mmproj_file: Path | None,
        context_size: int,
        gpu_layers: int,
        kv_quant: str,
        flash_attn: bool,
        active_preset_id: str,
        active_preset_name: str,
        sampling: dict[str, Any] | None,
    ) -> dict[str, Any]:
        self.stop()
        with self._lock:
            self._loading = True
            self._loading_target = str(model)
            port = _find_free_port()
            log_path = self.paths.logs_dir / "llama-server.log"
            # Rotate log if > 5 MB
            if log_path.exists() and log_path.stat().st_size > 5 * 1024 * 1024:
                log_path.unlink(missing_ok=True)
            log_fh = log_path.open("w", encoding="utf-8", errors="replace")

            cmd = [
                bin_path,
                "-m",
                str(model),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                str(context_size),
                "-ngl",
                str(gpu_layers),
                "--jinja",
            ]
            if mmproj_file:
                cmd.extend(["--mmproj", str(mmproj_file)])
            if kv_quant in ("q8_0", "q4_0"):
                cmd.extend(["-ctk", kv_quant, "-ctv", kv_quant])
            fa_style = self._detect_flash_attn_cli_style(bin_path)
            if fa_style == "arg":
                cmd.extend(["-fa", "on" if flash_attn else "off"])
            elif flash_attn:
                cmd.append("-fa")

            self._last_error = ""
            self._ready = False
            proc = subprocess.Popen(
                cmd,
                cwd=str(Path(bin_path).parent),
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._proc = proc
            self._log_fh = log_fh
            self._port = port
            self._active_model_path = str(model)
            self._active_mmproj_path = str(mmproj_file) if mmproj_file else None
            self._active_context = context_size
            self._active_gpu_layers = gpu_layers
            self._active_kv_quant = kv_quant or "q8_0"
            self._active_flash_attn = bool(flash_attn)
            self._active_preset_id = active_preset_id
            self._active_preset_name = active_preset_name
            self._active_sampling = dict(sampling or {})

        # Wait until llama-server /health AND /v1/models confirm model + mmproj finished loading
        deadline = time.time() + 180
        health_url = f"http://127.0.0.1:{port}/health"
        models_url = f"http://127.0.0.1:{port}/v1/models"
        while time.time() < deadline:
            if proc.poll() is not None:
                tail = self.read_recent_log(tail_lines=30)
                self._last_error = f"Engine failed to start (exit {proc.returncode}): {tail}"
                self.stop()
                raise RuntimeError(self._last_error)
            try:
                resp = httpx.get(health_url, timeout=2.0)
                if resp.status_code == 200:
                    m_resp = httpx.get(models_url, timeout=2.0)
                    if m_resp.status_code == 200:
                        with self._lock:
                            self._ready = True
                            self._loading = False
                            self._loading_target = None
                        return self.status()
            except httpx.HTTPError:
                pass
            time.sleep(0.6)

        self.stop()
        raise TimeoutError("Timed out waiting for model to load (180s). Check logs or try a smaller quantization.")

    def read_recent_log(self, tail_lines: int = 80) -> str:
        log_path = self.paths.logs_dir / "llama-server.log"
        if not log_path.exists():
            return "(No engine logs yet)"
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-tail_lines:])


def _download_and_extract(url: str, zip_dest: Path, target_dir: Path) -> None:
    with httpx.stream("GET", url, timeout=180, follow_redirects=True) as stream:
        stream.raise_for_status()
        with zip_dest.open("wb") as fh:
            for chunk in stream.iter_bytes(chunk_size=1024 * 256):
                fh.write(chunk)
    with zipfile.ZipFile(zip_dest, "r") as zf:
        zf.extractall(target_dir)
    zip_dest.unlink(missing_ok=True)


def _find_release_assets(releases: list[dict[str, Any]], variant: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    want = variant.lower()
    for release in releases:
        if release.get("draft"):
            continue
        assets = release.get("assets", [])
        win_zips = [
            a
            for a in assets
            if str(a.get("name", "")).lower().endswith(".zip")
            and "win" in str(a.get("name", "")).lower()
            and "x64" in str(a.get("name", "")).lower()
        ]
        if not win_zips:
            continue

        if want == "cuda":
            cuda_bins = [
                a
                for a in win_zips
                if "cuda" in a["name"].lower() and not a["name"].lower().startswith("cudart-")
            ]
            cand = next((a for a in cuda_bins if "12.4" in a["name"].lower()), None) or (cuda_bins[0] if cuda_bins else None)
            if cand:
                ver_hint = "12.4" if "12.4" in cand["name"].lower() else ("13.5" if "13.5" in cand["name"].lower() else "")
                cudarts = [a for a in win_zips if a["name"].lower().startswith("cudart-")]
                cudart_asset = (
                    next((a for a in cudarts if ver_hint and ver_hint in a["name"].lower()), None)
                    or (cudarts[0] if cudarts else None)
                )
                return release, cand, cudart_asset
        elif want == "vulkan":
            cand = next((a for a in win_zips if "vulkan" in a["name"].lower()), None)
            if cand:
                return release, cand, None
        elif want == "cpu":
            cand = next((a for a in win_zips if "cpu" in a["name"].lower() or "avx2" in a["name"].lower()), None)
            if cand:
                return release, cand, None
    return None, None, None


def get_llama_cpp_download_links(variant: str = "vulkan") -> dict[str, Any]:
    """Return direct download URLs for official Windows x64 llama.cpp binaries."""
    releases_page = "https://github.com/ggml-org/llama.cpp/releases"
    try:
        resp = httpx.get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15", timeout=6, follow_redirects=True)
        resp.raise_for_status()
        releases = resp.json()
        if not isinstance(releases, list):
            releases = [releases]
        rel, primary, extra = _find_release_assets(releases, variant)
        if rel and primary:
            return {
                "online": True,
                "tag": rel.get("tag_name", ""),
                "primary_name": primary["name"],
                "primary_url": primary["browser_download_url"],
                "extra_name": extra["name"] if extra else None,
                "extra_url": extra["browser_download_url"] if extra else None,
                "releases_url": releases_page,
            }
    except Exception:
        pass
    return {
        "online": False,
        "tag": None,
        "primary_name": None,
        "primary_url": None,
        "extra_name": None,
        "extra_url": None,
        "releases_url": releases_page,
    }


def install_llama_cpp_release(paths: AppPaths, config: ConfigManager, variant: str = "vulkan") -> dict[str, Any]:
    """Download official ggml-org/llama.cpp Windows x64 binary release into AppData/runtime."""
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
    resp = httpx.get(api_url, timeout=20, follow_redirects=True)
    resp.raise_for_status()
    releases = resp.json()
    if not isinstance(releases, list):
        releases = [releases]

    want = variant.lower()
    chosen_release, chosen, cudart_asset = _find_release_assets(releases, want)

    if not chosen or not chosen_release:
        raise RuntimeError(f"Could not find a Windows x64 '{variant}' package in recent llama.cpp releases.")

    target_dir = paths.runtime_dir / f"llama-{want}"
    target_dir.mkdir(parents=True, exist_ok=True)

    _download_and_extract(
        chosen["browser_download_url"],
        paths.runtime_dir / str(chosen["name"]),
        target_dir,
    )
    if cudart_asset:
        _download_and_extract(
            cudart_asset["browser_download_url"],
            paths.runtime_dir / str(cudart_asset["name"]),
            target_dir,
        )

    exe_found = None
    for candidate in target_dir.rglob("llama-server.exe"):
        exe_found = candidate
        break
    if not exe_found:
        raise RuntimeError("Archive extracted, but the engine binary was not found inside.")

    config.update({"llama_server_path": str(exe_found)})
    return {
        "tag": chosen_release.get("tag_name", "latest"),
        "asset": chosen["name"],
        "llama_server_path": str(exe_found),
    }
