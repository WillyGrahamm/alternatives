"""Configuration and AppData storage paths for Alternatives."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

APP_NAME = "Alternatives"
APP_VERSION = "1.0.0"


def get_install_info(paths: Any | None = None) -> dict[str, Any]:
    frozen = bool(getattr(sys, "frozen", False))
    install_dir = str(Path(sys.executable).resolve().parent if frozen else get_bundle_root().resolve())
    data_dir = str(paths.root) if paths is not None and hasattr(paths, "root") else str(get_app_data_dir())
    return {
        "name": APP_NAME,
        "version": APP_VERSION,
        "installed": frozen,
        "install_mode": "Installed" if frozen else "Development",
        "install_dir": install_dir,
        "data_dir": data_dir,
    }


def get_default_downloads_dir() -> Path:
    """Return default user Downloads directory cleanly with AppData fallback."""
    dl = Path.home() / "Downloads"
    if dl.exists() and dl.is_dir():
        return dl
    return get_app_data_dir() / "downloads"


def get_bundle_root() -> Path:
    """Return the root folder containing ui/ assets (works both frozen and in dev)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def get_app_data_dir() -> Path:
    """Resolve Windows AppData/Local/Alternatives (with safe cross-platform fallback)."""
    override = os.environ.get("ALTERNATIVES_DATA_DIR")
    if override:
        base = Path(override)
    elif os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            base = Path(local_app_data) / APP_NAME
        else:
            base = Path.home() / "AppData" / "Local" / APP_NAME
    else:
        base = Path.home() / ".local" / "share" / APP_NAME.lower()

    base.mkdir(parents=True, exist_ok=True)
    return base


def get_default_model_dirs() -> list[str]:
    candidates = [
        Path.home() / "Models",
        Path.home() / ".cache" / "lm-studio" / "models",
        Path.home() / "Downloads",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return [str(cand)]
    return [str(get_app_data_dir())]


class AppPaths:
    """Concrete subdirectories under %LOCALAPPDATA%/Alternatives."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_app_data_dir()).resolve()
        self.db_path = self.root / "history.db"
        self.uploads_dir = self.root / "uploads"
        self.logs_dir = self.root / "logs"
        self.runtime_dir = self.root / "runtime"
        self.comfyui_dir = self.root / "comfyui"
        self.audio_dir = self.root / "audio_runtime"
        self.stt_dir = self.root / "stt_runtime"
        self.browser_dir = self.root / "browser_runtime"
        self.forecast_dir = self.root / "forecast_runtime"
        self.snapshots_dir = self.root / "snapshots"
        self.startup_cache_path = self.root / "startup_cache.json"
        self.instance_path = self.root / "instance.json"
        self.config_path = self.root / "config.json"
        for d in (
            self.root,
            self.uploads_dir,
            self.logs_dir,
            self.runtime_dir,
            self.comfyui_dir,
            self.audio_dir,
            self.stt_dir,
            self.browser_dir,
            self.forecast_dir,
            self.snapshots_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG: dict[str, Any] = {
    "added_models": [],
    "model_dirs": [],
    "llama_server_path": "",
    "external_base_url": "",
    "default_context_size": 16384,
    "default_kv_quant": "q8_0",
    "default_flash_attn": True,
    "default_gpu_layers": "auto",
    "require_command_approval": True,
    "require_write_approval": False,
    "desktop_notifications": "background",
    "auto_delete_uploads_on_session_delete": True,
    "last_session_id": "",
    "t2i_enabled": False,
    "comfyui_dir": "",
    "comfyui_url": "http://127.0.0.1:8188",
    "comfyui_auto_extra_paths": True,
    "comfyui_checkpoints": [],
    "comfyui_loras": [],
    "comfyui_default_checkpoint": "",
    "comfyui_default_lora": "",
    "comfyui_default_lora_strength": 0.85,
    "comfyui_active_loras": [],
    "comfyui_enhance_prompt": False,
    "comfyui_default_negative": "low quality, blurry, watermark, deformed",
    "comfyui_default_width": 1024,
    "comfyui_default_height": 1024,
    "comfyui_default_steps": 25,
    "comfyui_default_cfg": 7.0,
    "comfyui_default_sampler": "euler",
    "comfyui_default_scheduler": "normal",
    "comfyui_ai_rules": "",
    "t2a_enabled": False,
    "t2a_backend": "auto",
    "t2a_url": "http://127.0.0.1:8880",
    "t2a_model": "kokoro",
    "t2a_voice": "af_alloy",
    "t2a_speed": 1.0,
    "t2a_piper_path": "",
    "t2a_piper_model": "",
    "t2a_runtime_dir": "",
    "t2a_voice_folders": [],
    "t2a_selected_bundle": "",
    "t2a_ref_audios": [],
    "t2a_selected_ref_audio": "",
    "embed_enabled": False,
    "embed_models": [],
    "embed_model_path": "",
    "embed_url": "",
    "embed_context_size": 2048,
    "stt_enabled": False,
    "stt_backend": "auto",
    "stt_url": "http://127.0.0.1:8881",
    "stt_runtime_dir": "",
    "stt_models": [],
    "stt_selected_model": "",
    "stt_language": "auto",
    "stt_auto_transcribe_uploads": True,
    "web_enabled": False,
    "web_mode": "auto",
    "web_runtime_dir": "",
    "web_allow_local": False,
    "web_headless": True,
    "web_max_chars": 12000,
    "ts_enabled": False,
    "ts_backend": "auto",
    "ts_model_id": "",
    "ts_runtime_dir": "",
    "ts_url": "",
    "ts_models": [],
    "ts_horizon": 16,
    "ts_context_len": 512,
    "plugin_memory_mode": "auto",
    "plugin_reload_llm_after": False,
    "user_first_name": "",
    "user_last_name": "",
    "onboarding_completed": False,
    "downloads_dir": "",
    "project_folders": {},
    "host": "127.0.0.1",
    "port": 8420,
}


class ConfigManager:
    """Read and persist config.json under AppData."""

    def __init__(self, paths: AppPaths | None = None) -> None:
        self.paths = paths or AppPaths()
        self._data: dict[str, Any] = {}
        self.load()

    def load(self) -> dict[str, Any]:
        cfg = dict(DEFAULT_CONFIG)
        if self.paths.config_path.exists():
            try:
                loaded = json.loads(self.paths.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg.update(loaded)
            except (OSError, json.JSONDecodeError):
                pass
        if not isinstance(cfg.get("project_folders"), dict):
            cfg["project_folders"] = {}
        else:
            cfg["project_folders"] = {
                str(k): dict(v)
                for k, v in cfg["project_folders"].items()
                if isinstance(k, str) and isinstance(v, dict)
            }
        if not cfg.get("ts_models") and str(cfg.get("ts_model_id") or "").strip() == "google/timesfm-2.5-200m-pytorch":
            cfg["ts_model_id"] = ""
        if str(cfg.get("ts_backend") or "").strip().lower() == "statistical":
            cfg["ts_backend"] = "auto"
        elif str(cfg.get("ts_backend") or "").strip().lower() in ("timesfm", "chronos"):
            cfg["ts_backend"] = "local"
        if not cfg.get("model_dirs"):
            cfg["model_dirs"] = get_default_model_dirs()
        if not cfg.get("comfyui_active_loras") and str(cfg.get("comfyui_default_lora") or "").strip():
            cfg["comfyui_active_loras"] = [
                {
                    "name": str(cfg["comfyui_default_lora"]).strip(),
                    "strength": float(cfg.get("comfyui_default_lora_strength") or 0.85),
                }
            ]
        self._data = cfg
        self.save()
        return self.get()

    def get(self) -> dict[str, Any]:
        out = dict(self._data)
        if isinstance(out.get("project_folders"), dict):
            out["project_folders"] = {
                str(k): dict(v)
                for k, v in out["project_folders"].items()
                if isinstance(v, dict)
            }
        return out

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        for key, value in patch.items():
            if key in DEFAULT_CONFIG:
                self._data[key] = value
        self.save()
        return dict(self._data)

    def save(self) -> None:
        self.paths.config_path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
