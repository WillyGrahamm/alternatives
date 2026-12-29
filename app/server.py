"""FastAPI server wiring hardware detection, user-added model registry, sandboxed agent, and UI."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .agent import AgentManager
from .audio import TextToAudioManager
from .browser import WebBrowserManager
from .comfyui import (
    ComfyUIManager,
    analyze_comfy_asset_target,
    build_txt2img_workflow,
    get_comfyui_download_links,
)
from .config import APP_VERSION, AppPaths, ConfigManager, get_bundle_root, get_default_downloads_dir, get_install_info
from .embeddings import EmbeddingManager, cosine_similarity
from .engine import LlamaEngineManager, get_llama_cpp_download_links, install_llama_cpp_release
from .forecast import TimeSeriesForecastManager
from .gguf_inspector import estimate_memory_fit, inspect_gguf_header
from .hardware import detect_hardware
from .models import (
    analyze_safetensors_file,
    evaluate_added_models,
    find_mmproj_candidates,
    make_model_id,
    normalize_model_preset,
    scan_models,
)
from .runtime_setup import kill_all_active_subprocesses, reset_shutdown_flag
from .sandbox import ProjectSandbox, validate_project_root
from .storage import StorageManager
from .stt import SpeechToTextManager
from .ui_packer import resolve_ui_asset
from .window_control import DesktopWindowController


class CreateSessionReq(BaseModel):
    mode: str = Field(..., pattern="^(chat|project)$")
    title: str | None = None
    project_root: str | None = None
    model_path: str | None = None
    mmproj_path: str | None = None


class AddModelReq(BaseModel):
    model_path: str
    mmproj_path: str | None = None
    name: str | None = None


class ProbeMmprojReq(BaseModel):
    model_path: str


class ImportFolderReq(BaseModel):
    folder_path: str


class UpdateModelReq(BaseModel):
    mmproj_path: str | None = None
    name: str | None = None
    presets: list[dict[str, Any]] | None = None
    active_preset_id: str | None = None


class LoadModelReq(BaseModel):
    model_path: str
    mmproj_path: str | None = None
    context_size: int = 16384
    gpu_layers: int | str = "auto"
    kv_quant: str = "q8_0"
    flash_attn: bool = True
    preset_id: str = ""
    preset_name: str = ""
    sampling: dict[str, Any] = Field(default_factory=dict)
    force: bool = False


class SetupRuntimeReq(BaseModel):
    packages: list[str] = Field(default_factory=list)


class SessionPatchReq(BaseModel):
    title: str | None = None
    pinned: bool | None = None
    archived: bool | None = None
    unread: bool | None = None


class ArchiveBulkReq(BaseModel):
    action: str = Field(..., pattern="^(restore|erase)$")
    session_ids: list[str] = Field(default_factory=list)


class UndoSessionReq(BaseModel):
    revert_files: bool = False


class OpenGuideReq(BaseModel):
    section: str = ""


class ComfyGenerateReq(BaseModel):
    checkpoint_name: str
    prompt: str
    negative_prompt: str = ""
    lora_name: str = ""
    lora_strength: float = 0.85
    loras: list[dict[str, Any]] = Field(default_factory=list)
    width: int = 1024
    height: int = 1024
    steps: int = 25
    cfg: float = 7.0
    sampler_name: str = "euler"
    scheduler: str = "normal"
    seed: int = -1


class ComfyAssetReq(BaseModel):
    action: str = Field(..., pattern="^(add|remove)$")
    kind: str = Field(..., pattern="^(checkpoint|lora)$")
    path: str


class ConfigPatchReq(BaseModel):
    model_dirs: list[str] | None = None
    llama_server_path: str | None = None
    external_base_url: str | None = None
    default_context_size: int | None = None
    default_kv_quant: str | None = None
    default_flash_attn: bool | None = None
    require_command_approval: bool | None = None
    require_write_approval: bool | None = None
    desktop_notifications: str | None = Field(default=None, pattern="^(off|background|always)$")
    auto_delete_uploads_on_session_delete: bool | None = None
    last_session_id: str | None = None
    t2i_enabled: bool | None = None
    comfyui_dir: str | None = None
    comfyui_url: str | None = None
    comfyui_auto_extra_paths: bool | None = None
    comfyui_checkpoints: list[str] | None = None
    comfyui_loras: list[str] | None = None
    comfyui_default_checkpoint: str | None = None
    comfyui_default_lora: str | None = None
    comfyui_default_lora_strength: float | None = None
    comfyui_active_loras: list[dict[str, Any]] | None = None
    comfyui_enhance_prompt: bool | None = None
    comfyui_default_negative: str | None = None
    comfyui_default_width: int | None = None
    comfyui_default_height: int | None = None
    comfyui_default_steps: int | None = None
    comfyui_default_cfg: float | None = None
    comfyui_default_sampler: str | None = None
    comfyui_default_scheduler: str | None = None
    comfyui_ai_rules: str | None = None
    t2a_enabled: bool | None = None
    t2a_backend: str | None = None
    t2a_url: str | None = None
    t2a_model: str | None = None
    t2a_voice: str | None = None
    t2a_speed: float | None = None
    t2a_piper_path: str | None = None
    t2a_piper_model: str | None = None
    t2a_runtime_dir: str | None = None
    t2a_voice_folders: list[str] | None = None
    t2a_selected_bundle: str | None = None
    t2a_ref_audios: list[str] | None = None
    t2a_selected_ref_audio: str | None = None
    embed_enabled: bool | None = None
    embed_models: list[str] | None = None
    embed_model_path: str | None = None
    embed_url: str | None = None
    embed_context_size: int | None = None
    stt_enabled: bool | None = None
    stt_backend: str | None = None
    stt_url: str | None = None
    stt_runtime_dir: str | None = None
    stt_models: list[str] | None = None
    stt_selected_model: str | None = None
    stt_language: str | None = None
    stt_auto_transcribe_uploads: bool | None = None
    web_enabled: bool | None = None
    web_mode: str | None = None
    web_runtime_dir: str | None = None
    web_allow_local: bool | None = None
    web_headless: bool | None = None
    web_max_chars: int | None = None
    ts_enabled: bool | None = None
    ts_backend: str | None = None
    ts_model_id: str | None = None
    ts_runtime_dir: str | None = None
    ts_url: str | None = None
    ts_models: list[str] | None = None
    ts_horizon: int | None = None
    ts_context_len: int | None = None
    plugin_memory_mode: str | None = None
    plugin_reload_llm_after: bool | None = None
    user_first_name: str | None = None
    user_last_name: str | None = None
    onboarding_completed: bool | None = None
    downloads_dir: str | None = None
    project_folders: dict[str, Any] | None = None


class SaveFileReq(BaseModel):
    url: str
    filename: str = ""


class ProjectFolderPatchReq(BaseModel):
    project_root: str
    name: str | None = None
    pinned: bool | None = None


class ProjectFolderDeleteReq(BaseModel):
    project_root: str


class AudioGenerateReq(BaseModel):
    text: str
    voice: str | None = None
    speed: float | None = None


class AudioAssetReq(BaseModel):
    action: str = Field(..., pattern="^(add|remove)$")
    kind: str = Field(default="bundle", pattern="^(bundle|ref_audio)$")
    path: str


class EmbedAssetReq(BaseModel):
    action: str = Field(..., pattern="^(add|remove)$")
    path: str


class SttAssetReq(BaseModel):
    action: str = Field(..., pattern="^(add|remove)$")
    path: str


class EmbedTextReq(BaseModel):
    texts: list[str] = Field(default_factory=list)


class WebTestReq(BaseModel):
    query_or_url: str
    interactive: bool = False
    open_browser: bool = False


class ForecastAssetReq(BaseModel):
    action: str = Field(..., pattern="^(add|remove)$")
    path: str


class ForecastRunReq(BaseModel):
    values: list[float] = Field(default_factory=list)
    horizon: int | None = None
    source_label: str = "input series"


class ChatTurnReq(BaseModel):
    message: str = ""
    attachments: list[dict[str, Any]] = Field(default_factory=list)


class ApprovalReq(BaseModel):
    approved: bool


class ClearCacheReq(BaseModel):
    target: str = "uploads_and_logs"


class DownloadEngineReq(BaseModel):
    variant: str = "vulkan"


class PickFileReq(BaseModel):
    title: str = "Select Model File (.gguf)"
    kind: str = "model"  # model | mmproj | executable


class WindowBoundsReq(BaseModel):
    x: int
    y: int
    width: int
    height: int


class AppContext:
    def __init__(self, data_dir: Path | None = None) -> None:
        reset_shutdown_flag()
        self._shutting_down = False
        self.paths = AppPaths(data_dir)
        self.config = ConfigManager(self.paths)
        self.storage = StorageManager(self.paths)
        self.engine = LlamaEngineManager(self.paths, self.config)
        self.comfyui = ComfyUIManager(self.paths, self.config)
        self.audio = TextToAudioManager(self.paths, self.config)
        self.embeddings = EmbeddingManager(self.paths, self.config, self.engine)
        self.stt = SpeechToTextManager(self.paths, self.config)
        self.browser = WebBrowserManager(self.paths, self.config)
        self.forecast = TimeSeriesForecastManager(self.paths, self.config)
        self.window_controller: DesktopWindowController | None = None
        self.agent = AgentManager(
            self.storage,
            self.engine,
            self.config,
            self.comfyui,
            self.audio,
            self.embeddings,
            self.stt,
            self.browser,
            self.forecast,
            notify_callback=self.emit_desktop_notification,
        )

    def emit_desktop_notification(self, payload: dict[str, Any]) -> dict[str, Any]:
        cfg = self.config.get()
        mode = str(cfg.get("desktop_notifications") or "background").strip().lower()
        if mode == "off":
            return {"ok": False, "sent": False, "reason": "disabled"}
        ctrl = self.window_controller
        if ctrl is None or ctrl.window is None:
            return {"ok": False, "sent": False, "reason": "no_desktop_window"}
        if mode == "background" and ctrl.is_foreground():
            return {"ok": False, "sent": False, "reason": "foreground"}
        return ctrl.send_notification(
            str(payload.get("title") or "alternatives"),
            str(payload.get("message") or ""),
            level=str(payload.get("level") or "info"),
        )

    def shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        try:
            self.agent.shutdown_all_runs()
        except Exception:
            pass
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [
                pool.submit(self.engine.stop),
                pool.submit(self.embeddings.stop),
                pool.submit(self.comfyui.stop),
                pool.submit(self.audio.kill_active_worker),
                pool.submit(self.forecast.kill_active_worker),
                pool.submit(kill_all_active_subprocesses),
            ]
            concurrent.futures.wait(futs, timeout=2.5)


def create_app(data_dir: Path | None = None) -> FastAPI:
    ctx = AppContext(data_dir=data_dir)
    app = FastAPI(title="Alternatives", version=APP_VERSION)
    app.state.ctx = ctx

    ui_dir = get_bundle_root() / "ui"

    def _resolved_downloads_dir(cfg: dict[str, Any]) -> Path:
        raw = str(cfg.get("downloads_dir") or "").strip().strip('"')
        target = Path(raw) if raw else get_default_downloads_dir()
        target.mkdir(parents=True, exist_ok=True)
        return target.resolve()

    def _serve_ui(rel_path: str, *, status_code: int = 200) -> Response:
        norm = rel_path.lstrip("/").replace("\\", "/")
        if norm and ".." not in Path(norm).parts and not getattr(sys, "frozen", False):
            root_ui = ui_dir.resolve()
            cand = (root_ui / norm).resolve()
            if cand.is_relative_to(root_ui) and cand.is_file():
                return FileResponse(str(cand), status_code=status_code)
        try:
            loaded = resolve_ui_asset(rel_path, dev_ui_dir=ui_dir)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if loaded is None:
            raise HTTPException(status_code=404, detail="UI asset not found")
        return Response(content=loaded[0], media_type=loaded[1], status_code=status_code)

    @app.get("/assets/{asset_path:path}")
    def get_ui_asset(asset_path: str) -> Response:
        return _serve_ui(asset_path)

    @app.exception_handler(StarletteHTTPException)
    async def custom_http_exception_handler(request: Request, exc: StarletteHTTPException) -> Any:
        if exc.status_code == 404 and not request.url.path.startswith("/api/"):
            try:
                return _serve_ui("404.html", status_code=404)
            except Exception:
                pass
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    def _evaluated_models_bundle() -> dict[str, Any]:
        cfg = ctx.config.get()
        eng = ctx.engine.status()
        hw = detect_hardware(eng.get("binary_path"))
        c_size = int(cfg.get("default_context_size", 16384))
        kv = str(cfg.get("default_kv_quant", "q8_0"))
        models = evaluate_added_models(
            cfg.get("added_models", []),
            hw,
            context_size=c_size,
            kv_quant=kv,
        )
        return {
            "models": models,
            "hardware": hw.to_dict(),
            "context_size": c_size,
            "kv_quant": kv,
        }

    def _models_signature(cfg: dict[str, Any]) -> list[Any]:
        c_size = int(cfg.get("default_context_size", 16384))
        kv = str(cfg.get("default_kv_quant", "q8_0"))
        sig_items: list[Any] = [c_size, kv]
        for entry in cfg.get("added_models") or []:
            mp = str(entry.get("model_path") or "")
            mm = str(entry.get("mmproj_path") or "")
            presets = entry.get("presets") or []
            ap = str(entry.get("active_preset_id") or "")
            mtime = 0.0
            try:
                p = Path(mp)
                if p.exists():
                    mtime = round(p.stat().st_mtime, 2)
            except OSError:
                pass
            sig_items.append([entry.get("id"), mp, mm, mtime, ap, len(presets), entry.get("name")])
        return sig_items

    def _read_startup_cache() -> dict[str, Any] | None:
        cp = ctx.paths.startup_cache_path
        try:
            if not cp.exists():
                return None
            raw = json.loads(cp.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except (OSError, ValueError):
            return None

    def _write_startup_cache(payload: dict[str, Any]) -> None:
        cp = ctx.paths.startup_cache_path
        try:
            tmp = cp.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(cp)
        except OSError:
            pass

    @app.get("/")
    def index() -> Response:
        resp = _serve_ui("index.html")
        try:
            onb_done = bool(ctx.config.get().get("onboarding_completed", False))
            resp.set_cookie("alt_onb", "1" if onb_done else "0", path="/", samesite="lax")
        except Exception:
            pass
        return resp

    @app.get("/guide")
    def guide_page() -> Response:
        return _serve_ui("guide.html")

    @app.get("/welcome")
    def welcome_page() -> Response:
        return _serve_ui("index.html")

    @app.get("/api/welcome-suggestion")
    def get_welcome_suggestion(generate: bool = False) -> dict[str, Any]:
        """Return topic-aware personalized welcome heading (optionally enriched by active idle LLM)."""
        cfg = ctx.config.get()
        first_name = str(cfg.get("user_first_name") or "").strip()
        last_name = str(cfg.get("user_last_name") or "").strip()
        sessions = ctx.storage.list_sessions(archived=False)[:18]
        titles_low = " ".join(str(s.get("title") or "").lower() for s in sessions)
        proj_count = sum(1 for s in sessions if s.get("mode") == "project")

        topic = "general"
        scores = {
            "forecast": sum(titles_low.count(k) for k in ("predict", "forecast", "timesfm", "chronos", "trend", "sales", "csv")),
            "image": sum(titles_low.count(k) for k in ("image", "comfy", "lora", "flux", "draw", "render", "art")),
            "audio": sum(titles_low.count(k) for k in ("audio", "voice", "speech", "whisper", "transcribe", "stt")),
            "web": sum(titles_low.count(k) for k in ("web", "search", "news", "url", "scrape", "browse")),
            "code": proj_count + sum(titles_low.count(k) for k in ("code", "bug", "app", "api", "fix", "build", "repo")),
        }
        best_topic, best_score = max(scores.items(), key=lambda kv: kv[1])
        if best_score > 0:
            topic = best_topic

        suffix = f", {first_name}" if first_name else ""
        fallback_by_topic = {
            "forecast": f"What are we gonna predict today{suffix}?",
            "image": f"What visual are we creating today{suffix}?",
            "audio": f"What should we voice or transcribe today{suffix}?",
            "web": f"What are we researching today{suffix}?",
            "code": f"What are we gonna build today{suffix}?",
            "general": f"What should we explore today{suffix}?",
        }
        ai_line = ""
        base_url = ctx.engine.get_base_url()
        if generate and base_url and sessions:
            sample_titles = [str(s.get("title") or "").strip() for s in sessions[:6] if s.get("title")]
            if sample_titles:
                try:
                    import httpx

                    prompt = (
                        "Write ONE very short warm workspace greeting question (5 to 10 words max, "
                        "ending with ?, no quotes, no emojis, English) inspired by the user's recent topics: "
                        + "; ".join(sample_titles[:5])
                        + (f". Address user by first name '{first_name}'." if first_name else ".")
                    )
                    r = httpx.post(
                        f"{base_url.rstrip('/')}/v1/chat/completions",
                        json={
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 28,
                            "temperature": 0.7,
                        },
                        timeout=4.0,
                    )
                    if r.status_code == 200:
                        cand = (
                            r.json()
                            .get("choices", [{}])[0]
                            .get("message", {})
                            .get("content", "")
                            .strip()
                            .splitlines()[0]
                            .strip('"\' ')
                        )
                        if 8 <= len(cand) <= 84:
                            ai_line = cand
                except Exception:
                    ai_line = ""

        return {
            "first_name": first_name,
            "last_name": last_name,
            "topic": topic,
            "heading": ai_line or fallback_by_topic[topic],
            "ai_generated": bool(ai_line),
        }

    @app.post("/api/guide/open")
    def open_guide(request: Request, req: OpenGuideReq | None = None) -> dict[str, Any]:
        sec = "".join(ch for ch in (req.section if req else "") if ch.isalnum() or ch in ("-", "_"))
        base = str(request.base_url).rstrip("/")
        url = f"{base}/guide#{sec}" if sec else f"{base}/guide"
        try:
            webbrowser.open(url)
        except Exception:
            pass
        return {"ok": True, "url": url}

    def _window_ctrl() -> DesktopWindowController:
        ctrl = getattr(app.state, "window_controller", None)
        if ctrl is not None:
            return ctrl
        win = getattr(app.state, "webview_window", None)
        return DesktopWindowController(win, frameless=bool(win is not None))

    def _annotate_sessions(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in items:
            copy_s = dict(s)
            copy_s["is_running"] = ctx.agent.has_active_run(s["id"])
            out.append(copy_s)
        return out

    def _build_resumed_session(cfg: dict[str, Any], active_sessions: list[dict[str, Any]]) -> dict[str, Any] | None:
        rid = str(cfg.get("last_session_id") or "").strip()
        if not rid or not any(s.get("id") == rid for s in active_sessions):
            return None
        sess = ctx.storage.get_session(rid)
        if not sess:
            return None
        return {
            "session": sess,
            "messages": ctx.storage.list_messages(rid),
            "active_run": ctx.agent.get_active_run_for_session(rid),
        }

    @app.get("/api/bootstrap")
    def bootstrap(fast: bool = False) -> dict[str, Any]:
        cfg = ctx.config.get()
        eng = ctx.engine.status()
        active_sessions = _annotate_sessions(ctx.storage.list_sessions(archived=False))
        archived_sessions = ctx.storage.list_sessions(archived=True)
        resumed = _build_resumed_session(cfg, active_sessions)
        cur_sig = _models_signature(cfg)

        if fast:
            cached = _read_startup_cache()
            if (
                cached
                and cached.get("models_sig") == cur_sig
                and isinstance(cached.get("hardware"), dict)
                and isinstance(cached.get("models"), list)
                and isinstance(cached.get("cache"), dict)
            ):
                return {
                    "version": APP_VERSION,
                    "install_info": get_install_info(ctx.paths),
                    "downloads_dir": str(_resolved_downloads_dir(cfg)),
                    "config": cfg,
                    "hardware": cached["hardware"],
                    "models": cached["models"],
                    "engine": eng,
                    "comfyui": cached.get("comfyui") or {"enabled": bool(cfg.get("t2i_enabled", False)), "running": False, "deferred": True},
                    "audio": cached.get("audio") or {"enabled": bool(cfg.get("t2a_enabled", False)), "ready": False, "deferred": True},
                    "embeddings": cached.get("embeddings") or {"enabled": bool(cfg.get("embed_enabled", False)), "running": False, "deferred": True},
                    "stt": cached.get("stt") or {"enabled": bool(cfg.get("stt_enabled", False)), "ready": False, "deferred": True},
                    "web": cached.get("web") or {"enabled": bool(cfg.get("web_enabled", False)), "ready": True, "deferred": True},
                    "forecast": cached.get("forecast") or {"enabled": bool(cfg.get("ts_enabled", False)), "ready": False, "deferred": True},
                    "cache": cached["cache"],
                    "sessions": active_sessions,
                    "archived_count": len(archived_sessions),
                    "resumed_session": resumed,
                    "window": _window_ctrl().get_state(),
                    "fast_cached": True,
                }

        model_bundle = _evaluated_models_bundle()
        comfy_st = ctx.comfyui.status()
        audio_st = ctx.audio.status()
        embed_st = ctx.embeddings.status()
        stt_st = ctx.stt.status()
        web_st = ctx.browser.status()
        forecast_st = ctx.forecast.status()
        cache_st = ctx.storage.get_cache_stats()

        _write_startup_cache(
            {
                "models_sig": cur_sig,
                "hardware": model_bundle["hardware"],
                "models": model_bundle["models"],
                "cache": cache_st,
                "comfyui": comfy_st,
                "audio": audio_st,
                "embeddings": embed_st,
                "stt": stt_st,
                "web": web_st,
                "forecast": forecast_st,
                "updated_at": time.time(),
            }
        )

        return {
            "version": APP_VERSION,
            "install_info": get_install_info(ctx.paths),
            "downloads_dir": str(_resolved_downloads_dir(cfg)),
            "config": cfg,
            "hardware": model_bundle["hardware"],
            "models": model_bundle["models"],
            "engine": eng,
            "comfyui": comfy_st,
            "audio": audio_st,
            "embeddings": embed_st,
            "stt": stt_st,
            "web": web_st,
            "forecast": forecast_st,
            "cache": cache_st,
            "sessions": active_sessions,
            "archived_count": len(archived_sessions),
            "resumed_session": resumed,
            "window": _window_ctrl().get_state(),
            "fast_cached": False,
        }

    @app.get("/api/bootstrap/deferred")
    def bootstrap_deferred() -> dict[str, Any]:
        """Refresh hardware, model evaluations, cache stats, and startup_cache.json in background after initial paint."""
        cfg = ctx.config.get()
        eng = ctx.engine.status()
        model_bundle = _evaluated_models_bundle()
        cache_st = ctx.storage.get_cache_stats()
        comfy_st = ctx.comfyui.status()
        audio_st = ctx.audio.status()
        embed_st = ctx.embeddings.status()
        stt_st = ctx.stt.status()
        web_st = ctx.browser.status()
        forecast_st = ctx.forecast.status()
        _write_startup_cache(
            {
                "models_sig": _models_signature(cfg),
                "hardware": model_bundle["hardware"],
                "models": model_bundle["models"],
                "cache": cache_st,
                "comfyui": comfy_st,
                "audio": audio_st,
                "embeddings": embed_st,
                "stt": stt_st,
                "web": web_st,
                "forecast": forecast_st,
                "updated_at": time.time(),
            }
        )
        return {
            "version": APP_VERSION,
            "install_info": get_install_info(ctx.paths),
            "downloads_dir": str(_resolved_downloads_dir(cfg)),
            "hardware": model_bundle["hardware"],
            "models": model_bundle["models"],
            "engine": eng,
            "cache": cache_st,
            "comfyui": comfy_st,
            "audio": audio_st,
            "embeddings": embed_st,
            "stt": stt_st,
            "web": web_st,
            "forecast": forecast_st,
        }

    @app.get("/api/hardware")
    def get_hardware() -> dict[str, Any]:
        eng = ctx.engine.status()
        return detect_hardware(eng.get("binary_path")).to_dict()

    @app.get("/api/models")
    def list_models(context_size: int | None = None, kv_quant: str | None = None) -> dict[str, Any]:
        cfg = ctx.config.get()
        eng = ctx.engine.status()
        hw = detect_hardware(eng.get("binary_path"))
        c_size = context_size or int(cfg.get("default_context_size", 16384))
        kv = kv_quant or str(cfg.get("default_kv_quant", "q8_0"))
        models = evaluate_added_models(cfg.get("added_models", []), hw, context_size=c_size, kv_quant=kv)
        return {
            "models": models,
            "hardware": hw.to_dict(),
            "context_size": c_size,
            "kv_quant": kv,
        }

    @app.post("/api/models/probe-mmproj")
    def probe_mmproj(req: ProbeMmprojReq) -> dict[str, Any]:
        raw_path = req.model_path.strip().strip('"')
        if not raw_path:
            return {"candidates": [], "best_match": None}
        model_file = Path(raw_path)
        if not model_file.exists() or not model_file.is_file() or model_file.suffix.lower() != ".gguf":
            return {"candidates": [], "best_match": None}
        cands = find_mmproj_candidates(model_file)
        return {
            "candidates": [c.to_dict() for c in cands],
            "best_match": cands[0].to_dict() if cands else None,
        }

    @app.post("/api/models/add")
    def add_model(req: AddModelReq) -> dict[str, Any]:
        raw_path = req.model_path.strip().strip('"')
        if not raw_path:
            raise HTTPException(status_code=400, detail="Model file path cannot be empty.")
        model_file = Path(raw_path)
        if not model_file.exists() or not model_file.is_file():
            raise HTTPException(status_code=404, detail=f"Model file not found: {raw_path}")

        if model_file.suffix.lower() == ".gguf":
            meta = inspect_gguf_header(model_file)
            if meta.valid and (meta.architecture == "clip" or meta.model_type == "mmproj"):
                raise HTTPException(
                    status_code=400,
                    detail="This file is a vision adapter (mmproj / clip), not a main model. Add the main model first, then attach mmproj on its row.",
                )
        if "mmproj" in model_file.name.lower() and model_file.suffix.lower() == ".gguf":
            raise HTTPException(
                status_code=400,
                detail="An mmproj file is a vision adapter. Add the main model first, then click '+ Add mmproj' on that model.",
            )
        if model_file.suffix.lower() == ".safetensors":
            sf_info = analyze_safetensors_file(model_file)
            role = sf_info.get("role", "unknown")
            if role == "lora":
                raise HTTPException(
                    status_code=400,
                    detail="Detected a LoRA .safetensors adapter. Keep your file where it is and add it under Plugins -> Text to Image -> LoRAs instead.",
                )
            if role == "audio":
                raise HTTPException(
                    status_code=400,
                    detail="Detected an audio/voice model weight. Keep your file where it is and add it under Plugins -> Text to Audio instead.",
                )

        mmproj_path = req.mmproj_path.strip().strip('"') if req.mmproj_path else ""

        cfg = ctx.config.get()
        existing: list[dict[str, Any]] = list(cfg.get("added_models", []))
        resolved_norm = str(model_file.resolve()).lower()
        new_id = make_model_id(model_file.resolve())
        record = {
            "id": new_id,
            "name": (req.name or "").strip() or model_file.name,
            "model_path": str(model_file.resolve()),
            "mmproj_path": mmproj_path,
        }
        updated_list = [m for m in existing if str(Path(m.get("model_path", "")).resolve()).lower() != resolved_norm]
        updated_list.append(record)
        ctx.config.update({"added_models": updated_list})
        bundle = _evaluated_models_bundle()
        added_eval = next((m for m in bundle["models"] if m["id"] == new_id), record)
        return {"added": added_eval, **bundle}

    @app.post("/api/models/import-folder")
    def import_models_from_folder(req: ImportFolderReq) -> dict[str, Any]:
        folder = Path(req.folder_path.strip().strip('"'))
        if not folder.exists() or not folder.is_dir():
            raise HTTPException(status_code=404, detail=f"Folder not found: {req.folder_path}")

        eng = ctx.engine.status()
        hw = detect_hardware(eng.get("binary_path"))
        scanned = scan_models([str(folder)], hw)
        cfg = ctx.config.get()
        existing: list[dict[str, Any]] = list(cfg.get("added_models", []))
        seen_paths = {str(Path(m.get("model_path", "")).resolve()).lower() for m in existing if m.get("model_path")}

        added_count = 0
        already_count = 0
        skipped_loras = 0
        skipped_checkpoints = 0
        skipped_other = 0
        for m in scanned.get("models", []):
            p_obj = Path(m["path"]).resolve()
            p = str(p_obj)
            if m.get("format") != "gguf":
                if p_obj.suffix.lower() == ".safetensors":
                    role = analyze_safetensors_file(p_obj).get("role", "unknown")
                    if role == "lora":
                        skipped_loras += 1
                    elif role == "checkpoint":
                        skipped_checkpoints += 1
                    else:
                        skipped_other += 1
                else:
                    skipped_other += 1
                continue
            if not m.get("runnable"):
                skipped_other += 1
                continue
            if p.lower() in seen_paths:
                already_count += 1
                continue
            seen_paths.add(p.lower())
            existing.append(
                {
                    "id": m["id"],
                    "name": m["name"],
                    "model_path": p,
                    "mmproj_path": m.get("mmproj_path") or "",
                }
            )
            added_count += 1

        ctx.config.update({"added_models": existing})
        skipped_parts: list[str] = []
        if skipped_loras:
            skipped_parts.append(f"{skipped_loras} LoRA")
        if skipped_checkpoints:
            skipped_parts.append(f"{skipped_checkpoints} checkpoint")
        if skipped_other:
            skipped_parts.append(f"{skipped_other} non-GGUF")
        summary = f"Folder analyzed: added {added_count} GGUF model(s)"
        if already_count:
            summary += f", {already_count} already listed"
        if skipped_parts:
            summary += f"; skipped {', '.join(skipped_parts)} file(s) so non-LLM weights are not mixed into Models"
        summary += "."
        return {
            "added_count": added_count,
            "analysis": {
                "gguf_added": added_count,
                "gguf_existing": already_count,
                "skipped_loras": skipped_loras,
                "skipped_checkpoints": skipped_checkpoints,
                "skipped_other": skipped_other,
                "summary": summary,
            },
            **_evaluated_models_bundle(),
        }

    @app.patch("/api/models/{model_id}")
    def update_added_model(model_id: str, req: UpdateModelReq) -> dict[str, Any]:
        cfg = ctx.config.get()
        existing: list[dict[str, Any]] = list(cfg.get("added_models", []))
        found = False
        for item in existing:
            if item.get("id") == model_id:
                found = True
                if req.mmproj_path is not None:
                    mp_str = req.mmproj_path.strip().strip('"')
                    if mp_str:
                        mp_file = Path(mp_str)
                        if not mp_file.exists() or not mp_file.is_file():
                            raise HTTPException(status_code=404, detail=f"mmproj file not found: {mp_str}")
                        if mp_file.suffix.lower() != ".gguf":
                            raise HTTPException(status_code=400, detail="mmproj file must be in .gguf format.")
                        mp_meta = inspect_gguf_header(mp_file)
                        if mp_meta.valid and mp_meta.architecture != "clip" and mp_meta.model_type != "mmproj" and "mmproj" not in mp_file.name.lower():
                            raise HTTPException(
                                status_code=400,
                                detail=f"This file appears to be '{mp_meta.architecture}' ({mp_meta.model_type}), not a vision mmproj (clip) adapter.",
                            )
                        item["mmproj_path"] = str(mp_file.resolve())
                    else:
                        item["mmproj_path"] = ""
                if req.name is not None and req.name.strip():
                    item["name"] = req.name.strip()
                if req.presets is not None:
                    norm_presets = [
                        normalize_model_preset(p, idx)
                        for idx, p in enumerate(req.presets)
                        if isinstance(p, dict)
                    ]
                    item["presets"] = norm_presets
                cur_presets = list(item.get("presets") or [])
                if req.active_preset_id is not None:
                    req_pid = req.active_preset_id.strip()
                    if cur_presets and any(p.get("id") == req_pid for p in cur_presets):
                        item["active_preset_id"] = req_pid
                    elif not cur_presets:
                        item["active_preset_id"] = ""
                elif cur_presets and not any(p.get("id") == item.get("active_preset_id") for p in cur_presets):
                    item["active_preset_id"] = cur_presets[0]["id"]
                elif not cur_presets:
                    item["active_preset_id"] = ""

                # If updating the currently running model's active preset/sampling, sync runtime immediately
                cur_eng = ctx.engine.status()
                active_mp = str(cur_eng.get("active_model_path") or "").lower()
                item_mp = str(Path(item.get("model_path", "")).resolve()).lower() if item.get("model_path") else ""
                if active_mp and item_mp and active_mp == item_mp:
                    sel_p = next((p for p in cur_presets if p.get("id") == item.get("active_preset_id")), None)
                    ctx.engine.update_active_preset_runtime(
                        preset_id=sel_p["id"] if sel_p else "",
                        preset_name=sel_p["name"] if sel_p else "",
                        sampling=(
                            {
                                "temperature": sel_p["temperature"],
                                "min_p": sel_p["min_p"],
                                "repeat_penalty": sel_p["repeat_penalty"],
                                "max_tokens": sel_p["max_tokens"],
                                "reasoning_effort": sel_p["reasoning_effort"],
                            }
                            if sel_p
                            else {}
                        ),
                    )
                break
        if not found:
            raise HTTPException(status_code=404, detail="Model not found in list.")
        ctx.config.update({"added_models": existing})
        return _evaluated_models_bundle()

    @app.delete("/api/models/{model_id}")
    def remove_added_model(model_id: str) -> dict[str, Any]:
        cfg = ctx.config.get()
        existing: list[dict[str, Any]] = list(cfg.get("added_models", []))
        updated = [m for m in existing if m.get("id") != model_id]
        if len(updated) == len(existing):
            raise HTTPException(status_code=404, detail="Model not found in list.")
        ctx.config.update({"added_models": updated})
        return _evaluated_models_bundle()

    @app.post("/api/models/load")
    def load_model(req: LoadModelReq) -> dict[str, Any]:
        model_file = Path(req.model_path)
        if not model_file.exists() or not model_file.is_file():
            raise HTTPException(status_code=404, detail=f"Model file not found: {req.model_path}")
        if model_file.suffix.lower() != ".gguf":
            raise HTTPException(status_code=400, detail="Only .gguf model files are supported by the LLM engine.")

        mmproj_bytes = 0
        mmproj_path = req.mmproj_path or None
        if mmproj_path:
            mp = Path(mmproj_path)
            if not mp.exists():
                raise HTTPException(status_code=404, detail=f"mmproj file not found: {mmproj_path}")
            mmproj_bytes = mp.stat().st_size

        eng = ctx.engine.status()
        hw = detect_hardware(eng.get("binary_path"))
        meta = inspect_gguf_header(model_file)
        if not meta.valid:
            raise HTTPException(status_code=400, detail=f"Invalid GGUF file: {meta.error}")

        est = estimate_memory_fit(
            model_size_bytes=model_file.stat().st_size,
            mmproj_size_bytes=mmproj_bytes,
            meta=meta,
            hardware=hw,
            context_size=req.context_size,
            kv_quant=req.kv_quant,
        )

        if isinstance(req.gpu_layers, int):
            ngl = req.gpu_layers
        elif str(req.gpu_layers).isdigit():
            ngl = int(req.gpu_layers)
        else:
            ngl = est.recommended_gpu_layers

        try:
            status = ctx.engine.start_model(
                model_path=str(model_file),
                mmproj_path=mmproj_path,
                context_size=req.context_size,
                gpu_layers=ngl,
                kv_quant=req.kv_quant,
                flash_attn=req.flash_attn,
                active_preset_id=req.preset_id,
                active_preset_name=req.preset_name,
                sampling=req.sampling,
            )
            return {"engine": status, "estimate": est.to_dict()}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/models/stop")
    def stop_model() -> dict[str, Any]:
        ctx.engine.stop()
        return {"engine": ctx.engine.status()}

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return ctx.config.get()

    @app.patch("/api/config")
    def patch_config(req: ConfigPatchReq) -> dict[str, Any]:
        patch = {k: v for k, v in req.model_dump().items() if v is not None}

        # Guard: active/running plugins cannot be turned off until stopped
        if patch.get("t2i_enabled") is False:
            c_st = ctx.comfyui.status()
            if c_st.get("starting") or (c_st.get("running") and c_st.get("managed")):
                raise HTTPException(
                    status_code=400,
                    detail="Cannot turn off Text to Image while ComfyUI server is running. Stop the server first.",
                )
        if patch.get("embed_enabled") is False:
            e_st = ctx.embeddings.status()
            if e_st.get("running") and e_st.get("mode") == "managed":
                raise HTTPException(
                    status_code=400,
                    detail="Cannot turn off Text Embedding while the embedding server is running. Stop the server first.",
                )
        if patch.get("t2a_enabled") is False:
            a_st = ctx.audio.status()
            if a_st.get("busy"):
                raise HTTPException(
                    status_code=400,
                    detail="Cannot turn off Text to Audio while audio generation or setup is running.",
                )
        if patch.get("stt_enabled") is False:
            s_st = ctx.stt.status()
            if s_st.get("busy"):
                raise HTTPException(
                    status_code=400,
                    detail="Cannot turn off Audio to Text while transcription or setup is running.",
                )
        if patch.get("web_enabled") is False:
            w_st = ctx.browser.status()
            if w_st.get("busy"):
                raise HTTPException(
                    status_code=400,
                    detail="Cannot turn off Web Browser while web browsing or setup is running.",
                )
        if patch.get("ts_enabled") is False:
            f_st = ctx.forecast.status()
            if f_st.get("busy"):
                raise HTTPException(
                    status_code=400,
                    detail="Cannot turn off Time-Series Prediction while forecasting or setup is running.",
                )
        if patch.get("t2a_enabled") is False or "t2a_selected_bundle" in patch or "t2a_runtime_dir" in patch:
            ctx.audio.unload_worker()
        if patch.get("ts_enabled") is False or "ts_model_id" in patch or "ts_runtime_dir" in patch or "ts_backend" in patch:
            ctx.forecast.unload_worker()

        if "model_dirs" in patch:
            cleaned = [d.strip() for d in patch["model_dirs"] if d and d.strip()]
            patch["model_dirs"] = cleaned
        if "comfyui_active_loras" in patch:
            sanitized_loras: list[dict[str, Any]] = []
            seen_names: set[str] = set()
            for entry in patch["comfyui_active_loras"]:
                if not isinstance(entry, dict):
                    continue
                lname = str(entry.get("name") or "").strip()
                if not lname or lname.lower() in seen_names:
                    continue
                seen_names.add(lname.lower())
                strength = max(-2.0, min(2.0, float(entry.get("strength", 0.85))))
                sanitized_loras.append({"name": lname, "strength": round(strength, 2)})
            patch["comfyui_active_loras"] = sanitized_loras
            patch["comfyui_default_lora"] = sanitized_loras[0]["name"] if sanitized_loras else ""
            patch["comfyui_default_lora_strength"] = sanitized_loras[0]["strength"] if sanitized_loras else 0.85
        elif "comfyui_default_lora" in patch:
            cur_cfg = ctx.config.get()
            lname = str(patch["comfyui_default_lora"] or "").strip()
            strength = float(patch.get("comfyui_default_lora_strength", cur_cfg.get("comfyui_default_lora_strength") or 0.85))
            patch["comfyui_active_loras"] = (
                [{"name": lname, "strength": round(strength, 2)}] if lname else []
            )
        return ctx.config.update(patch)

    @app.get("/api/engine/status")
    def engine_status() -> dict[str, Any]:
        return ctx.engine.status()

    @app.get("/api/engine/logs")
    def engine_logs() -> dict[str, Any]:
        return {"log": ctx.engine.read_recent_log(tail_lines=120)}

    @app.get("/api/engine/download-links")
    def engine_download_links(variant: str = "vulkan") -> dict[str, Any]:
        return {
            **get_llama_cpp_download_links(variant),
            "runtime_dir": str(ctx.paths.runtime_dir),
        }

    @app.post("/api/engine/open-runtime")
    def open_runtime_folder() -> dict[str, Any]:
        ctx.paths.runtime_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(ctx.paths.runtime_dir))  # type: ignore[attr-defined]
        return {"runtime_dir": str(ctx.paths.runtime_dir)}

    @app.post("/api/engine/download")
    def engine_download(req: DownloadEngineReq) -> dict[str, Any]:
        try:
            info = install_llama_cpp_release(ctx.paths, ctx.config, variant=req.variant)
            return {"installed": info, "engine": ctx.engine.status()}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/cache")
    def cache_stats() -> dict[str, Any]:
        return ctx.storage.get_cache_stats()

    @app.post("/api/cache/clear")
    def cache_clear(req: ClearCacheReq) -> dict[str, Any]:
        if req.target == "all":
            ctx.config.update({"last_session_id": ""})
        return ctx.storage.clear_cache(req.target)

    @app.post("/api/pick-folder")
    def pick_folder() -> dict[str, Any]:
        """Open native folder picker dialog on desktop when available."""
        win = getattr(app.state, "webview_window", None)
        if win is not None:
            try:
                import webview

                picked = win.create_file_dialog(webview.FOLDER_DIALOG)
                if picked and len(picked) > 0:
                    return {"path": str(picked[0])}
                return {"path": None}
            except Exception:
                pass
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askdirectory(title="Select Project Folder (Sandbox)")
            root.destroy()
            return {"path": selected or None}
        except Exception as exc:
            return {"path": None, "note": f"Folder picker unavailable ({exc}); enter the path manually."}

    @app.post("/api/pick-file")
    def pick_file(req: PickFileReq) -> dict[str, Any]:
        """Open native file picker dialog for adding model / mmproj / executable files."""
        win = getattr(app.state, "webview_window", None)
        if req.kind == "executable":
            file_types = ("Executable (*.exe)", "All files (*.*)")
            tk_types = [("Executable", "*.exe"), ("All files", "*.*")]
        elif req.kind == "mmproj":
            file_types = ("GGUF mmproj (*.gguf)", "All files (*.*)")
            tk_types = [("GGUF Vision Projector", "*.gguf"), ("All files", "*.*")]
        elif req.kind == "diffusion":
            file_types = ("Diffusion Weights (*.safetensors;*.ckpt;*.pt)", "All files (*.*)")
            tk_types = [("Diffusion Weights", "*.safetensors *.ckpt *.pt"), ("All files", "*.*")]
        elif req.kind == "onnx":
            file_types = ("Voice Model (*.onnx)", "All files (*.*)")
            tk_types = [("Piper ONNX Voice", "*.onnx"), ("All files", "*.*")]
        elif req.kind == "gguf":
            file_types = ("GGUF Model (*.gguf)", "All files (*.*)")
            tk_types = [("GGUF Model", "*.gguf"), ("All files", "*.*")]
        elif req.kind == "audio_model":
            file_types = ("Voice Model (*.onnx;*.safetensors;*.pt)", "All files (*.*)")
            tk_types = [("Voice Model", "*.onnx *.safetensors *.pt"), ("All files", "*.*")]
        elif req.kind == "audio_clip":
            file_types = ("Audio Clip (*.wav;*.mp3;*.ogg;*.flac;*.m4a)", "All files (*.*)")
            tk_types = [("Audio Clip", "*.wav *.mp3 *.ogg *.flac *.m4a"), ("All files", "*.*")]
        elif req.kind == "stt":
            file_types = ("Whisper Model (*.bin;*.gguf;*.json)", "All files (*.*)")
            tk_types = [("Whisper Model", "*.bin *.gguf *.json"), ("All files", "*.*")]
        else:
            file_types = ("AI Model Files (*.gguf;*.safetensors;*.bin;*.pt)", "All files (*.*)")
            tk_types = [("AI Model Files", "*.gguf *.safetensors *.bin *.pt"), ("All files", "*.*")]

        if win is not None:
            try:
                import webview

                picked = win.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=False, file_types=file_types)
                if picked and len(picked) > 0:
                    return {"path": str(picked[0])}
                return {"path": None}
            except Exception:
                pass
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askopenfilename(title=req.title, filetypes=tk_types)
            root.destroy()
            return {"path": selected or None}
        except Exception as exc:
            return {"path": None, "note": f"File picker unavailable ({exc}); enter the file path manually."}

    @app.get("/api/sessions")
    def list_sessions(archived: bool = False, q: str = "") -> list[dict[str, Any]]:
        return _annotate_sessions(ctx.storage.list_sessions(archived=archived, query=q))

    @app.post("/api/sessions")
    def create_session(req: CreateSessionReq) -> dict[str, Any]:
        project_root: str | None = None
        if req.mode == "project":
            if not req.project_root:
                raise HTTPException(status_code=400, detail="Project mode requires a project_root folder.")
            try:
                project_root = str(validate_project_root(req.project_root))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        created = ctx.storage.create_session(
            mode=req.mode,
            title=req.title,
            project_root=project_root,
            model_path=req.model_path,
            mmproj_path=req.mmproj_path,
        )
        ctx.config.update({"last_session_id": created["id"]})
        return created

    @app.post("/api/sessions/archive-bulk")
    def archive_bulk(req: ArchiveBulkReq) -> dict[str, Any]:
        cfg = ctx.config.get()
        count = ctx.storage.bulk_archive_action(
            req.session_ids,
            req.action,
            delete_uploads=bool(cfg.get("auto_delete_uploads_on_session_delete", True)),
        )
        if req.action == "erase" and cfg.get("last_session_id") in req.session_ids:
            ctx.config.update({"last_session_id": ""})
        return {"ok": True, "count": count}

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        session = ctx.storage.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found.")
        return {
            "session": session,
            "messages": ctx.storage.list_messages(session_id),
            "active_run": ctx.agent.get_active_run_for_session(session_id),
            "engine": ctx.engine.status(),
        }

    @app.patch("/api/sessions/{session_id}")
    def patch_session(session_id: str, req: SessionPatchReq) -> dict[str, Any]:
        existing = ctx.storage.get_session(session_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Session not found.")
        updated = ctx.storage.update_session(
            session_id,
            title=req.title,
            pinned=req.pinned,
            archived=req.archived,
            unread=req.unread,
        )
        if req.archived is True and ctx.config.get().get("last_session_id") == session_id:
            ctx.config.update({"last_session_id": ""})
        return {"session": updated}

    @app.post("/api/sessions/{session_id}/duplicate")
    def duplicate_session(session_id: str) -> dict[str, Any]:
        dup = ctx.storage.duplicate_session(session_id)
        if not dup:
            raise HTTPException(status_code=404, detail="Session not found.")
        return {"session": dup}

    @app.post("/api/sessions/{session_id}/branch/{message_id}")
    def branch_session(session_id: str, message_id: str) -> dict[str, Any]:
        branched = ctx.storage.branch_session_from_message(session_id, message_id)
        if not branched:
            raise HTTPException(status_code=404, detail="Session or message not found.")
        return {"session": branched}

    @app.get("/api/sessions/{session_id}/changes")
    def session_changes(session_id: str) -> dict[str, Any]:
        if not ctx.storage.get_session(session_id):
            raise HTTPException(status_code=404, detail="Session not found.")
        return ctx.storage.get_session_changes(session_id)

    @app.get("/api/sessions/{session_id}/undo-preview/{message_id}")
    def undo_preview(session_id: str, message_id: str) -> dict[str, Any]:
        if not ctx.storage.get_session(session_id):
            raise HTTPException(status_code=404, detail="Session not found.")
        preview = ctx.storage.preview_undo_changes(session_id, message_id)
        if not preview:
            raise HTTPException(status_code=404, detail="Message not found.")
        return preview

    @app.post("/api/sessions/{session_id}/undo/{message_id}")
    def undo_session_to_message(
        session_id: str,
        message_id: str,
        req: UndoSessionReq | None = None,
    ) -> dict[str, Any]:
        if not ctx.storage.get_session(session_id):
            raise HTTPException(status_code=404, detail="Session not found.")
        if ctx.agent.has_active_run(session_id):
            raise HTTPException(status_code=400, detail="Stop the active response before undoing.")
        revert_files = bool(req.revert_files) if req is not None else False
        res = ctx.storage.undo_to_message(session_id, message_id, revert_files=revert_files)
        if not res:
            raise HTTPException(status_code=404, detail="Message not found.")
        return {
            "session": ctx.storage.get_session(session_id),
            "restored": res["restored_message"],
            "revert_files": bool(res.get("revert_files", False)),
            "reverted_files": res.get("reverted_files", []),
            "messages": res["messages"],
        }

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, Any]:
        cfg = ctx.config.get()
        ok = ctx.storage.delete_session(
            session_id,
            delete_uploads=bool(cfg.get("auto_delete_uploads_on_session_delete", True)),
        )
        if not ok:
            raise HTTPException(status_code=404, detail="Session not found.")
        if cfg.get("last_session_id") == session_id:
            ctx.config.update({"last_session_id": ""})
        return {"deleted": True}

    def _norm_project_key(raw_root: str) -> str:
        s = str(raw_root or "").strip()
        if not s:
            return ""
        try:
            return os.path.normcase(os.path.realpath(s))
        except OSError:
            return os.path.normcase(os.path.normpath(s))

    def _invalidate_startup_cache() -> None:
        try:
            ctx.paths.startup_cache_path.unlink(missing_ok=True)
        except OSError:
            pass

    @app.patch("/api/projects")
    def patch_project_folder(req: ProjectFolderPatchReq) -> dict[str, Any]:
        raw_root = str(req.project_root or "").strip()
        key = _norm_project_key(raw_root)
        if not key:
            raise HTTPException(status_code=400, detail="project_root is required.")
        cfg = ctx.config.get()
        folders_raw = cfg.get("project_folders") if isinstance(cfg.get("project_folders"), dict) else {}
        folders: dict[str, dict[str, Any]] = {}
        entry: dict[str, Any] = {}
        for k, v in folders_raw.items():
            if not isinstance(k, str) or not isinstance(v, dict):
                continue
            nk = _norm_project_key(k)
            if nk == key:
                entry.update(v)
            else:
                folders[nk] = dict(v)

        entry["root"] = str(entry.get("root") or raw_root)
        if req.name is not None:
            clean_name = req.name.strip()[:80]
            default_base = Path(raw_root).name or raw_root
            if not clean_name or clean_name == default_base:
                entry.pop("name", None)
            else:
                entry["name"] = clean_name

        if req.pinned is not None:
            if req.pinned:
                entry["pinned"] = True
                entry["pinned_at"] = time.time()
            else:
                entry.pop("pinned", None)
                entry.pop("pinned_at", None)

        if entry.get("name") or entry.get("pinned"):
            folders[key] = entry
        new_cfg = ctx.config.update({"project_folders": folders})
        _invalidate_startup_cache()
        return {"project_key": key, "project": entry, "config": new_cfg}

    @app.post("/api/projects/open-explorer")
    def open_project_in_explorer(req: ProjectFolderDeleteReq) -> dict[str, Any]:
        target = Path(str(req.project_root or "").strip())
        if not str(target) or not target.exists() or not target.is_dir():
            raise HTTPException(status_code=404, detail="Project folder not found on disk.")
        if os.name == "nt" and hasattr(os, "startfile"):
            os.startfile(str(target))
        else:
            import subprocess
            import sys
            subprocess.Popen(["xdg-open" if sys.platform.startswith("linux") else "open", str(target)])
        return {"opened": True, "path": str(target)}

    @app.post("/api/projects/delete")
    def delete_project_folder(req: ProjectFolderDeleteReq) -> dict[str, Any]:
        raw_root = str(req.project_root or "").strip()
        key = _norm_project_key(raw_root)
        if not key:
            raise HTTPException(status_code=400, detail="project_root is required.")
        sids = ctx.storage.list_session_ids_by_project_root(raw_root)
        if any(ctx.agent.has_active_run(sid) for sid in sids):
            raise HTTPException(
                status_code=400,
                detail="Stop the active response in this project before deleting it.",
            )
        cfg = ctx.config.get()
        deleted_ids = ctx.storage.delete_sessions_by_project_root(
            raw_root,
            delete_uploads=bool(cfg.get("auto_delete_uploads_on_session_delete", True)),
        )
        folders_raw = cfg.get("project_folders") if isinstance(cfg.get("project_folders"), dict) else {}
        folders = {
            _norm_project_key(k): dict(v)
            for k, v in folders_raw.items()
            if isinstance(k, str) and isinstance(v, dict) and _norm_project_key(k) != key
        }
        patch: dict[str, Any] = {"project_folders": folders}
        if cfg.get("last_session_id") in deleted_ids:
            patch["last_session_id"] = ""
        new_cfg = ctx.config.update(patch)
        _invalidate_startup_cache()
        return {
            "deleted": True,
            "deleted_count": len(deleted_ids),
            "deleted_ids": deleted_ids,
            "config": new_cfg,
        }

    @app.get("/api/sessions/{session_id}/files")
    def list_project_files(session_id: str, path: str = ".") -> dict[str, Any]:
        session = ctx.storage.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found.")
        if session["mode"] != "project" or not session.get("project_root"):
            raise HTTPException(status_code=400, detail="This session is in Chat Only mode.")
        try:
            sandbox = ProjectSandbox(session["project_root"])
            return sandbox.list_directory(path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/web/status")
    def web_status() -> dict[str, Any]:
        return ctx.browser.status()

    @app.post("/api/web/setup-runtime")
    def web_setup_runtime(req: SetupRuntimeReq | None = None) -> dict[str, Any]:
        try:
            setup = ctx.browser.setup_runtime(packages=req.packages if req and req.packages else None)
            return {"setup_runtime": setup, "web": ctx.browser.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/web/open-cache")
    def web_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("web_runtime_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.browser_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.post("/api/web/test")
    def web_test(req: WebTestReq) -> dict[str, Any]:
        raw = str(req.query_or_url or "").strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Enter a URL or search query first.")
        try:
            looks_like_url = bool(
                re.match(r"^(https?://|[a-z0-9.-]+\.[a-z]{2,}(/|$|:))", raw.split()[0], re.IGNORECASE)
            )
            if req.open_browser and looks_like_url:
                return ctx.browser.open_in_system_browser(raw.split()[0])
            if looks_like_url:
                url = raw.split()[0]
                if req.interactive:
                    res = ctx.browser.run_interactive(url, capture_screenshot=False)
                    res.pop("screenshot_bytes", None)
                    return {"kind": "page", **res}
                return {"kind": "page", **ctx.browser.fetch_page(url)}
            return {"kind": "search", **ctx.browser.search(raw, max_results=5)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sessions/{session_id}/upload")
    def upload_attachment(session_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        session = ctx.storage.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found.")
        raw = file.file.read()
        if len(raw) > 25 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Maximum file size is 25 MB.")
        return ctx.storage.save_upload(session_id, file.filename or "upload", raw)

    @app.post("/api/sessions/{session_id}/chat")
    def chat_turn(session_id: str, req: ChatTurnReq) -> dict[str, Any]:
        if not req.message.strip() and not req.attachments:
            raise HTTPException(status_code=400, detail="Message or attachment cannot be empty.")

        uploads_root = Path(os.path.realpath(ctx.paths.uploads_dir))
        sanitized_atts: list[dict[str, Any]] = []
        for att in req.attachments:
            copy_att = dict(att)
            sp = copy_att.get("stored_path")
            if sp:
                real_sp = Path(os.path.realpath(sp))
                if not real_sp.is_relative_to(uploads_root):
                    raise HTTPException(status_code=400, detail="Invalid attachment path.")
                copy_att["stored_path"] = str(real_sp)
            sanitized_atts.append(copy_att)

        try:
            return ctx.agent.start_turn(session_id, req.message, sanitized_atts)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run = ctx.agent.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found.")
        return run

    @app.post("/api/runs/{run_id}/approve")
    def approve_run(run_id: str, req: ApprovalReq) -> dict[str, Any]:
        ok = ctx.agent.resolve_approval(run_id, req.approved)
        if not ok:
            raise HTTPException(status_code=404, detail="Run not found.")
        return {"ok": True, "approved": req.approved}

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: str, force: bool = False) -> dict[str, Any]:
        ok = ctx.agent.stop_run(run_id, force=force)
        if not ok:
            raise HTTPException(status_code=404, detail="Run not found.")
        return {"ok": True, "stopped": True, "forced": force}

    @app.get("/api/uploads/{session_id}/{filename}")
    def get_session_upload(session_id: str, filename: str) -> FileResponse:
        uploads_root = Path(os.path.realpath(ctx.paths.uploads_dir))
        candidate = Path(os.path.realpath(uploads_root / session_id / Path(filename).name))
        if not candidate.is_relative_to(uploads_root) or not candidate.exists() or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Attachment not found.")
        return FileResponse(str(candidate))

    @app.post("/api/files/save")
    def save_file_to_downloads(req: SaveFileReq) -> dict[str, Any]:
        cfg = ctx.config.get()
        dest_dir = _resolved_downloads_dir(cfg)
        raw_url = (req.url or "").strip()
        parsed = urllib.parse.urlsplit(raw_url)
        m = re.match(r"^/api/uploads/([^/]+)/([^/?#]+)$", parsed.path)
        if not m:
            raise HTTPException(status_code=400, detail="Unsupported file URL for saving.")
        sid = urllib.parse.unquote(m.group(1))
        fname = Path(urllib.parse.unquote(m.group(2))).name
        uploads_root = Path(os.path.realpath(ctx.paths.uploads_dir))
        src = Path(os.path.realpath(uploads_root / sid / fname))
        if not src.is_relative_to(uploads_root) or not src.exists() or not src.is_file():
            raise HTTPException(status_code=404, detail="Source attachment not found.")

        wanted_name = Path((req.filename or fname).strip() or fname).name
        dest = dest_dir / wanted_name
        if dest.exists():
            stem = dest.stem
            suffix = dest.suffix
            idx = 1
            while True:
                cand = dest_dir / f"{stem} ({idx}){suffix}"
                if not cand.exists():
                    dest = cand
                    break
                idx += 1
        shutil.copy2(str(src), str(dest))
        return {
            "saved_path": str(dest),
            "folder": str(dest_dir),
            "filename": dest.name,
        }

    @app.post("/api/downloads/open")
    def open_downloads_folder() -> dict[str, Any]:
        cfg = ctx.config.get()
        target_dir = _resolved_downloads_dir(cfg)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"downloads_dir": str(target_dir)}

    @app.get("/api/comfyui/status")
    def comfyui_status() -> dict[str, Any]:
        return ctx.comfyui.status()

    @app.get("/api/comfyui/download-links")
    def comfyui_download_links() -> dict[str, Any]:
        return {
            **get_comfyui_download_links(),
            "cache_dir": str(ctx.paths.comfyui_dir),
        }

    @app.post("/api/comfyui/open-cache")
    def comfyui_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("comfyui_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.comfyui_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.get("/api/comfyui/workflow")
    def comfyui_workflow_template() -> dict[str, Any]:
        cfg = ctx.config.get()
        st = ctx.comfyui.status()
        ckpts = st.get("checkpoints") or []
        ckpt = str(cfg.get("comfyui_default_checkpoint") or (ckpts[0] if ckpts else "<select-checkpoint.safetensors>"))
        active_loras = list(cfg.get("comfyui_active_loras") or [])
        if not active_loras and str(cfg.get("comfyui_default_lora") or "").strip():
            active_loras = [
                {
                    "name": str(cfg["comfyui_default_lora"]).strip(),
                    "strength": float(cfg.get("comfyui_default_lora_strength") or 0.85),
                }
            ]
        prompt_ph = "<LLM-enhanced prompt from @comfy>" if cfg.get("comfyui_enhance_prompt") else "<direct prompt from @comfy>"
        wf, seed = build_txt2img_workflow(
            checkpoint_name=ckpt,
            prompt=prompt_ph,
            negative_prompt=str(cfg.get("comfyui_default_negative") or "low quality, blurry, watermark, deformed"),
            loras=active_loras,
            width=int(cfg.get("comfyui_default_width") or 1024),
            height=int(cfg.get("comfyui_default_height") or 1024),
            steps=int(cfg.get("comfyui_default_steps") or 25),
            cfg=float(cfg.get("comfyui_default_cfg") or 7.0),
            sampler_name=str(cfg.get("comfyui_default_sampler") or "euler"),
            scheduler=str(cfg.get("comfyui_default_scheduler") or "normal"),
            seed=123456,
        )
        return {
            "name": "Text to Image (KSampler)",
            "workflow": wf,
            "sample_seed": seed,
        }

    @app.post("/api/comfyui/assets")
    def comfyui_manage_asset(req: ComfyAssetReq) -> dict[str, Any]:
        cfg = ctx.config.get()
        key = "comfyui_checkpoints" if req.kind == "checkpoint" else "comfyui_loras"
        current: list[str] = list(cfg.get(key) or [])
        raw_p = req.path.strip().strip('"')
        if not raw_p:
            raise HTTPException(status_code=400, detail="Path cannot be empty.")

        extra_patch: dict[str, Any] = {}
        analysis: dict[str, Any] | None = None
        if req.action == "add":
            target = Path(raw_p)
            if not target.exists():
                raise HTTPException(status_code=404, detail=f"Path not found: {raw_p}")
            if target.is_file() and target.suffix.lower() not in (".safetensors", ".ckpt", ".pt", ".pth"):
                raise HTTPException(status_code=400, detail="Select a .safetensors, .ckpt, or .pt file (or folder).")
            analysis = analyze_comfy_asset_target(target, req.kind)
            if not analysis.get("ok"):
                raise HTTPException(status_code=400, detail=analysis.get("message") or "Incompatible weight file.")
            resolved = str(target.resolve())
            updated = [x for x in current if x.lower() != resolved.lower()]
            updated.append(resolved)
            extra_patch[key] = updated
        else:
            updated = [x for x in current if x.lower() != raw_p.lower()]
            extra_patch[key] = updated

        ctx.config.update(extra_patch)
        st = ctx.comfyui.status()
        sync_patch: dict[str, Any] = {}
        cur_after = ctx.config.get()
        avail_ckpts: list[str] = list(st.get("checkpoints") or [])
        cur_ckpt = str(cur_after.get("comfyui_default_checkpoint") or "").strip()
        if avail_ckpts and (not cur_ckpt or cur_ckpt not in avail_ckpts):
            sync_patch["comfyui_default_checkpoint"] = avail_ckpts[0]
        elif not avail_ckpts and cur_ckpt:
            sync_patch["comfyui_default_checkpoint"] = ""

        avail_lora_set = {x.lower() for x in (st.get("loras") or [])}
        filtered_loras = [
            x
            for x in (cur_after.get("comfyui_active_loras") or [])
            if isinstance(x, dict) and str(x.get("name") or "").lower() in avail_lora_set
        ]
        if len(filtered_loras) != len(cur_after.get("comfyui_active_loras") or []):
            sync_patch["comfyui_active_loras"] = filtered_loras
            sync_patch["comfyui_default_lora"] = filtered_loras[0]["name"] if filtered_loras else ""
            sync_patch["comfyui_default_lora_strength"] = filtered_loras[0]["strength"] if filtered_loras else 0.85

        new_cfg = ctx.config.update(sync_patch) if sync_patch else cur_after
        resp: dict[str, Any] = {"config": new_cfg, "comfyui": st}
        if analysis is not None:
            resp["analysis"] = analysis
        return resp

    @app.post("/api/comfyui/start")
    def comfyui_start() -> dict[str, Any]:
        try:
            return ctx.comfyui.start()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/comfyui/stop")
    def comfyui_stop() -> dict[str, Any]:
        return ctx.comfyui.stop()

    @app.post("/api/comfyui/generate")
    def comfyui_generate(req: ComfyGenerateReq) -> dict[str, Any]:
        try:
            return ctx.comfyui.generate_txt2img(req.model_dump())
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/comfyui/jobs/{prompt_id}")
    def comfyui_job(prompt_id: str) -> dict[str, Any]:
        return ctx.comfyui.get_job(prompt_id)

    @app.post("/api/comfyui/interrupt")
    def comfyui_interrupt() -> dict[str, Any]:
        return ctx.comfyui.interrupt()

    @app.get("/api/audio/status")
    def audio_status() -> dict[str, Any]:
        return ctx.audio.status()

    @app.post("/api/audio/setup-runtime")
    def audio_setup_runtime(req: SetupRuntimeReq | None = None) -> dict[str, Any]:
        try:
            setup = ctx.audio.setup_runtime(packages=req.packages if req else None)
            return {"setup_runtime": setup, "audio": ctx.audio.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/web/status")
    def web_status() -> dict[str, Any]:
        return ctx.browser.status()

    @app.post("/api/web/setup-runtime")
    def web_setup_runtime(req: SetupRuntimeReq | None = None) -> dict[str, Any]:
        try:
            setup = ctx.browser.setup_runtime(packages=req.packages if req and req.packages else None)
            return {"setup_runtime": setup, "web": ctx.browser.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/web/open-cache")
    def web_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("web_runtime_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.browser_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.post("/api/web/test")
    def web_test(req: WebTestReq) -> dict[str, Any]:
        raw = str(req.query_or_url or "").strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Enter a URL or search query first.")
        try:
            looks_like_url = bool(
                re.match(r"^(https?://|[a-z0-9.-]+\.[a-z]{2,}(/|$|:))", raw.split()[0], re.IGNORECASE)
            )
            if req.open_browser and looks_like_url:
                return ctx.browser.open_in_system_browser(raw.split()[0])
            if looks_like_url:
                url = raw.split()[0]
                if req.interactive:
                    res = ctx.browser.run_interactive(url, capture_screenshot=False)
                    res.pop("screenshot_bytes", None)
                    return {"kind": "page", **res}
                return {"kind": "page", **ctx.browser.fetch_page(url)}
            return {"kind": "search", **ctx.browser.search(raw, max_results=5)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/audio/open-cache")
    def audio_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("t2a_runtime_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.audio_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.post("/api/audio/assets")
    def audio_manage_asset(req: AudioAssetReq) -> dict[str, Any]:
        cfg = ctx.config.get()
        raw_p = req.path.strip().strip('"')
        if not raw_p:
            raise HTTPException(status_code=400, detail="Path cannot be empty.")

        if req.kind == "ref_audio":
            current_refs: list[str] = list(cfg.get("t2a_ref_audios") or [])
            if req.action == "add":
                target = Path(raw_p)
                if not target.exists() or not target.is_file():
                    raise HTTPException(status_code=404, detail=f"Audio file not found: {raw_p}")
                resolved = str(target.resolve())
                updated_refs = [x for x in current_refs if x.lower() != resolved.lower()]
                updated_refs.append(resolved)
            else:
                updated_refs = [x for x in current_refs if x.lower() != raw_p.lower()]
            new_cfg = ctx.config.update({"t2a_ref_audios": updated_refs})
            st = ctx.audio.status()
            refs = st.get("ref_audios") or []
            cur_ref = str(new_cfg.get("t2a_selected_ref_audio") or "")
            if refs and (not cur_ref or not any(r["path"].lower() == cur_ref.lower() for r in refs)):
                new_cfg = ctx.config.update({"t2a_selected_ref_audio": refs[0]["path"]})
                st = ctx.audio.status()
            elif not refs and cur_ref:
                new_cfg = ctx.config.update({"t2a_selected_ref_audio": ""})
                st = ctx.audio.status()
            return {"config": new_cfg, "audio": st}

        current: list[str] = list(cfg.get("t2a_voice_folders") or [])
        if req.action == "add":
            target = Path(raw_p)
            if not target.exists():
                raise HTTPException(status_code=404, detail=f"Path not found: {raw_p}")
            resolved = str(target.resolve())
            updated = [x for x in current if x.lower() != resolved.lower()]
            updated.append(resolved)
        else:
            updated = [x for x in current if x.lower() != raw_p.lower()]
        new_cfg = ctx.config.update({"t2a_voice_folders": updated})
        st = ctx.audio.status()
        bundles = st.get("voice_bundles") or []
        cur_sel = str(new_cfg.get("t2a_selected_bundle") or "")
        if bundles and (not cur_sel or not any(b["path"].lower() == cur_sel.lower() for b in bundles)):
            new_cfg = ctx.config.update({"t2a_selected_bundle": bundles[0]["path"]})
            st = ctx.audio.status()
        elif not bundles and cur_sel:
            new_cfg = ctx.config.update({"t2a_selected_bundle": ""})
            st = ctx.audio.status()
        return {"config": new_cfg, "audio": st}

    @app.get("/api/audio/ref-preview")
    def audio_ref_preview(path: str) -> FileResponse:
        cfg = ctx.config.get()
        registered = {str(Path(x).resolve()).lower() for x in (cfg.get("t2a_ref_audios") or []) if x}
        target = Path(path.strip().strip('"'))
        try:
            resolved = str(target.resolve())
        except OSError as exc:
            raise HTTPException(status_code=404, detail="Invalid audio path.") from exc
        if resolved.lower() not in registered or not target.is_file():
            raise HTTPException(status_code=404, detail="Registered reference audio not found.")
        return FileResponse(resolved)

    @app.post("/api/audio/generate")
    def audio_generate(req: AudioGenerateReq) -> Response:
        try:
            res = ctx.audio.synthesize(req.text, voice=req.voice, speed=req.speed)
            ctype = "audio/mpeg" if res["filename"].endswith(".mp3") else "audio/wav"
            return Response(
                content=res["bytes"],
                media_type=ctype,
                headers={"Content-Disposition": f'inline; filename="{res["filename"]}"'},
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/web/status")
    def web_status() -> dict[str, Any]:
        return ctx.browser.status()

    @app.post("/api/web/setup-runtime")
    def web_setup_runtime(req: SetupRuntimeReq | None = None) -> dict[str, Any]:
        try:
            setup = ctx.browser.setup_runtime(packages=req.packages if req and req.packages else None)
            return {"setup_runtime": setup, "web": ctx.browser.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/web/open-cache")
    def web_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("web_runtime_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.browser_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.post("/api/web/test")
    def web_test(req: WebTestReq) -> dict[str, Any]:
        raw = str(req.query_or_url or "").strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Enter a URL or search query first.")
        try:
            looks_like_url = bool(
                re.match(r"^(https?://|[a-z0-9.-]+\.[a-z]{2,}(/|$|:))", raw.split()[0], re.IGNORECASE)
            )
            if req.open_browser and looks_like_url:
                return ctx.browser.open_in_system_browser(raw.split()[0])
            if looks_like_url:
                url = raw.split()[0]
                if req.interactive:
                    res = ctx.browser.run_interactive(url, capture_screenshot=False)
                    res.pop("screenshot_bytes", None)
                    return {"kind": "page", **res}
                return {"kind": "page", **ctx.browser.fetch_page(url)}
            return {"kind": "search", **ctx.browser.search(raw, max_results=5)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/embeddings/status")
    def embeddings_status() -> dict[str, Any]:
        return ctx.embeddings.status()

    @app.post("/api/embeddings/start")
    def embeddings_start() -> dict[str, Any]:
        try:
            return ctx.embeddings.start()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/web/status")
    def web_status() -> dict[str, Any]:
        return ctx.browser.status()

    @app.post("/api/web/setup-runtime")
    def web_setup_runtime(req: SetupRuntimeReq | None = None) -> dict[str, Any]:
        try:
            setup = ctx.browser.setup_runtime(packages=req.packages if req and req.packages else None)
            return {"setup_runtime": setup, "web": ctx.browser.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/web/open-cache")
    def web_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("web_runtime_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.browser_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.post("/api/web/test")
    def web_test(req: WebTestReq) -> dict[str, Any]:
        raw = str(req.query_or_url or "").strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Enter a URL or search query first.")
        try:
            looks_like_url = bool(
                re.match(r"^(https?://|[a-z0-9.-]+\.[a-z]{2,}(/|$|:))", raw.split()[0], re.IGNORECASE)
            )
            if req.open_browser and looks_like_url:
                return ctx.browser.open_in_system_browser(raw.split()[0])
            if looks_like_url:
                url = raw.split()[0]
                if req.interactive:
                    res = ctx.browser.run_interactive(url, capture_screenshot=False)
                    res.pop("screenshot_bytes", None)
                    return {"kind": "page", **res}
                return {"kind": "page", **ctx.browser.fetch_page(url)}
            return {"kind": "search", **ctx.browser.search(raw, max_results=5)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/embeddings/stop")
    def embeddings_stop() -> dict[str, Any]:
        return ctx.embeddings.stop()

    @app.post("/api/embeddings/assets")
    def embeddings_manage_asset(req: EmbedAssetReq) -> dict[str, Any]:
        cfg = ctx.config.get()
        current: list[str] = list(cfg.get("embed_models") or [])
        cur_single = str(cfg.get("embed_model_path") or "").strip()
        if not current and cur_single:
            current = [cur_single]
        raw_p = req.path.strip().strip('"')
        if not raw_p:
            raise HTTPException(status_code=400, detail="Path cannot be empty.")

        if req.action == "add":
            target = Path(raw_p)
            if not target.exists():
                raise HTTPException(status_code=404, detail=f"Path not found: {raw_p}")
            if target.is_file() and target.suffix.lower() != ".gguf":
                raise HTTPException(status_code=400, detail="Select a .gguf embedding model or folder.")
            resolved = str(target.resolve())
            updated = [x for x in current if x.lower() != resolved.lower()]
            updated.append(resolved)
        else:
            updated = [x for x in current if x.lower() != raw_p.lower()]

        new_cfg = ctx.config.update({"embed_models": updated})
        st = ctx.embeddings.status()
        models = st.get("models") or []
        cur_sel = str(new_cfg.get("embed_model_path") or "").strip()
        if models and (not cur_sel or not any(m["path"].lower() == cur_sel.lower() for m in models)):
            new_cfg = ctx.config.update({"embed_model_path": models[0]["path"]})
            st = ctx.embeddings.status()
        elif not models and cur_sel:
            new_cfg = ctx.config.update({"embed_model_path": ""})
            st = ctx.embeddings.status()
        return {"config": new_cfg, "embeddings": st}

    @app.post("/api/embeddings/embed")
    def embeddings_embed(req: EmbedTextReq) -> dict[str, Any]:
        try:
            res = ctx.embeddings.embed_texts(req.texts)
            vecs = res["vectors"]
            sim = round(cosine_similarity(vecs[0], vecs[1]), 4) if len(vecs) >= 2 else None
            return {
                "count": res["count"],
                "dimensions": res["dimensions"],
                "similarity": sim,
                "preview": [round(v, 5) for v in vecs[0][:8]] if vecs else [],
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/web/status")
    def web_status() -> dict[str, Any]:
        return ctx.browser.status()

    @app.post("/api/web/setup-runtime")
    def web_setup_runtime(req: SetupRuntimeReq | None = None) -> dict[str, Any]:
        try:
            setup = ctx.browser.setup_runtime(packages=req.packages if req and req.packages else None)
            return {"setup_runtime": setup, "web": ctx.browser.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/web/open-cache")
    def web_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("web_runtime_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.browser_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.post("/api/web/test")
    def web_test(req: WebTestReq) -> dict[str, Any]:
        raw = str(req.query_or_url or "").strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Enter a URL or search query first.")
        try:
            looks_like_url = bool(
                re.match(r"^(https?://|[a-z0-9.-]+\.[a-z]{2,}(/|$|:))", raw.split()[0], re.IGNORECASE)
            )
            if req.open_browser and looks_like_url:
                return ctx.browser.open_in_system_browser(raw.split()[0])
            if looks_like_url:
                url = raw.split()[0]
                if req.interactive:
                    res = ctx.browser.run_interactive(url, capture_screenshot=False)
                    res.pop("screenshot_bytes", None)
                    return {"kind": "page", **res}
                return {"kind": "page", **ctx.browser.fetch_page(url)}
            return {"kind": "search", **ctx.browser.search(raw, max_results=5)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/stt/status")
    def stt_status() -> dict[str, Any]:
        return ctx.stt.status()

    @app.post("/api/stt/setup-runtime")
    def stt_setup_runtime(req: SetupRuntimeReq | None = None) -> dict[str, Any]:
        try:
            setup = ctx.stt.setup_runtime(packages=req.packages if req and req.packages else None)
            return {"setup_runtime": setup, "stt": ctx.stt.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/web/status")
    def web_status() -> dict[str, Any]:
        return ctx.browser.status()

    @app.post("/api/web/setup-runtime")
    def web_setup_runtime(req: SetupRuntimeReq | None = None) -> dict[str, Any]:
        try:
            setup = ctx.browser.setup_runtime(packages=req.packages if req and req.packages else None)
            return {"setup_runtime": setup, "web": ctx.browser.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/web/open-cache")
    def web_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("web_runtime_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.browser_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.post("/api/web/test")
    def web_test(req: WebTestReq) -> dict[str, Any]:
        raw = str(req.query_or_url or "").strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Enter a URL or search query first.")
        try:
            looks_like_url = bool(
                re.match(r"^(https?://|[a-z0-9.-]+\.[a-z]{2,}(/|$|:))", raw.split()[0], re.IGNORECASE)
            )
            if req.open_browser and looks_like_url:
                return ctx.browser.open_in_system_browser(raw.split()[0])
            if looks_like_url:
                url = raw.split()[0]
                if req.interactive:
                    res = ctx.browser.run_interactive(url, capture_screenshot=False)
                    res.pop("screenshot_bytes", None)
                    return {"kind": "page", **res}
                return {"kind": "page", **ctx.browser.fetch_page(url)}
            return {"kind": "search", **ctx.browser.search(raw, max_results=5)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/stt/open-cache")
    def stt_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("stt_runtime_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.stt_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.post("/api/stt/assets")
    def stt_manage_asset(req: SttAssetReq) -> dict[str, Any]:
        cfg = ctx.config.get()
        current: list[str] = list(cfg.get("stt_models") or [])
        raw_p = req.path.strip().strip('"')
        if not raw_p:
            raise HTTPException(status_code=400, detail="Path cannot be empty.")
        if req.action == "add":
            target = Path(raw_p)
            if not target.exists():
                raise HTTPException(status_code=404, detail=f"Path not found: {raw_p}")
            resolved = str(target.resolve())
            updated = [x for x in current if x.lower() != resolved.lower()]
            updated.append(resolved)
        else:
            updated = [x for x in current if x.lower() != raw_p.lower()]
        new_cfg = ctx.config.update({"stt_models": updated})
        st = ctx.stt.status()
        models = st.get("models") or []
        cur_sel = str(new_cfg.get("stt_selected_model") or "")
        if models and (not cur_sel or not any(m["path"].lower() == cur_sel.lower() for m in models)):
            new_cfg = ctx.config.update({"stt_selected_model": models[0]["path"]})
            st = ctx.stt.status()
        elif not models and cur_sel:
            new_cfg = ctx.config.update({"stt_selected_model": ""})
            st = ctx.stt.status()
        return {"config": new_cfg, "stt": st}

    @app.post("/api/stt/transcribe")
    def stt_transcribe(file: UploadFile = File(...), language: str = "auto") -> dict[str, Any]:
        import tempfile

        raw = file.file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty audio upload.")
        suffix = Path(file.filename or "clip.wav").suffix or ".wav"
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(raw)
                tmp_path = Path(tf.name)
            try:
                return ctx.stt.transcribe_file(tmp_path, language=language)
            finally:
                tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/web/status")
    def web_status() -> dict[str, Any]:
        return ctx.browser.status()

    @app.post("/api/web/setup-runtime")
    def web_setup_runtime(req: SetupRuntimeReq | None = None) -> dict[str, Any]:
        try:
            setup = ctx.browser.setup_runtime(packages=req.packages if req and req.packages else None)
            return {"setup_runtime": setup, "web": ctx.browser.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/web/open-cache")
    def web_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("web_runtime_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.browser_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.post("/api/web/test")
    def web_test(req: WebTestReq) -> dict[str, Any]:
        raw = str(req.query_or_url or "").strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Enter a URL or search query first.")
        try:
            looks_like_url = bool(
                re.match(r"^(https?://|[a-z0-9.-]+\.[a-z]{2,}(/|$|:))", raw.split()[0], re.IGNORECASE)
            )
            if req.open_browser and looks_like_url:
                return ctx.browser.open_in_system_browser(raw.split()[0])
            if looks_like_url:
                url = raw.split()[0]
                if req.interactive:
                    res = ctx.browser.run_interactive(url, capture_screenshot=False)
                    res.pop("screenshot_bytes", None)
                    return {"kind": "page", **res}
                return {"kind": "page", **ctx.browser.fetch_page(url)}
            return {"kind": "search", **ctx.browser.search(raw, max_results=5)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/forecast/status")
    def forecast_status() -> dict[str, Any]:
        return ctx.forecast.status()

    @app.post("/api/forecast/setup-runtime")
    def forecast_setup_runtime(req: SetupRuntimeReq | None = None) -> dict[str, Any]:
        try:
            setup = ctx.forecast.setup_runtime(packages=req.packages if req and req.packages else None)
            return {"setup_runtime": setup, "forecast": ctx.forecast.status()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/forecast/open-cache")
    def forecast_open_cache() -> dict[str, Any]:
        cfg = ctx.config.get()
        custom = str(cfg.get("ts_runtime_dir") or "").strip().strip('"')
        target_dir = Path(custom) if custom and Path(custom).exists() else ctx.paths.forecast_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return {"cache_dir": str(target_dir)}

    @app.post("/api/forecast/assets")
    def forecast_manage_asset(req: ForecastAssetReq) -> dict[str, Any]:
        cfg = ctx.config.get()
        current: list[str] = list(cfg.get("ts_models") or [])
        raw_p = req.path.strip().strip('"')
        if not raw_p:
            raise HTTPException(status_code=400, detail="Path cannot be empty.")

        resolved = ""
        if req.action == "add":
            target = Path(raw_p)
            if not target.exists() or not target.is_dir():
                raise HTTPException(status_code=404, detail=f"Model folder not found: {raw_p}")
            resolved = str(target.resolve())
            updated = [x for x in current if x.lower() != resolved.lower()]
            updated.append(resolved)
        else:
            raw_res = str(Path(raw_p).resolve()) if Path(raw_p).exists() else raw_p
            updated = [x for x in current if x.lower() not in (raw_p.lower(), raw_res.lower())]

        patch: dict[str, Any] = {"ts_models": updated}
        cur_id = str(cfg.get("ts_model_id") or "").strip()
        if req.action == "add" and resolved:
            patch["ts_model_id"] = resolved
        elif req.action == "remove" and cur_id.lower() in (raw_p.lower(), (str(Path(raw_p).resolve()) if Path(raw_p).exists() else raw_p).lower()):
            patch["ts_model_id"] = updated[0] if updated else ""

        new_cfg = ctx.config.update(patch)
        ctx.forecast.unload_worker()
        st = ctx.forecast.status()
        return {"config": new_cfg, "forecast": st}

    @app.post("/api/forecast/run")
    def forecast_run(req: ForecastRunReq) -> dict[str, Any]:
        if not req.values or len(req.values) < 2:
            raise HTTPException(status_code=400, detail="Provide at least 2 numeric values to forecast.")
        try:
            res = ctx.forecast.forecast(
                req.values,
                horizon=req.horizon,
                source_label=req.source_label or "input series",
            )
            res.pop("chart_bytes", None)
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/window/state")
    def window_state() -> dict[str, Any]:
        ctrl = _window_ctrl()
        st = ctrl.get_state()
        st["desktop"] = bool(ctrl.window is not None)
        return st

    @app.post("/api/window/minimize")
    def window_minimize() -> dict[str, Any]:
        return _window_ctrl().minimize()

    @app.post("/api/window/toggle-maximize")
    def window_toggle_maximize() -> dict[str, Any]:
        return _window_ctrl().toggle_maximize()

    @app.post("/api/window/focus")
    def window_focus() -> dict[str, Any]:
        return _window_ctrl().bring_to_front()

    @app.post("/api/window/bounds")
    def window_set_bounds(req: WindowBoundsReq) -> dict[str, Any]:
        return _window_ctrl().set_bounds(req.x, req.y, req.width, req.height)

    @app.post("/api/window/close")
    def window_close() -> dict[str, Any]:
        return _window_ctrl().close()

    @app.post("/api/notify/test")
    def notify_test() -> dict[str, Any]:
        cfg = ctx.config.get()
        mode = str(cfg.get("desktop_notifications") or "background").strip().lower()
        ctrl = getattr(app.state, "window_controller", None) or ctx.window_controller
        if ctrl is not None and ctrl.window is not None:
            if isinstance(ctrl, DesktopWindowController):
                res = ctrl.send_notification(
                    "Alternatives",
                    "Windows notifications are active for completed runs and confirmations.",
                    level="info",
                    wait=True,
                )
            else:
                res = ctrl.send_notification(
                    "Alternatives",
                    "Windows notifications are active for completed runs and confirmations.",
                    level="info",
                )
            res["mode"] = mode
            res["desktop"] = True
            return res
        return {"ok": False, "sent": False, "desktop": False, "mode": mode}

    @app.get("/api/comfyui/image")
    def comfyui_image(filename: str, subfolder: str = "", type: str = "output") -> Response:
        try:
            raw, ctype = ctx.comfyui.fetch_image(filename, subfolder=subfolder, img_type=type)
            return Response(content=raw, media_type=ctype)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app
