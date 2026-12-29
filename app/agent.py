"""Chat and Project-Scoped Agent execution loop with streaming, cancellation, approval gate & fallback parsing."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from .audio import TextToAudioManager
from .browser import WebBrowserManager
from .comfyui import ComfyUIManager
from .config import ConfigManager
from .embeddings import EmbeddingManager, cosine_similarity
from .engine import LlamaEngineManager
from .forecast import (
    TimeSeriesForecastManager,
    format_forecast_markdown,
    parse_forecast_prompt,
    parse_series_from_file,
)
from .hardware import detect_hardware
from .sandbox import ProjectSandbox
from .storage import StorageManager, image_file_to_data_url
from .stt import SpeechToTextManager


def _remote_kwargs(url: str) -> dict[str, Any]:
    low = (url or "").lower()
    if "ngrok" in low:
        return {"headers": {"ngrok-skip-browser-warning": "1"}}
    return {}


_COMFY_TAG_RE = re.compile(r"(?:^|\s)@comfy\b", re.IGNORECASE)
_AUDIO_TAG_RE = re.compile(r"(?:^|\s)@audio\b", re.IGNORECASE)
_EMBED_TAG_RE = re.compile(r"(?:^|\s)@embed\b", re.IGNORECASE)
_STT_TAG_RE = re.compile(r"(?:^|\s)@(stt|transcribe)\b", re.IGNORECASE)
_WEB_TAG_RE = re.compile(r"(?:^|\s)@web\b", re.IGNORECASE)
_FORECAST_TAG_RE = re.compile(r"(?:^|\s)@(forecast|timesfm)\b", re.IGNORECASE)
_PARTIAL_PATH_RE = re.compile(r'"path"\s*:\s*"([^"]+)"')


def _format_preparing_phase(fn_name: str, raw_args: str) -> str:
    size_bytes = len(raw_args.encode("utf-8", errors="ignore")) if raw_args else 0
    if size_bytes >= 1024:
        size_hint = f"{size_bytes / 1024:.1f} KB"
    elif size_bytes > 0:
        size_hint = f"{size_bytes} B"
    else:
        size_hint = ""
    path_hint = ""
    if raw_args:
        m = _PARTIAL_PATH_RE.search(raw_args[:600])
        if m:
            path_hint = Path(m.group(1)).name or m.group(1)
    details = " · ".join(p for p in (path_hint, size_hint) if p)
    return f"Preparing {fn_name} ({details})…" if details else f"Preparing {fn_name}…"


def _has_repetition_loop(text: str, min_repeats: int = 8) -> bool:
    """Detect degenerate token/substring repetition loops during long streaming responses."""
    n = len(text)
    if n < 2048:
        return False
    tail = text[-1600:]
    tlen = len(tail)
    max_unit = min(140, tlen // min_repeats)
    for unit_len in range(12, max_unit + 1):
        unit = tail[-unit_len:]
        if not unit.strip() and unit_len < 48:
            # Skip short whitespace padding until longer repetitive whitespace blocks form
            continue
        if tail.endswith(unit * min_repeats):
            return True
    return False

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and folders inside the authorized project folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a text, markdown, code, or PDF file inside the project folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line (default 250)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a text/markdown/code file inside the project folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside project."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique block of text inside an existing project file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside project."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search for a text string across project files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text or identifier to find."},
                    "path": {"type": "string", "description": "Subfolder or '.' (default '.')."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command inside the project folder (may ask user approval first).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run in project root."}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spawn_subagent",
            "description": (
                "Delegate a focused subtask to an isolated sequential sub-agent sharing the active model "
                "(zero extra VRAM). Keeps main context clean on multi-file research, isolated edits, or test reviews."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "role": {
                        "type": "string",
                        "enum": ["researcher", "coder", "reviewer"],
                        "description": "researcher (read/search only), coder (read/write/edit files), reviewer (read + run_command tests).",
                    },
                    "task": {
                        "type": "string",
                        "description": "Clear instruction, target paths, and what summary to return.",
                    },
                    "focus_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional relative file or directory hints.",
                    },
                },
                "required": ["role", "task"],
            },
        },
    },
]

PLUGIN_T2I_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "generate_image",
        "description": (
            "Generate an image using the local Text to Image (ComfyUI) plugin when the user asks to create, "
            "draw, render, or generate a picture (works in both Chat Mode and Project Mode). "
            "Expand the idea into a rich English Stable Diffusion prompt and pass any requested KSampler / LoRA / size rules."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Detailed English visual prompt describing subject, style, lighting, and composition.",
                },
                "negative_prompt": {
                    "type": "string",
                    "description": "Optional things to exclude from the image.",
                },
                "steps": {
                    "type": "integer",
                    "description": "Optional KSampler steps override (1-100, e.g. 25 or 30).",
                },
                "cfg": {
                    "type": "number",
                    "description": "Optional KSampler CFG guidance scale override (1.0-30.0, e.g. 7.0).",
                },
                "sampler_name": {
                    "type": "string",
                    "description": "Optional ComfyUI KSampler sampler_name override (e.g. euler, euler_ancestral, dpmpp_2m, dpmpp_2m_sde, ddim, uni_pc).",
                },
                "scheduler": {
                    "type": "string",
                    "description": "Optional ComfyUI scheduler override (e.g. normal, karras, exponential, sgm_uniform, simple).",
                },
                "width": {
                    "type": "integer",
                    "description": "Optional image width in pixels (256-2048, multiple of 8).",
                },
                "height": {
                    "type": "integer",
                    "description": "Optional image height in pixels (256-2048, multiple of 8).",
                },
                "seed": {
                    "type": "integer",
                    "description": "Optional fixed seed (-1 for random).",
                },
                "checkpoint_name": {
                    "type": "string",
                    "description": "Optional checkpoint filename override if the user requests a specific checkpoint.",
                },
                "lora_strength": {
                    "type": "number",
                    "description": "Optional LoRA weight override (-2.0 to 2.0) applied to active LoRAs.",
                },
                "loras": {
                    "type": "array",
                    "description": "Optional explicit list of LoRAs with {name, strength} overrides.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "strength": {"type": "number"},
                        },
                        "required": ["name"],
                    },
                },
            },
            "required": ["prompt"],
        },
    },
}

PLUGIN_T2A_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "generate_audio",
        "description": (
            "Synthesize expressive spoken voice/audio (.wav/.mp3) using the enabled Text to Audio plugin when the user asks "
            "to generate audio, speak text, or create a voiceover. Infer emotional delivery (e.g. excited, flirty, playful, warm, calm, whisper, sad, angry) "
            "and matching intensity from context."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Exact text to synthesize into spoken audio (with natural punctuation for pacing)."},
                "emotion": {
                    "type": "string",
                    "description": "Detected emotional tone: neutral, excited, happy, flirty, playful, warm, whisper, calm, sad, angry, or dramatic.",
                },
                "exaggeration": {
                    "type": "number",
                    "description": "Optional expressive intensity (0.0 calm/flat to 1.5+ highly expressive; default ~0.5).",
                },
                "cfg_weight": {
                    "type": "number",
                    "description": "Optional pacing/adherence control (0.1 faster/free to 1.0 deliberate/steady; default 0.5).",
                },
                "style_instruction": {
                    "type": "string",
                    "description": "Optional short natural-language voice direction for remote/style-capable TTS APIs.",
                },
                "ref_audio": {
                    "type": "string",
                    "description": "Optional reference voice clip filename to match the chosen mood when multiple clips exist.",
                },
                "voice": {"type": "string", "description": "Optional voice identifier."},
                "speed": {"type": "number", "description": "Optional speech speed multiplier (0.5 to 2.0)."},
            },
            "required": ["text"],
        },
    },
}

PLUGIN_EMBED_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "semantic_search",
        "description": "Search project files by meaning/concept using the enabled Text Embedding plugin.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Concept or question to search across the codebase."},
                "top_k": {"type": "integer", "description": "Maximum number of matching files (default 5)."},
            },
            "required": ["query"],
        },
    },
}

PLUGIN_EMBED_TEXT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "compute_embedding",
        "description": "Compute vector embeddings and cosine similarity for one or more texts using Text Embedding plugin.",
        "parameters": {
            "type": "object",
            "properties": {
                "texts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of texts to embed (if 2+ texts are given, similarity is also returned).",
                }
            },
            "required": ["texts"],
        },
    },
}

PLUGIN_STT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "transcribe_audio",
        "description": (
            "Transcribe an uploaded session audio attachment or an audio file inside Project Mode into text "
            "using the enabled Audio to Text (Whisper) plugin."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Filename of attached audio or relative path inside project (optional if transcribing latest attached audio).",
                },
                "language": {
                    "type": "string",
                    "description": "Optional ISO language code (e.g. 'id', 'en', or 'auto').",
                },
            },
        },
    },
}

PLUGIN_WEB_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web using the enabled Web Browser plugin to find up-to-date pages, documentation, or facts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Web search query."},
                "max_results": {"type": "integer", "description": "Maximum results (1 to 10, default 6)."},
            },
            "required": ["query"],
        },
    },
}

PLUGIN_WEB_READ_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_read_page",
        "description": (
            "Fetch and read clean text + links from a webpage URL using the enabled Web Browser plugin."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full webpage URL (http:// or https://)."},
                "use_interactive": {
                    "type": "boolean",
                    "description": "Set true only if the page requires JS rendering via Playwright interactive runtime.",
                },
            },
            "required": ["url"],
        },
    },
}

PLUGIN_WEB_BROWSE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_browser_action",
        "description": (
            "Operate a webpage interactively (click, fill inputs, scroll, capture screenshot) when Playwright isolated "
            "runtime is installed under Web Browser plugin."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Starting webpage URL."},
                "actions": {
                    "type": "array",
                    "description": "Optional ordered actions: {type: 'click'|'fill'|'press'|'scroll'|'wait_ms'|'goto', selector, value}.",
                    "items": {"type": "object"},
                },
                "capture_screenshot": {"type": "boolean", "description": "Attach visible page screenshot PNG to the reply."},
            },
            "required": ["url"],
        },
    },
}

PLUGIN_FORECAST_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "forecast_timeseries",
        "description": (
            "Predict future time-series values using Time-Series Prediction plugin (your targeted local model folder "
            "or a remote Colab/HTTP API) and render a PNG forecast chart with P10/P50/P90 quantiles."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "values": {
                    "type": "array",
                    "description": "Ordered numeric observations (oldest to newest), if provided inline.",
                    "items": {"type": "number"},
                },
                "file_path": {
                    "type": "string",
                    "description": "Optional attached filename or relative project CSV/TSV/JSON file path.",
                },
                "target_column": {
                    "type": "string",
                    "description": "Optional column name to predict when reading a multi-column CSV/JSON table.",
                },
                "horizon": {
                    "type": "integer",
                    "description": "Number of future steps to forecast (1-256).",
                },
            },
        },
    },
}

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def parse_fallback_tool_calls(content: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse <tool_call>{...}</tool_call> blocks emitted as text by smaller local GGUF models."""
    if not content:
        return "", []
    calls: list[dict[str, Any]] = []
    for idx, match in enumerate(_TOOL_CALL_TAG_RE.finditer(content)):
        raw_json = match.group(1)
        try:
            obj = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if isinstance(name, str) and isinstance(args, dict):
            calls.append(
                {
                    "id": f"fallback_{idx}_{uuid.uuid4().hex[:6]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            )
    cleaned = _TOOL_CALL_TAG_RE.sub("", content).strip()
    return cleaned, calls


def _describe_tool_phase(tool_name: str, args: dict[str, Any]) -> str:
    path = str(args.get("path") or "").strip()
    if tool_name == "list_directory":
        return f"Listing directory {path or '.'}…"
    if tool_name == "read_file":
        return f"Reading {path or 'file'}…"
    if tool_name == "write_file":
        return f"Writing {path or 'file'}…"
    if tool_name == "edit_file":
        return f"Editing {path or 'file'}…"
    if tool_name == "search_text":
        return f"Searching \"{args.get('query', '')}\"…"
    if tool_name == "run_command":
        cmd = str(args.get("command") or "").strip()
        return f"Running `{cmd[:48]}`…"
    if tool_name == "spawn_subagent":
        role = str(args.get("role") or "researcher").strip().lower()
        return f"Delegating to {role} sub-agent…"
    if tool_name == "generate_image":
        return "Generating image via Text to Image (ComfyUI)…"
    if tool_name == "generate_audio":
        return "Generating audio via Text to Audio…"
    if tool_name in ("semantic_search", "compute_embedding"):
        return "Running Text Embedding…"
    if tool_name == "transcribe_audio":
        return "Transcribing audio via Audio to Text…"
    if tool_name == "web_search":
        return f"Searching web for \"{str(args.get('query') or '')[:42]}\"…"
    if tool_name == "web_read_page":
        return f"Reading webpage {str(args.get('url') or '')[:48]}…"
    if tool_name == "web_browser_action":
        return f"Automating browser on {str(args.get('url') or '')[:44]}…"
    if tool_name == "forecast_timeseries":
        return "Forecasting time series…"
    return f"Running {tool_name}…"


def _fallback_session_title(raw_text: str) -> str:
    cleaned = re.sub(r"@(comfy|audio|stt|transcribe)\b", "", raw_text or "", flags=re.IGNORECASE)
    cleaned = " ".join(cleaned.replace("\n", " ").split()).strip(" .,:;\"'")
    if not cleaned:
        return "New Chat"
    words = cleaned.split()[:6]
    title = " ".join(words)
    if len(title) > 42:
        title = title[:42].rstrip()
    return title[0].upper() + title[1:]


@dataclass
class RunState:
    run_id: str
    session_id: str
    user_message_id: str = ""
    user_prompt: str = ""
    needs_auto_title: bool = False
    status: str = "running"  # running | awaiting_approval | completed | cancelled | error
    phase: str = "Thinking…"
    live_content: str = ""
    started_at: float = field(default_factory=time.time)
    events: list[dict[str, Any]] = field(default_factory=list)
    pending_approval: dict[str, Any] | None = None
    final_message: dict[str, Any] | None = None
    error: str = ""
    cancel_requested: bool = False
    active_plugin: str = ""
    _finalizing: bool = False
    _cond: threading.Condition = field(default_factory=threading.Condition, repr=False)
    _approval_decision: bool | None = None


class AgentManager:
    """Runs chat & project-mode turns asynchronously with live streaming, stop control & approvals."""

    def __init__(
        self,
        storage: StorageManager,
        engine: LlamaEngineManager,
        config: ConfigManager,
        comfyui: ComfyUIManager | None = None,
        audio: TextToAudioManager | None = None,
        embeddings: EmbeddingManager | None = None,
        stt: SpeechToTextManager | None = None,
        browser: WebBrowserManager | None = None,
        forecast: TimeSeriesForecastManager | None = None,
        notify_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.storage = storage
        self.engine = engine
        self.config = config
        self.comfyui = comfyui
        self.audio = audio
        self.embeddings = embeddings
        self.stt = stt
        self.browser = browser
        self.forecast = forecast
        self._notify_callback = notify_callback
        self._runs: dict[str, RunState] = {}
        self._lock = threading.Lock()

    def _session_title(self, session_id: str) -> str:
        try:
            sess = self.storage.get_session(session_id) or {}
            title = str(sess.get("title") or "").strip()
            return title or "Workspace"
        except Exception:
            return "Workspace"

    @staticmethod
    def _clean_notification_preview(text: str, limit: int = 140) -> str:
        cleaned = re.sub(r"[`*_#>~]+", "", str(text or ""))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) <= limit:
            return cleaned
        return cleaned[: max(20, limit - 3)].rstrip() + "..."

    def _emit_notification(
        self,
        *,
        kind: str,
        session_id: str,
        title: str,
        message: str,
        level: str = "info",
    ) -> None:
        cb = self._notify_callback
        if cb is None:
            return
        try:
            cb(
                {
                    "kind": kind,
                    "session_id": session_id,
                    "title": title,
                    "message": message,
                    "level": level,
                }
            )
        except Exception:
            pass

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            run = self._runs.get(run_id)
        if not run:
            return None
        return {
            "run_id": run.run_id,
            "session_id": run.session_id,
            "status": run.status,
            "phase": run.phase,
            "live_content": run.live_content,
            "elapsed_sec": round(max(0.0, time.time() - run.started_at), 1),
            "events": list(run.events),
            "pending_approval": run.pending_approval,
            "final_message": run.final_message,
            "error": run.error,
            "engine": self.engine.status(),
        }

    def has_active_run(self, session_id: str) -> bool:
        with self._lock:
            return any(
                r.session_id == session_id and r.status in ("running", "awaiting_approval")
                for r in self._runs.values()
            )

    def get_active_run_for_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            matching = [
                r
                for r in self._runs.values()
                if r.session_id == session_id and r.status in ("running", "awaiting_approval")
            ]
        if not matching:
            return None
        latest = max(matching, key=lambda r: r.started_at)
        return self.get_run(latest.run_id)

    def resolve_approval(self, run_id: str, approved: bool) -> bool:
        with self._lock:
            run = self._runs.get(run_id)
        if not run:
            return False
        with run._cond:
            run._approval_decision = bool(approved)
            run._cond.notify_all()
        return True

    def _finalize_run(
        self,
        run: RunState,
        session_id: str,
        *,
        status: str,
        content: str,
        attachments: list[dict[str, Any]] | None = None,
        error: str = "",
        title_preview: str = "",
        title_base_url: str | None = None,
    ) -> dict[str, Any] | None:
        with run._cond:
            if run._finalizing or run.status in ("completed", "cancelled", "error"):
                return None
            run._finalizing = True
            if status == "cancelled":
                for ev in run.events:
                    if ev.get("status") == "running":
                        ev["status"] = "denied"
                        ev["result"] = {"message": "Stopped by user."}
        saved = self.storage.add_message(
            session_id=session_id,
            role="assistant",
            content=content,
            attachments=attachments or [],
            tool_events=run.events,
        )
        if status == "completed" and run.needs_auto_title and not run.cancel_requested:
            with run._cond:
                run.phase = "Titling conversation…"
            live_url = title_base_url or self.engine.get_base_url()
            self._auto_title_session(
                session_id,
                run.user_prompt,
                title_preview or content,
                live_url,
            )
        with run._cond:
            run.final_message = saved
            run.active_plugin = ""
            run.error = error
            run.status = status
            run._finalizing = False
            run._cond.notify_all()
        if status in ("completed", "error"):
            sess_title = self._session_title(session_id)
            if status == "error":
                preview = self._clean_notification_preview(error or content) or "Run stopped with an error."
                self._emit_notification(
                    kind="error",
                    session_id=session_id,
                    title=f"Error: {sess_title}",
                    message=preview,
                    level="error",
                )
            else:
                preview = self._clean_notification_preview(content) or "Response ready."
                self._emit_notification(
                    kind="completed",
                    session_id=session_id,
                    title=f"Finished: {sess_title}",
                    message=preview,
                    level="info",
                )
        return saved

    def _handle_plugin_exception(
        self,
        run: RunState,
        session_id: str,
        exc: Exception,
        error_prefix: str,
    ) -> None:
        if run.cancel_requested or isinstance(exc, InterruptedError):
            prefix = (run.live_content + "\n\n").lstrip() if run.live_content else ""
            self._finalize_run(
                run,
                session_id,
                status="cancelled",
                content=f"{prefix}*(Stopped by user)*".strip(),
            )
            return
        self._finalize_run(
            run,
            session_id,
            status="error",
            content=f"**{error_prefix}:** {exc}",
            error=str(exc),
        )

    def stop_run(self, run_id: str, *, force: bool = False) -> bool:
        with self._lock:
            run = self._runs.get(run_id)
        if not run:
            return False
        with run._cond:
            if run.status in ("completed", "cancelled", "error"):
                return True
            run.cancel_requested = True
            run._approval_decision = False
            run.phase = "Stopping…"
            active_plugin = run.active_plugin
            run._cond.notify_all()

        if active_plugin == "comfyui" and self.comfyui:
            try:
                self.comfyui.interrupt()
            except Exception:
                pass
        elif active_plugin == "audio" and self.audio:
            self.audio.kill_active_worker()
        elif active_plugin == "forecast" and self.forecast:
            self.forecast.kill_active_worker()

        def _force_if_stuck() -> None:
            with run._cond:
                if run.status in ("completed", "cancelled", "error"):
                    return
                stuck_plugin = run.active_plugin
            if stuck_plugin == "comfyui" and self.comfyui:
                try:
                    self.comfyui.interrupt()
                except Exception:
                    pass
            elif stuck_plugin == "audio" and self.audio:
                self.audio.kill_active_worker()
            elif stuck_plugin == "forecast" and self.forecast:
                self.forecast.kill_active_worker()
            prefix = (run.live_content + "\n\n").lstrip() if run.live_content else ""
            self._finalize_run(
                run,
                run.session_id,
                status="cancelled",
                content=f"{prefix}*(Stopped by user)*".strip(),
            )

        if force:
            _force_if_stuck()
        else:
            t = threading.Timer(3.5, _force_if_stuck)
            t.daemon = True
            t.start()
        return True

    def shutdown_all_runs(self) -> int:
        with self._lock:
            active_ids = [
                r.run_id
                for r in self._runs.values()
                if r.status in ("running", "awaiting_approval")
            ]
        for rid in active_ids:
            try:
                self.stop_run(rid, force=True)
            except Exception:
                pass
        return len(active_ids)

    def start_turn(
        self,
        session_id: str,
        user_text: str,
        attachments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        session = self.storage.get_session(session_id)
        if not session:
            raise ValueError("Session not found.")

        if self.has_active_run(session_id):
            raise RuntimeError("AI is still responding. Wait until finished or click Stop.")

        is_comfy_turn = bool(_COMFY_TAG_RE.search(user_text))
        is_audio_turn = bool(_AUDIO_TAG_RE.search(user_text)) and not is_comfy_turn
        is_stt_turn = bool(_STT_TAG_RE.search(user_text)) and not (is_comfy_turn or is_audio_turn)
        eng_status = self.engine.status()
        base_url = self.engine.get_base_url()

        if is_comfy_turn:
            if not self.comfyui:
                raise RuntimeError("Text to Image plugin (ComfyUI) is unavailable.")
            if not self.config.get().get("t2i_enabled", False):
                raise RuntimeError(
                    "Text to Image plugin is disabled. Enable it in Plugins -> Text to Image."
                )
            comfy_st = self.comfyui.status()
            if not comfy_st.get("running"):
                raise RuntimeError(
                    "ComfyUI server is not running. Start it in Plugins -> Text to Image."
                )
        elif is_audio_turn:
            if not self.audio:
                raise RuntimeError("Text to Audio plugin is unavailable.")
            if not self.config.get().get("t2a_enabled", False):
                raise RuntimeError(
                    "Text to Audio plugin is disabled. Enable it in Plugins -> Text to Audio."
                )
        elif is_stt_turn:
            if not self.stt:
                raise RuntimeError("Audio to Text plugin is unavailable.")
            if not self.config.get().get("stt_enabled", False):
                raise RuntimeError(
                    "Audio to Text plugin is disabled. Enable it in Plugins -> Audio to Text."
                )
        else:
            if not base_url:
                if eng_status.get("loading"):
                    raise RuntimeError("Model is still loading into memory. Please wait until it is ready.")
                raise RuntimeError(
                    "No model active. Select a model from the menu below the chatbox."
                )

        att_list = attachments or []
        has_images = any(a.get("kind") == "image" for a in att_list)
        if has_images and not (is_comfy_turn or is_audio_turn or is_stt_turn) and eng_status["mode"] == "managed" and not eng_status.get("active_mmproj_path"):
            raise RuntimeError(
                "Active model has no mmproj vision adapter attached. Add mmproj in Settings to read images."
            )

        user_msg = self.storage.add_message(
            session_id=session_id,
            role="user",
            content=user_text,
            attachments=att_list,
        )

        all_msgs = self.storage.list_messages(session_id)
        is_default_proj_title = bool(
            session["mode"] == "project"
            and session.get("project_root")
            and session["title"] == f"Project: {Path(session['project_root']).name}"
        )
        already_titled = bool(session.get("auto_titled"))
        needs_auto_title = bool(
            not already_titled
            and user_text.strip()
            and (len(all_msgs) == 1 or session["title"] in ("New Chat", "") or is_default_proj_title)
        )

        run_id = uuid.uuid4().hex[:12]
        run = RunState(
            run_id=run_id,
            session_id=session_id,
            user_message_id=user_msg["id"],
            user_prompt=user_text,
            needs_auto_title=needs_auto_title,
        )
        with self._lock:
            self._runs[run_id] = run

        if is_comfy_turn:
            target_fn = self._execute_comfy_turn
            target_args = (run, session, user_text, base_url)
        elif is_audio_turn:
            target_fn = self._execute_audio_turn
            target_args = (run, session, user_text, base_url)
        elif is_stt_turn:
            target_fn = self._execute_stt_turn
            target_args = (run, session, user_text, base_url)
        else:
            target_fn = self._execute_turn
            target_args = (run, session, base_url)

        worker = threading.Thread(
            target=target_fn,
            args=target_args,
            daemon=True,
        )
        worker.start()

        return {
            "run_id": run_id,
            "user_message": user_msg,
        }

    def _active_tools_for_session(self, is_project: bool) -> list[dict[str, Any]]:
        cfg = self.config.get()
        tools: list[dict[str, Any]] = list(TOOL_SCHEMAS) if is_project else []
        if cfg.get("t2i_enabled") and self.comfyui:
            tools.append(PLUGIN_T2I_TOOL)
        if cfg.get("t2a_enabled") and self.audio:
            tools.append(PLUGIN_T2A_TOOL)
        if cfg.get("embed_enabled") and self.embeddings:
            if is_project:
                tools.append(PLUGIN_EMBED_SEARCH_TOOL)
            tools.append(PLUGIN_EMBED_TEXT_TOOL)
        if cfg.get("stt_enabled") and self.stt:
            tools.append(PLUGIN_STT_TOOL)
        if cfg.get("web_enabled") and self.browser:
            tools.append(PLUGIN_WEB_SEARCH_TOOL)
            tools.append(PLUGIN_WEB_READ_TOOL)
            if self.browser.status().get("interactive_ready"):
                tools.append(PLUGIN_WEB_BROWSE_TOOL)
        if cfg.get("ts_enabled") and self.forecast:
            tools.append(PLUGIN_FORECAST_TOOL)
        return tools

    def _build_llm_messages(self, session: dict[str, Any]) -> list[dict[str, Any]]:
        mode = session["mode"]
        cfg = self.config.get()
        plugin_hints: list[str] = []
        if cfg.get("t2i_enabled") and self.comfyui:
            try:
                c_st = self.comfyui.status()
            except Exception:
                c_st = {"running": False, "checkpoints": [], "loras": []}
            ckpts = list(c_st.get("checkpoints") or [])[:8]
            avail_loras = list(c_st.get("loras") or [])[:8]
            act_loras = self._resolved_active_loras(cfg)
            act_lora_str = ", ".join(f"{x['name']}@{x['strength']}" for x in act_loras) if act_loras else "(none)"
            avail_lora_str = f" | Installed LoRAs: {', '.join(avail_loras)}" if avail_loras else ""
            rules_txt = str(cfg.get("comfyui_ai_rules") or "").strip()
            t2i_hint = (
                "- Text to Image (ComfyUI) plugin IS ENABLED in this session (available even in Chat Mode; no `@comfy` tag needed).\n"
                f"  - Server status: {'RUNNING' if c_st.get('running') else 'STOPPED (start in Plugins -> Text to Image)'}.\n"
                f"  - Defaults: size {cfg.get('comfyui_default_width', 1024)}x{cfg.get('comfyui_default_height', 1024)}, "
                f"steps={cfg.get('comfyui_default_steps', 25)}, cfg={cfg.get('comfyui_default_cfg', 7.0)}, "
                f"sampler={cfg.get('comfyui_default_sampler', 'euler')}, scheduler={cfg.get('comfyui_default_scheduler', 'normal')}.\n"
                f"  - Checkpoints: {', '.join(ckpts) if ckpts else '(none)'}; Active LoRAs: {act_lora_str}{avail_lora_str}.\n"
                "  - CRITICAL: When the user asks to generate, draw, render, or create a concrete image subject, call `generate_image`. If the user only asks whether you CAN make images without giving any subject, confirm yes and ask what they want to draw instead of inventing an image.\n"
                "Apply any user-requested steps, cfg, sampler_name, scheduler, width, height, seed, checkpoint_name, lora_strength, or loras overrides directly in tool arguments."
            )
            if rules_txt:
                t2i_hint += f"\n  - User Image Generation Rules (MUST obey): {rules_txt}"
            plugin_hints.append(t2i_hint)
        if cfg.get("t2a_enabled") and self.audio:
            try:
                a_hint_st = self.audio.status()
            except Exception:
                a_hint_st = {"ref_audios": []}
            ref_names = [str(r.get("name") or "") for r in (a_hint_st.get("ref_audios") or []) if r.get("name")][:6]
            ref_clause = f" Available reference voice clips: {', '.join(ref_names)}." if ref_names else ""
            plugin_hints.append(
                "- Text to Audio plugin is enabled: ONLY call `generate_audio` when the user gives concrete text, dialogue, or a script to speak "
                "(or explicitly asks you to write words AND generate audio right now). If the user only asks whether you CAN generate audio "
                "(e.g. 'can you generate audio?'), answer yes and ask what text, tone, or language they want spoken instead of calling the tool.\n"
                "  - Expressive auto-directing: automatically read the conversational mood/intent (e.g. excited, happy, flirty, playful, warm, whisper, calm, sad, angry, dramatic) "
                "and set `emotion`, `exaggeration` (0.3-1.2), `cfg_weight` (0.3-0.7), `speed`, and natural punctuation (`!`, `...`) in `generate_audio` to fit the delivery."
                + ref_clause
            )
        if cfg.get("embed_enabled") and self.embeddings:
            plugin_hints.append(
                "- Text Embedding plugin is enabled: use `semantic_search` (in Project Mode) or `compute_embedding` "
                "when conceptual code search or text similarity/embeddings are helpful."
            )
        if cfg.get("stt_enabled") and self.stt:
            plugin_hints.append(
                "- Audio to Text plugin is enabled: uploaded voice clips may already be transcribed, or call "
                "`transcribe_audio` on audio attachments or project audio files."
            )
        if cfg.get("web_enabled") and self.browser:
            web_st = self.browser.status()
            if web_st.get("interactive_ready"):
                plugin_hints.append(
                    "- Web Browser plugin IS ENABLED (Lightweight + Interactive Playwright ready): use `web_search` to find pages, "
                    "`web_read_page` to read articles, or `web_browser_action` to click/fill forms or capture screenshots."
                )
            else:
                plugin_hints.append(
                    "- Web Browser plugin IS ENABLED (Lightweight mode): use `web_search` to search the web and `web_read_page` "
                    "to read webpage content and links directly."
                )
        if cfg.get("ts_enabled") and self.forecast:
            try:
                f_st = self.forecast.status()
            except Exception:
                f_st = {"active_backend": "unconfigured", "model_id": "", "ready": False}
            f_model_hint = f_st.get("model_id") or ("remote API" if f_st.get("http_running") else "none targeted")
            plugin_hints.append(
                f"- Time-Series Prediction plugin IS ENABLED (active backend: {f_st.get('active_backend')}, model: {f_model_hint}, ready: {bool(f_st.get('ready'))}). "
                "When the user asks to forecast, predict future trends/values, or analyze sequential numbers or attached CSV/TSV/JSON series, "
                "call `forecast_timeseries` (passing `values` or `file_path` + optional `target_column` and `horizon`). "
                "Wait until numeric data or a data file is provided before calling it."
            )
        plugins_block = ("\nActive Plugins:\n" + "\n".join(plugin_hints) + "\n") if plugin_hints else ""

        if mode == "project":
            sys_prompt = (
                "You are alternatives, a helpful local AI assistant operating inside a strictly sandboxed project folder.\n"
                f"Authorized project root: {session['project_root']}\n"
                "Rules:\n"
                "- You may ONLY inspect, edit, create, search, or run commands inside this project folder.\n"
                "- Always read relevant files before modifying them.\n"
                "- Keep each write_file modular and compact (under ~120 lines / 4 KB). For web UIs, split HTML, CSS, and JS into separate files (e.g. index.html, styles.css, app.js) instead of putting everything into one large file; expand files incrementally with edit_file.\n"
                "- For complex multi-file research, isolated code edits, or running tests, you may call `spawn_subagent` (roles: `researcher`, `coder`, `reviewer`) to run a focused sequential sub-task sharing the active model cleanly without bloating your context.\n"
                "- Keep responses concise, accurate, and cite only files/outputs you actually observed.\n"
                f"{plugins_block}"
            )
        else:
            sys_prompt = (
                "You are alternatives, a helpful local AI assistant in Chat Mode.\n"
                "Folder and terminal tools are off in this session, EXCEPT any Active Plugins listed below ARE enabled and MUST be invoked directly via function calls whenever relevant.\n"
                "- Do NOT tell the user that Chat Mode lacks image or plugin capabilities when those tools are provided below.\n"
                "Answer clearly using the conversation and any attached images, audio transcripts, or text/markdown documents.\n"
                f"{plugins_block}"
            )

        llm_msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        history = self.storage.list_messages(session["id"])

        for msg in history[-24:]:
            role = msg["role"]
            if role not in ("user", "assistant"):
                continue
            text = msg.get("content") or ""
            atts = msg.get("attachments") or []
            text_blocks: list[str] = []
            image_parts: list[dict[str, Any]] = []

            for att in atts:
                if att.get("kind") == "text" and att.get("preview_text"):
                    text_blocks.append(
                        f"\n\n--- Attached File: {att.get('name')} ---\n{att['preview_text']}\n--- End of {att.get('name')} ---"
                    )
                elif att.get("kind") == "image" and att.get("stored_path"):
                    img_path = Path(att["stored_path"])
                    if img_path.exists():
                        try:
                            data_url = image_file_to_data_url(img_path)
                            image_parts.append({"type": "image_url", "image_url": {"url": data_url}})
                        except Exception:
                            text_blocks.append(f"\n[Image attachment unreadable: {att.get('name')}]")
                elif att.get("kind") == "audio":
                    tr = str(att.get("transcript") or "").strip()
                    dur = f" ({att['duration_sec']}s)" if att.get("duration_sec") else ""
                    if tr:
                        text_blocks.append(
                            f"\n\n--- Audio Transcript ({att.get('name')}{dur}) ---\n{tr}\n--- End Audio Transcript ---"
                        )
                    else:
                        text_blocks.append(f"\n[Audio attachment attached: {att.get('name')}{dur}]")

            combined_text = (text + "".join(text_blocks)).strip()
            if (
                role == "user"
                and len(llm_msgs) > 1
                and llm_msgs[-1].get("role") == "user"
            ):
                prev_content = llm_msgs[-1].get("content")
                merged_texts: list[str] = []
                merged_images: list[dict[str, Any]] = []
                if isinstance(prev_content, list):
                    for part in prev_content:
                        if part.get("type") == "text" and str(part.get("text") or "").strip():
                            merged_texts.append(str(part["text"]).strip())
                        elif part.get("type") == "image_url":
                            merged_images.append(part)
                elif isinstance(prev_content, str) and prev_content.strip() and prev_content != "(empty)":
                    merged_texts.append(prev_content.strip())

                if combined_text:
                    merged_texts.append(combined_text)
                if image_parts:
                    merged_images.extend(image_parts)

                full_txt = "\n\n".join(merged_texts)
                if merged_images:
                    merged_parts: list[dict[str, Any]] = []
                    if full_txt:
                        merged_parts.append({"type": "text", "text": full_txt})
                    merged_parts.extend(merged_images)
                    llm_msgs[-1]["content"] = merged_parts
                else:
                    llm_msgs[-1]["content"] = full_txt or "(empty)"
                continue

            if image_parts and role == "user":
                content_parts: list[dict[str, Any]] = []
                if combined_text:
                    content_parts.append({"type": "text", "text": combined_text})
                content_parts.extend(image_parts)
                llm_msgs.append({"role": role, "content": content_parts})
            else:
                llm_msgs.append({"role": role, "content": combined_text or "(empty)"})

        return llm_msgs

    def _wait_for_approval(self, run: RunState, tool_name: str, args: dict[str, Any]) -> bool:
        approval_id = uuid.uuid4().hex[:8]
        with run._cond:
            if run.cancel_requested:
                return False
            run._approval_decision = None
            run.status = "awaiting_approval"
            run.phase = f"Waiting for permission: {tool_name}…"
            run.pending_approval = {
                "approval_id": approval_id,
                "tool": tool_name,
                "arguments": args,
            }
            run._cond.notify_all()
        self._emit_notification(
            kind="awaiting_approval",
            session_id=run.session_id,
            title=f"Action needed: {self._session_title(run.session_id)}",
            message=f"Waiting for permission to run {tool_name}.",
            level="warning",
        )
        with run._cond:
            while run._approval_decision is None and not run.cancel_requested:
                run._cond.wait(timeout=0.5)
            approved = bool(run._approval_decision) and not run.cancel_requested
            run.pending_approval = None
            run.status = "running"
            return approved

    def _resolved_active_loras(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        raw = cfg.get("comfyui_active_loras")
        active_loras: list[dict[str, Any]] = []
        if isinstance(raw, list) and raw:
            for entry in raw:
                if isinstance(entry, dict) and str(entry.get("name") or "").strip():
                    active_loras.append(
                        {"name": str(entry["name"]).strip(), "strength": float(entry.get("strength", 0.85))}
                    )
        else:
            legacy = str(cfg.get("comfyui_default_lora") or "").strip()
            if legacy:
                active_loras.append(
                    {"name": legacy, "strength": float(cfg.get("comfyui_default_lora_strength") or 0.85)}
                )
        return active_loras

    @staticmethod
    def _is_local_url(url: str) -> bool:
        low = (url or "").strip().lower()
        return not low or ("127.0.0.1" in low) or ("localhost" in low) or ("::1" in low)

    def _prepare_plugin_memory(
        self,
        run: RunState,
        *,
        is_heavy_local: bool,
        keep_audio_worker: bool = False,
        keep_forecast_worker: bool = False,
    ) -> dict[str, Any] | None:
        """Unload active local llama-server before heavy local GPU plugin tasks when configured/needed."""
        if not is_heavy_local:
            return None
        if not keep_audio_worker and self.audio:
            self.audio.unload_worker()
        if not keep_forecast_worker and self.forecast:
            self.forecast.unload_worker()
        cfg = self.config.get()
        mode = str(cfg.get("plugin_memory_mode") or "auto").strip().lower()
        if mode == "keep_llm":
            return None
        eng_st = self.engine.status()
        if eng_st.get("mode") != "managed" or not eng_st.get("running"):
            return None

        should_unload = False
        if mode == "unload_llm":
            should_unload = True
        else:
            # auto: keep LLM on >= 12 GB GPUs with ample free RAM; unload on tighter GPUs (e.g. 4-8 GB)
            hw = detect_hardware(eng_st.get("binary_path"))
            vram_gb = hw.primary_gpu.vram_total_gb if hw.primary_gpu else 0.0
            should_unload = not (vram_gb >= 12.0 and hw.ram_available_gb >= 10.0)

        if not should_unload:
            return None

        spec = self.engine.capture_active_spec()
        if not spec:
            return None
        run.phase = "Unloading chat model to free VRAM…"
        self.engine.stop()
        return spec

    def _finish_plugin_memory(
        self,
        run: RunState,
        unloaded_spec: dict[str, Any] | None,
        *,
        force_reload: bool = False,
    ) -> None:
        if not unloaded_spec or run.cancel_requested:
            return
        cfg = self.config.get()
        if force_reload or bool(cfg.get("plugin_reload_llm_after", False)):
            if self.audio:
                self.audio.unload_worker()
            if self.forecast:
                self.forecast.unload_worker()
            run.phase = "Reloading chat model…"
            self.engine.restore_spec(unloaded_spec)

    def _find_session_file(
        self,
        session_id: str,
        path_hint: str = "",
        sandbox: ProjectSandbox | None = None,
        *,
        required_kind: str | None = None,
        allowed_exts: tuple[str, ...] | None = None,
    ) -> Path | None:
        clean_hint = (path_hint or "").strip()
        if sandbox is not None and clean_hint:
            try:
                p = sandbox.resolve_path(clean_hint, must_exist=True)
                if p.is_file() and (not allowed_exts or p.suffix.lower() in allowed_exts):
                    return p
            except Exception:
                pass

        msgs = self.storage.list_messages(session_id)
        for m in reversed(msgs):
            for att in reversed(m.get("attachments") or []):
                if not att.get("stored_path"):
                    continue
                if required_kind and att.get("kind") != required_kind:
                    continue
                sp = Path(att["stored_path"])
                if not sp.exists() or not sp.is_file():
                    continue
                if allowed_exts and sp.suffix.lower() not in allowed_exts and Path(att.get("name", "")).suffix.lower() not in allowed_exts:
                    continue
                if not clean_hint or Path(att.get("name", "")).name.lower() == Path(clean_hint).name.lower():
                    return sp
        return None

    def _find_session_audio_file(
        self,
        session_id: str,
        path_hint: str = "",
        sandbox: ProjectSandbox | None = None,
    ) -> Path | None:
        return self._find_session_file(session_id, path_hint, sandbox, required_kind="audio")

    def _find_session_data_file(
        self,
        session_id: str,
        path_hint: str = "",
        sandbox: ProjectSandbox | None = None,
    ) -> Path | None:
        return self._find_session_file(
            session_id,
            path_hint,
            sandbox,
            allowed_exts=(".csv", ".tsv", ".json"),
        )

    def _auto_transcribe_user_audio_if_enabled(self, run: RunState, session: dict[str, Any]) -> None:
        if not self.stt:
            return
        cfg = self.config.get()
        if not cfg.get("stt_enabled", False) or not cfg.get("stt_auto_transcribe_uploads", True):
            return
        stt_st = self.stt.status()
        if not stt_st.get("ready"):
            return

        msgs = self.storage.list_messages(session["id"])
        if not msgs:
            return
        last_msg = msgs[-1]
        if last_msg.get("role") != "user":
            return
        atts = list(last_msg.get("attachments") or [])
        pending = [a for a in atts if a.get("kind") == "audio" and a.get("stored_path") and not a.get("transcript")]
        if not pending:
            return

        is_heavy = stt_st["active_backend"] in ("faster_whisper", "whisper_cpp") or (
            stt_st["active_backend"] == "http" and self._is_local_url(stt_st.get("url", ""))
        )
        unloaded_spec = self._prepare_plugin_memory(run, is_heavy_local=is_heavy)
        changed = False
        try:
            for att in atts:
                if att.get("kind") != "audio" or att.get("transcript") or not att.get("stored_path"):
                    continue
                sp = Path(att["stored_path"])
                if not sp.exists() or not sp.is_file():
                    continue
                ev: dict[str, Any] = {
                    "step": len(run.events) + 1,
                    "tool": "transcribe_audio",
                    "arguments": {"file": att.get("name", sp.name)},
                    "status": "running",
                    "result": None,
                }
                run.events.append(ev)
                run.phase = f"Transcribing {att.get('name', sp.name)}…"
                try:
                    res = self.stt.transcribe_file(sp, cancel_check=lambda: run.cancel_requested)
                    att["transcript"] = res.get("text", "")
                    changed = True
                    ev["status"] = "ok"
                    ev["result"] = {"backend": res.get("backend"), "text_preview": att["transcript"][:160]}
                except Exception as exc:
                    ev["status"] = "error"
                    ev["result"] = {"error": str(exc)}
        finally:
            if changed:
                self.storage.update_message_attachments(last_msg["id"], atts)
            # Always reload LLM after pre-turn upload transcription so the model can reply to the transcript
            self._finish_plugin_memory(run, unloaded_spec, force_reload=True)

    def _resolve_comfy_params(
        self,
        cfg: dict[str, Any],
        c_status: dict[str, Any],
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ov = overrides or {}
        available_ckpts: list[str] = list(c_status.get("checkpoints") or [])
        req_ckpt = str(ov.get("checkpoint_name") or "").strip()
        ckpt_choice = str(cfg.get("comfyui_default_checkpoint") or "").strip()
        if req_ckpt and available_ckpts:
            exact = next((c for c in available_ckpts if c.lower() == req_ckpt.lower()), "")
            by_name = next((c for c in available_ckpts if Path(c).name.lower() == Path(req_ckpt).name.lower()), "")
            by_sub = next((c for c in available_ckpts if req_ckpt.lower() in c.lower()), "")
            ckpt_choice = exact or by_name or by_sub or ckpt_choice
        elif ckpt_choice and available_ckpts and ckpt_choice not in available_ckpts:
            matched = next((c for c in available_ckpts if Path(c).name.lower() == Path(ckpt_choice).name.lower()), "")
            ckpt_choice = matched or available_ckpts[0]
        if not ckpt_choice and available_ckpts:
            ckpt_choice = available_ckpts[0]

        def _snap_dim(raw_v: Any, fallback: int) -> int:
            try:
                val = int(raw_v)
            except (TypeError, ValueError):
                val = fallback
            val = max(256, min(2048, val))
            return max(256, (val // 8) * 8)

        width = _snap_dim(ov.get("width"), int(cfg.get("comfyui_default_width") or 1024))
        height = _snap_dim(ov.get("height"), int(cfg.get("comfyui_default_height") or 1024))

        try:
            steps = max(1, min(100, int(ov.get("steps") if ov.get("steps") is not None else (cfg.get("comfyui_default_steps") or 25))))
        except (TypeError, ValueError):
            steps = int(cfg.get("comfyui_default_steps") or 25)

        try:
            cfg_scale = round(
                max(1.0, min(30.0, float(ov.get("cfg") if ov.get("cfg") is not None else (cfg.get("comfyui_default_cfg") or 7.0)))),
                2,
            )
        except (TypeError, ValueError):
            cfg_scale = float(cfg.get("comfyui_default_cfg") or 7.0)

        sampler = str(ov.get("sampler_name") or cfg.get("comfyui_default_sampler") or "euler").strip() or "euler"
        scheduler = str(ov.get("scheduler") or cfg.get("comfyui_default_scheduler") or "normal").strip() or "normal"
        try:
            seed = int(ov.get("seed")) if ov.get("seed") is not None else -1
        except (TypeError, ValueError):
            seed = -1

        avail_loras: list[str] = list(c_status.get("loras") or [])
        active_loras = self._resolved_active_loras(cfg)
        if isinstance(ov.get("loras"), list) and ov["loras"]:
            custom_loras: list[dict[str, Any]] = []
            for item in ov["loras"]:
                if not isinstance(item, dict):
                    continue
                raw_name = str(item.get("name") or "").strip()
                if not raw_name:
                    continue
                matched_lora = raw_name
                if avail_loras:
                    matched_lora = next(
                        (
                            l
                            for l in avail_loras
                            if l.lower() == raw_name.lower()
                            or Path(l).name.lower() == Path(raw_name).name.lower()
                            or raw_name.lower() in l.lower()
                        ),
                        raw_name,
                    )
                try:
                    st_val = round(max(-2.0, min(2.0, float(item.get("strength", 0.85)))), 2)
                except (TypeError, ValueError):
                    st_val = 0.85
                custom_loras.append({"name": matched_lora, "strength": st_val})
            if custom_loras:
                active_loras = custom_loras
        elif ov.get("lora_strength") is not None and active_loras:
            try:
                ov_strength = round(max(-2.0, min(2.0, float(ov["lora_strength"]))), 2)
                active_loras = [{**entry, "strength": ov_strength} for entry in active_loras]
            except (TypeError, ValueError):
                pass

        return {
            "checkpoint_name": ckpt_choice,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg_scale,
            "sampler_name": sampler,
            "scheduler": scheduler,
            "seed": seed,
            "loras": active_loras,
        }

    def _run_comfy_generation(
        self,
        run: RunState,
        session_id: str,
        pos_prompt: str,
        neg_prompt: str,
        overrides: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if not self.comfyui:
            raise RuntimeError("Text to Image plugin (ComfyUI) is unavailable.")
        cfg = self.config.get()
        if not cfg.get("t2i_enabled", False):
            raise RuntimeError("Text to Image plugin is disabled in Plugins -> Text to Image.")
        c_status = self.comfyui.status()
        if not c_status.get("running"):
            raise RuntimeError("ComfyUI server is not running. Start it in Plugins -> Text to Image.")

        params = self._resolve_comfy_params(cfg, c_status, overrides)
        ckpt_choice = params["checkpoint_name"]
        if not ckpt_choice:
            raise RuntimeError("No ComfyUI checkpoint found. Add a checkpoint in Plugins -> Text to Image.")

        active_loras = params["loras"]
        job = self.comfyui.generate_txt2img(
            {
                "checkpoint_name": ckpt_choice,
                "prompt": pos_prompt,
                "negative_prompt": neg_prompt,
                "loras": active_loras,
                "lora_name": active_loras[0]["name"] if active_loras else "",
                "lora_strength": active_loras[0]["strength"] if active_loras else 0.85,
                "width": params["width"],
                "height": params["height"],
                "steps": params["steps"],
                "cfg": params["cfg"],
                "sampler_name": params["sampler_name"],
                "scheduler": params["scheduler"],
                "seed": params["seed"],
            }
        )
        prompt_id = str(job["prompt_id"])
        deadline = time.time() + 300.0
        final_job = job

        while time.time() < deadline:
            if run.cancel_requested:
                self.comfyui.interrupt()
                raise InterruptedError("Stopped by user")
            final_job = self.comfyui.get_job(prompt_id)
            st = final_job.get("status")
            run.phase = f"ComfyUI generating ({st or 'queued'})…"
            if st in ("completed", "error"):
                break
            time.sleep(0.6)
        else:
            raise RuntimeError("Timed out waiting for ComfyUI to finish rendering.")

        if final_job.get("status") == "error":
            raise RuntimeError(final_job.get("error") or "ComfyUI workflow failed.")

        saved_atts: list[dict[str, Any]] = []
        for img_info in final_job.get("images") or []:
            raw_bytes, _ctype = self.comfyui.fetch_image(
                img_info["filename"],
                subfolder=img_info.get("subfolder", ""),
                img_type=img_info.get("type", "output"),
            )
            att = self.storage.save_upload(
                session_id,
                img_info["filename"],
                raw_bytes,
                source="generated",
            )
            saved_atts.append(att)

        return {
            "prompt_id": prompt_id,
            "checkpoint": ckpt_choice,
            "loras": active_loras,
            "width": params["width"],
            "height": params["height"],
            "steps": params["steps"],
            "cfg": params["cfg"],
            "sampler_name": params["sampler_name"],
            "scheduler": params["scheduler"],
            "seed": final_job.get("seed"),
            "images": [a["name"] for a in saved_atts],
        }, saved_atts

    def _execute_tool(
        self,
        run: RunState,
        sandbox: ProjectSandbox | None,
        tool_name: str,
        args: dict[str, Any],
        generated_attachments: list[dict[str, Any]] | None = None,
        *,
        allow_subagent: bool = True,
        event_entry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = self.config.get()
        if sandbox is not None:
            needs_approval = (
                (tool_name == "run_command" and cfg.get("require_command_approval", True))
                or (tool_name in ("write_file", "edit_file") and cfg.get("require_write_approval", False))
            )
            if needs_approval:
                approved = self._wait_for_approval(run, tool_name, args)
                if not approved:
                    return {"denied_by_user": True, "message": f"User denied or cancelled {tool_name}."}

        run.phase = _describe_tool_phase(tool_name, args)
        try:
            if tool_name == "generate_image":
                prompt_text = str(args.get("prompt") or "").strip()
                default_neg = str(cfg.get("comfyui_default_negative") or "low quality, blurry, watermark, deformed")
                neg_text = str(args.get("negative_prompt") or default_neg).strip()
                c_url = str(cfg.get("comfyui_url") or "http://127.0.0.1:8188")
                unloaded = self._prepare_plugin_memory(run, is_heavy_local=self._is_local_url(c_url))
                try:
                    run.phase = "Submitting ComfyUI workflow…"
                    info, atts = self._run_comfy_generation(
                        run,
                        run.session_id,
                        prompt_text,
                        neg_text,
                        overrides=args,
                    )
                finally:
                    self._finish_plugin_memory(run, unloaded)
                if generated_attachments is not None:
                    generated_attachments.extend(atts)
                return {"status": "ok", **info}

            if tool_name == "generate_audio":
                if not self.audio:
                    return {"error": "Text to Audio plugin is unavailable."}
                if not cfg.get("t2a_enabled", False):
                    return {"error": "Text to Audio plugin is disabled in Plugins -> Text to Audio."}
                text_in = str(args.get("text") or "").strip()
                voice = str(args.get("voice") or "").strip() or None
                speed = float(args.get("speed")) if args.get("speed") is not None else None
                emotion = str(args.get("emotion") or "").strip() or None
                exaggeration = float(args.get("exaggeration")) if args.get("exaggeration") is not None else None
                cfg_weight = float(args.get("cfg_weight")) if args.get("cfg_weight") is not None else None
                style_instruction = str(args.get("style_instruction") or "").strip() or None
                ref_audio = str(args.get("ref_audio") or "").strip() or None
                a_st = self.audio.status()
                is_heavy = a_st["active_backend"] in ("local_python", "chatterbox", "piper") or (
                    a_st["active_backend"] == "http" and self._is_local_url(a_st.get("url", ""))
                )
                unloaded = self._prepare_plugin_memory(
                    run,
                    is_heavy_local=is_heavy,
                    keep_audio_worker=True,
                )
                try:
                    run.active_plugin = "audio"
                    run.phase = "Synthesizing audio via Text to Audio…"
                    synth = self.audio.synthesize(
                        text_in,
                        voice=voice,
                        speed=speed,
                        emotion=emotion,
                        exaggeration=exaggeration,
                        cfg_weight=cfg_weight,
                        style_instruction=style_instruction,
                        ref_audio=ref_audio,
                        phase_callback=lambda msg: setattr(run, "phase", msg),
                        cancel_check=lambda: run.cancel_requested,
                    )
                finally:
                    run.active_plugin = ""
                    self._finish_plugin_memory(run, unloaded)
                att = self.storage.save_upload(
                    run.session_id,
                    synth["filename"],
                    synth["bytes"],
                    source="generated",
                )
                if generated_attachments is not None:
                    generated_attachments.append(att)
                return {
                    "status": "ok",
                    "backend": synth["backend"],
                    "voice": synth["voice"],
                    "emotion": synth.get("emotion") or emotion or "neutral",
                    "audio_file": att["name"],
                }

            if tool_name == "transcribe_audio":
                if not self.stt:
                    return {"error": "Audio to Text plugin is unavailable."}
                if not cfg.get("stt_enabled", False):
                    return {"error": "Audio to Text plugin is disabled in Plugins -> Audio to Text."}
                audio_target = self._find_session_audio_file(
                    run.session_id, str(args.get("path") or ""), sandbox
                )
                if not audio_target:
                    return {"error": "No audio attachment or matching audio file found to transcribe."}
                lang = str(args.get("language") or "").strip() or None
                stt_st = self.stt.status()
                is_heavy = stt_st["active_backend"] in ("faster_whisper", "whisper_cpp") or (
                    stt_st["active_backend"] == "http" and self._is_local_url(stt_st.get("url", ""))
                )
                unloaded = self._prepare_plugin_memory(
                    run,
                    is_heavy_local=is_heavy,
                    keep_audio_worker=True,
                )
                try:
                    run.active_plugin = "stt"
                    run.phase = f"Transcribing {audio_target.name}…"
                    res = self.stt.transcribe_file(
                        audio_target,
                        language=lang,
                        cancel_check=lambda: run.cancel_requested,
                    )
                finally:
                    run.active_plugin = ""
                    self._finish_plugin_memory(run, unloaded)
                return {"status": "ok", "file": audio_target.name, **res}

            if tool_name == "semantic_search":
                if sandbox is None:
                    return {"error": "semantic_search is only available inside Project Mode."}
                if not cfg.get("embed_enabled", False):
                    return {"error": "Text Embedding plugin is disabled in Plugins -> Text Embedding."}
                if not self.embeddings:
                    return {"error": "Text Embedding plugin is unavailable."}
                run.active_plugin = "embed"
                try:
                    return self.embeddings.semantic_search(
                        sandbox.root,
                        str(args.get("query") or ""),
                        int(args.get("top_k") or 5),
                        cancel_check=lambda: run.cancel_requested,
                    )
                finally:
                    run.active_plugin = ""

            if tool_name == "compute_embedding":
                if not cfg.get("embed_enabled", False):
                    return {"error": "Text Embedding plugin is disabled in Plugins -> Text Embedding."}
                if not self.embeddings:
                    return {"error": "Text Embedding plugin is unavailable."}
                texts = list(args.get("texts") or [])
                run.active_plugin = "embed"
                try:
                    res = self.embeddings.embed_texts(texts, cancel_check=lambda: run.cancel_requested)
                finally:
                    run.active_plugin = ""
                out: dict[str, Any] = {
                    "count": res["count"],
                    "dimensions": res["dimensions"],
                }
                vecs = res["vectors"]
                if len(vecs) >= 2:
                    out["cosine_similarity_0_1"] = round(cosine_similarity(vecs[0], vecs[1]), 4)
                if vecs:
                    out["first_vector_preview"] = [round(v, 5) for v in vecs[0][:8]]
                return out

            if tool_name == "web_search":
                if not self.browser or not cfg.get("web_enabled", False):
                    return {"error": "Web Browser plugin is disabled in Plugins -> Web Browser."}
                run.active_plugin = "web"
                try:
                    return self.browser.search(
                        str(args.get("query") or ""),
                        max_results=int(args.get("max_results") or 6),
                        cancel_check=lambda: run.cancel_requested,
                    )
                finally:
                    run.active_plugin = ""

            if tool_name == "web_read_page":
                if not self.browser or not cfg.get("web_enabled", False):
                    return {"error": "Web Browser plugin is disabled in Plugins -> Web Browser."}
                target_url = str(args.get("url") or "").strip()
                use_pw = bool(args.get("use_interactive")) or (
                    cfg.get("web_mode") == "interactive" and bool(self.browser.status().get("interactive_ready"))
                )
                run.active_plugin = "web"
                try:
                    if use_pw:
                        pw_res = self.browser.run_interactive(
                            target_url,
                            cancel_check=lambda: run.cancel_requested,
                        )
                        pw_res.pop("screenshot_bytes", None)
                        return pw_res
                    return self.browser.fetch_page(target_url, cancel_check=lambda: run.cancel_requested)
                finally:
                    run.active_plugin = ""

            if tool_name == "web_browser_action":
                if not self.browser or not cfg.get("web_enabled", False):
                    return {"error": "Web Browser plugin is disabled in Plugins -> Web Browser."}
                target_url = str(args.get("url") or "").strip()
                acts = list(args.get("actions") or []) if isinstance(args.get("actions"), list) else []
                cap_shot = bool(args.get("capture_screenshot", False))
                run.active_plugin = "web"
                try:
                    pw_res = self.browser.run_interactive(
                        target_url,
                        actions=acts,
                        capture_screenshot=cap_shot,
                        cancel_check=lambda: run.cancel_requested,
                    )
                finally:
                    run.active_plugin = ""
                shot_bytes = pw_res.pop("screenshot_bytes", None)
                if shot_bytes and generated_attachments is not None:
                    att = self.storage.save_upload(
                        run.session_id,
                        f"browser_{uuid.uuid4().hex[:6]}.png",
                        shot_bytes,
                        source="generated",
                    )
                    generated_attachments.append(att)
                    pw_res["screenshot_file"] = att["name"]
                return pw_res

            if tool_name == "forecast_timeseries":
                if not self.forecast or not cfg.get("ts_enabled", False):
                    return {"error": "Time-Series Prediction plugin is disabled in Plugins -> Time-Series Prediction."}
                raw_vals = args.get("values")
                values: list[float] = []
                if isinstance(raw_vals, list):
                    for x in raw_vals:
                        if x is not None:
                            values.append(float(x))
                source_label = "inline series"
                file_hint = str(args.get("file_path") or "").strip()
                col_hint = str(args.get("target_column") or "").strip() or None
                if not values or file_hint:
                    data_target = self._find_session_data_file(run.session_id, file_hint, sandbox)
                    if data_target is None:
                        if not values:
                            return {"error": "Provide numeric values or a valid CSV/TSV/JSON file path."}
                    else:
                        values, source_label = parse_series_from_file(data_target, target_column=col_hint)
                if len(values) < 2:
                    return {"error": "Provide at least 2 numeric observations to forecast."}

                horizon_val = int(args.get("horizon") or cfg.get("ts_horizon") or 16)
                f_st = self.forecast.status()
                is_heavy = f_st.get("active_backend") in ("timesfm", "chronos") or (
                    f_st.get("active_backend") == "http" and self._is_local_url(f_st.get("url", ""))
                )
                unloaded = self._prepare_plugin_memory(
                    run,
                    is_heavy_local=is_heavy,
                    keep_forecast_worker=True,
                )
                try:
                    run.active_plugin = "forecast"
                    run.phase = f"Forecasting {horizon_val} steps ({source_label})…"
                    res = self.forecast.forecast(
                        values,
                        horizon=horizon_val,
                        source_label=source_label,
                        phase_callback=lambda msg: setattr(run, "phase", msg),
                        cancel_check=lambda: run.cancel_requested,
                    )
                finally:
                    run.active_plugin = ""
                    self._finish_plugin_memory(run, unloaded)

                chart_bytes = res.pop("chart_bytes", None)
                chart_name = res.pop("chart_filename", None) or f"forecast_{uuid.uuid4().hex[:6]}.png"
                if chart_bytes and generated_attachments is not None:
                    att = self.storage.save_upload(
                        run.session_id,
                        chart_name,
                        chart_bytes,
                        source="generated",
                    )
                    generated_attachments.append(att)
                    res["chart_file"] = att["name"]
                return {"status": "ok", **res}

            if sandbox is None:
                return {"error": f"Filesystem tool `{tool_name}` requires Project Mode."}
            if tool_name == "list_directory":
                return sandbox.list_directory(str(args.get("path", ".")))
            if tool_name == "read_file":
                return sandbox.read_file(
                    str(args.get("path", "")),
                    int(args.get("start_line") or 1),
                    int(args.get("end_line") or 250),
                )
            if tool_name == "write_file":
                rel_in = str(args.get("path", ""))
                target = sandbox.resolve_path(rel_in, must_exist=False)
                if not target.is_dir():
                    self.storage.record_file_snapshot(
                        run.session_id,
                        run.user_message_id,
                        str(sandbox.root),
                        target,
                        sandbox.rel(target),
                    )
                return sandbox.write_file(rel_in, str(args.get("content", "")))
            if tool_name == "edit_file":
                rel_in = str(args.get("path", ""))
                target = sandbox.resolve_path(rel_in, must_exist=True)
                self.storage.record_file_snapshot(
                    run.session_id,
                    run.user_message_id,
                    str(sandbox.root),
                    target,
                    sandbox.rel(target),
                )
                return sandbox.edit_file(
                    rel_in,
                    str(args.get("old_text", "")),
                    str(args.get("new_text", "")),
                )
            if tool_name == "search_text":
                return sandbox.search_text(
                    str(args.get("query", "")),
                    str(args.get("path", ".")),
                )
            if tool_name == "run_command":
                return sandbox.run_command(str(args.get("command", "")))
            if tool_name == "spawn_subagent":
                if not allow_subagent:
                    return {"error": "Nested spawn_subagent calls are disabled (depth limit = 1)."}
                return self._run_subagent(
                    run,
                    sandbox,
                    args,
                    event_entry=event_entry,
                    generated_attachments=generated_attachments,
                )
            return {"error": f"Unknown tool: {tool_name}"}
        except Exception as exc:
            if run.cancel_requested:
                return {"denied_by_user": True, "message": "Stopped by user."}
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _run_subagent(
        self,
        run: RunState,
        sandbox: ProjectSandbox,
        args: dict[str, Any],
        *,
        event_entry: dict[str, Any] | None = None,
        generated_attachments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        role_raw = str(args.get("role") or "researcher").strip().lower()
        role = role_raw if role_raw in ("researcher", "coder", "reviewer") else "researcher"
        task = str(args.get("task") or "").strip()
        if not task:
            return {"error": "Sub-agent task cannot be empty."}

        base_url = self.engine.get_base_url()
        if not base_url:
            return {"error": "No active model loaded to run sub-agent."}

        focus_paths = [str(p).strip() for p in (args.get("focus_paths") or []) if str(p).strip()]
        role_specs: dict[str, dict[str, Any]] = {
            "researcher": {
                "temperature": 0.2,
                "allowed": {"list_directory", "read_file", "search_text", "semantic_search", "web_search", "web_read_page"},
                "sys": (
                    f"You are a read-only Researcher sub-agent working inside {sandbox.root}. "
                    "Inspect only relevant files and return a concise factual summary with file paths, symbols, and gaps. "
                    "You have no write or command tools."
                ),
            },
            "coder": {
                "temperature": 0.25,
                "allowed": {"list_directory", "read_file", "search_text", "write_file", "edit_file"},
                "sys": (
                    f"You are a focused Coder sub-agent operating inside {sandbox.root}. "
                    "Read target files before editing, keep each write_file modular (< 120 lines), and summarize exact edits made."
                ),
            },
            "reviewer": {
                "temperature": 0.15,
                "allowed": {"list_directory", "read_file", "search_text", "run_command"},
                "sys": (
                    f"You are a read-only + verification Reviewer sub-agent operating inside {sandbox.root}. "
                    "Inspect modified code and run targeted tests/checks to verify behavior, reporting exact outputs."
                ),
            },
        }
        spec = role_specs[role]
        allowed_names: set[str] = spec["allowed"]
        sub_tools = [
            t for t in self._active_tools_for_session(is_project=True)
            if (t.get("function") or {}).get("name") in allowed_names
        ]

        user_prompt = task
        if focus_paths:
            user_prompt += "\n\nFocus paths:\n- " + "\n- ".join(focus_paths[:12])

        sub_messages: list[dict[str, Any]] = [
            {"role": "system", "content": spec["sys"]},
            {"role": "user", "content": user_prompt},
        ]
        ctx_limit = int(self.config.get().get("default_context_size", 16384) or 16384)
        sub_max_tokens = max(1536, min(6144, ctx_limit // 2))
        sampling = dict(self.engine.status().get("active_sampling") or {})
        phase_prefix = f"Sub-agent ({role}): "
        sub_events: list[dict[str, Any]] = []
        if event_entry is not None:
            event_entry["sub_events"] = sub_events

        tools_used: list[str] = []
        summary_text = ""
        steps_used = 0
        for sub_step in range(8):
            if run.cancel_requested:
                summary_text = "*(Sub-agent stopped by user)*"
                break
            steps_used = sub_step + 1
            run.phase = f"{phase_prefix}Thinking…" if sub_step == 0 else f"{phase_prefix}Analyzing…"

            payload: dict[str, Any] = {
                "model": "local-model",
                "messages": sub_messages,
                "temperature": float(spec["temperature"]),
                "max_tokens": min(sub_max_tokens, int(sampling.get("max_tokens", sub_max_tokens))),
                "repeat_penalty": float(sampling.get("repeat_penalty", 1.06)),
            }
            if "min_p" in sampling:
                payload["min_p"] = float(sampling["min_p"])
            reasoning = str(sampling.get("reasoning_effort") or "").strip().lower()
            if reasoning == "off":
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            elif reasoning in ("low", "medium", "high"):
                payload["reasoning_effort"] = reasoning
            if sub_tools:
                payload["tools"] = sub_tools
                payload["tool_choice"] = "auto"

            content, tool_calls = self._call_chat_completion(
                run,
                base_url,
                payload,
                stream_to_live=False,
                phase_prefix=phase_prefix,
            )
            if run.cancel_requested:
                summary_text = "*(Sub-agent stopped by user)*"
                break
            if sub_tools and not tool_calls and "<tool_call>" in content.lower():
                content, tool_calls = parse_fallback_tool_calls(content)

            if not tool_calls:
                summary_text = content or "(Sub-agent finished with empty response)"
                break

            sub_messages.append({"role": "assistant", "content": content or "", "tool_calls": tool_calls})
            for tc in tool_calls:
                if run.cancel_requested:
                    break
                fn = tc.get("function") or {}
                sub_t_name = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    sub_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    parse_err = ""
                except json.JSONDecodeError as exc:
                    sub_args = {}
                    parse_err = f"Invalid JSON tool arguments: {exc}"

                if not parse_err and sub_t_name not in allowed_names:
                    sub_res: dict[str, Any] = {"error": f"Tool `{sub_t_name}` is not allowed for role `{role}`."}
                elif parse_err:
                    sub_res = {"error": parse_err}
                else:
                    sub_ev: dict[str, Any] = {
                        "step": steps_used,
                        "tool": sub_t_name,
                        "arguments": sub_args,
                        "status": "running",
                        "result": None,
                    }
                    sub_events.append(sub_ev)
                    sub_res = self._execute_tool(
                        run,
                        sandbox,
                        sub_t_name,
                        sub_args,
                        generated_attachments,
                        allow_subagent=False,
                    )
                    run.phase = f"{phase_prefix}Finished {sub_t_name}"
                    sub_ev["result"] = sub_res
                    sub_ev["status"] = (
                        "denied"
                        if isinstance(sub_res, dict) and sub_res.get("denied_by_user")
                        else "error"
                        if isinstance(sub_res, dict) and sub_res.get("error")
                        else "ok"
                    )
                    tools_used.append(sub_t_name)
                sub_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", uuid.uuid4().hex[:8]),
                        "name": sub_t_name,
                        "content": json.dumps(sub_res, ensure_ascii=False),
                    }
                )
        else:
            if not summary_text:
                summary_text = "Sub-agent reached its 8-step budget. Review sub_events above."

        if not run.cancel_requested:
            run.phase = "Analyzing sub-agent results…"

        return {
            "status": "cancelled" if run.cancel_requested else "ok",
            "role": role,
            "steps_used": steps_used,
            "tools_called": tools_used,
            "summary": summary_text,
            "sub_events": sub_events,
        }

    def _call_chat_completion(
        self,
        run: RunState,
        base_url: str,
        payload: dict[str, Any],
        *,
        stream_to_live: bool = True,
        phase_prefix: str = "",
    ) -> tuple[str, list[dict[str, Any]]]:
        """Call /v1/chat/completions with streaming, 503 Loading retry, and instant stop."""
        stream_payload = dict(payload, stream=True)
        wait_deadline = time.time() + 120.0
        local_text = ""

        while True:
            if run.cancel_requested:
                return (run.live_content if stream_to_live else local_text), []

            try:
                with httpx.stream(
                    "POST",
                    f"{base_url}/v1/chat/completions",
                    json=stream_payload,
                    timeout=180.0,
                    **_remote_kwargs(base_url),
                ) as resp:
                    if resp.status_code == 503:
                        raw_err = resp.read().decode("utf-8", errors="replace")
                        if "loading model" in raw_err.lower() and time.time() < wait_deadline:
                            run.phase = f"{phase_prefix}Waiting for model to finish loading…"
                            time.sleep(1.0)
                            continue
                        raise RuntimeError(f"Inference server error (503): {raw_err[:600]}")

                    if resp.status_code >= 400:
                        raw_err = resp.read().decode("utf-8", errors="replace")
                        raise RuntimeError(f"Inference server error ({resp.status_code}): {raw_err[:600]}")

                    ctype = (resp.headers.get("content-type") or "").lower()
                    if "text/event-stream" not in ctype and "application/json" in ctype:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        choice = (data.get("choices") or [{}])[0]
                        msg_obj = choice.get("message") or {}
                        content = msg_obj.get("content") or ""
                        if stream_to_live:
                            run.live_content = content
                        return content, (msg_obj.get("tool_calls") or [])

                    acc_text: list[str] = []
                    tc_map: dict[int, dict[str, Any]] = {}
                    chunk_count = 0
                    for raw_line in resp.iter_lines():
                        if run.cancel_requested:
                            break
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        delta = ((chunk.get("choices") or [{}])[0]).get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            acc_text.append(piece)
                            live_str = "".join(acc_text)
                            local_text = live_str
                            if stream_to_live:
                                run.live_content = live_str
                            run.phase = f"{phase_prefix}Writing response…"
                            chunk_count += 1
                            if chunk_count % 24 == 0 and len(live_str) > 3000 and _has_repetition_loop(live_str):
                                raise RuntimeError(
                                    "Stopped early: model entered a repetitive output loop."
                                )
                        for tc_delta in delta.get("tool_calls") or []:
                            idx = int(tc_delta.get("index", 0))
                            entry = tc_map.setdefault(
                                idx,
                                {
                                    "id": tc_delta.get("id") or f"call_{idx}_{uuid.uuid4().hex[:6]}",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc_delta.get("id"):
                                entry["id"] = tc_delta["id"]
                            fn_delta = tc_delta.get("function") or {}
                            if fn_delta.get("name"):
                                entry["function"]["name"] += fn_delta["name"]
                                run.phase = phase_prefix + _format_preparing_phase(
                                    entry["function"]["name"], entry["function"]["arguments"]
                                )
                            if fn_delta.get("arguments"):
                                entry["function"]["arguments"] += fn_delta["arguments"]
                                chunk_count += 1
                                fn_name = entry["function"]["name"] or "tool"
                                if chunk_count % 12 == 0:
                                    run.phase = phase_prefix + _format_preparing_phase(
                                        fn_name, entry["function"]["arguments"]
                                    )
                                if (
                                    chunk_count % 24 == 0
                                    and len(entry["function"]["arguments"]) > 3000
                                    and _has_repetition_loop(entry["function"]["arguments"])
                                ):
                                    raise RuntimeError(
                                        f"Stopped early: model entered a repetitive loop while preparing {fn_name}."
                                    )

                    tool_calls = [tc_map[k] for k in sorted(tc_map.keys())]
                    return "".join(acc_text), tool_calls
            except httpx.ReadTimeout as exc:
                raise RuntimeError(
                    "Timed out waiting for the model to generate the next token (180s idle). "
                    "If using a large model on limited VRAM, try Q4_K_M or a smaller context (4,096 or 8,192)."
                ) from exc
            except httpx.StreamClosed:
                return (run.live_content if stream_to_live else local_text), []

    def _auto_title_session(
        self,
        session_id: str,
        user_prompt: str,
        assistant_preview: str,
        base_url: str | None,
    ) -> None:
        current = self.storage.get_session(session_id)
        if not current or current.get("auto_titled"):
            return
        title = ""
        live_url = base_url or self.engine.get_base_url()
        if live_url:
            try:
                resp = httpx.post(
                    f"{live_url}/v1/chat/completions",
                    json={
                        "model": "local-model",
                        "temperature": 0.2,
                        "max_tokens": 28,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Create a concise 3 to 5 word session title summarizing the core topic/task. "
                                    "Output ONLY the title text without quotes, markdown, or trailing punctuation."
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"Request: {user_prompt[:500]}\n"
                                    f"Response preview: {(assistant_preview or '')[:240]}"
                                ),
                            },
                        ],
                    },
                    timeout=18.0,
                    **_remote_kwargs(live_url),
                )
                if resp.status_code == 200:
                    data = resp.json()
                    raw = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
                    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
                    cleaned = " ".join(raw.replace("\n", " ").split()).strip(" .,:;\"'`*-")
                    if cleaned and len(cleaned) >= 3:
                        title = cleaned[:48].rstrip()
            except Exception:
                pass
        if not title:
            title = _fallback_session_title(user_prompt)
        if title:
            try:
                self.storage.update_session(session_id, title=title, auto_titled=True)
            except Exception:
                pass

    def _execute_turn(self, run: RunState, session: dict[str, Any], base_url: str) -> None:
        try:
            self._auto_transcribe_user_audio_if_enabled(run, session)
            base_url = self.engine.get_base_url() or base_url
            messages = self._build_llm_messages(session)
            is_project = session["mode"] == "project"
            sandbox = ProjectSandbox(session["project_root"]) if is_project else None
            active_tools = self._active_tools_for_session(is_project)
            has_tools = bool(active_tools)

            max_steps = 14 if is_project else (8 if has_tools else 1)
            final_text = ""
            generated_attachments: list[dict[str, Any]] = []
            json_retry_count = 0
            ctx_limit = int(self.config.get().get("default_context_size", 16384) or 16384)
            max_gen_tokens = max(3072, min(12288, ctx_limit - 2048))
            sampling = dict(self.engine.status().get("active_sampling") or {})

            for step in range(max_steps):
                if run.cancel_requested:
                    break
                run.live_content = ""
                run.phase = "Thinking…" if step == 0 else "Analyzing results…"

                payload: dict[str, Any] = {
                    "model": "local-model",
                    "messages": messages,
                    "temperature": float(sampling["temperature"]) if "temperature" in sampling else (0.35 if is_project else 0.65),
                    "max_tokens": int(sampling["max_tokens"]) if "max_tokens" in sampling else max_gen_tokens,
                    "repeat_penalty": float(sampling["repeat_penalty"]) if "repeat_penalty" in sampling else 1.08,
                }
                if "min_p" in sampling:
                    payload["min_p"] = float(sampling["min_p"])
                reasoning = str(sampling.get("reasoning_effort") or "").strip().lower()
                if reasoning == "off":
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                elif reasoning in ("low", "medium", "high"):
                    payload["reasoning_effort"] = reasoning
                if has_tools:
                    payload["tools"] = active_tools
                    payload["tool_choice"] = "auto"

                try:
                    content, tool_calls = self._call_chat_completion(run, base_url, payload)
                except RuntimeError as call_err:
                    err_low = str(call_err).lower()
                    if (
                        has_tools
                        and json_retry_count < 2
                        and (
                            "failed to parse tool call arguments as json" in err_low
                            or "missing closing quote" in err_low
                        )
                    ):
                        json_retry_count += 1
                        run.phase = "Tool JSON truncated — retrying with smaller files…"
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "System notice: your previous tool call failed JSON argument parsing "
                                    "(arguments were too large or had missing closing quotes). Keep each write_file "
                                    "compact (~100 lines / < 4 KB) by splitting HTML, CSS, and JS into separate files, "
                                    "then retry."
                                ),
                            }
                        )
                        continue
                    raise

                if run.cancel_requested:
                    partial = (content or run.live_content).strip()
                    final_text = (partial + "\n\n*(Stopped by user)*").strip()
                    break

                if has_tools and not tool_calls and "<tool_call>" in content.lower():
                    content, tool_calls = parse_fallback_tool_calls(content)

                if not has_tools or not tool_calls:
                    final_text = content or "(Model returned an empty response)"
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": content or "",
                        "tool_calls": tool_calls,
                    }
                )

                for tc in tool_calls:
                    if run.cancel_requested:
                        break
                    fn = tc.get("function") or {}
                    t_name = fn.get("name", "")
                    raw_args = fn.get("arguments") or "{}"
                    arg_parse_error = ""
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError as exc:
                        parsed_args = {}
                        arg_parse_error = (
                            f"Tool call arguments were invalid or truncated JSON ({exc}). "
                            "Split large content into separate smaller write_file calls (< 4 KB each)."
                        )

                    event_entry: dict[str, Any] = {
                        "step": step + 1,
                        "tool": t_name,
                        "arguments": parsed_args,
                        "status": "running",
                        "result": None,
                    }
                    run.events.append(event_entry)

                    result = (
                        {"error": arg_parse_error}
                        if arg_parse_error
                        else self._execute_tool(
                            run,
                            sandbox,
                            t_name,
                            parsed_args,
                            generated_attachments,
                            event_entry=event_entry,
                        )
                    )
                    event_entry["result"] = result
                    event_entry["status"] = (
                        "denied"
                        if isinstance(result, dict) and result.get("denied_by_user")
                        else "error"
                        if isinstance(result, dict) and result.get("error")
                        else "ok"
                    )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", uuid.uuid4().hex[:8]),
                            "name": t_name,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )

                # If a plugin unloaded local LLM to save VRAM and immediate reload is disabled, finish cleanly now
                if not self.engine.get_base_url():
                    lines = []
                    for ev in run.events:
                        if ev.get("status") == "ok" and isinstance(ev.get("result"), dict):
                            r = ev["result"]
                            if ev["tool"] == "generate_image":
                                lines.append(f"Generated image (`{r.get('checkpoint', '')}` · Seed `{r.get('seed', '')}`).")
                            elif ev["tool"] == "generate_audio":
                                lines.append(f"Generated audio (`{r.get('backend', '')}` · Voice `{r.get('voice', '')}`).")
                            elif ev["tool"] == "transcribe_audio" and r.get("text"):
                                lines.append(f"**Transcript ({r.get('file', '')}):**\n{r['text']}")
                    final_text = "\n\n".join(lines) or "Task completed (chat model unloaded to keep VRAM free until your next message)."
                    break
            else:
                final_text = (
                    "Reached the tool step limit (14 steps). Partial tool activity is shown above."
                )

            if run.cancel_requested and not final_text:
                final_text = "*(Stopped by user)*"

            self._finalize_run(
                run,
                session["id"],
                status="cancelled" if run.cancel_requested else "completed",
                content=final_text,
                attachments=generated_attachments,
                title_preview=final_text,
                title_base_url=base_url if self.engine.get_base_url() else None,
            )
        except Exception as exc:
            self._handle_plugin_exception(run, session["id"], exc, "Error")

    def _enhance_prompt_for_comfy(
        self,
        run: RunState,
        base_url: str,
        raw_idea: str,
        default_negative: str,
    ) -> tuple[str, str, bool]:
        """Ask active LLM to expand user idea into a rich positive/negative Stable Diffusion prompt."""
        rules_txt = str(self.config.get().get("comfyui_ai_rules") or "").strip()
        rule_clause = f" Follow these user rules: {rules_txt}." if rules_txt else ""
        payload = {
            "model": "local-model",
            "temperature": 0.7,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert Stable Diffusion / ComfyUI prompt engineer. "
                        "Rewrite and enhance the user's image request into a vivid, detailed English text-to-image prompt "
                        f"(describing subject, lighting, composition, lens/framing, and texture) plus a clean negative prompt.{rule_clause} "
                        'Respond strictly as compact JSON with keys "positive" and "negative".'
                    ),
                },
                {"role": "user", "content": raw_idea},
            ],
        }
        raw_out, _ = self._call_chat_completion(run, base_url, payload)
        cleaned = raw_out.strip()
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                pos = str(parsed.get("positive") or "").strip()
                neg = str(parsed.get("negative") or default_negative).strip()
                if pos:
                    return pos, neg or default_negative, True
            except json.JSONDecodeError:
                pass
        cleaned_no_fence = re.sub(r"^```[a-z]*\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
        if cleaned_no_fence:
            return cleaned_no_fence, default_negative, True
        return raw_idea, default_negative, False

    def _execute_comfy_turn(
        self,
        run: RunState,
        session: dict[str, Any],
        user_text: str,
        base_url: str | None,
    ) -> None:
        try:
            assert self.comfyui is not None
            raw_idea = _COMFY_TAG_RE.sub("", user_text).strip()
            if not raw_idea:
                saved = self.storage.add_message(
                    session_id=session["id"],
                    role="assistant",
                    content="Include an image prompt after `@comfy` (for example: `@comfy cyberpunk cat in neon rain`).",
                )
                run.final_message = saved
                run.status = "completed"
                return

            cfg = self.config.get()
            c_status = self.comfyui.status()
            available_ckpts: list[str] = list(c_status.get("checkpoints") or [])
            ckpt_choice = str(cfg.get("comfyui_default_checkpoint") or "").strip()
            if ckpt_choice and available_ckpts and ckpt_choice not in available_ckpts:
                matched = next((c for c in available_ckpts if Path(c).name.lower() == Path(ckpt_choice).name.lower()), "")
                ckpt_choice = matched or available_ckpts[0]
            if not ckpt_choice and available_ckpts:
                ckpt_choice = available_ckpts[0]

            if not ckpt_choice:
                saved = self.storage.add_message(
                    session_id=session["id"],
                    role="assistant",
                    content="No ComfyUI checkpoint was found. Register a `.safetensors` checkpoint in **Plugins -> Text to Image** first.",
                )
                run.final_message = saved
                run.status = "completed"
                return

            default_neg = str(cfg.get("comfyui_default_negative") or "low quality, blurry, watermark, deformed")
            params = self._resolve_comfy_params(cfg, c_status)
            ckpt_choice = params["checkpoint_name"]
            width = params["width"]
            height = params["height"]
            steps = params["steps"]
            cfg_scale = params["cfg"]
            sampler = params["sampler_name"]
            scheduler = params["scheduler"]
            active_loras = params["loras"]
            enhance_enabled = bool(cfg.get("comfyui_enhance_prompt", False))

            enhanced_used = False
            pos_prompt = raw_idea
            neg_prompt = default_neg

            if enhance_enabled and base_url:
                enh_event: dict[str, Any] = {
                    "step": 1,
                    "tool": "enhance_prompt",
                    "arguments": {"idea": raw_idea},
                    "status": "running",
                    "result": None,
                }
                run.events.append(enh_event)
                run.phase = "Enhancing prompt for ComfyUI…"
                pos_prompt, neg_prompt, enhanced_used = self._enhance_prompt_for_comfy(
                    run, base_url, raw_idea, default_neg
                )
                if run.cancel_requested:
                    enh_event["status"] = "denied"
                    saved = self.storage.add_message(
                        session_id=session["id"],
                        role="assistant",
                        content="*(Stopped by user)*",
                        tool_events=run.events,
                    )
                    run.final_message = saved
                    run.status = "cancelled"
                    return
                enh_event["status"] = "ok"
                enh_event["result"] = {"positive": pos_prompt, "negative": neg_prompt}

            run.live_content = f"**Prompt sent to ComfyUI:** {pos_prompt}"
            run.phase = "Submitting Text to Image workflow…"

            comfy_args: dict[str, Any] = {
                "checkpoint": ckpt_choice,
                "prompt": pos_prompt,
                "negative_prompt": neg_prompt,
                "width": width,
                "height": height,
                "steps": steps,
                "cfg": cfg_scale,
                "sampler": sampler,
            }
            if active_loras:
                comfy_args["loras"] = active_loras
                if len(active_loras) == 1:
                    comfy_args["lora"] = active_loras[0]["name"]
                    comfy_args["lora_strength"] = active_loras[0]["strength"]

            comfy_event: dict[str, Any] = {
                "step": len(run.events) + 1,
                "tool": "comfyui_txt2img",
                "arguments": comfy_args,
                "status": "running",
                "result": None,
            }
            run.events.append(comfy_event)

            unloaded_spec = self._prepare_plugin_memory(run, is_heavy_local=self._is_local_url(c_status.get("url", "")))
            try:
                run.phase = "Submitting ComfyUI workflow…"
                job = self.comfyui.generate_txt2img(
                    {
                        "checkpoint_name": ckpt_choice,
                        "prompt": pos_prompt,
                        "negative_prompt": neg_prompt,
                        "loras": active_loras,
                        "lora_name": active_loras[0]["name"] if active_loras else "",
                        "lora_strength": active_loras[0]["strength"] if active_loras else 0.85,
                        "width": width,
                        "height": height,
                        "steps": steps,
                        "cfg": cfg_scale,
                        "sampler_name": sampler,
                        "scheduler": scheduler,
                        "seed": -1,
                    }
                )
                prompt_id = str(job["prompt_id"])
                deadline = time.time() + 300.0
                final_job = job
                run.active_plugin = "comfyui"

                while time.time() < deadline:
                    if run.cancel_requested:
                        self.comfyui.interrupt()
                        self._finalize_run(
                            run,
                            session["id"],
                            status="cancelled",
                            content=(run.live_content + "\n\n*(Stopped by user)*").strip(),
                        )
                        return
                    final_job = self.comfyui.get_job(prompt_id)
                    st = final_job.get("status")
                    run.phase = f"ComfyUI generating ({st or 'queued'})…"
                    if st in ("completed", "error"):
                        break
                    time.sleep(0.6)
                else:
                    raise RuntimeError("Timed out waiting for ComfyUI to finish rendering.")

                if final_job.get("status") == "error":
                    raise RuntimeError(final_job.get("error") or "ComfyUI workflow failed.")

                saved_atts: list[dict[str, Any]] = []
                for img_info in final_job.get("images") or []:
                    raw_bytes, _ctype = self.comfyui.fetch_image(
                        img_info["filename"],
                        subfolder=img_info.get("subfolder", ""),
                        img_type=img_info.get("type", "output"),
                    )
                    att = self.storage.save_upload(
                        session["id"],
                        img_info["filename"],
                        raw_bytes,
                        source="generated",
                    )
                    saved_atts.append(att)
            finally:
                run.active_plugin = ""
                self._finish_plugin_memory(run, unloaded_spec)

            comfy_event["status"] = "ok"
            comfy_event["result"] = {
                "prompt_id": prompt_id,
                "seed": final_job.get("seed"),
                "images_count": len(saved_atts),
            }

            lora_note = (
                " · LoRAs " + ", ".join(f"`{x['name']}` ({x['strength']:.2f})" for x in active_loras)
                if active_loras
                else ""
            )
            summary_lines = [
                f"**Generated with ComfyUI (`{ckpt_choice}`{lora_note})** · {width}x{height} · Steps {steps} · Seed `{final_job.get('seed')}`",
                "",
                f"**{'Enhanced ' if enhanced_used else ''}Prompt:** {pos_prompt}",
            ]

            self._finalize_run(
                run,
                session["id"],
                status="completed",
                content="\n".join(summary_lines),
                attachments=saved_atts,
                title_preview=pos_prompt,
                title_base_url=base_url if self.engine.get_base_url() else None,
            )
        except Exception as exc:
            self._handle_plugin_exception(run, session["id"], exc, "ComfyUI Error")

    def _execute_audio_turn(
        self,
        run: RunState,
        session: dict[str, Any],
        user_text: str,
        base_url: str | None,
    ) -> None:
        try:
            assert self.audio is not None
            clean_text = _AUDIO_TAG_RE.sub("", user_text).strip()
            if not clean_text:
                saved = self.storage.add_message(
                    session_id=session["id"],
                    role="assistant",
                    content="Provide text after `@audio`, for example: `@audio Welcome to alternatives!`",
                )
                run.final_message = saved
                run.status = "completed"
                return

            run.phase = "Synthesizing audio…"
            ev: dict[str, Any] = {
                "step": 1,
                "tool": "generate_audio",
                "arguments": {"text": clean_text},
                "status": "running",
                "result": None,
            }
            run.events.append(ev)

            a_st = self.audio.status()
            is_heavy = a_st["active_backend"] in ("local_python", "chatterbox", "piper") or (
                a_st["active_backend"] == "http" and self._is_local_url(a_st.get("url", ""))
            )
            unloaded_spec = self._prepare_plugin_memory(
                run,
                is_heavy_local=is_heavy,
                keep_audio_worker=True,
            )
            try:
                run.active_plugin = "audio"
                run.phase = "Synthesizing audio via Text to Audio…"
                synth = self.audio.synthesize(
                    clean_text,
                    phase_callback=lambda msg: setattr(run, "phase", msg),
                    cancel_check=lambda: run.cancel_requested,
                )
            finally:
                run.active_plugin = ""
                self._finish_plugin_memory(run, unloaded_spec)
            if run.cancel_requested or run.status != "running":
                self._finalize_run(run, session["id"], status="cancelled", content="*(Stopped by user)*")
                return
            att = self.storage.save_upload(
                session["id"],
                synth["filename"],
                synth["bytes"],
                source="generated",
            )
            ev["status"] = "ok"
            ev["result"] = {"backend": synth["backend"], "voice": synth["voice"], "file": att["name"]}

            self._finalize_run(
                run,
                session["id"],
                status="completed",
                content=f"**Generated audio** (`{synth['backend']}` · Voice `{synth['voice']}`)",
                attachments=[att],
                title_preview=clean_text,
                title_base_url=base_url if self.engine.get_base_url() else None,
            )
        except Exception as exc:
            self._handle_plugin_exception(run, session["id"], exc, "Audio Error")

    def _execute_embed_turn(
        self,
        run: RunState,
        session: dict[str, Any],
        user_text: str,
        base_url: str | None,
    ) -> None:
        try:
            assert self.embeddings is not None
            raw = _EMBED_TAG_RE.sub("", user_text).strip()
            if not raw:
                saved = self.storage.add_message(
                    session_id=session["id"],
                    role="assistant",
                    content="Provide text after `@embed`, or separate two texts with `|` to compare cosine similarity.",
                )
                run.final_message = saved
                run.status = "completed"
                return

            parts = [p.strip() for p in raw.split("|") if p.strip()]
            run.phase = "Computing text embeddings…"
            ev: dict[str, Any] = {
                "step": 1,
                "tool": "compute_embedding",
                "arguments": {"texts": parts},
                "status": "running",
                "result": None,
            }
            run.events.append(ev)

            run.active_plugin = "embed"
            try:
                res = self.embeddings.embed_texts(parts, cancel_check=lambda: run.cancel_requested)
            finally:
                run.active_plugin = ""
            if run.cancel_requested or run.status != "running":
                self._finalize_run(run, session["id"], status="cancelled", content="*(Stopped by user)*")
                return
            vecs = res["vectors"]
            sim_line = ""
            if len(vecs) >= 2:
                sim = cosine_similarity(vecs[0], vecs[1])
                sim_line = f"\n- **Cosine similarity (text 1 vs 2):** `{sim:.4f}`"

            preview = ", ".join(f"{x:.5f}" for x in vecs[0][:6]) if vecs and vecs[0] else ""
            ev["status"] = "ok"
            ev["result"] = {"count": res["count"], "dimensions": res["dimensions"]}

            self._finalize_run(
                run,
                session["id"],
                status="completed",
                content=(
                    f"**Text Embedding Computed**\n"
                    f"- **Inputs:** {res['count']} · **Dimensions:** `{res['dimensions']}`{sim_line}\n"
                    f"- **Vector[0][:6]:** `[{preview}, ...]`"
                ),
                title_preview=raw,
                title_base_url=base_url,
            )
        except Exception as exc:
            self._handle_plugin_exception(run, session["id"], exc, "Embedding Error")

    def _execute_stt_turn(
        self,
        run: RunState,
        session: dict[str, Any],
        user_text: str,
        base_url: str | None,
    ) -> None:
        try:
            assert self.stt is not None
            path_hint = _STT_TAG_RE.sub("", user_text).strip()
            sandbox = ProjectSandbox(session["project_root"]) if session["mode"] == "project" and session.get("project_root") else None
            target = self._find_session_audio_file(session["id"], path_hint, sandbox)
            if not target:
                saved = self.storage.add_message(
                    session_id=session["id"],
                    role="assistant",
                    content="Attach an audio file via `+` first (or specify a project audio file path after `@stt`).",
                )
                run.final_message = saved
                run.status = "completed"
                return

            run.phase = f"Transcribing {target.name}…"
            ev: dict[str, Any] = {
                "step": 1,
                "tool": "transcribe_audio",
                "arguments": {"file": target.name},
                "status": "running",
                "result": None,
            }
            run.events.append(ev)

            stt_st = self.stt.status()
            is_heavy = stt_st["active_backend"] in ("faster_whisper", "whisper_cpp") or (
                stt_st["active_backend"] == "http" and self._is_local_url(stt_st.get("url", ""))
            )
            unloaded_spec = self._prepare_plugin_memory(run, is_heavy_local=is_heavy)
            try:
                run.active_plugin = "stt"
                run.phase = f"Transcribing {target.name}…"
                res = self.stt.transcribe_file(target, cancel_check=lambda: run.cancel_requested)
            finally:
                run.active_plugin = ""
                self._finish_plugin_memory(run, unloaded_spec)
            if run.cancel_requested or run.status != "running":
                self._finalize_run(run, session["id"], status="cancelled", content="*(Stopped by user)*")
                return

            text_out = str(res.get("text") or "").strip() or "(Empty transcript)"
            ev["status"] = "ok"
            ev["result"] = {"backend": res.get("backend"), "language": res.get("language"), "chars": len(text_out)}

            self._finalize_run(
                run,
                session["id"],
                status="completed",
                content=(
                    f"**Audio Transcript (`{target.name}`)** · `{res.get('backend')}` · Lang `{res.get('language')}`\n\n"
                    f"{text_out}"
                ),
                title_preview=text_out[:200],
                title_base_url=base_url if self.engine.get_base_url() else None,
            )
        except Exception as exc:
            self._handle_plugin_exception(run, session["id"], exc, "Audio to Text Error")

    def _execute_web_turn(
        self,
        run: RunState,
        session: dict[str, Any],
        user_text: str,
        base_url: str | None,
    ) -> None:
        try:
            assert self.browser is not None
            raw = _WEB_TAG_RE.sub("", user_text).strip()
            if not raw:
                saved = self.storage.add_message(
                    session_id=session["id"],
                    role="assistant",
                    content="Provide a URL or search query after `@web`, for example: `@web https://example.com` or `@web latest python release`.",
                )
                run.final_message = saved
                run.status = "completed"
                return

            looks_like_url = bool(
                re.match(r"^(https?://|[a-z0-9.-]+\.[a-z]{2,}(/|$|:))", raw.split()[0], re.IGNORECASE)
            )
            generated_atts: list[dict[str, Any]] = []
            if looks_like_url:
                target_url = raw.split()[0]
                run.phase = f"Opening {target_url}…"
                ev: dict[str, Any] = {
                    "step": 1,
                    "tool": "web_read_page",
                    "arguments": {"url": target_url},
                    "status": "running",
                    "result": None,
                }
                run.events.append(ev)
                web_st = self.browser.status()
                use_pw = web_st.get("mode") == "interactive" or (
                    web_st.get("interactive_ready") and "screenshot" in raw.lower()
                )
                run.active_plugin = "web"
                try:
                    if use_pw:
                        want_shot = "screenshot" in raw.lower()
                        res = self.browser.run_interactive(
                            target_url,
                            capture_screenshot=want_shot,
                            cancel_check=lambda: run.cancel_requested,
                        )
                        shot_bytes = res.pop("screenshot_bytes", None)
                        if shot_bytes:
                            att = self.storage.save_upload(
                                session["id"],
                                f"web_{uuid.uuid4().hex[:6]}.png",
                                shot_bytes,
                                source="generated",
                            )
                            generated_atts.append(att)
                    else:
                        res = self.browser.fetch_page(target_url, cancel_check=lambda: run.cancel_requested)
                finally:
                    run.active_plugin = ""
                ev["status"] = "ok"
                ev["result"] = {"url": res.get("url"), "title": res.get("title"), "mode": res.get("mode")}
                links = res.get("links") or []
                links_md = "\n".join(f"- [{lk['text']}]({lk['url']})" for lk in links[:6])
                snippet = str(res.get("content") or "")[:3500]
                content_out = (
                    f"**{res.get('title') or res.get('url')}** (`{res.get('mode', 'lightweight')}`)\n"
                    f"URL: {res.get('url')}\n\n"
                    f"{snippet}"
                    + (f"\n\n**Top Links:**\n{links_md}" if links_md else "")
                )
            else:
                run.phase = f"Searching web for \"{raw[:42]}\"…"
                ev = {
                    "step": 1,
                    "tool": "web_search",
                    "arguments": {"query": raw},
                    "status": "running",
                    "result": None,
                }
                run.events.append(ev)
                run.active_plugin = "web"
                try:
                    res = self.browser.search(raw, max_results=6, cancel_check=lambda: run.cancel_requested)
                finally:
                    run.active_plugin = ""
                ev["status"] = "ok"
                ev["result"] = {"count": res.get("count", 0)}
                rows = res.get("results") or []
                if rows:
                    lines = [f"**Web Search Results for `{raw}`:**\n"]
                    for idx, item in enumerate(rows, 1):
                        lines.append(f"{idx}. **[{item['title']}]({item['url']})**\n   {item.get('snippet') or ''}")
                    content_out = "\n".join(lines)
                else:
                    content_out = f"No web results returned for `{raw}`."

            if run.cancel_requested or run.status != "running":
                self._finalize_run(run, session["id"], status="cancelled", content="*(Stopped by user)*")
                return

            self._finalize_run(
                run,
                session["id"],
                status="completed",
                content=content_out,
                attachments=generated_atts,
                title_preview=raw[:180],
                title_base_url=base_url if self.engine.get_base_url() else None,
            )
        except Exception as exc:
            self._handle_plugin_exception(run, session["id"], exc, "Web Browser Error")

    def _execute_forecast_turn(
        self,
        run: RunState,
        session: dict[str, Any],
        user_text: str,
        base_url: str | None,
    ) -> None:
        try:
            assert self.forecast is not None
            raw = _FORECAST_TAG_RE.sub("", user_text).strip()
            cfg = self.config.get()
            vals, horizon, col_hint = parse_forecast_prompt(
                raw, default_horizon=int(cfg.get("ts_horizon") or 16)
            )
            sandbox = (
                ProjectSandbox(Path(session["project_root"]))
                if session.get("mode") == "project" and session.get("project_root")
                else None
            )
            source_label = "inline series"
            data_file = self._find_session_data_file(session["id"], "", sandbox)
            if data_file is not None and (len(vals) < 3 or not raw):
                vals, source_label = parse_series_from_file(data_file, target_column=col_hint or None)

            if len(vals) < 2:
                saved = self._finalize_run(
                    run,
                    session["id"],
                    status="completed",
                    content=(
                        "Provide numeric observations or attach a `.csv`, `.tsv`, or `.json` file with `@forecast`, "
                        "for example:\n`@forecast 120 125 131 129 136 142 horizon=6`"
                    ),
                )
                if saved:
                    run.final_message = saved
                    run.status = "completed"
                return

            f_st = self.forecast.status()
            is_heavy = f_st.get("active_backend") in ("timesfm", "chronos") or (
                f_st.get("active_backend") == "http" and self._is_local_url(f_st.get("url", ""))
            )
            run.phase = f"Forecasting {horizon} steps ({source_label})…"
            ev: dict[str, Any] = {
                "step": 1,
                "tool": "forecast_timeseries",
                "arguments": {"points": len(vals), "horizon": horizon, "source": source_label},
                "status": "running",
                "result": None,
            }
            run.events.append(ev)

            unloaded_spec = self._prepare_plugin_memory(
                run,
                is_heavy_local=is_heavy,
                keep_forecast_worker=True,
            )
            generated_atts: list[dict[str, Any]] = []
            try:
                run.active_plugin = "forecast"
                res = self.forecast.forecast(
                    vals,
                    horizon=horizon,
                    source_label=source_label,
                    phase_callback=lambda msg: setattr(run, "phase", msg),
                    cancel_check=lambda: run.cancel_requested,
                )
            finally:
                run.active_plugin = ""
                self._finish_plugin_memory(run, unloaded_spec)

            if run.cancel_requested or run.status != "running":
                self._finalize_run(run, session["id"], status="cancelled", content="*(Stopped by user)*")
                return

            chart_bytes = res.pop("chart_bytes", None)
            chart_name = res.pop("chart_filename", None) or f"forecast_{uuid.uuid4().hex[:6]}.png"
            if chart_bytes:
                att = self.storage.save_upload(
                    session["id"],
                    chart_name,
                    chart_bytes,
                    source="generated",
                )
                generated_atts.append(att)

            ev["status"] = "ok"
            ev["result"] = {
                "backend": res.get("backend"),
                "horizon": horizon,
                "last_observed": res.get("last_observed"),
                "forecast_tail": (res.get("point_forecast") or [])[-1:],
            }
            md_out = format_forecast_markdown(res)
            self._finalize_run(
                run,
                session["id"],
                status="completed",
                content=md_out,
                attachments=generated_atts,
                title_preview=f"Forecast {source_label}",
                title_base_url=base_url if self.engine.get_base_url() else None,
            )
        except Exception as exc:
            self._handle_plugin_exception(run, session["id"], exc, "Time-Series Forecast Error")
