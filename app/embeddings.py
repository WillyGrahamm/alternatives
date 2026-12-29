"""Local Text Embedding runtime and semantic search powered by llama-server --embedding or external API."""

from __future__ import annotations

import math
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from .config import AppPaths, ConfigManager
from .engine import LlamaEngineManager
from .runtime_setup import kill_proc_tree, run_cancellable_call

_SKIP_SEARCH_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    "venv",
    ".venv",
    "python_embeded",
    "python_embedded",
    "site-packages",
    "dist",
    "build",
}
_SEARCH_EXTS = {
    ".txt",
    ".md",
    ".markdown",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".html",
    ".css",
    ".sql",
    ".rs",
    ".go",
    ".java",
    ".c",
    ".cpp",
    ".h",
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def _remote_kwargs(url: str) -> dict[str, Any]:
    low = (url or "").lower()
    if "ngrok" in low:
        return {"headers": {"ngrok-skip-browser-warning": "1"}}
    return {}


class EmbeddingManager:
    """Manage a lightweight llama-server --embedding server or external /v1/embeddings API."""

    def __init__(self, paths: AppPaths, config: ConfigManager, engine: LlamaEngineManager) -> None:
        self.paths = paths
        self.config = config
        self.engine = engine
        self.log_path = paths.logs_dir / "embeddings.log"
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self._port: int | None = None
        self._active_model_path: str | None = None
        self._last_error: str = ""
        self._last_dim: int | None = None
        self._vec_cache: dict[tuple[str, float, str], list[float]] = {}

    def _external_url(self) -> str:
        raw = str(self.config.get().get("embed_url") or "").strip().rstrip("/")
        return re.sub(r"/v1/?$", "", raw, flags=re.IGNORECASE) if raw else ""

    def get_base_url(self) -> str | None:
        ext = self._external_url()
        if ext:
            return ext
        with self._lock:
            if self._proc and self._proc.poll() is None and self._port:
                return f"http://127.0.0.1:{self._port}"
        return None

    def registered_embedding_models(self) -> list[dict[str, str]]:
        """Return manually registered GGUF embedding models (no implicit auto-scanning)."""
        cfg = self.config.get()
        seen: set[str] = set()
        models: list[dict[str, str]] = []

        def _add_file(fp: Path, registered_path: str, origin: str) -> None:
            if not fp.exists() or not fp.is_file() or fp.suffix.lower() != ".gguf":
                return
            if "mmproj" in fp.name.lower():
                return
            res = str(fp.resolve())
            if res.lower() in seen:
                return
            seen.add(res.lower())
            models.append(
                {
                    "name": fp.name,
                    "path": res,
                    "folder": str(fp.parent.resolve()),
                    "registered_path": registered_path,
                    "origin": origin,
                }
            )

        raw_entries = list(cfg.get("embed_models") or [])
        cur = str(cfg.get("embed_model_path") or "").strip().strip('"')
        if not raw_entries and cur:
            raw_entries.append(cur)

        for entry in raw_entries:
            s = str(entry or "").strip().strip('"')
            if not s:
                continue
            p = Path(s)
            if not p.exists():
                continue
            if p.is_file():
                _add_file(p, str(p.resolve()), "file")
            elif p.is_dir():
                for dirpath, dirnames, filenames in os.walk(p, onerror=lambda _e: None):
                    dirnames[:] = [x for x in dirnames if x.lower() not in _SKIP_SEARCH_DIRS and not x.startswith(".")]
                    for fn in sorted(filenames, key=str.lower):
                        _add_file(Path(dirpath) / fn, str(p.resolve()), "folder")

        return models

    def status(self) -> dict[str, Any]:
        cfg = self.config.get()
        enabled = bool(cfg.get("embed_enabled", False))
        ext = self._external_url()
        models = self.registered_embedding_models()
        model_path = str(cfg.get("embed_model_path") or "").strip().strip('"')
        if models:
            if not model_path or not any(m["path"].lower() == model_path.lower() for m in models):
                model_path = models[0]["path"]
        bin_path = self.engine.get_binary_path()

        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            if self._proc is not None and not alive:
                self._proc = None
                self._port = None
                if self._log_fh:
                    try:
                        self._log_fh.close()
                    except OSError:
                        pass
                    self._log_fh = None
            port = self._port
            active_model = self._active_model_path
            err = self._last_error
            dim = self._last_dim

        ext_running = False
        if ext and enabled:
            rkw = _remote_kwargs(ext)
            tmo = httpx.Timeout(1.5, connect=0.8) if rkw else httpx.Timeout(0.9, connect=0.35)
            for suffix in ("/health", "/v1/models"):
                try:
                    r = httpx.get(f"{ext}{suffix}", timeout=tmo, **rkw)
                    if 200 <= r.status_code < 300:
                        ext_running = True
                        break
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    break
                except httpx.HTTPError:
                    continue

        running = bool(ext_running if ext else alive)
        model_ready = bool(ext_running if ext else (model_path and Path(model_path).exists()))
        requirements = {
            "engine_or_url": {
                "ok": bool(ext_running or bin_path),
                "label": "Inference Engine binary or remote Colab /v1/embeddings URL",
                "path": ext if ext_running else (bin_path or ""),
            },
            "model_or_url": {
                "ok": model_ready,
                "label": "Embedding GGUF model added (or remote Embeddings URL)",
                "path": ext if ext_running else model_path,
            },
        }
        return {
            "enabled": enabled,
            "mode": "external" if ext else "managed",
            "running": running,
            "binary_found": bool(bin_path),
            "embed_url": ext,
            "model_path": model_path,
            "model_name": Path(active_model or model_path).name if (active_model or model_path) else "",
            "active_model_path": active_model or "",
            "context_size": int(cfg.get("embed_context_size") or 2048),
            "port": port if alive else None,
            "dimensions": dim,
            "error": err,
            "models": models,
            "requirements": requirements,
        }

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            log_fh = self._log_fh
            self._proc = None
            self._log_fh = None
            self._port = None
            self._active_model_path = None
        kill_proc_tree(proc, wait_timeout=1.2)
        if log_fh is not None:
            try:
                log_fh.close()
            except OSError:
                pass
        return self.status()

    def start(self, model_path: str | None = None) -> dict[str, Any]:
        cfg = self.config.get()
        ext = self._external_url()
        if ext:
            return self.status()

        chosen = str(model_path or self.status().get("model_path") or "").strip().strip('"')
        if not chosen:
            raise ValueError("Select an embedding .gguf model first in Plugins -> Text Embedding.")
        model_file = Path(chosen)
        if not model_file.exists():
            raise FileNotFoundError(f"Embedding model not found: {chosen}")

        bin_path = self.engine.get_binary_path()
        if not bin_path:
            raise FileNotFoundError("Inference engine binary not found. Configure it in Settings -> GPU & Engine.")

        with self._lock:
            if (
                self._proc
                and self._proc.poll() is None
                and self._active_model_path == str(model_file)
            ):
                return self.status()

        self.stop()
        ctx_size = max(512, min(32768, int(cfg.get("embed_context_size") or 2048)))

        with self._lock:
            port = _find_free_port()
            log_fh = self.log_path.open("w", encoding="utf-8", errors="replace")
            # Keep embedding server lightweight (-ngl 0 avoids competing for primary GPU VRAM if LLM is loaded)
            cmd = [
                bin_path,
                "-m",
                str(model_file),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                str(ctx_size),
                "-ngl",
                "0",
                "--embedding",
            ]
            self._last_error = ""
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
            self._active_model_path = str(model_file)

        deadline = time.time() + 60.0
        health_url = f"http://127.0.0.1:{port}/health"
        while time.time() < deadline:
            if proc.poll() is not None:
                self._last_error = f"Embedding server exited with code {proc.returncode}"
                self.stop()
                raise RuntimeError(self._last_error)
            try:
                r = httpx.get(health_url, timeout=1.5)
                if r.status_code == 200:
                    return self.status()
            except httpx.HTTPError:
                pass
            time.sleep(0.35)

        self._last_error = "Timed out waiting for embedding server to start."
        self.stop()
        raise RuntimeError(self._last_error)

    def ensure_running(self) -> str:
        base_url = self.get_base_url()
        if base_url:
            return base_url
        cfg = self.config.get()
        if not cfg.get("embed_enabled", False):
            raise RuntimeError("Text Embedding plugin is disabled. Enable it in Plugins -> Text Embedding.")
        st = self.start()
        if not st.get("running"):
            raise RuntimeError("Embedding server failed to start.")
        url = self.get_base_url()
        if not url:
            raise RuntimeError("Embedding server URL is unavailable.")
        return url

    def embed_texts(self, texts: list[str], *, cancel_check: Any = None) -> dict[str, Any]:
        clean = [str(t or "").strip() for t in texts if str(t or "").strip()]
        if not clean:
            raise ValueError("No non-empty texts provided for embedding.")
        if cancel_check and cancel_check():
            raise InterruptedError("Stopped by user.")
        base_url = self.ensure_running()
        resp = run_cancellable_call(
            lambda: httpx.post(
                f"{base_url}/v1/embeddings",
                json={"model": "local-embedding", "input": clean},
                timeout=60.0,
                **_remote_kwargs(base_url),
            ),
            timeout_sec=65.0,
            cancel_check=cancel_check,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Embedding API error ({resp.status_code}): {resp.text[:300]}")
        body = resp.json()
        data = sorted(body.get("data") or [], key=lambda x: int(x.get("index", 0)))
        vectors = [list(map(float, item.get("embedding") or [])) for item in data]
        dim = len(vectors[0]) if vectors and vectors[0] else 0
        with self._lock:
            if dim:
                self._last_dim = dim
        return {
            "count": len(vectors),
            "dimensions": dim,
            "vectors": vectors,
        }

    def semantic_search(
        self,
        project_root: Path,
        query: str,
        top_k: int = 5,
        *,
        cancel_check: Any = None,
    ) -> dict[str, Any]:
        clean_q = (query or "").strip()
        if not clean_q:
            raise ValueError("Semantic search query cannot be empty.")
        if cancel_check and cancel_check():
            raise InterruptedError("Stopped by user.")
        base_url = self.ensure_running()
        model_key = self._active_model_path or base_url

        chunks: list[dict[str, Any]] = []
        root_real = Path(os.path.realpath(project_root))
        for dirpath, dirnames, filenames in os.walk(root_real, onerror=lambda _e: None):
            dirnames[:] = [d for d in dirnames if d.lower() not in _SKIP_SEARCH_DIRS and not d.startswith(".")]
            for fname in sorted(filenames, key=str.lower):
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() not in _SEARCH_EXTS:
                    continue
                try:
                    stat = fpath.stat()
                    if stat.st_size > 256 * 1024 or stat.st_size == 0:
                        continue
                    text = fpath.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    continue
                if not text:
                    continue
                rel = str(fpath.relative_to(root_real)).replace("\\", "/")
                excerpt = text[:2200]
                chunks.append(
                    {
                        "path": rel,
                        "mtime": float(stat.st_mtime),
                        "text": f"File: {rel}\n{excerpt}",
                        "preview": text[:400],
                    }
                )
                if len(chunks) >= 60:
                    break
            if len(chunks) >= 60:
                break

        q_res = self.embed_texts([clean_q], cancel_check=cancel_check)
        q_vec = q_res["vectors"][0]

        missing_indices: list[int] = []
        chunk_vecs: list[list[float] | None] = [None] * len(chunks)
        for idx, ch in enumerate(chunks):
            ckey = (ch["path"], ch["mtime"], model_key)
            cached = self._vec_cache.get(ckey)
            if cached is not None:
                chunk_vecs[idx] = cached
            else:
                missing_indices.append(idx)

        if missing_indices:
            batch_texts = [chunks[i]["text"] for i in missing_indices]
            b_res = self.embed_texts(batch_texts, cancel_check=cancel_check)
            for idx, vec in zip(missing_indices, b_res["vectors"]):
                ch = chunks[idx]
                self._vec_cache[(ch["path"], ch["mtime"], model_key)] = vec
                chunk_vecs[idx] = vec

        scored: list[dict[str, Any]] = []
        for ch, vec in zip(chunks, chunk_vecs):
            if not vec:
                continue
            scored.append(
                {
                    "path": ch["path"],
                    "score": round(cosine_similarity(q_vec, vec), 4),
                    "preview": ch["preview"],
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return {
            "query": clean_q,
            "dimensions": q_res["dimensions"],
            "scanned_files": len(chunks),
            "matches": scored[: max(1, min(10, int(top_k)))],
        }
