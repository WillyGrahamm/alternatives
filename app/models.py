"""Model inspection, automatic mmproj vision pairing, and user-added model evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .gguf_inspector import GgufMetadata, estimate_memory_fit, inspect_gguf_header
from .hardware import HardwareSnapshot


def analyze_safetensors_file(path: Path) -> dict[str, Any]:
    """Inspect .safetensors JSON header (zero tensor load) to classify LoRA vs Checkpoint vs Audio weights."""
    result: dict[str, Any] = {"role": "unknown", "reason": "", "key_count": 0}
    try:
        if not path.exists() or not path.is_file():
            return result
        file_size = path.stat().st_size
        if file_size < 16:
            return result
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                return result
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > 8 * 1024 * 1024 or header_len > file_size:
                return result
            header_bytes = fh.read(header_len)
        header = json.loads(header_bytes.decode("utf-8", errors="ignore"))
        if not isinstance(header, dict):
            return result
    except (OSError, ValueError, struct.error):
        return result

    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    tensor_keys = [k for k in header.keys() if k != "__metadata__"]
    result["key_count"] = len(tensor_keys)

    meta_keys_low = {str(k).lower() for k in meta.keys()}
    sample_keys_low = [str(k).lower() for k in tensor_keys[:250]]

    lora_meta_markers = ("ss_network_module", "ss_base_model_version", "ss_output_name", "ss_sd_scripts_commit_hash")
    if any(m in meta_keys_low for m in lora_meta_markers):
        result["role"] = "lora"
        result["reason"] = "LoRA training metadata detected in safetensors header."
        return result

    lora_key_tokens = ("lora_unet", "lora_te", "lora_up", "lora_down", ".lora_a", ".lora_b", "lokr_", "loha_")
    if any(any(tok in k for tok in lora_key_tokens) for k in sample_keys_low):
        result["role"] = "lora"
        result["reason"] = "LoRA adapter tensor keys detected."
        return result

    audio_tokens = ("s3gen", "t3_cfg", "speaker_enc", "campplus", "vocoder", "hifigan")
    if any(any(tok in k for tok in audio_tokens) for k in sample_keys_low):
        result["role"] = "audio"
        result["reason"] = "Voice/audio model weights detected."
        return result

    ckpt_tokens = (
        "model.diffusion_model.",
        "first_stage_model.",
        "cond_stage_model.",
        "conditioner.embedders.",
        "model.model.diffusion_model.",
        "single_blocks.",
        "double_blocks.",
    )
    if any(any(tok in k for tok in ckpt_tokens) for k in sample_keys_low):
        result["role"] = "checkpoint"
        result["reason"] = "Diffusion base checkpoint tensor architecture detected."
        return result

    return result


def normalize_model_preset(raw: dict[str, Any], index: int = 0) -> dict[str, Any]:
    """Normalize Engine & Memory + Sampling parameters for one saved model preset."""
    pid = str(raw.get("id") or f"preset_{uuid.uuid4().hex[:8]}").strip()
    name = str(raw.get("name") or f"Preset {index + 1}").strip()[:36] or f"Preset {index + 1}"

    raw_ngl = raw.get("n_gpu_layers", "auto")
    if isinstance(raw_ngl, int):
        ngl: int | str = raw_ngl
    else:
        s_ngl = str(raw_ngl or "auto").strip().lower()
        if s_ngl in ("-1", "all"):
            ngl = -1
        elif s_ngl.lstrip("-").isdigit():
            ngl = int(s_ngl)
        else:
            ngl = "auto"

    try:
        ctx_size = max(512, min(131072, int(raw.get("ctx_size", 16384) or 16384)))
    except (TypeError, ValueError):
        ctx_size = 16384

    kv = str(raw.get("kv_cache_type") or "q8_0").strip().lower()
    if kv not in ("q8_0", "q4_0", "f16"):
        kv = "q8_0"

    flash_attn = bool(raw.get("flash_attn", True))

    try:
        temperature = round(max(0.0, min(2.0, float(raw.get("temperature", 0.6)))), 2)
    except (TypeError, ValueError):
        temperature = 0.6

    try:
        min_p = round(max(0.0, min(1.0, float(raw.get("min_p", 0.05)))), 3)
    except (TypeError, ValueError):
        min_p = 0.05

    try:
        repeat_penalty = round(max(0.8, min(2.0, float(raw.get("repeat_penalty", 1.05)))), 2)
    except (TypeError, ValueError):
        repeat_penalty = 1.05

    try:
        max_tokens = max(128, min(32768, int(raw.get("max_tokens", 4096) or 4096)))
    except (TypeError, ValueError):
        max_tokens = 4096

    reasoning = str(raw.get("reasoning_effort") or "auto").strip().lower()
    if reasoning not in ("auto", "off", "low", "medium", "high"):
        reasoning = "auto"

    return {
        "id": pid,
        "name": name,
        "n_gpu_layers": ngl,
        "ctx_size": ctx_size,
        "kv_cache_type": kv,
        "flash_attn": flash_attn,
        "temperature": temperature,
        "min_p": min_p,
        "repeat_penalty": repeat_penalty,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning,
    }

_QUANT_PATTERN = re.compile(
    r"(?:^|[-_.])(i?q\d+_[0-9a-z_]+|f16|f32|bf16|iq\d+_[a-z0-9]+|q\d+)(?=$|[-_.])",
    re.IGNORECASE,
)


def _normalize_tokens(filename: str) -> list[str]:
    stem = Path(filename).stem
    stem = re.sub(r"^(?:mmproj[-_.])+", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"[-_.]mmproj(?:[-_.][a-z0-9_]+)*$", "", stem, flags=re.IGNORECASE)
    stem = _QUANT_PATTERN.sub("", stem)
    tokens = [t.lower() for t in re.split(r"[^a-zA-Z0-9]+", stem) if t]
    return [t for t in tokens if t not in ("mmproj", "i1", "gguf")]


def _extract_quant_tag(filename: str) -> str:
    stem = Path(filename).stem
    m = re.search(
        r"(i?q\d+_[0-9a-z_]+|iq\d+_[a-z0-9]+|f16|bf16|f32)$",
        stem,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).upper()
    m2 = _QUANT_PATTERN.search(stem)
    return m2.group(1).upper() if m2 else "GGUF"


def make_model_id(path: str | Path) -> str:
    return hashlib.sha1(str(path).lower().encode("utf-8")).hexdigest()[:12]


@dataclass
class MmprojCandidate:
    id: str
    name: str
    path: str
    size_bytes: int
    size_gb: float
    quant: str
    match_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelEntry:
    id: str
    name: str
    path: str
    relative_path: str
    root_dir: str
    format: str  # gguf | safetensors | bin | pt
    runnable: bool
    can_run: bool
    has_memory_warning: bool
    warning_reason: str
    disabled_reason: str
    note: str
    size_bytes: int
    size_gb: float
    quant: str
    supports_vision: bool
    mmproj_path: str | None = None
    mmproj_name: str | None = None
    mmproj_candidates: list[MmprojCandidate] = field(default_factory=list)
    metadata: GgufMetadata | None = None
    memory_estimate: dict[str, Any] | None = None
    presets: list[dict[str, Any]] = field(default_factory=list)
    active_preset_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "path": self.path,
            "relative_path": self.relative_path,
            "root_dir": self.root_dir,
            "format": self.format,
            "runnable": self.runnable,
            "can_run": self.can_run,
            "has_memory_warning": self.has_memory_warning,
            "warning_reason": self.warning_reason,
            "disabled_reason": self.disabled_reason,
            "note": self.note,
            "size_bytes": self.size_bytes,
            "size_gb": round(self.size_gb, 2),
            "quant": self.quant,
            "supports_vision": self.supports_vision,
            "mmproj_path": self.mmproj_path,
            "mmproj_name": self.mmproj_name,
            "mmproj_candidates": [c.to_dict() for c in self.mmproj_candidates],
            "metadata": self.metadata.to_dict() if self.metadata else None,
            "memory_estimate": self.memory_estimate,
            "presets": self.presets,
            "active_preset_id": self.active_preset_id,
        }


def _score_mmproj_match(model_path: Path, mmproj_path: Path) -> float:
    m_tokens = _normalize_tokens(model_path.name)
    p_tokens = _normalize_tokens(mmproj_path.name)
    if not m_tokens or not p_tokens:
        return 0.0

    m_set = set(m_tokens)
    p_set = set(p_tokens)
    overlap = len(m_set & p_set)
    coverage_p = overlap / len(p_set)
    coverage_m = overlap / len(m_set)
    if coverage_p < 0.70 or overlap < 2:
        return 0.0

    score = coverage_p * 0.65 + coverage_m * 0.35
    if model_path.parent == mmproj_path.parent:
        score += 0.08
    if _extract_quant_tag(model_path.name) == _extract_quant_tag(mmproj_path.name):
        score += 0.06
    elif "f16" in mmproj_path.name.lower():
        score += 0.02
    return round(score, 4)


def find_mmproj_candidates(model_path: Path, extra_search_dirs: list[Path] | None = None) -> list[MmprojCandidate]:
    """Search nearby folders (same dir, parent dir, subdirs) for matching mmproj*.gguf files."""
    search_roots: list[Path] = []
    for candidate_dir in [model_path.parent, model_path.parent.parent, *(extra_search_dirs or [])]:
        if candidate_dir and candidate_dir.exists() and candidate_dir.is_dir():
            if candidate_dir not in search_roots:
                search_roots.append(candidate_dir)

    seen: set[str] = set()
    mmprojs: list[Path] = []
    for root in search_roots:
        # Check direct children and 1-level subdirs to avoid scanning huge drives
        for pattern in ("*mmproj*.gguf", "*/*mmproj*.gguf"):
            try:
                for p in root.glob(pattern):
                    if p.is_file():
                        norm = str(p.resolve()).lower()
                        if norm not in seen:
                            seen.add(norm)
                            mmprojs.append(p)
            except OSError:
                continue

    candidates: list[MmprojCandidate] = []
    for mp in mmprojs:
        score = _score_mmproj_match(model_path, mp)
        if score >= 0.70:
            mp_size = mp.stat().st_size
            candidates.append(
                MmprojCandidate(
                    id=make_model_id(mp),
                    name=mp.name,
                    path=str(mp),
                    size_bytes=mp_size,
                    size_gb=round(mp_size / (1024 ** 3), 2),
                    quant=_extract_quant_tag(mp.name),
                    match_score=score,
                )
            )
    candidates.sort(key=lambda c: (c.match_score, c.size_bytes), reverse=True)
    return candidates


def evaluate_added_models(
    added_models: list[dict[str, Any]],
    hardware: HardwareSnapshot,
    context_size: int = 16384,
    kv_quant: str = "q8_0",
) -> list[dict[str, Any]]:
    """Inspect user-added models, validate file & format, pair mmproj, and compute hardware fit."""
    evaluated: list[dict[str, Any]] = []

    for item in added_models:
        raw_path = str(item.get("model_path") or "").strip()
        if not raw_path:
            continue
        model_path = Path(raw_path)
        entry_id = str(item.get("id") or make_model_id(raw_path))
        display_name = str(item.get("name") or model_path.name)
        explicit_mmproj = item.get("mmproj_path")
        raw_presets = item.get("presets") or []
        presets = [normalize_model_preset(p, idx) for idx, p in enumerate(raw_presets) if isinstance(p, dict)]
        active_preset_id = str(item.get("active_preset_id") or "").strip()
        if presets and (not active_preset_id or not any(p["id"] == active_preset_id for p in presets)):
            active_preset_id = presets[0]["id"]
        elif not presets:
            active_preset_id = ""
        active_preset = next((p for p in presets if p["id"] == active_preset_id), None)

        if not model_path.exists() or not model_path.is_file():
            evaluated.append(
                ModelEntry(
                    id=entry_id,
                    name=display_name,
                    path=str(model_path),
                    relative_path=str(model_path),
                    root_dir=str(model_path.parent),
                    format=model_path.suffix.lstrip(".").lower() or "unknown",
                    runnable=False,
                    can_run=False,
                    has_memory_warning=False,
                    warning_reason="",
                    disabled_reason="Model file not found on disk.",
                    note="Missing file",
                    size_bytes=0,
                    size_gb=0.0,
                    quant="MISSING",
                    supports_vision=False,
                ).to_dict()
            )
            continue

        size_bytes = model_path.stat().st_size
        ext = model_path.suffix.lower()

        if ext != ".gguf":
            fmt = ext.lstrip(".") or "unknown"
            is_diffusion = ext in (".safetensors", ".ckpt", ".pt", ".pth")
            evaluated.append(
                ModelEntry(
                    id=entry_id,
                    name=display_name,
                    path=str(model_path),
                    relative_path=model_path.name,
                    root_dir=str(model_path.parent),
                    format=fmt,
                    runnable=False,
                    can_run=False,
                    has_memory_warning=False,
                    warning_reason="",
                    disabled_reason=(
                        f".{fmt} diffusion weight — select in Plugins -> Image Engine (@comfy)."
                        if is_diffusion
                        else f".{fmt} format is not GGUF (unsupported by the LLM engine)."
                    ),
                    note="ComfyUI / Diffusion" if is_diffusion else f"Unsupported .{fmt} format",
                    size_bytes=size_bytes,
                    size_gb=size_bytes / (1024 ** 3),
                    quant=fmt.upper(),
                    supports_vision=False,
                ).to_dict()
            )
            continue

        meta = inspect_gguf_header(model_path)
        if not meta.valid:
            evaluated.append(
                ModelEntry(
                    id=entry_id,
                    name=display_name,
                    path=str(model_path),
                    relative_path=model_path.name,
                    root_dir=str(model_path.parent),
                    format="gguf",
                    runnable=False,
                    can_run=False,
                    has_memory_warning=False,
                    warning_reason="",
                    disabled_reason=f"Invalid GGUF header: {meta.error}",
                    note="Corrupt/invalid GGUF",
                    size_bytes=size_bytes,
                    size_gb=size_bytes / (1024 ** 3),
                    quant=_extract_quant_tag(model_path.name),
                    supports_vision=False,
                    metadata=meta,
                ).to_dict()
            )
            continue

        candidates = find_mmproj_candidates(model_path)
        selected_mp: Path | None = None
        if explicit_mmproj is not None and str(explicit_mmproj).strip():
            cand_p = Path(str(explicit_mmproj))
            if cand_p.exists() and cand_p.is_file():
                selected_mp = cand_p
                if all(c.path.lower() != str(cand_p).lower() for c in candidates):
                    mp_sz = cand_p.stat().st_size
                    candidates.insert(
                        0,
                        MmprojCandidate(
                            id=make_model_id(cand_p),
                            name=cand_p.name,
                            path=str(cand_p),
                            size_bytes=mp_sz,
                            size_gb=round(mp_sz / (1024 ** 3), 2),
                            quant=_extract_quant_tag(cand_p.name),
                            match_score=1.0,
                        ),
                    )

        mp_bytes = selected_mp.stat().st_size if selected_mp else 0
        eff_ctx = int(active_preset["ctx_size"]) if active_preset else context_size
        eff_kv = str(active_preset["kv_cache_type"]) if active_preset else kv_quant
        est = estimate_memory_fit(
            model_size_bytes=size_bytes,
            mmproj_size_bytes=mp_bytes,
            meta=meta,
            hardware=hardware,
            context_size=eff_ctx,
            kv_quant=eff_kv,
        )

        has_warning = est.status == "insufficient"
        warning_reason = est.reasons[0] if (has_warning and est.reasons) else ""

        evaluated.append(
            ModelEntry(
                id=entry_id,
                name=display_name,
                path=str(model_path),
                relative_path=str(model_path),
                root_dir=str(model_path.parent),
                format="gguf",
                runnable=True,
                can_run=True,
                has_memory_warning=has_warning,
                warning_reason=warning_reason,
                disabled_reason="",
                note="GGUF + Vision mmproj" if selected_mp else "GGUF Text-only",
                size_bytes=size_bytes,
                size_gb=size_bytes / (1024 ** 3),
                quant=_extract_quant_tag(model_path.name),
                supports_vision=selected_mp is not None,
                mmproj_path=str(selected_mp) if selected_mp else None,
                mmproj_name=selected_mp.name if selected_mp else None,
                mmproj_candidates=candidates,
                metadata=meta,
                memory_estimate=est.to_dict(),
                presets=presets,
                active_preset_id=active_preset_id,
            ).to_dict()
        )

    return evaluated


def scan_models(
    model_dirs: list[str],
    hardware: HardwareSnapshot,
    context_size: int = 16384,
    kv_quant: str = "q8_0",
) -> dict[str, Any]:
    """Scan directories for GGUF models, pair mmproj vision files, and estimate fit."""
    gguf_llms: list[tuple[Path, Path]] = []
    mmprojs: list[Path] = []
    other_models: list[tuple[Path, Path]] = []

    seen_files: set[str] = set()
    skip_dirs = {
        "python_embeded",
        "python_embedded",
        "site-packages",
        "venv",
        ".venv",
        "node_modules",
        "__pycache__",
        ".git",
        "dist",
        "build",
        "runtime",
    }
    for raw_dir in model_dirs:
        root = Path(raw_dir)
        if not root.exists() or not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda _err: None):
            dirnames[:] = [
                d for d in dirnames if d.lower() not in skip_dirs and not d.startswith(".")
            ]
            for fname in filenames:
                path = Path(dirpath) / fname
                try:
                    if not path.is_file():
                        continue
                    norm = str(path.resolve()).lower()
                except OSError:
                    continue
                if norm in seen_files:
                    continue
                seen_files.add(norm)
                ext = path.suffix.lower()
                if ext == ".gguf":
                    if "mmproj" in path.name.lower():
                        mmprojs.append(path)
                    else:
                        gguf_llms.append((root, path))
                elif ext in (".safetensors", ".ckpt", ".pt", ".pth"):
                    other_models.append((root, path))

    entries: list[ModelEntry] = []

    for root, model_path in sorted(gguf_llms, key=lambda x: x[1].name.lower()):
        size_bytes = model_path.stat().st_size
        meta = inspect_gguf_header(model_path)

        candidates: list[MmprojCandidate] = []
        for mp in mmprojs:
            score = _score_mmproj_match(model_path, mp)
            if score >= 0.70:
                mp_size = mp.stat().st_size
                candidates.append(
                    MmprojCandidate(
                        id=make_model_id(mp),
                        name=mp.name,
                        path=str(mp),
                        size_bytes=mp_size,
                        size_gb=round(mp_size / (1024 ** 3), 2),
                        quant=_extract_quant_tag(mp.name),
                        match_score=score,
                    )
                )
        candidates.sort(key=lambda c: (c.match_score, c.size_bytes), reverse=True)
        best_mp = candidates[0] if candidates else None
        est = estimate_memory_fit(
            model_size_bytes=size_bytes,
            mmproj_size_bytes=best_mp.size_bytes if best_mp else 0,
            meta=meta,
            hardware=hardware,
            context_size=context_size,
            kv_quant=kv_quant,
        )
        has_warning = est.status == "insufficient"

        try:
            rel = str(model_path.relative_to(root))
        except ValueError:
            rel = model_path.name

        entries.append(
            ModelEntry(
                id=make_model_id(model_path),
                name=model_path.name,
                path=str(model_path),
                relative_path=rel,
                root_dir=str(root),
                format="gguf",
                runnable=True,
                can_run=True,
                has_memory_warning=has_warning,
                warning_reason=est.reasons[0] if (has_warning and est.reasons) else "",
                disabled_reason="",
                note="GGUF LLM" + (" + Vision mmproj" if best_mp else " (Text only)"),
                size_bytes=size_bytes,
                size_gb=size_bytes / (1024 ** 3),
                quant=_extract_quant_tag(model_path.name),
                supports_vision=best_mp is not None,
                mmproj_path=best_mp.path if best_mp else None,
                mmproj_name=best_mp.name if best_mp else None,
                mmproj_candidates=candidates,
                metadata=meta,
                memory_estimate=est.to_dict(),
            )
        )

    for root, other_path in sorted(other_models, key=lambda x: x[1].name.lower()):
        size_bytes = other_path.stat().st_size
        fmt = other_path.suffix.lstrip(".").lower()
        try:
            rel = str(other_path.relative_to(root))
        except ValueError:
            rel = other_path.name
        entries.append(
            ModelEntry(
                id=make_model_id(other_path),
                name=other_path.name,
                path=str(other_path),
                relative_path=rel,
                root_dir=str(root),
                format=fmt,
                runnable=False,
                can_run=False,
                has_memory_warning=False,
                warning_reason="",
                disabled_reason=f".{fmt} diffusion weight — select in Plugins -> Image Engine (@comfy).",
                note="ComfyUI / Diffusion",
                size_bytes=size_bytes,
                size_gb=size_bytes / (1024 ** 3),
                quant=fmt.upper(),
                supports_vision=False,
                metadata=None,
                memory_estimate=None,
            )
        )

    return {
        "models": [e.to_dict() for e in entries],
        "mmproj_files": [
            {
                "id": make_model_id(mp),
                "name": mp.name,
                "path": str(mp),
                "size_gb": round(mp.stat().st_size / (1024 ** 3), 2),
                "quant": _extract_quant_tag(mp.name),
            }
            for mp in sorted(mmprojs, key=lambda p: p.name.lower())
        ],
    }
