"""ComfyUI auto-detection, process launcher, extra model paths sync, and txt2img API client."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import httpx

from .config import AppPaths, ConfigManager
from .models import analyze_safetensors_file
from .runtime_setup import kill_proc_tree

_DIFFUSION_EXTS = {".safetensors", ".ckpt", ".pt", ".pth"}


def _candidate_comfy_dirs(configured_dir: str = "", cache_dir: Path | None = None) -> list[Path]:
    cands: list[Path] = []
    if configured_dir and configured_dir.strip():
        base = Path(configured_dir.strip().strip('"'))
        if base.is_file():
            base = base.parent
        cands.extend(
            [
                base,
                base / "ComfyUI",
                base / "ComfyUI_windows_portable" / "ComfyUI",
                base.parent / "ComfyUI",
            ]
        )

    if cache_dir:
        cands.extend(
            [
                cache_dir,
                cache_dir / "ComfyUI",
                cache_dir / "ComfyUI_windows_portable" / "ComfyUI",
            ]
        )

    dedup: list[Path] = []
    seen: set[str] = set()
    for p in cands:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            dedup.append(p)
    return dedup


def _find_comfy_python(comfy_dir: Path) -> str:
    py_candidates = [
        comfy_dir / "venv" / "Scripts" / "python.exe",
        comfy_dir / ".venv" / "Scripts" / "python.exe",
        comfy_dir / "python_embeded" / "python.exe",
        comfy_dir.parent / "python_embeded" / "python.exe",
        comfy_dir / "venv" / "bin" / "python",
        comfy_dir / ".venv" / "bin" / "python",
    ]
    for p in py_candidates:
        if p.exists() and p.is_file():
            return str(p)
    return ""


def _find_suggested_portable_dir() -> str:
    from .config import get_bundle_root

    roots = [get_bundle_root(), Path.cwd()]
    if not getattr(sys, "frozen", False):
        roots.append(get_bundle_root().parent)
    for r in roots:
        for cand in (r / "ComfyUI_windows_portable" / "ComfyUI", r / "ComfyUI"):
            if (cand / "main.py").is_file() and _find_comfy_python(cand):
                return str(cand.resolve())
    return ""


def _matches_comfy_role(path: Path, expected_kind: str) -> bool:
    """Return False when a .safetensors header explicitly proves the opposite role (LoRA vs Checkpoint)."""
    if path.suffix.lower() != ".safetensors":
        return True
    role = analyze_safetensors_file(path).get("role", "unknown")
    if expected_kind == "checkpoint" and role == "lora":
        return False
    if expected_kind == "lora" and role == "checkpoint":
        return False
    return True


def _scan_relative_weights(folder: Path, expected_kind: str = "") -> list[str]:
    if not folder.exists() or not folder.is_dir():
        return []
    found: list[str] = []
    try:
        for dirpath, dirnames, filenames in os.walk(folder, onerror=lambda _err: None):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
            for fname in filenames:
                p = Path(dirpath) / fname
                if p.suffix.lower() in _DIFFUSION_EXTS:
                    if expected_kind and not _matches_comfy_role(p, expected_kind):
                        continue
                    found.append(str(p.relative_to(folder)).replace("\\", "/"))
        found.sort(key=str.lower)
    except OSError:
        return []
    return found


def analyze_comfy_asset_target(path: Path, expected_kind: str) -> dict[str, Any]:
    """Analyze a single file or folder before/upon registration without modifying disk layout."""
    opposite_kind = "lora" if expected_kind == "checkpoint" else "checkpoint"
    if path.is_file():
        if path.suffix.lower() == ".safetensors":
            info = analyze_safetensors_file(path)
            role = info.get("role", "unknown")
            if role == opposite_kind:
                return {
                    "ok": False,
                    "role": role,
                    "matched": 0,
                    "skipped_opposite": 1,
                    "message": (
                        f"Detected {role.upper()} weights in {path.name} ({info.get('reason') or 'header match'}). "
                        f"Add it under {'LoRAs' if role == 'lora' else 'Checkpoints'} instead."
                    ),
                }
        return {
            "ok": True,
            "role": expected_kind,
            "matched": 1,
            "skipped_opposite": 0,
            "message": f"Verified {path.name} for {expected_kind}.",
        }

    matched = 0
    skipped_opposite = 0
    for dirpath, dirnames, filenames in os.walk(path, onerror=lambda _err: None):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
        for fname in filenames:
            p = Path(dirpath) / fname
            if p.suffix.lower() not in _DIFFUSION_EXTS:
                continue
            if p.suffix.lower() == ".safetensors":
                role = analyze_safetensors_file(p).get("role", "unknown")
                if role == opposite_kind:
                    skipped_opposite += 1
                    continue
            matched += 1

    noun = "checkpoint" if expected_kind == "checkpoint" else "LoRA"
    opp_noun = "LoRA" if expected_kind == "checkpoint" else "checkpoint"
    msg = f"Folder analyzed: {matched} {noun}(s) detected"
    if skipped_opposite:
        msg += f"; skipped {skipped_opposite} detected {opp_noun} file(s) so lists stay clean"
    msg += "."
    return {
        "ok": True,
        "role": expected_kind,
        "matched": matched,
        "skipped_opposite": skipped_opposite,
        "message": msg,
    }


def _collect_extra_assets(
    raw_paths: list[str],
    existing_names: list[str],
    comfy_subdir_root: Path | None,
    *,
    source_map: dict[str, dict[str, str]] | None = None,
    expected_kind: str = "",
    seen_files: set[str] | None = None,
    out_folder_dirs: list[str] | None = None,
    out_file_only_dirs: list[str] | None = None,
) -> list[str]:
    """Resolve user-registered files or folders into weight names and unique extra dirs."""
    extra_dirs: list[str] = []
    seen_dirs: set[str] = set()
    explicit_folder_keys: set[str] = set()
    file_parent_dirs: list[Path] = []
    seen_names: set[str] = {n.lower() for n in existing_names}
    resolved_files: set[str] = seen_files if seen_files is not None else set()

    def _is_inside_comfy_subdir(resolved: Path) -> bool:
        if not comfy_subdir_root:
            return False
        return (
            resolved == comfy_subdir_root
            or comfy_subdir_root in resolved.parents
            or resolved in comfy_subdir_root.parents
        )

    def _add_dir(d: Path) -> None:
        resolved = d.resolve()
        if _is_inside_comfy_subdir(resolved):
            return
        key = str(resolved).lower()
        if key not in seen_dirs:
            seen_dirs.add(key)
            extra_dirs.append(str(resolved))

    for raw in raw_paths:
        s = str(raw or "").strip()
        if not s:
            continue
        p = Path(s)
        if not p.exists():
            continue
        if p.is_file() and p.suffix.lower() in _DIFFUSION_EXTS:
            if expected_kind and not _matches_comfy_role(p, expected_kind):
                continue
            res_file = p.resolve()
            res_file_key = str(res_file).lower()
            _add_dir(p.parent)
            if not _is_inside_comfy_subdir(p.parent.resolve()):
                file_parent_dirs.append(p.parent.resolve())
            if comfy_subdir_root and comfy_subdir_root in res_file.parents:
                entry_name = str(res_file.relative_to(comfy_subdir_root)).replace("\\", "/")
            else:
                entry_name = p.name
            if res_file_key not in resolved_files and entry_name.lower() not in seen_names:
                resolved_files.add(res_file_key)
                seen_names.add(entry_name.lower())
                existing_names.append(entry_name)
            if source_map is not None:
                source_map[entry_name.lower()] = {
                    "name": entry_name,
                    "registered_path": str(res_file),
                    "origin": "file",
                }
        elif p.is_dir():
            res_dir = p.resolve()
            if not _is_inside_comfy_subdir(res_dir):
                explicit_folder_keys.add(str(res_dir).lower())
                if out_folder_dirs is not None and str(res_dir) not in out_folder_dirs:
                    out_folder_dirs.append(str(res_dir))
            rel_weights = _scan_relative_weights(p, expected_kind=expected_kind)
            _add_dir(p)
            for rel_name in rel_weights:
                res_file_key = str((res_dir / rel_name).resolve()).lower()
                if res_file_key not in resolved_files and rel_name.lower() not in seen_names:
                    resolved_files.add(res_file_key)
                    seen_names.add(rel_name.lower())
                    existing_names.append(rel_name)
                if source_map is not None:
                    source_map.setdefault(
                        rel_name.lower(),
                        {"name": rel_name, "registered_path": str(res_dir), "origin": "folder"},
                    )

    if out_file_only_dirs is not None:
        seen_fo: set[str] = set()
        for parent_dir in file_parent_dirs:
            k = str(parent_dir).lower()
            if k in explicit_folder_keys or k in seen_fo:
                continue
            seen_fo.add(k)
            out_file_only_dirs.append(str(parent_dir))

    return extra_dirs


def detect_comfyui_installation(
    configured_dir: str = "",
    added_models: list[dict[str, Any]] | None = None,
    cache_dir: Path | None = None,
    registered_checkpoints: list[str] | None = None,
    registered_loras: list[str] | None = None,
) -> dict[str, Any]:
    """Locate ComfyUI inside AppData cache or configured folder (never cross-adds from Models tab)."""
    del added_models
    detected_dir: Path | None = None
    for cand in _candidate_comfy_dirs(configured_dir, cache_dir=cache_dir):
        if cand.exists() and cand.is_dir() and (cand / "main.py").is_file():
            detected_dir = cand.resolve()
            break

    main_py_found = detected_dir is not None
    python_path = _find_comfy_python(detected_dir) if detected_dir else ""
    installed = bool(main_py_found and python_path)
    checkpoints = _scan_relative_weights(detected_dir / "models" / "checkpoints", expected_kind="checkpoint") if detected_dir else []
    loras = _scan_relative_weights(detected_dir / "models" / "loras", expected_kind="lora") if detected_dir else []
    vaes = _scan_relative_weights(detected_dir / "models" / "vae") if detected_dir else []

    ckpt_source_map: dict[str, dict[str, str]] = {
        n.lower(): {"name": n, "registered_path": "", "origin": "comfyui"} for n in checkpoints
    }
    lora_source_map: dict[str, dict[str, str]] = {
        n.lower(): {"name": n, "registered_path": "", "origin": "comfyui"} for n in loras
    }

    comfy_ckpt_root = (detected_dir / "models" / "checkpoints").resolve() if detected_dir else None
    comfy_lora_root = (detected_dir / "models" / "loras").resolve() if detected_dir else None

    seen_ckpt_files: set[str] = {
        str((comfy_ckpt_root / n).resolve()).lower() for n in checkpoints
    } if comfy_ckpt_root else set()
    seen_lora_files: set[str] = {
        str((comfy_lora_root / n).resolve()).lower() for n in loras
    } if comfy_lora_root else set()

    folder_ckpt_dirs: list[str] = []
    file_only_ckpt_dirs: list[str] = []
    folder_lora_dirs: list[str] = []
    file_only_lora_dirs: list[str] = []

    ckpt_inputs = list(registered_checkpoints or [])
    extra_ckpt_dirs = _collect_extra_assets(
        ckpt_inputs,
        checkpoints,
        comfy_ckpt_root,
        source_map=ckpt_source_map,
        expected_kind="checkpoint",
        seen_files=seen_ckpt_files,
        out_folder_dirs=folder_ckpt_dirs,
        out_file_only_dirs=file_only_ckpt_dirs,
    )
    extra_lora_dirs = _collect_extra_assets(
        list(registered_loras or []),
        loras,
        comfy_lora_root,
        source_map=lora_source_map,
        expected_kind="lora",
        seen_files=seen_lora_files,
        out_folder_dirs=folder_lora_dirs,
        out_file_only_dirs=file_only_lora_dirs,
    )

    checkpoint_items = [
        ckpt_source_map.get(n.lower(), {"name": n, "registered_path": "", "origin": "comfyui"}) for n in checkpoints
    ]
    lora_items = [
        lora_source_map.get(n.lower(), {"name": n, "registered_path": "", "origin": "comfyui"}) for n in loras
    ]

    requirements = {
        "main_py": {
            "ok": main_py_found,
            "label": "ComfyUI Core (main.py)",
            "expected": "ComfyUI\\main.py inside selected or cache folder",
            "path": str(detected_dir / "main.py") if detected_dir else "",
        },
        "python_exe": {
            "ok": bool(python_path),
            "label": "Isolated Python (python_embeded\\python.exe or venv\\Scripts\\python.exe)",
            "expected": "python_embeded\\python.exe or venv\\Scripts\\python.exe",
            "path": python_path,
        },
        "checkpoint": {
            "ok": len(checkpoints) > 0,
            "label": "At least 1 Checkpoint (.safetensors / .ckpt)",
            "count": len(checkpoints),
        },
    }

    return {
        "installed": installed,
        "main_py_found": main_py_found,
        "comfyui_dir": str(detected_dir) if detected_dir else "",
        "python_path": python_path,
        "suggested_dir": "" if installed or configured_dir.strip() else _find_suggested_portable_dir(),
        "requirements": requirements,
        "checkpoints": checkpoints,
        "loras": loras,
        "checkpoint_items": checkpoint_items,
        "lora_items": lora_items,
        "vaes": vaes,
        "extra_checkpoint_dirs": extra_ckpt_dirs,
        "extra_lora_dirs": extra_lora_dirs,
        "resolved_checkpoint_files": sorted(seen_ckpt_files),
        "resolved_lora_files": sorted(seen_lora_files),
        "folder_checkpoint_dirs": folder_ckpt_dirs,
        "file_only_checkpoint_dirs": file_only_ckpt_dirs,
        "folder_lora_dirs": folder_lora_dirs,
        "file_only_lora_dirs": file_only_lora_dirs,
    }


def write_extra_model_paths_yaml(
    paths: AppPaths,
    extra_checkpoint_dirs: list[str],
    extra_lora_dirs: list[str] | None = None,
) -> Path | None:
    """Write AppData/Local/Alternatives/comfy_extra_paths.yaml so ComfyUI reads models in place."""
    target = paths.root / "comfy_extra_paths.yaml"
    lora_dirs = extra_lora_dirs or []
    if not extra_checkpoint_dirs and not lora_dirs:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    lines = ["alternatives_extra:"]
    if extra_checkpoint_dirs:
        lines.append("  checkpoints: |")
        for d in extra_checkpoint_dirs:
            lines.append(f"    {d.replace(os.sep, '/')}")
    if lora_dirs:
        lines.append("  loras: |")
        for d in lora_dirs:
            lines.append(f"    {d.replace(os.sep, '/')}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def build_txt2img_workflow(
    *,
    checkpoint_name: str,
    prompt: str,
    negative_prompt: str = "",
    lora_name: str = "",
    lora_strength: float = 0.85,
    loras: list[dict[str, Any]] | None = None,
    width: int = 1024,
    height: int = 1024,
    steps: int = 25,
    cfg: float = 7.0,
    sampler_name: str = "euler",
    scheduler: str = "normal",
    seed: int = -1,
    batch_size: int = 1,
) -> tuple[dict[str, Any], int]:
    """Construct a standard ComfyUI API workflow graph for text-to-image (with multi-LoRA chaining)."""
    actual_seed = int(seed) if seed is not None and int(seed) >= 0 else random.randint(1, 2**50 - 1)
    model_ref: list[Any] = ["4", 0]
    clip_ref: list[Any] = ["4", 1]

    workflow: dict[str, Any] = {
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint_name},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": max(256, min(2048, int(width))),
                "height": max(256, min(2048, int(height))),
                "batch_size": max(1, min(4, int(batch_size))),
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["3", 0],
                "vae": ["4", 2],
            },
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": "alternatives",
                "images": ["8", 0],
            },
        },
    }

    normalized_loras: list[dict[str, Any]] = []
    if loras:
        for item in loras:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if name:
                normalized_loras.append({"name": name, "strength": float(item.get("strength", 0.85))})
    elif lora_name and lora_name.strip():
        normalized_loras.append({"name": lora_name.strip(), "strength": float(lora_strength)})

    for idx, entry in enumerate(normalized_loras):
        node_id = str(10 + idx)
        strength = float(entry["strength"])
        workflow[node_id] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": entry["name"],
                "strength_model": strength,
                "strength_clip": strength,
            },
        }
        model_ref = [node_id, 0]
        clip_ref = [node_id, 1]

    workflow["6"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "text": prompt.strip(),
            "clip": clip_ref,
        },
    }
    workflow["7"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "text": negative_prompt.strip(),
            "clip": clip_ref,
        },
    }
    workflow["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": actual_seed,
            "steps": max(1, min(100, int(steps))),
            "cfg": max(1.0, min(30.0, float(cfg))),
            "sampler_name": sampler_name or "euler",
            "scheduler": scheduler or "normal",
            "denoise": 1.0,
            "model": model_ref,
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0],
        },
    }
    return workflow, actual_seed


def write_ui_txt2img_workflow(
    comfy_dir: str | Path,
    *,
    checkpoint_name: str,
    loras: list[dict[str, Any]] | None = None,
    negative_prompt: str = "low quality, blurry, watermark, deformed",
    width: int = 1024,
    height: int = 1024,
    steps: int = 25,
    cfg: float = 7.0,
    sampler_name: str = "euler",
    scheduler: str = "normal",
) -> Path | None:
    """Save a LiteGraph UI workflow into ComfyUI/user/default/workflows/ so Open ComfyUI shows a ready graph."""
    cdir = Path(comfy_dir)
    if not (cdir / "main.py").is_file():
        return None
    wf_dir = cdir / "user" / "default" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    target = wf_dir / "alternatives_txt2img_lora.json"

    active_loras = [x for x in (loras or []) if isinstance(x, dict) and str(x.get("name") or "").strip()]
    lora_name = str(active_loras[0]["name"]).strip() if active_loras else ""
    lora_str = float(active_loras[0].get("strength", 0.85)) if active_loras else 0.85
    lora_mode = 0 if active_loras else 4  # mode 4 = bypassed so LoRA node stays wired cleanly when unused

    graph = {
        "last_node_id": 10,
        "last_link_id": 11,
        "nodes": [
            {
                "id": 4,
                "type": "CheckpointLoaderSimple",
                "pos": [40, 120],
                "size": [320, 98],
                "flags": {},
                "order": 0,
                "mode": 0,
                "inputs": [],
                "outputs": [
                    {"name": "MODEL", "type": "MODEL", "links": [1]},
                    {"name": "CLIP", "type": "CLIP", "links": [2]},
                    {"name": "VAE", "type": "VAE", "links": [3]},
                ],
                "properties": {"Node name for S&R": "CheckpointLoaderSimple"},
                "widgets_values": [checkpoint_name or ""],
            },
            {
                "id": 10,
                "type": "LoraLoader",
                "pos": [400, 120],
                "size": [315, 126],
                "flags": {},
                "order": 1,
                "mode": lora_mode,
                "inputs": [
                    {"name": "model", "type": "MODEL", "link": 1},
                    {"name": "clip", "type": "CLIP", "link": 2},
                ],
                "outputs": [
                    {"name": "MODEL", "type": "MODEL", "links": [4]},
                    {"name": "CLIP", "type": "CLIP", "links": [5, 6]},
                ],
                "properties": {"Node name for S&R": "LoraLoader"},
                "widgets_values": [lora_name, lora_str, lora_str],
            },
            {
                "id": 6,
                "type": "CLIPTextEncode",
                "pos": [760, 40],
                "size": [400, 160],
                "flags": {},
                "order": 2,
                "mode": 0,
                "inputs": [{"name": "clip", "type": "CLIP", "link": 5}],
                "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": [7]}],
                "properties": {"Node name for S&R": "CLIPTextEncode"},
                "widgets_values": ["high quality studio render, detailed lighting"],
            },
            {
                "id": 7,
                "type": "CLIPTextEncode",
                "pos": [760, 240],
                "size": [400, 140],
                "flags": {},
                "order": 3,
                "mode": 0,
                "inputs": [{"name": "clip", "type": "CLIP", "link": 6}],
                "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": [8]}],
                "properties": {"Node name for S&R": "CLIPTextEncode"},
                "widgets_values": [negative_prompt],
            },
            {
                "id": 5,
                "type": "EmptyLatentImage",
                "pos": [760, 420],
                "size": [300, 106],
                "flags": {},
                "order": 4,
                "mode": 0,
                "inputs": [],
                "outputs": [{"name": "LATENT", "type": "LATENT", "links": [9]}],
                "properties": {"Node name for S&R": "EmptyLatentImage"},
                "widgets_values": [int(width), int(height), 1],
            },
            {
                "id": 3,
                "type": "KSampler",
                "pos": [1200, 120],
                "size": [315, 262],
                "flags": {},
                "order": 5,
                "mode": 0,
                "inputs": [
                    {"name": "model", "type": "MODEL", "link": 4},
                    {"name": "positive", "type": "CONDITIONING", "link": 7},
                    {"name": "negative", "type": "CONDITIONING", "link": 8},
                    {"name": "latent_image", "type": "LATENT", "link": 9},
                ],
                "outputs": [{"name": "LATENT", "type": "LATENT", "links": [10]}],
                "properties": {"Node name for S&R": "KSampler"},
                "widgets_values": [42, "randomize", int(steps), float(cfg), sampler_name, scheduler, 1.0],
            },
            {
                "id": 8,
                "type": "VAEDecode",
                "pos": [1550, 120],
                "size": [210, 46],
                "flags": {},
                "order": 6,
                "mode": 0,
                "inputs": [
                    {"name": "samples", "type": "LATENT", "link": 10},
                    {"name": "vae", "type": "VAE", "link": 3},
                ],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [11]}],
                "properties": {"Node name for S&R": "VAEDecode"},
                "widgets_values": [],
            },
            {
                "id": 9,
                "type": "SaveImage",
                "pos": [1800, 120],
                "size": [315, 270],
                "flags": {},
                "order": 7,
                "mode": 0,
                "inputs": [{"name": "images", "type": "IMAGE", "link": 11}],
                "outputs": [],
                "properties": {"Node name for S&R": "SaveImage"},
                "widgets_values": ["alternatives"],
            },
        ],
        "links": [
            [1, 4, 0, 10, 0, "MODEL"],
            [2, 4, 1, 10, 1, "CLIP"],
            [3, 4, 2, 8, 1, "VAE"],
            [4, 10, 0, 3, 0, "MODEL"],
            [5, 10, 1, 6, 0, "CLIP"],
            [6, 10, 1, 7, 0, "CLIP"],
            [7, 6, 0, 3, 1, "CONDITIONING"],
            [8, 7, 0, 3, 2, "CONDITIONING"],
            [9, 5, 0, 3, 3, "LATENT"],
            [10, 3, 0, 8, 0, "LATENT"],
            [11, 8, 0, 9, 0, "IMAGE"],
        ],
        "groups": [],
        "config": {},
        "extra": {},
        "version": 0.4,
    }
    target.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    return target


def get_comfyui_download_links() -> dict[str, Any]:
    """Return official ComfyUI release URLs without downloading or installing automatically."""
    fallback = {
        "releases_page": "https://github.com/comfyanonymous/ComfyUI/releases",
        "primary_name": "ComfyUI Official Releases",
        "primary_url": "https://github.com/comfyanonymous/ComfyUI/releases",
        "tag": "latest",
    }
    try:
        resp = httpx.get(
            "https://api.github.com/repos/comfyanonymous/ComfyUI/releases/latest",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "Alternatives-App"},
            timeout=5.0,
        )
        if resp.status_code != 200:
            return fallback
        rel = resp.json()
        tag = str(rel.get("tag_name") or "latest")
        assets = rel.get("assets") or []
        for a in assets:
            name = str(a.get("name") or "")
            low = name.lower()
            if "windows_portable" in low and (low.endswith(".7z") or low.endswith(".zip")):
                return {
                    "releases_page": str(rel.get("html_url") or fallback["releases_page"]),
                    "primary_name": name,
                    "primary_url": str(a.get("browser_download_url") or fallback["primary_url"]),
                    "tag": tag,
                }
        return {**fallback, "releases_page": str(rel.get("html_url") or fallback["releases_page"]), "tag": tag}
    except Exception:
        return fallback


def _remote_kwargs(url: str) -> dict[str, Any]:
    low = (url or "").lower()
    if "ngrok" in low:
        return {"headers": {"ngrok-skip-browser-warning": "1"}}
    return {}


class ComfyUIManager:
    """Lifecycle, inspection, and image generation client for local ComfyUI."""

    def __init__(self, paths: AppPaths, config: ConfigManager) -> None:
        self.paths = paths
        self.config = config
        self.log_path = paths.logs_dir / "comfyui.log"
        self._client_id = uuid.uuid4().hex[:12]
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._starting = False
        self._start_started_at = 0.0
        self._log_start_offset = 0
        self._start_error = ""
        self._jobs: dict[str, dict[str, Any]] = {}

    def _base_url(self) -> str:
        cfg = self.config.get()
        url = str(cfg.get("comfyui_url") or "http://127.0.0.1:8188").strip().rstrip("/")
        return url or "http://127.0.0.1:8188"

    def _probe_live(self, base_url: str) -> tuple[bool, list[str] | None, list[str] | None]:
        rkw = _remote_kwargs(base_url)
        timeout = 2.5 if rkw else 1.2
        try:
            resp = httpx.get(f"{base_url}/system_stats", timeout=timeout, **rkw)
            if resp.status_code != 200:
                return False, None, None
        except httpx.HTTPError:
            return False, None, None

        live_ckpts: list[str] | None = None
        live_loras: list[str] | None = None
        try:
            r_ckpt = httpx.get(f"{base_url}/models/checkpoints", timeout=timeout + 1.0, **rkw)
            if r_ckpt.status_code == 200:
                data = r_ckpt.json()
                if isinstance(data, list):
                    live_ckpts = [str(x).replace("\\", "/") for x in data]
        except httpx.HTTPError:
            pass
        try:
            r_lora = httpx.get(f"{base_url}/models/loras", timeout=timeout + 1.0, **rkw)
            if r_lora.status_code == 200:
                data = r_lora.json()
                if isinstance(data, list):
                    live_loras = [str(x).replace("\\", "/") for x in data]
        except httpx.HTTPError:
            pass
        return True, live_ckpts, live_loras

    def _read_startup_progress(self) -> tuple[str, str]:
        if not self.log_path.exists():
            return "Launching Python runtime...", ""
        try:
            with self.log_path.open("rb") as fh:
                if self._log_start_offset > 0:
                    fh.seek(self._log_start_offset)
                raw = fh.read().decode("utf-8", errors="replace")
        except OSError:
            return "Starting ComfyUI...", ""

        lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.startswith("--- Launching")]
        last_line = lines[-1][-140:] if lines else ""
        short_line = self._shorten_comfy_log_line(last_line)
        low = raw.lower()
        if "to see the gui go to" in low or "starting server" in low:
            stage = "Binding HTTP server..."
        elif "import times for custom nodes" in low or "custom_nodes" in low:
            stage = "Loading custom nodes..."
        elif "total vram" in low or "pytorch version" in low or "device:" in low:
            stage = "Initializing PyTorch and GPU memory..."
        elif "alembic" in low or "migration" in low or "context" in low:
            stage = "Initializing ComfyUI database..."
        elif lines:
            stage = "Loading ComfyUI modules..."
        else:
            stage = "Starting embedded Python..."
        return stage, last_line, short_line

    @staticmethod
    def _shorten_comfy_log_line(raw_line: str) -> str:
        s = (raw_line or "").strip()
        if not s:
            return ""
        s = re.sub(r"^\[?\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}[^\]]*\]?\s*", "", s)
        s = re.sub(r"^(INFO|WARNING|DEBUG|ERROR)[:\s-]+", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r'[A-Za-z]:\\(?:[^\\:*?"<>|\r\n]+\\)+', "", s)
        s = re.sub(r"\s+", " ", s).strip(" -:|")
        if len(s) > 48:
            s = s[:45].rstrip() + "..."
        return s

    @staticmethod
    def _reconcile_live_assets(
        det_names: list[str],
        live_names: list[str] | None,
        *,
        comfy_subdir: Path | None,
        folder_dirs: list[str],
        file_only_dirs: list[str],
        resolved_known_files: set[str],
        expected_kind: str,
    ) -> list[str]:
        if live_names is None:
            return list(det_names)
        det_low_map = {n.lower(): n for n in det_names}
        search_dirs: list[Path] = []
        if comfy_subdir and comfy_subdir.is_dir():
            search_dirs.append(comfy_subdir)
        for fd in folder_dirs:
            fp = Path(fd)
            if fp.is_dir():
                search_dirs.append(fp)
        fo_dirs = [Path(d) for d in file_only_dirs if Path(d).is_dir()]

        out: list[str] = []
        seen_low: set[str] = set()
        seen_resolved: set[str] = set()
        for raw in live_names:
            norm = str(raw or "").strip().replace("\\", "/")
            if not norm:
                continue
            low = norm.lower()
            if low in seen_low:
                continue
            if low in det_low_map:
                canon = det_low_map[low]
                seen_low.add(low)
                out.append(canon)
                for base in (*search_dirs, *fo_dirs):
                    cand = base / canon
                    if cand.is_file():
                        seen_resolved.add(str(cand.resolve()).lower())
                continue

            skip_item = False
            for fo in fo_dirs:
                cand = fo / norm
                if cand.is_file():
                    skip_item = True
                    break
            if skip_item:
                continue

            for sd in search_dirs:
                cand = sd / norm
                if cand.is_file():
                    res_k = str(cand.resolve()).lower()
                    if res_k in seen_resolved or res_k in resolved_known_files:
                        skip_item = True
                        break
                    if not _matches_comfy_role(cand, expected_kind):
                        skip_item = True
                        break
                    seen_resolved.add(res_k)
                    break
            if skip_item:
                continue

            seen_low.add(low)
            out.append(norm)
        return out

    def status(self) -> dict[str, Any]:
        cfg = self.config.get()
        url = self._base_url()
        self.paths.comfyui_dir.mkdir(parents=True, exist_ok=True)
        det = detect_comfyui_installation(
            configured_dir=str(cfg.get("comfyui_dir") or ""),
            added_models=cfg.get("added_models", []),
            cache_dir=self.paths.comfyui_dir,
            registered_checkpoints=list(cfg.get("comfyui_checkpoints") or []),
            registered_loras=list(cfg.get("comfyui_loras") or []),
        )
        running, live_ckpts, live_loras = self._probe_live(url)

        with self._lock:
            managed = self._proc is not None and self._proc.poll() is None
            starting = self._starting
            started_at = self._start_started_at
            start_error = self._start_error
            if running and starting:
                self._starting = False
                starting = False

        startup_stage = ""
        startup_log_line = ""
        startup_log_summary = ""
        starting_elapsed = 0.0
        if starting and not running:
            starting_elapsed = round(max(0.0, time.time() - started_at), 1) if started_at else 0.0
            startup_stage, startup_log_line, startup_log_summary = self._read_startup_progress()

        comfy_base = Path(det["comfyui_dir"]) if det.get("comfyui_dir") else None
        checkpoints = (
            self._reconcile_live_assets(
                det["checkpoints"],
                live_ckpts,
                comfy_subdir=(comfy_base / "models" / "checkpoints") if comfy_base else None,
                folder_dirs=det.get("folder_checkpoint_dirs") or [],
                file_only_dirs=det.get("file_only_checkpoint_dirs") or [],
                resolved_known_files=set(det.get("resolved_checkpoint_files") or []),
                expected_kind="checkpoint",
            )
            if (running and live_ckpts is not None)
            else det["checkpoints"]
        )
        loras = (
            self._reconcile_live_assets(
                det["loras"],
                live_loras,
                comfy_subdir=(comfy_base / "models" / "loras") if comfy_base else None,
                folder_dirs=det.get("folder_lora_dirs") or [],
                file_only_dirs=det.get("file_only_lora_dirs") or [],
                resolved_known_files=set(det.get("resolved_lora_files") or []),
                expected_kind="lora",
            )
            if (running and live_loras is not None)
            else det["loras"]
        )

        ckpt_meta_by_name = {m["name"].lower(): m for m in det.get("checkpoint_items", [])}
        lora_meta_by_name = {m["name"].lower(): m for m in det.get("lora_items", [])}
        checkpoint_items = [
            ckpt_meta_by_name.get(n.lower(), {"name": n, "registered_path": "", "origin": "comfyui"})
            for n in checkpoints
        ]
        lora_items = [
            lora_meta_by_name.get(n.lower(), {"name": n, "registered_path": "", "origin": "comfyui"})
            for n in loras
        ]

        return {
            "installed": det["installed"],
            "main_py_found": det["main_py_found"],
            "suggested_dir": det.get("suggested_dir", ""),
            "requirements": det.get("requirements", {}),
            "cache_dir": str(self.paths.comfyui_dir),
            "comfyui_dir": det["comfyui_dir"],
            "python_path": det["python_path"],
            "url": url,
            "running": running,
            "managed": managed,
            "starting": starting and not running,
            "starting_elapsed_sec": starting_elapsed,
            "startup_stage": startup_stage,
            "startup_log_line": startup_log_line,
            "startup_log_summary": startup_log_summary,
            "start_error": start_error,
            "checkpoints": checkpoints,
            "loras": loras,
            "checkpoint_items": checkpoint_items,
            "lora_items": lora_items,
            "extra_checkpoint_dirs": det["extra_checkpoint_dirs"],
            "extra_lora_dirs": det["extra_lora_dirs"],
            "log_path": str(self.log_path),
        }

    def start(self) -> dict[str, Any]:
        url = self._base_url()
        running, _, _ = self._probe_live(url)
        if running:
            return self.status()

        cfg = self.config.get()
        det = detect_comfyui_installation(
            configured_dir=str(cfg.get("comfyui_dir") or ""),
            added_models=cfg.get("added_models", []),
            cache_dir=self.paths.comfyui_dir,
            registered_checkpoints=list(cfg.get("comfyui_checkpoints") or []),
            registered_loras=list(cfg.get("comfyui_loras") or []),
        )
        if not det["installed"] or not det["comfyui_dir"]:
            raise FileNotFoundError(
                f"ComfyUI runtime is not placed in cache folder yet ({self.paths.comfyui_dir})."
            )
        if not det["python_path"]:
            raise FileNotFoundError(
                f"No Python runtime found inside {det['comfyui_dir']} (expected venv/Scripts/python.exe or python_embeded)."
            )

        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8188
        is_embedded_py = "python_embeded" in det["python_path"].lower()

        cmd = [det["python_path"]]
        if is_embedded_py:
            cmd.append("-s")
        cmd.extend(
            [
                "-u",
                "main.py",
                "--listen",
                host,
                "--port",
                str(port),
                "--disable-auto-launch",
                "--enable-cors-header",
            ]
        )
        if is_embedded_py:
            cmd.append("--windows-standalone-build")
        if cfg.get("comfyui_auto_extra_paths", True) and (det["extra_checkpoint_dirs"] or det["extra_lora_dirs"]):
            extra_yaml = write_extra_model_paths_yaml(
                self.paths,
                det["extra_checkpoint_dirs"],
                det["extra_lora_dirs"],
            )
            if extra_yaml and extra_yaml.exists():
                cmd.extend(["--extra-model-paths-config", str(extra_yaml)])

        ckpts = det.get("checkpoints") or []
        chosen_ckpt = str(cfg.get("comfyui_default_checkpoint") or (ckpts[0] if ckpts else "")).strip()
        active_loras = list(cfg.get("comfyui_active_loras") or [])
        write_ui_txt2img_workflow(
            det["comfyui_dir"],
            checkpoint_name=chosen_ckpt,
            loras=active_loras,
            negative_prompt=str(cfg.get("comfyui_default_negative") or "low quality, blurry, watermark, deformed"),
            width=int(cfg.get("comfyui_default_width") or 1024),
            height=int(cfg.get("comfyui_default_height") or 1024),
            steps=int(cfg.get("comfyui_default_steps") or 25),
            cfg=float(cfg.get("comfyui_default_cfg") or 7.0),
            sampler_name=str(cfg.get("comfyui_default_sampler") or "euler"),
        )

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")

        with self._lock:
            if self._proc and self._proc.poll() is None:
                return self.status()
            self._start_error = ""
            self._starting = True
            self._start_started_at = time.time()
            self._log_start_offset = self.log_path.stat().st_size if self.log_path.exists() else 0
            log_handle = self.log_path.open("a", encoding="utf-8", errors="replace")
            log_handle.write(f"\n--- Launching ComfyUI: {' '.join(cmd)} ---\n")
            log_handle.flush()
            self._proc = subprocess.Popen(
                cmd,
                cwd=det["comfyui_dir"],
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=creationflags,
            )

        threading.Thread(target=self._wait_until_ready, args=(url,), daemon=True).start()
        return self.status()

    def _wait_until_ready(self, url: str) -> None:
        deadline = time.time() + 240.0
        while time.time() < deadline:
            with self._lock:
                proc = self._proc
                if not self._starting:
                    return
            if proc is not None and proc.poll() is not None:
                _, last_ln = self._read_startup_progress()
                hint = f" ({last_ln})" if last_ln else ""
                with self._lock:
                    self._starting = False
                    self._start_error = f"ComfyUI exited early (code {proc.returncode}){hint}. Check {self.log_path.name}."
                return
            running, _, _ = self._probe_live(url)
            if running:
                with self._lock:
                    self._starting = False
                    self._start_error = ""
                return
            time.sleep(0.9)

        _, last_ln = self._read_startup_progress()
        hint = f" Last log: {last_ln}" if last_ln else ""
        with self._lock:
            self._starting = False
            self._start_error = f"Timed out after 240s waiting for ComfyUI HTTP server.{hint}"

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._starting = False
        kill_proc_tree(proc, wait_timeout=1.5)
        return self.status()

    def generate_txt2img(self, params: dict[str, Any]) -> dict[str, Any]:
        url = self._base_url()
        running, _, _ = self._probe_live(url)
        if not running:
            raise RuntimeError("ComfyUI is not running. Start ComfyUI first.")

        checkpoint_name = str(params.get("checkpoint_name") or "").strip()
        if not checkpoint_name:
            raise ValueError("Please select a ComfyUI checkpoint.")
        prompt_text = str(params.get("prompt") or "").strip()
        if not prompt_text:
            raise ValueError("Prompt cannot be empty.")

        workflow, actual_seed = build_txt2img_workflow(
            checkpoint_name=checkpoint_name,
            prompt=prompt_text,
            negative_prompt=str(params.get("negative_prompt") or ""),
            lora_name=str(params.get("lora_name") or ""),
            lora_strength=float(params.get("lora_strength") or 0.85),
            loras=list(params.get("loras") or []),
            width=int(params.get("width") or 1024),
            height=int(params.get("height") or 1024),
            steps=int(params.get("steps") or 25),
            cfg=float(params.get("cfg") or 7.0),
            sampler_name=str(params.get("sampler_name") or "euler"),
            scheduler=str(params.get("scheduler") or "normal"),
            seed=int(params.get("seed") if params.get("seed") is not None else -1),
        )

        resp = httpx.post(
            f"{url}/prompt",
            json={"prompt": workflow, "client_id": self._client_id},
            timeout=25.0,
            **_remote_kwargs(url),
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"ComfyUI rejected prompt ({resp.status_code}): {resp.text[:400]}")

        body = resp.json()
        prompt_id = str(body.get("prompt_id") or "")
        if not prompt_id:
            raise RuntimeError("ComfyUI did not return a prompt_id.")

        job = {
            "prompt_id": prompt_id,
            "seed": actual_seed,
            "checkpoint_name": checkpoint_name,
            "prompt": prompt_text,
            "negative_prompt": str(params.get("negative_prompt") or ""),
            "width": int(params.get("width") or 1024),
            "height": int(params.get("height") or 1024),
            "started_at": time.time(),
            "status": "queued",
            "images": [],
            "error": "",
        }
        with self._lock:
            self._jobs[prompt_id] = job
        return dict(job)

    def get_job(self, prompt_id: str) -> dict[str, Any]:
        url = self._base_url()
        with self._lock:
            job = dict(self._jobs.get(prompt_id, {"prompt_id": prompt_id, "started_at": time.time(), "images": []}))

        rkw = _remote_kwargs(url)
        try:
            hist_resp = httpx.get(f"{url}/history/{prompt_id}", timeout=5.0, **rkw)
            if hist_resp.status_code == 200:
                hist_data = hist_resp.json()
                entry = hist_data.get(prompt_id) if isinstance(hist_data, dict) else None
                if isinstance(entry, dict):
                    outputs = entry.get("outputs") or {}
                    images: list[dict[str, Any]] = []
                    for _node_id, node_out in outputs.items():
                        for img in node_out.get("images") or []:
                            fn = str(img.get("filename") or "")
                            sub = str(img.get("subfolder") or "")
                            itype = str(img.get("type") or "output")
                            if fn:
                                qs = urllib.parse.urlencode({"filename": fn, "subfolder": sub, "type": itype})
                                images.append(
                                    {
                                        "filename": fn,
                                        "subfolder": sub,
                                        "type": itype,
                                        "view_url": f"/api/comfyui/image?{qs}",
                                    }
                                )
                    status_info = entry.get("status") or {}
                    status_str = str(status_info.get("status_str") or "")
                    if status_str == "error":
                        job["status"] = "error"
                        job["error"] = json.dumps(status_info.get("messages") or "ComfyUI execution error")
                    elif images or status_info.get("completed"):
                        job["status"] = "completed"
                        job["images"] = images
                        with self._lock:
                            self._jobs[prompt_id] = dict(job)
                        return job

            q_resp = httpx.get(f"{url}/queue", timeout=4.0, **rkw)
            if q_resp.status_code == 200:
                q_data = q_resp.json()
                running_ids = [str(item[1]) for item in (q_data.get("queue_running") or []) if len(item) > 1]
                pending_ids = [str(item[1]) for item in (q_data.get("queue_pending") or []) if len(item) > 1]
                if prompt_id in running_ids:
                    job["status"] = "running"
                elif prompt_id in pending_ids:
                    job["status"] = "queued"
        except httpx.HTTPError as exc:
            job["status"] = "error"
            job["error"] = f"Lost connection to ComfyUI: {exc}"

        job["elapsed_sec"] = round(max(0.0, time.time() - float(job.get("started_at") or time.time())), 1)
        return job

    def interrupt(self) -> dict[str, Any]:
        url = self._base_url()
        try:
            httpx.post(f"{url}/interrupt", timeout=4.0, **_remote_kwargs(url))
        except httpx.HTTPError:
            pass
        return {"ok": True}

    def fetch_image(self, filename: str, subfolder: str = "", img_type: str = "output") -> tuple[bytes, str]:
        url = self._base_url()
        resp = httpx.get(
            f"{url}/view",
            params={"filename": filename, "subfolder": subfolder, "type": img_type},
            timeout=25.0,
            **_remote_kwargs(url),
        )
        if resp.status_code >= 400:
            raise FileNotFoundError(f"ComfyUI image not found: {filename}")
        ctype = resp.headers.get("content-type") or "image/png"
        return resp.content, ctype
