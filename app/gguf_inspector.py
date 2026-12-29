"""Pure-Python GGUF binary header parser and memory/fit estimator."""

from __future__ import annotations

import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

from .hardware import HardwareSnapshot

GB = 1024 ** 3

# GGUF metadata value types
_TYPE_UINT8 = 0
_TYPE_INT8 = 1
_TYPE_UINT16 = 2
_TYPE_INT16 = 3
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT64 = 10
_TYPE_INT64 = 11
_TYPE_FLOAT64 = 12

_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    _TYPE_UINT8: ("<B", 1),
    _TYPE_INT8: ("<b", 1),
    _TYPE_UINT16: ("<H", 2),
    _TYPE_INT16: ("<h", 2),
    _TYPE_UINT32: ("<I", 4),
    _TYPE_INT32: ("<i", 4),
    _TYPE_FLOAT32: ("<f", 4),
    _TYPE_BOOL: ("<?", 1),
    _TYPE_UINT64: ("<Q", 8),
    _TYPE_INT64: ("<q", 8),
    _TYPE_FLOAT64: ("<d", 8),
}

_WANTED_SUFFIXES = (
    "general.architecture",
    "general.type",
    "general.name",
    "general.basename",
    "general.file_type",
    "general.quantization_version",
    ".block_count",
    ".context_length",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
)

_KV_BYTES_PER_ELEMENT = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}


@dataclass
class GgufMetadata:
    valid: bool
    version: int = 0
    tensor_count: int = 0
    architecture: str = "unknown"
    model_type: str = "model"
    model_name: str = ""
    basename: str = ""
    block_count: int | None = None
    context_length: int | None = None
    embedding_length: int | None = None
    head_count: int | None = None
    head_count_kv: int | None = None
    key_length: int | None = None
    value_length: int | None = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_exact(fh: BinaryIO, size: int) -> bytes:
    data = fh.read(size)
    if len(data) != size:
        raise EOFError("Unexpected EOF while reading GGUF header")
    return data


def _read_string(fh: BinaryIO, max_len: int = 1024 * 1024) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > max_len:
        fh.seek(length, 1)
        return ""
    raw = _read_exact(fh, length)
    return raw.decode("utf-8", errors="replace")


def _skip_value(fh: BinaryIO, val_type: int) -> None:
    if val_type in _SCALAR_FORMATS:
        _, size = _SCALAR_FORMATS[val_type]
        fh.seek(size, 1)
        return
    if val_type == _TYPE_STRING:
        (length,) = struct.unpack("<Q", _read_exact(fh, 8))
        fh.seek(length, 1)
        return
    if val_type == _TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if elem_type in _SCALAR_FORMATS:
            _, size = _SCALAR_FORMATS[elem_type]
            fh.seek(size * count, 1)
            return
        for _ in range(count):
            _skip_value(fh, elem_type)
        return
    raise ValueError(f"Unsupported GGUF metadata type: {val_type}")


def _read_value(fh: BinaryIO, val_type: int) -> Any:
    if val_type in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[val_type]
        return struct.unpack(fmt, _read_exact(fh, size))[0]
    if val_type == _TYPE_STRING:
        return _read_string(fh)
    raise ValueError("Complex value not parsed directly")


def _is_wanted_key(key: str) -> bool:
    return any(key == suf or key.endswith(suf) for suf in _WANTED_SUFFIXES)


def inspect_gguf_header(path: str | Path) -> GgufMetadata:
    """Parse essential model metadata from a GGUF header without loading tensor weights."""
    file_path = Path(path)
    try:
        with file_path.open("rb") as fh:
            magic = _read_exact(fh, 4)
            if magic != b"GGUF":
                return GgufMetadata(valid=False, error="Not a GGUF file")
            (version,) = struct.unpack("<I", _read_exact(fh, 4))
            if version == 1:
                tensor_count, kv_count = struct.unpack("<II", _read_exact(fh, 8))
            else:
                tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fh, 16))

            collected: dict[str, Any] = {}
            max_kv = min(kv_count, 4096)
            for _ in range(max_kv):
                key = _read_string(fh, max_len=4096)
                (val_type,) = struct.unpack("<I", _read_exact(fh, 4))
                if _is_wanted_key(key) and val_type != _TYPE_ARRAY:
                    collected[key] = _read_value(fh, val_type)
                else:
                    _skip_value(fh, val_type)

            arch = str(collected.get("general.architecture") or "unknown")
            mtype = str(collected.get("general.type") or ("mmproj" if arch == "clip" else "model"))
            name = str(collected.get("general.name") or "")
            basename = str(collected.get("general.basename") or "")

            def pick_int(suffix: str) -> int | None:
                pref = collected.get(f"{arch}.{suffix}")
                if isinstance(pref, int):
                    return pref
                for k, v in collected.items():
                    if k.endswith(f".{suffix}") and isinstance(v, int):
                        return v
                return None

            return GgufMetadata(
                valid=True,
                version=version,
                tensor_count=tensor_count,
                architecture=arch,
                model_type=mtype,
                model_name=name,
                basename=basename,
                block_count=pick_int("block_count"),
                context_length=pick_int("context_length"),
                embedding_length=pick_int("embedding_length"),
                head_count=pick_int("attention.head_count"),
                head_count_kv=pick_int("attention.head_count_kv"),
                key_length=pick_int("attention.key_length"),
                value_length=pick_int("attention.value_length"),
            )
    except (OSError, EOFError, ValueError, struct.error) as exc:
        return GgufMetadata(valid=False, error=str(exc))


@dataclass
class MemoryEstimate:
    model_size_gb: float
    mmproj_size_gb: float
    kv_cache_gb: float
    compute_overhead_gb: float
    total_estimated_gb: float
    context_size: int
    kv_quant: str
    status: str  # fits_vram | hybrid_ram | insufficient | unverified_vram
    label: str
    recommended_gpu_layers: int
    max_layers: int
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_memory_fit(
    model_size_bytes: int,
    mmproj_size_bytes: int,
    meta: GgufMetadata,
    hardware: HardwareSnapshot,
    context_size: int = 16384,
    kv_quant: str = "q8_0",
) -> MemoryEstimate:
    """Estimate memory footprint and whether the model fits in GPU VRAM / System RAM."""
    model_gb = model_size_bytes / GB
    mmproj_gb = mmproj_size_bytes / GB

    bytes_per_el = _KV_BYTES_PER_ELEMENT.get(kv_quant.lower(), 1.0625)
    layers = meta.block_count or 36
    head_count = meta.head_count or 32
    head_count_kv = meta.head_count_kv or max(4, head_count // 4)
    emb = meta.embedding_length or 4096
    key_len = meta.key_length or (emb // max(1, head_count))
    val_len = meta.value_length or key_len

    # Hybrid attention architectures (e.g., Qwen3.5 delta-net + full attn) may use fewer full-KV layers,
    # so this full-attention calculation is a safe upper bound.
    kv_bytes_per_token = layers * head_count_kv * (key_len + val_len) * bytes_per_el
    kv_gb = (kv_bytes_per_token * context_size) / GB
    # Cap absurd heuristic if metadata unusual; clamp cleanly
    kv_gb = max(0.15, min(kv_gb, max(0.5, model_gb * 1.5)))

    compute_overhead_gb = 0.55 + (0.35 if mmproj_gb > 0 else 0.0) + (0.25 if context_size >= 16384 else 0.0)
    total_gb = model_gb + mmproj_gb + kv_gb + compute_overhead_gb

    reasons: list[str] = []
    if meta.context_length and context_size > meta.context_length:
        reasons.append(
            f"Target context ({context_size}) exceeds native model max ({meta.context_length})."
        )

    gpu = hardware.primary_gpu
    ram_avail = hardware.ram_available_gb

    if gpu and gpu.vram_total_gb > 0:
        usable_vram = (
            max(0.0, gpu.vram_free_gb - 0.35)
            if gpu.vram_free_gb is not None
            else max(0.0, gpu.vram_total_gb - 0.85)
        )
        combined_pool = usable_vram + max(0.0, ram_avail - 1.5)

        if total_gb <= usable_vram:
            status = "fits_vram"
            label = "Fits GPU"
            ngl = 999
            reasons.append(
                f"Fits completely in VRAM ({total_gb:.2f} GB <= ~{usable_vram:.2f} GB available on {gpu.name})."
            )
        elif total_gb <= combined_pool:
            status = "hybrid_ram"
            label = "Hybrid GPU+RAM"
            vram_for_weights = max(0.0, usable_vram - kv_gb - mmproj_gb - compute_overhead_gb)
            ratio = min(1.0, vram_for_weights / max(0.1, model_gb))
            ngl = max(0, min(layers, int(math.floor(layers * ratio))))
            reasons.append(
                f"Exceeds VRAM (~{usable_vram:.2f} GB), fits combined GPU+RAM "
                f"(~{ngl}/{layers} layers on GPU, rest in RAM)."
            )
        else:
            status = "insufficient"
            label = "Exceeds Memory"
            ngl = 0
            reasons.append(
                f"Estimated ~{total_gb:.2f} GB exceeds available VRAM + RAM (~{combined_pool:.2f} GB)."
            )
    else:
        usable_ram = max(0.0, ram_avail - 1.5)
        if total_gb <= usable_ram:
            status = "unverified_vram"
            label = "System RAM"
            ngl = 0
            reasons.append(
                f"GPU VRAM unavailable; fits in free System RAM (~{usable_ram:.2f} GB)."
            )
        else:
            status = "insufficient"
            label = "Exceeds Memory"
            ngl = 0
            reasons.append(
                f"Estimated ~{total_gb:.2f} GB exceeds free System RAM (~{usable_ram:.2f} GB)."
            )

    return MemoryEstimate(
        model_size_gb=round(model_gb, 2),
        mmproj_size_gb=round(mmproj_gb, 2),
        kv_cache_gb=round(kv_gb, 2),
        compute_overhead_gb=round(compute_overhead_gb, 2),
        total_estimated_gb=round(total_gb, 2),
        context_size=context_size,
        kv_quant=kv_quant,
        status=status,
        label=label,
        recommended_gpu_layers=ngl,
        max_layers=layers,
        reasons=reasons,
    )
