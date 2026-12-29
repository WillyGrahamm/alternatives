"""Pack and integrity-verify UI assets into compiled Python bytecode for frozen releases."""

from __future__ import annotations

import base64
import hashlib
import mimetypes
import sys
import zlib
from pathlib import Path
from typing import Any

from .config import get_bundle_root

_PACKED_MODULE_REL = Path("app") / "_ui_packed.py"
_MEDIA_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
}


def pack_ui(project_root: Path | None = None, output_path: Path | None = None) -> Path:
    """Bundle ui/ assets with per-file SHA-256 checksums and master digest into app/_ui_packed.py."""
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    ui_dir = root / "ui"
    if not ui_dir.is_dir():
        raise FileNotFoundError(f"UI directory not found: {ui_dir}")

    dest = (output_path or (root / _PACKED_MODULE_REL)).resolve()
    entries: dict[str, tuple[str, str]] = {}
    master = hashlib.sha256()

    for item in sorted(ui_dir.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(ui_dir).as_posix()
        raw = item.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        comp = zlib.compress(raw, level=9)
        encoded = base64.b85encode(comp).decode("ascii")
        entries[rel] = (sha, encoded)
        master.update(rel.encode("utf-8"))
        master.update(b":")
        master.update(sha.encode("ascii"))
        master.update(b"\n")

    lines = [
        '"""Auto-generated packed UI bundle with SHA-256 tamper protection."""',
        "",
        "from __future__ import annotations",
        "",
        f"MASTER_DIGEST = {master.hexdigest()!r}",
        "ASSETS: dict[str, tuple[str, str]] = {",
    ]
    for rel, (sha, encoded) in entries.items():
        lines.append(f"    {rel!r}: ({sha!r}, {encoded!r}),")
    lines.append("}")
    lines.append("")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def _decode_and_verify_packed(rel_path: str, packed_mod: Any) -> tuple[bytes, str] | None:
    norm = rel_path.lstrip("/").replace("\\", "/")
    assets = getattr(packed_mod, "ASSETS", None)
    master_expected = getattr(packed_mod, "MASTER_DIGEST", "")
    if not isinstance(assets, dict) or not master_expected:
        raise RuntimeError("Packed UI manifest is invalid.")

    # Verify manifest integrity before trusting any asset entry
    check = hashlib.sha256()
    for key in sorted(assets.keys()):
        entry = assets[key]
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise RuntimeError("UI manifest entry corrupted.")
        check.update(str(key).encode("utf-8"))
        check.update(b":")
        check.update(str(entry[0]).encode("ascii"))
        check.update(b"\n")
    if check.hexdigest() != master_expected:
        raise RuntimeError("UI integrity verification failed (manifest digest mismatch).")

    target = assets.get(norm)
    if target is None:
        return None
    expected_sha, encoded = target
    raw = zlib.decompress(base64.b85decode(encoded.encode("ascii")))
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise RuntimeError(f"UI integrity verification failed for '{norm}'.")
    ctype = _MEDIA_TYPES.get(Path(norm).suffix.lower()) or mimetypes.guess_type(norm)[0] or "application/octet-stream"
    return raw, ctype


def resolve_ui_asset(
    rel_path: str,
    *,
    dev_ui_dir: Path | None = None,
    packed_mod: Any = None,
    force_packed: bool | None = None,
) -> tuple[bytes, str] | None:
    """Serve live UI files in dev mode and verified bytecode-packed UI in frozen builds."""
    norm = rel_path.lstrip("/").replace("\\", "/")
    if not norm or ".." in Path(norm).parts:
        return None

    use_packed = getattr(sys, "frozen", False) if force_packed is None else bool(force_packed)
    if not use_packed:
        ui_root = (dev_ui_dir or (get_bundle_root() / "ui")).resolve()
        candidate = (ui_root / norm).resolve()
        if candidate.is_relative_to(ui_root) and candidate.is_file():
            ctype = (
                _MEDIA_TYPES.get(candidate.suffix.lower())
                or mimetypes.guess_type(candidate.name)[0]
                or "application/octet-stream"
            )
            return candidate.read_bytes(), ctype

    mod = packed_mod
    if mod is None:
        try:
            from . import _ui_packed  # type: ignore

            mod = _ui_packed
        except ImportError:
            mod = None
    if mod is not None:
        return _decode_and_verify_packed(norm, mod)
    return None
