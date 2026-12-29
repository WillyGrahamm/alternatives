"""Strict folder-scoped workspace sandbox and tools for Project Mode."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".next"}
MAX_READ_CHARS = 24000
MAX_CMD_OUTPUT_CHARS = 16000


class SandboxSecurityError(PermissionError):
    """Raised when a tool attempts to access paths outside the authorized project folder."""


def validate_project_root(folder_path: str) -> Path:
    """Validate that a chosen project root is an existing, non-OS-root directory."""
    if not folder_path or "\x00" in folder_path:
        raise ValueError("Invalid project folder path.")
    candidate = Path(folder_path).expanduser().resolve()
    if not candidate.exists() or not candidate.is_dir():
        raise ValueError(f"Project folder not found: {folder_path}")

    if candidate == candidate.anchor or str(candidate) == candidate.anchor:
        raise ValueError("For safety, choose a specific project subfolder rather than a drive root (e.g. C:\\).")
    if os.name == "nt":
        win_dir = Path(os.environ.get("WINDIR", r"C:\Windows")).resolve()
        if candidate == win_dir or win_dir in candidate.parents:
            raise ValueError("For safety, the Windows system folder cannot be selected as a project root.")
    return candidate


class ProjectSandbox:
    """Enforces that all file & command tools stay strictly inside project_root."""

    def __init__(self, project_root: str) -> None:
        self.root = validate_project_root(project_root)
        self.root_real = Path(os.path.realpath(self.root))

    def resolve_path(self, user_path: str = ".", *, must_exist: bool = False) -> Path:
        if user_path is None or "\x00" in user_path:
            raise SandboxSecurityError("Path contains invalid characters.")
        raw = user_path.strip() or "."
        p = Path(raw)

        joined = p if p.is_absolute() else (self.root_real / p)
        real_target = Path(os.path.realpath(joined))

        try:
            real_target.relative_to(self.root_real)
        except ValueError as exc:
            raise SandboxSecurityError(
                f"Access denied: '{user_path}' is outside the authorized project folder ({self.root_real})."
            ) from exc

        if must_exist and not real_target.exists():
            raise FileNotFoundError(f"Path not found in project: {user_path}")
        return real_target

    def rel(self, target: Path) -> str:
        try:
            r = target.relative_to(self.root_real)
            return "." if str(r) == "." else r.as_posix()
        except ValueError:
            return target.name

    def list_directory(self, path: str = ".", max_entries: int = 120) -> dict[str, Any]:
        target = self.resolve_path(path, must_exist=True)
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        entries: list[dict[str, Any]] = []
        items = sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        truncated = False
        for item in items:
            if item.name in SKIP_DIRS and path in (".", ""):
                continue
            if len(entries) >= max_entries:
                truncated = True
                break
            entry: dict[str, Any] = {
                "name": item.name,
                "relative_path": self.rel(item),
                "type": "dir" if item.is_dir() else "file",
            }
            if item.is_file():
                try:
                    entry["size_bytes"] = item.stat().st_size
                except OSError:
                    entry["size_bytes"] = 0
            entries.append(entry)

        return {
            "directory": self.rel(target),
            "entries": entries,
            "truncated": truncated,
        }

    def read_file(self, path: str, start_line: int = 1, end_line: int = 250) -> dict[str, Any]:
        target = self.resolve_path(path, must_exist=True)
        if not target.is_file():
            raise IsADirectoryError(f"Path is a directory, not a file: {path}")

        if target.suffix.lower() == ".pdf":
            from .storage import extract_pdf_text

            text = extract_pdf_text(target.read_bytes(), max_chars=MAX_READ_CHARS)
            return {
                "path": self.rel(target),
                "type": "pdf_text",
                "content": text,
            }

        raw = target.read_bytes()
        if b"\x00" in raw[:4096]:
            return {
                "path": self.rel(target),
                "type": "binary",
                "size_bytes": len(raw),
                "note": "Binary files cannot be read as plain text.",
            }

        lines = raw.decode("utf-8", errors="replace").splitlines()
        total_lines = len(lines)
        start = max(1, int(start_line or 1))
        end = min(total_lines, max(start, int(end_line or (start + 249))))
        slice_lines = lines[start - 1 : end]
        numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(slice_lines, start=start))
        if len(numbered) > MAX_READ_CHARS:
            numbered = numbered[:MAX_READ_CHARS] + "\n... [truncated]"

        return {
            "path": self.rel(target),
            "start_line": start,
            "end_line": end,
            "total_lines": total_lines,
            "content": numbered,
        }

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        target = self.resolve_path(path, must_exist=False)
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Target is a directory: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not Path(os.path.realpath(target.parent)).is_relative_to(self.root_real):
            raise SandboxSecurityError("Parent folder is outside the project sandbox.")
        existed = target.exists()
        target.write_text(content, encoding="utf-8")
        return {
            "path": self.rel(target),
            "action": "overwritten" if existed else "created",
            "bytes_written": len(content.encode("utf-8")),
            "lines": len(content.splitlines()),
        }

    def edit_file(self, path: str, old_text: str, new_text: str) -> dict[str, Any]:
        target = self.resolve_path(path, must_exist=True)
        if not target.is_file():
            raise IsADirectoryError(f"Target is not a file: {path}")
        original = target.read_text(encoding="utf-8", errors="replace")
        count = original.count(old_text)
        if count == 0:
            raise ValueError(f"old_text was not found in {self.rel(target)}.")
        if count > 1:
            raise ValueError(
                f"old_text appears {count} times in {self.rel(target)}; provide more specific line context."
            )
        updated = original.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        return {
            "path": self.rel(target),
            "action": "edited",
            "bytes_written": len(updated.encode("utf-8")),
        }

    def search_text(self, query: str, path: str = ".", max_matches: int = 50) -> dict[str, Any]:
        if not query:
            raise ValueError("query cannot be empty.")
        base = self.resolve_path(path, must_exist=True)
        matches: list[dict[str, Any]] = []
        q_low = query.lower()

        candidates = [base] if base.is_file() else list(base.rglob("*"))
        for item in candidates:
            if any(part in SKIP_DIRS for part in item.parts):
                continue
            if not item.is_file():
                continue
            # Double check each file stays inside root_real
            try:
                real_item = Path(os.path.realpath(item))
                real_item.relative_to(self.root_real)
            except ValueError:
                continue
            try:
                if item.stat().st_size > 1_500_000:
                    continue
                raw = item.read_bytes()
                if b"\x00" in raw[:2048]:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue

            for lineno, line in enumerate(text.splitlines(), start=1):
                if q_low in line.lower():
                    matches.append(
                        {
                            "path": self.rel(real_item),
                            "line": lineno,
                            "text": line[:240],
                        }
                    )
                    if len(matches) >= max_matches:
                        return {"query": query, "matches": matches, "truncated": True}
        return {"query": query, "matches": matches, "truncated": False}

    def run_command(self, command: str, timeout_sec: int = 60) -> dict[str, Any]:
        if not command or not command.strip():
            raise ValueError("command cannot be empty.")
        timeout = max(1, min(int(timeout_sec or 60), 180))
        if os.name == "nt":
            cmd_args = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
        else:
            cmd_args = ["sh", "-lc", command]

        proc = subprocess.run(
            cmd_args,
            cwd=str(self.root_real),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        stdout = (proc.stdout or "")[:MAX_CMD_OUTPUT_CHARS]
        stderr = (proc.stderr or "")[:MAX_CMD_OUTPUT_CHARS]
        return {
            "command": command,
            "cwd": str(self.root_real),
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }
