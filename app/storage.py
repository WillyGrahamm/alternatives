"""SQLite persistence for sessions, messages, uploads, and AppData cache management."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import difflib
import io
import json
import mimetypes
import os
import re
import shutil
import sqlite3
import struct
import time
import uuid
import wave
from pathlib import Path
from typing import Any

from PIL import Image

from .config import AppPaths

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".webm", ".opus"}
AUDIO_WAVEFORM_MAX_SEC = 60.0
AUDIO_WAVEFORM_MAX_WAV_BYTES = 4 * 1024 * 1024
AUDIO_WAVEFORM_MAX_COMP_BYTES = 2 * 1024 * 1024
TEXT_EXTENSIONS = {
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
    ".ini",
    ".cfg",
    ".csv",
    ".tsv",
    ".log",
    ".html",
    ".css",
    ".sql",
    ".sh",
    ".ps1",
    ".bat",
    ".xml",
    ".rst",
    ".env",
}


def _now() -> float:
    return time.time()


def _inspect_audio_metadata(raw_bytes: bytes, ext: str) -> dict[str, Any]:
    """Compute duration and lightweight waveform bars for short clips without decoding large files."""
    size_bytes = len(raw_bytes)
    duration_sec: float | None = None
    peaks: list[float] = []
    display_mode = "file"

    if ext == ".wav":
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                nframes = wf.getnframes()
                framerate = wf.getframerate()
                sampwidth = wf.getsampwidth()
                nchannels = max(1, wf.getnchannels())
                if framerate > 0 and nframes > 0:
                    duration_sec = round(nframes / float(framerate), 2)
                    if duration_sec <= AUDIO_WAVEFORM_MAX_SEC and size_bytes <= AUDIO_WAVEFORM_MAX_WAV_BYTES and sampwidth in (1, 2):
                        display_mode = "waveform"
                        bucket_count = 44
                        step = max(1, nframes // bucket_count)
                        frame_stride = max(1, step // 24)
                        raw_pcm = wf.readframes(nframes)
                        bytes_per_frame = sampwidth * nchannels
                        max_amp = 128.0 if sampwidth == 1 else 32768.0
                        for b_idx in range(bucket_count):
                            start_f = int(b_idx * nframes / bucket_count)
                            end_f = min(nframes, int((b_idx + 1) * nframes / bucket_count))
                            peak = 0.0
                            for f in range(start_f, end_f, frame_stride):
                                offset = f * bytes_per_frame
                                if offset + sampwidth > len(raw_pcm):
                                    break
                                if sampwidth == 2:
                                    val = abs(struct.unpack_from("<h", raw_pcm, offset)[0])
                                else:
                                    val = abs(raw_pcm[offset] - 128)
                                if val > peak:
                                    peak = float(val)
                            norm = min(1.0, max(0.08, round(peak / max_amp, 3)))
                            peaks.append(norm)
        except Exception:
            pass
    elif size_bytes <= AUDIO_WAVEFORM_MAX_COMP_BYTES:
        display_mode = "waveform"

    return {
        "duration_sec": duration_sec,
        "display_mode": display_mode,
        "waveform_peaks": peaks,
    }


def _sanitize_filename(name: str) -> str:
    clean = Path(name).name
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", clean).strip("._")
    return clean or "attachment"


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def extract_pdf_text(raw_bytes: bytes, max_chars: int = 35000) -> str:
    """Extract text from PDF bytes using PyMuPDF if available, falling back to pypdf."""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        parts: list[str] = []
        total = 0
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            chunk = f"[Page {idx}]\n{text.strip()}\n"
            parts.append(chunk)
            total += len(chunk)
            if total >= max_chars:
                break
        return "\n".join(parts)[:max_chars]
    except Exception:
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            parts = []
            for idx, page in enumerate(reader.pages, start=1):
                parts.append(f"[Page {idx}]\n{(page.extract_text() or '').strip()}\n")
            return "\n".join(parts)[:max_chars]
        except Exception as exc:
            return f"(Failed to extract PDF text: {exc})"


def image_file_to_data_url(path: Path, max_dim: int = 1536) -> str:
    """Normalize image via Pillow and encode as base64 data URL for vision models."""
    with Image.open(path) as img:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        if img.mode == "RGBA":
            img.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            img.save(buf, format="JPEG", quality=90, optimize=True)
            mime = "image/jpeg"
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:{mime};base64,{b64}"


class StorageManager:
    """Manage sessions, messages, file uploads, and AppData cache stats."""

    def __init__(self, paths: AppPaths) -> None:
        self.paths = paths
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.paths.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 15000")
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    mode TEXT NOT NULL CHECK (mode IN ('chat', 'project')),
                    project_root TEXT,
                    model_path TEXT,
                    mmproj_path TEXT,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    unread INTEGER NOT NULL DEFAULT 0,
                    auto_titled INTEGER NOT NULL DEFAULT 0,
                    pinned_at REAL NOT NULL DEFAULT 0,
                    archived_at REAL NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    attachments_json TEXT NOT NULL DEFAULT '[]',
                    tool_events_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS file_snapshots (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    project_root TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    existed INTEGER NOT NULL,
                    backup_path TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session_time
                    ON messages(session_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_snapshots_session_msg
                    ON file_snapshots(session_id, message_id);
                """
            )
            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            migrations = {
                "pinned": "ALTER TABLE sessions ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0",
                "archived": "ALTER TABLE sessions ADD COLUMN archived INTEGER NOT NULL DEFAULT 0",
                "unread": "ALTER TABLE sessions ADD COLUMN unread INTEGER NOT NULL DEFAULT 0",
                "auto_titled": "ALTER TABLE sessions ADD COLUMN auto_titled INTEGER NOT NULL DEFAULT 0",
                "pinned_at": "ALTER TABLE sessions ADD COLUMN pinned_at REAL NOT NULL DEFAULT 0",
                "archived_at": "ALTER TABLE sessions ADD COLUMN archived_at REAL NOT NULL DEFAULT 0",
            }
            for col, ddl in migrations.items():
                if col not in existing_cols:
                    conn.execute(ddl)
            if "auto_titled" not in existing_cols:
                conn.execute(
                    """
                    UPDATE sessions
                    SET auto_titled = 1
                    WHERE TRIM(COALESCE(title, '')) != ''
                      AND title != 'New Chat'
                      AND NOT (mode = 'project' AND title LIKE 'Project: %')
                    """
                )

    @staticmethod
    def _normalize_session_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        d = dict(row)
        d["pinned"] = bool(d.get("pinned", 0))
        d["archived"] = bool(d.get("archived", 0))
        d["unread"] = bool(d.get("unread", 0))
        d["auto_titled"] = bool(d.get("auto_titled", 0))
        d["pinned_at"] = float(d.get("pinned_at") or 0)
        d["archived_at"] = float(d.get("archived_at") or 0)
        return d

    def create_session(
        self,
        mode: str,
        title: str | None = None,
        project_root: str | None = None,
        model_path: str | None = None,
        mmproj_path: str | None = None,
    ) -> dict[str, Any]:
        if mode not in ("chat", "project"):
            raise ValueError("mode must be 'chat' or 'project'")
        sid = uuid.uuid4().hex[:12]
        now = _now()
        raw_title = (title or "").strip()
        explicit_title = bool(raw_title)
        clean_title = raw_title
        if not clean_title:
            clean_title = (
                f"Project: {Path(project_root).name}" if mode == "project" and project_root else "New Chat"
            )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, title, mode, project_root, model_path, mmproj_path,
                    pinned, archived, unread, auto_titled, pinned_at, archived_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, 0, 0, ?, 0, 0, ?, ?)
                """,
                (sid, clean_title, mode, project_root, model_path, mmproj_path, 1 if explicit_title else 0, now, now),
            )
        return self.get_session(sid)  # type: ignore[return-value]

    def list_sessions(
        self,
        *,
        archived: bool | None = False,
        query: str = "",
    ) -> list[dict[str, Any]]:
        where_clauses: list[str] = []
        params: list[Any] = []
        if archived is True:
            where_clauses.append("s.archived = 1")
        elif archived is False:
            where_clauses.append("s.archived = 0")

        q = (query or "").strip()
        if q:
            where_clauses.append("(LOWER(s.title) LIKE ? OR LOWER(COALESCE(s.project_root, '')) LIKE ?)")
            like = f"%{q.lower()}%"
            params.extend([like, like])

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        order_sql = (
            "s.archived_at DESC, s.updated_at DESC"
            if archived is True
            else "s.pinned DESC, s.pinned_at DESC, s.updated_at DESC"
        )
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT s.*, COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                {where_sql}
                GROUP BY s.id
                ORDER BY {order_sql}
                """,
                params,
            ).fetchall()
        return [self._normalize_session_row(r) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count
                FROM sessions s WHERE s.id = ?
                """,
                (session_id,),
            ).fetchone()
        return self._normalize_session_row(row) if row else None

    def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        model_path: str | None = None,
        mmproj_path: str | None = None,
        pinned: bool | None = None,
        archived: bool | None = None,
        unread: bool | None = None,
        auto_titled: bool | None = None,
    ) -> dict[str, Any] | None:
        updates: list[str] = []
        params: list[Any] = []
        now = _now()
        bump_updated_at = False

        if title is not None:
            updates.append("title = ?")
            params.append(title.strip() or "Chat")
            if auto_titled is None:
                auto_titled = True
        if auto_titled is not None:
            updates.append("auto_titled = ?")
            params.append(1 if auto_titled else 0)
        if model_path is not None:
            updates.append("model_path = ?")
            params.append(model_path)
            bump_updated_at = True
        if mmproj_path is not None:
            updates.append("mmproj_path = ?")
            params.append(mmproj_path or None)
            bump_updated_at = True
        if pinned is not None:
            updates.append("pinned = ?")
            params.append(1 if pinned else 0)
            updates.append("pinned_at = ?")
            params.append(now if pinned else 0.0)
        if archived is not None:
            updates.append("archived = ?")
            params.append(1 if archived else 0)
            updates.append("archived_at = ?")
            params.append(now if archived else 0.0)
        if unread is not None:
            updates.append("unread = ?")
            params.append(1 if unread else 0)

        if not updates:
            return self.get_session(session_id)
        if bump_updated_at:
            updates.append("updated_at = ?")
            params.append(now)
        params.append(session_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE sessions SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_session(session_id)

    def duplicate_session(self, session_id: str) -> dict[str, Any] | None:
        orig = self.get_session(session_id)
        if not orig:
            return None
        new_id = uuid.uuid4().hex[:12]
        now = _now()
        copy_title = f"{orig['title']} (Copy)"
        orig_msgs = self.list_messages(session_id)

        old_up_dir = self.paths.uploads_dir / session_id
        new_up_dir = self.paths.uploads_dir / new_id
        if old_up_dir.exists() and old_up_dir.is_dir():
            shutil.copytree(old_up_dir, new_up_dir, dirs_exist_ok=True)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, title, mode, project_root, model_path, mmproj_path,
                    pinned, archived, unread, auto_titled, pinned_at, archived_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, 0, 0, 1, 0, 0, ?, ?)
                """,
                (
                    new_id,
                    copy_title,
                    orig["mode"],
                    orig.get("project_root"),
                    orig.get("model_path"),
                    orig.get("mmproj_path"),
                    now,
                    now,
                ),
            )
            for msg in orig_msgs:
                atts = []
                for att in msg.get("attachments", []):
                    c_att = dict(att)
                    sp = c_att.get("stored_path")
                    if sp:
                        sp_path = Path(sp)
                        if sp_path.parent == old_up_dir and (new_up_dir / sp_path.name).exists():
                            c_att["stored_path"] = str(new_up_dir / sp_path.name)
                            if c_att.get("url"):
                                c_att["url"] = f"/api/uploads/{new_id}/{sp_path.name}"
                    atts.append(c_att)
                conn.execute(
                    """
                    INSERT INTO messages (id, session_id, role, content, attachments_json, tool_events_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid.uuid4().hex[:14],
                        new_id,
                        msg["role"],
                        msg["content"],
                        json.dumps(atts, ensure_ascii=False),
                        json.dumps(msg.get("tool_events", []), ensure_ascii=False),
                        float(msg.get("created_at") or now),
                    ),
                )
        return self.get_session(new_id)

    def branch_session_from_message(self, session_id: str, message_id: str) -> dict[str, Any] | None:
        """Create a new chat/project session branched up to and including message_id."""
        orig = self.get_session(session_id)
        if not orig:
            return None
        orig_msgs = self.list_messages(session_id)
        target_idx = next((i for i, m in enumerate(orig_msgs) if m["id"] == message_id), -1)
        if target_idx < 0:
            return None

        branch_msgs = orig_msgs[: target_idx + 1]
        new_id = uuid.uuid4().hex[:12]
        now = _now()
        base_title = re.sub(r"\s*\(Branch(?:\s+\d+)?\)$", "", str(orig["title"] or "Session")).strip()
        copy_title = f"{base_title} (Branch)"

        old_up_dir = (self.paths.uploads_dir / session_id).resolve()
        new_up_dir = (self.paths.uploads_dir / new_id).resolve()
        copied_names: set[str] = set()

        for msg in branch_msgs:
            for att in msg.get("attachments") or []:
                sp = att.get("stored_path")
                if not sp:
                    continue
                sp_path = Path(sp)
                try:
                    resolved = sp_path.resolve()
                except OSError:
                    continue
                if resolved.is_file() and (old_up_dir == resolved.parent or old_up_dir in resolved.parents):
                    new_up_dir.mkdir(parents=True, exist_ok=True)
                    dest = new_up_dir / resolved.name
                    if resolved.name not in copied_names:
                        shutil.copy2(resolved, dest)
                        copied_names.add(resolved.name)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, title, mode, project_root, model_path, mmproj_path,
                    pinned, archived, unread, auto_titled, pinned_at, archived_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, 0, 0, 1, 0, 0, ?, ?)
                """,
                (
                    new_id,
                    copy_title,
                    orig["mode"],
                    orig.get("project_root"),
                    orig.get("model_path"),
                    orig.get("mmproj_path"),
                    now,
                    now,
                ),
            )
            for msg in branch_msgs:
                atts = []
                for att in msg.get("attachments", []):
                    c_att = dict(att)
                    sp = c_att.get("stored_path")
                    if sp:
                        sp_path = Path(sp)
                        if (new_up_dir / sp_path.name).exists():
                            c_att["stored_path"] = str(new_up_dir / sp_path.name)
                            if c_att.get("url"):
                                c_att["url"] = f"/api/uploads/{new_id}/{sp_path.name}"
                    atts.append(c_att)
                conn.execute(
                    """
                    INSERT INTO messages (id, session_id, role, content, attachments_json, tool_events_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid.uuid4().hex[:14],
                        new_id,
                        msg["role"],
                        msg["content"],
                        json.dumps(atts, ensure_ascii=False),
                        json.dumps(msg.get("tool_events", []), ensure_ascii=False),
                        float(msg.get("created_at") or now),
                    ),
                )
        return self.get_session(new_id)

    def bulk_archive_action(
        self,
        session_ids: list[str],
        action: str,
        *,
        delete_uploads: bool = True,
    ) -> int:
        clean_ids = [sid.strip() for sid in session_ids if sid and sid.strip()]
        if not clean_ids:
            return 0
        placeholders = ",".join("?" for _ in clean_ids)
        if action == "restore":
            with self._connect() as conn:
                cur = conn.execute(
                    f"UPDATE sessions SET archived = 0, archived_at = 0 WHERE id IN ({placeholders})",
                    clean_ids,
                )
                return int(cur.rowcount)
        if action == "erase":
            with self._connect() as conn:
                cur = conn.execute(
                    f"DELETE FROM sessions WHERE id IN ({placeholders})",
                    clean_ids,
                )
                count = int(cur.rowcount)
            if delete_uploads:
                for sid in clean_ids:
                    up_dir = self.paths.uploads_dir / sid
                    if up_dir.exists():
                        shutil.rmtree(up_dir, ignore_errors=True)
                    snap_dir = self.paths.snapshots_dir / sid
                    if snap_dir.exists():
                        shutil.rmtree(snap_dir, ignore_errors=True)
            return count
        raise ValueError("action must be 'restore' or 'erase'")

    def delete_session(self, session_id: str, delete_uploads: bool = True) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            deleted = cur.rowcount > 0
        if deleted and delete_uploads:
            up_dir = self.paths.uploads_dir / session_id
            if up_dir.exists():
                shutil.rmtree(up_dir, ignore_errors=True)
            snap_dir = self.paths.snapshots_dir / session_id
            if snap_dir.exists():
                shutil.rmtree(snap_dir, ignore_errors=True)
        return deleted

    def list_session_ids_by_project_root(self, project_root: str) -> list[str]:
        raw = str(project_root or "").strip()
        if not raw:
            return []
        target_norms = {
            os.path.normcase(os.path.normpath(raw)),
            os.path.normcase(os.path.realpath(raw)),
        }
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, project_root FROM sessions WHERE mode = 'project'"
            ).fetchall()
        matched: list[str] = []
        for r in rows:
            sr = str(r["project_root"] or "").strip()
            if not sr:
                continue
            cand_norms = {
                os.path.normcase(os.path.normpath(sr)),
                os.path.normcase(os.path.realpath(sr)),
            }
            if target_norms & cand_norms:
                matched.append(str(r["id"]))
        return matched

    def delete_sessions_by_project_root(
        self,
        project_root: str,
        *,
        delete_uploads: bool = True,
    ) -> list[str]:
        sids = self.list_session_ids_by_project_root(project_root)
        if not sids:
            return []
        placeholders = ",".join("?" for _ in sids)
        with self._connect() as conn:
            conn.execute(f"DELETE FROM sessions WHERE id IN ({placeholders})", sids)
        if delete_uploads:
            for sid in sids:
                up_dir = self.paths.uploads_dir / sid
                if up_dir.exists():
                    shutil.rmtree(up_dir, ignore_errors=True)
                snap_dir = self.paths.snapshots_dir / sid
                if snap_dir.exists():
                    shutil.rmtree(snap_dir, ignore_errors=True)
        return sids

    def record_file_snapshot(
        self,
        session_id: str,
        message_id: str,
        project_root: str,
        target_path: Path,
        rel_path: str,
    ) -> None:
        """Capture exact pre-turn file state once per (message_id, rel_path) so undo can revert disk changes."""
        if not message_id or not project_root or not rel_path:
            return
        norm_rel = rel_path.replace("\\", "/")
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM file_snapshots WHERE session_id = ? AND message_id = ? AND LOWER(rel_path) = LOWER(?) LIMIT 1",
                (session_id, message_id, norm_rel),
            ).fetchone()
            if existing:
                return

        existed = 1 if (target_path.exists() and target_path.is_file()) else 0
        backup_path = ""
        if existed:
            snap_dir = self.paths.snapshots_dir / session_id
            snap_dir.mkdir(parents=True, exist_ok=True)
            bpath = snap_dir / f"{message_id}_{uuid.uuid4().hex[:8]}.bak"
            bpath.write_bytes(target_path.read_bytes())
            backup_path = str(bpath)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO file_snapshots (
                    id, session_id, message_id, project_root, rel_path, existed, backup_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (uuid.uuid4().hex[:14], session_id, message_id, project_root, norm_rel, existed, backup_path, _now()),
            )

    def _revert_snapshots_for_messages(self, session_id: str, message_ids: list[str]) -> list[dict[str, Any]]:
        if not message_ids:
            return []
        placeholders = ",".join("?" for _ in message_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM file_snapshots
                WHERE session_id = ? AND message_id IN ({placeholders})
                ORDER BY created_at ASC, rowid ASC
                """,
                [session_id, *message_ids],
            ).fetchall()

        if not rows:
            return []

        # Earliest snapshot per (project_root, rel_path) captures the disk state right before the first undone turn
        earliest_by_file: dict[tuple[str, str], dict[str, Any]] = {}
        all_backups: list[str] = []
        for r in rows:
            d = dict(r)
            if d.get("backup_path"):
                all_backups.append(str(d["backup_path"]))
            key = (str(d["project_root"]).lower(), str(d["rel_path"]).lower())
            if key not in earliest_by_file:
                earliest_by_file[key] = d

        reverted: list[dict[str, Any]] = []
        for snap in earliest_by_file.values():
            root_real = Path(snap["project_root"]).resolve()
            rel = str(snap["rel_path"]).replace("/", "\\")
            target = (root_real / rel).resolve()
            try:
                if not target.is_relative_to(root_real):
                    continue
                if snap["existed"] and snap["backup_path"] and Path(snap["backup_path"]).exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(Path(snap["backup_path"]).read_bytes())
                    reverted.append({"path": str(snap["rel_path"]), "action": "restored"})
                elif not snap["existed"]:
                    if target.exists() and target.is_file():
                        target.unlink(missing_ok=True)
                        reverted.append({"path": str(snap["rel_path"]), "action": "deleted"})
                        parent = target.parent
                        while parent != root_real and parent.exists():
                            try:
                                if any(parent.iterdir()):
                                    break
                                parent.rmdir()
                                parent = parent.parent
                            except OSError:
                                break
            except OSError:
                continue

        for bp in all_backups:
            try:
                Path(bp).unlink(missing_ok=True)
            except OSError:
                pass

        with self._connect() as conn:
            conn.execute(
                f"DELETE FROM file_snapshots WHERE session_id = ? AND message_id IN ({placeholders})",
                [session_id, *message_ids],
            )
        return reverted

    def _discard_snapshots_for_messages(self, session_id: str, message_ids: list[str]) -> None:
        """Delete snapshot metadata & backups without changing files on disk (used when undoing prompt only)."""
        if not message_ids:
            return
        placeholders = ",".join("?" for _ in message_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT backup_path FROM file_snapshots
                WHERE session_id = ? AND message_id IN ({placeholders})
                """,
                [session_id, *message_ids],
            ).fetchall()
            conn.execute(
                f"DELETE FROM file_snapshots WHERE session_id = ? AND message_id IN ({placeholders})",
                [session_id, *message_ids],
            )
        for r in rows:
            bp = r["backup_path"] if isinstance(r, sqlite3.Row) else r[0]
            if bp:
                try:
                    Path(str(bp)).unlink(missing_ok=True)
                except OSError:
                    pass

    @staticmethod
    def _compute_snapshot_diff(snap: dict[str, Any]) -> dict[str, Any]:
        root_raw = str(snap.get("project_root") or "")
        rel_posix = str(snap.get("rel_path") or "").replace("\\", "/")
        existed = bool(snap.get("existed"))
        backup_path = str(snap.get("backup_path") or "")

        before_bytes = b""
        if existed and backup_path:
            bp = Path(backup_path)
            if bp.exists() and bp.is_file():
                try:
                    before_bytes = bp.read_bytes()
                except OSError:
                    before_bytes = b""

        after_bytes = b""
        current_exists = False
        if root_raw and rel_posix:
            try:
                root_real = Path(root_raw).resolve()
                target = (root_real / rel_posix.replace("/", "\\")).resolve()
                if target.is_relative_to(root_real) and target.exists() and target.is_file():
                    current_exists = True
                    after_bytes = target.read_bytes()
            except OSError:
                pass

        is_binary = (b"\x00" in before_bytes[:4096]) or (b"\x00" in after_bytes[:4096])
        if not existed and current_exists:
            action = "created"
        elif existed and not current_exists:
            action = "deleted"
        elif before_bytes == after_bytes:
            action = "unchanged"
        else:
            action = "modified"

        added = 0
        removed = 0
        diff_lines: list[dict[str, Any]] = []
        truncated = False

        if not is_binary and action != "unchanged":
            before_txt = before_bytes.decode("utf-8", errors="replace")
            after_txt = after_bytes.decode("utf-8", errors="replace")
            before_lines = before_txt.splitlines()
            after_lines = after_txt.splitlines()

            matcher = difflib.SequenceMatcher(None, before_lines, after_lines)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "insert":
                    added += j2 - j1
                elif tag == "delete":
                    removed += i2 - i1
                elif tag == "replace":
                    removed += i2 - i1
                    added += j2 - j1

            raw_diff = list(
                difflib.unified_diff(
                    before_lines,
                    after_lines,
                    fromfile=f"a/{rel_posix}",
                    tofile=f"b/{rel_posix}",
                    n=3,
                    lineterm="",
                )
            )
            max_diff_lines = 450
            for raw_ln in raw_diff[2 : 2 + max_diff_lines]:
                if raw_ln.startswith("@@"):
                    diff_lines.append({"type": "hunk", "text": raw_ln})
                elif raw_ln.startswith("+"):
                    diff_lines.append({"type": "add", "text": raw_ln[1:]})
                elif raw_ln.startswith("-"):
                    diff_lines.append({"type": "del", "text": raw_ln[1:]})
                else:
                    diff_lines.append({"type": "ctx", "text": raw_ln[1:] if raw_ln.startswith(" ") else raw_ln})
            if len(raw_diff) - 2 > max_diff_lines:
                truncated = True

        rel_p = Path(rel_posix)
        parent_rel = rel_p.parent.as_posix()
        dir_display = root_raw.replace("\\", "/").rstrip("/")
        if parent_rel and parent_rel != ".":
            dir_display = f"{dir_display}/{parent_rel}" if dir_display else parent_rel

        return {
            "path": rel_posix,
            "name": rel_p.name,
            "dir": dir_display,
            "existed": existed,
            "action": action,
            "added": added,
            "removed": removed,
            "is_binary": is_binary,
            "lines": diff_lines,
            "truncated": truncated,
        }

    def get_session_changes(self, session_id: str) -> dict[str, Any]:
        """Compute per-file + / - line counts and unified diffs across the active session."""
        session = self.get_session(session_id)
        if not session:
            return {"session_id": session_id, "file_count": 0, "total_added": 0, "total_removed": 0, "files": []}
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT project_root, rel_path, existed, backup_path
                FROM file_snapshots
                WHERE session_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (session_id,),
            ).fetchall()

        earliest_by_file: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            key = (str(d["project_root"]).lower(), str(d["rel_path"]).lower())
            if key not in earliest_by_file:
                earliest_by_file[key] = d

        files: list[dict[str, Any]] = []
        total_added = 0
        total_removed = 0
        for snap in earliest_by_file.values():
            info = self._compute_snapshot_diff(snap)
            if info["action"] == "unchanged":
                continue
            total_added += int(info["added"])
            total_removed += int(info["removed"])
            files.append(info)

        return {
            "session_id": session_id,
            "file_count": len(files),
            "total_added": total_added,
            "total_removed": total_removed,
            "files": files,
        }

    def preview_undo_changes(self, session_id: str, message_id: str) -> dict[str, Any] | None:
        """Inspect messages and tracked disk file snapshots affected if undoing to message_id."""
        session = self.get_session(session_id)
        if not session:
            return None
        msgs = self.list_messages(session_id)
        target_idx = next((i for i, m in enumerate(msgs) if m["id"] == message_id), -1)
        if target_idx < 0:
            return None

        target = msgs[target_idx]
        to_delete_ids = [m["id"] for m in msgs[target_idx:]]
        placeholders = ",".join("?" for _ in to_delete_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT project_root, rel_path, existed, backup_path FROM file_snapshots
                WHERE session_id = ? AND message_id IN ({placeholders})
                ORDER BY created_at ASC, rowid ASC
                """,
                [session_id, *to_delete_ids],
            ).fetchall()

        earliest_by_file: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            key = (str(d["project_root"]).lower(), str(d["rel_path"]).lower())
            if key not in earliest_by_file:
                earliest_by_file[key] = d

        affected_files = []
        total_added = 0
        total_removed = 0
        for snap in earliest_by_file.values():
            diff_info = self._compute_snapshot_diff(snap)
            total_added += int(diff_info["added"])
            total_removed += int(diff_info["removed"])
            affected_files.append(
                {
                    "path": diff_info["path"],
                    "name": diff_info["name"],
                    "dir": diff_info["dir"],
                    "action": "restore" if snap["existed"] else "delete",
                    "added": diff_info["added"],
                    "removed": diff_info["removed"],
                    "is_binary": diff_info["is_binary"],
                    "lines": diff_info["lines"],
                    "truncated": diff_info["truncated"],
                }
            )
        return {
            "mode": session["mode"],
            "deleted_count": len(to_delete_ids),
            "restored_preview": str(target.get("content") or "")[:140],
            "total_added": total_added,
            "total_removed": total_removed,
            "affected_files": affected_files,
        }

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        attachments: list[dict[str, Any]] | None = None,
        tool_events: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        mid = uuid.uuid4().hex[:14]
        now = _now()
        att_json = json.dumps(attachments or [], ensure_ascii=False)
        tool_json = json.dumps(tool_events or [], ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, session_id, role, content, attachments_json, tool_events_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, session_id, role, content, att_json, tool_json, now),
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        return {
            "id": mid,
            "session_id": session_id,
            "role": role,
            "content": content,
            "attachments": attachments or [],
            "tool_events": tool_events or [],
            "created_at": now,
        }

    def update_message_attachments(self, message_id: str, attachments: list[dict[str, Any]]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE messages SET attachments_json = ? WHERE id = ?",
                (json.dumps(attachments, ensure_ascii=False), message_id),
            )

    def list_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at ASC, rowid ASC",
                (session_id,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["attachments"] = json.loads(item.pop("attachments_json", "[]") or "[]")
            item["tool_events"] = json.loads(item.pop("tool_events_json", "[]") or "[]")
            result.append(item)
        return result

    def undo_to_message(
        self, session_id: str, message_id: str, *, revert_files: bool = False
    ) -> dict[str, Any] | None:
        """Delete message_id onward; optionally revert project file changes when revert_files=True."""
        session = self.get_session(session_id)
        if not session:
            return None
        msgs = self.list_messages(session_id)
        target_idx = next((i for i, m in enumerate(msgs) if m["id"] == message_id), -1)
        if target_idx < 0:
            return None

        kept = msgs[:target_idx]
        target = msgs[target_idx]
        later = msgs[target_idx + 1 :]
        to_delete_ids = [m["id"] for m in msgs[target_idx:]]

        keep_paths: set[str] = set()
        for m in [*kept, target]:
            for att in m.get("attachments") or []:
                sp = att.get("stored_path")
                if sp:
                    keep_paths.add(str(Path(sp).resolve()).lower())

        sess_up_dir = (self.paths.uploads_dir / session_id).resolve()
        for m in later:
            for att in m.get("attachments") or []:
                sp = att.get("stored_path")
                if not sp:
                    continue
                try:
                    p = Path(sp).resolve()
                    if str(p).lower() not in keep_paths and sess_up_dir in p.parents and p.is_file():
                        p.unlink(missing_ok=True)
                except OSError:
                    continue

        if revert_files:
            reverted_files = self._revert_snapshots_for_messages(session_id, to_delete_ids)
        else:
            reverted_files = []
            self._discard_snapshots_for_messages(session_id, to_delete_ids)

        new_updated_at = float(kept[-1]["created_at"]) if kept else float(session["created_at"])
        placeholders = ",".join("?" for _ in to_delete_ids)
        with self._connect() as conn:
            conn.execute(
                f"DELETE FROM messages WHERE session_id = ? AND id IN ({placeholders})",
                [session_id, *to_delete_ids],
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (new_updated_at, session_id))

        return {
            "restored_message": target,
            "deleted_count": len(to_delete_ids),
            "revert_files": bool(revert_files),
            "reverted_files": reverted_files,
            "messages": kept,
        }

    def save_upload(
        self,
        session_id: str,
        filename: str,
        raw_bytes: bytes,
        *,
        source: str = "upload",
    ) -> dict[str, Any]:
        """Store an uploaded or generated image/text/md/pdf inside AppData/Local/Alternatives/uploads."""
        safe_name = _sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        sess_dir = self.paths.uploads_dir / session_id
        sess_dir.mkdir(parents=True, exist_ok=True)
        unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
        dest = sess_dir / unique_name
        dest.write_bytes(raw_bytes)

        mime = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
        meta: dict[str, Any] = {
            "id": uuid.uuid4().hex[:10],
            "name": Path(filename).name,
            "stored_path": str(dest),
            "url": f"/api/uploads/{session_id}/{unique_name}",
            "source": source,
            "size_bytes": len(raw_bytes),
            "mime_type": mime,
            "kind": "binary",
            "preview_text": "",
        }

        if ext in IMAGE_EXTENSIONS or mime.startswith("image/"):
            meta["kind"] = "image"
        elif ext in AUDIO_EXTENSIONS or mime.startswith("audio/"):
            meta["kind"] = "audio"
            audio_info = _inspect_audio_metadata(raw_bytes, ext)
            meta.update(audio_info)
        elif ext == ".pdf":
            meta["kind"] = "text"
            meta["preview_text"] = extract_pdf_text(raw_bytes)
        elif ext in TEXT_EXTENSIONS or mime.startswith("text/"):
            meta["kind"] = "text"
            meta["preview_text"] = raw_bytes.decode("utf-8", errors="replace")[:40000]
        else:
            # Try decoding small unknown text files cleanly
            if b"\x00" not in raw_bytes[:4096]:
                meta["kind"] = "text"
                meta["preview_text"] = raw_bytes.decode("utf-8", errors="replace")[:40000]
        return meta

    def get_cache_stats(self) -> dict[str, Any]:
        db_bytes = _dir_size_bytes(self.paths.db_path)
        uploads_bytes = _dir_size_bytes(self.paths.uploads_dir)
        logs_bytes = _dir_size_bytes(self.paths.logs_dir)
        runtime_bytes = _dir_size_bytes(self.paths.runtime_dir)
        comfy_bytes = _dir_size_bytes(self.paths.comfyui_dir)
        total_bytes = db_bytes + uploads_bytes + logs_bytes + runtime_bytes + comfy_bytes
        return {
            "app_data_dir": str(self.paths.root),
            "config_path": str(self.paths.config_path),
            "db_path": str(self.paths.db_path),
            "uploads_dir": str(self.paths.uploads_dir),
            "logs_dir": str(self.paths.logs_dir),
            "runtime_dir": str(self.paths.runtime_dir),
            "comfyui_dir": str(self.paths.comfyui_dir),
            "sizes_bytes": {
                "history_db": db_bytes,
                "uploads": uploads_bytes,
                "logs": logs_bytes,
                "runtime": runtime_bytes,
                "comfyui": comfy_bytes,
                "app_cache": uploads_bytes + logs_bytes + comfy_bytes,
                "total": total_bytes,
            },
        }

    def clear_cache(self, target: str = "uploads_and_logs") -> dict[str, Any]:
        """Clear AppData caches safely according to target."""
        if target in ("uploads", "uploads_and_logs", "all"):
            shutil.rmtree(self.paths.uploads_dir, ignore_errors=True)
            self.paths.uploads_dir.mkdir(parents=True, exist_ok=True)
        if target in ("logs", "uploads_and_logs", "all"):
            shutil.rmtree(self.paths.logs_dir, ignore_errors=True)
            self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        if target in ("uploads_and_logs", "all"):
            for sub in ("temp", "output", "input"):
                sub_dir = self.paths.comfyui_dir / sub
                if sub_dir.exists() and sub_dir.is_dir():
                    shutil.rmtree(sub_dir, ignore_errors=True)
            try:
                self.paths.startup_cache_path.unlink(missing_ok=True)
            except OSError:
                pass
        if target == "all":
            shutil.rmtree(self.paths.snapshots_dir, ignore_errors=True)
            self.paths.snapshots_dir.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.execute("DELETE FROM file_snapshots")
                conn.execute("DELETE FROM messages")
                conn.execute("DELETE FROM sessions")
        return self.get_cache_stats()
