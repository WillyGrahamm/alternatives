"""Automated unit & integration tests for alternatives."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi import HTTPException, UploadFile
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from app.agent import _format_preparing_phase, _has_repetition_loop, parse_fallback_tool_calls
from app.audio import TextToAudioManager
from app.browser import validate_public_url
from app.comfyui import (
    build_txt2img_workflow,
    detect_comfyui_installation,
    write_extra_model_paths_yaml,
)
from app.config import APP_VERSION, AppPaths, ConfigManager
from app.engine import install_llama_cpp_release
from app.forecast import (
    parse_forecast_prompt,
    parse_series_from_file,
    render_forecast_chart_png,
)
from app.gguf_inspector import estimate_memory_fit, inspect_gguf_header
from app.hardware import GpuDevice, HardwareSnapshot, detect_hardware
from app.models import evaluate_added_models, scan_models
from app.sandbox import ProjectSandbox, SandboxSecurityError, validate_project_root
from app.server import (
    AddModelReq,
    ApprovalReq,
    ArchiveBulkReq,
    AudioAssetReq,
    AudioGenerateReq,
    ChatTurnReq,
    ClearCacheReq,
    ComfyAssetReq,
    ComfyGenerateReq,
    ConfigPatchReq,
    CreateSessionReq,
    EmbedAssetReq,
    EmbedTextReq,
    ForecastAssetReq,
    ForecastRunReq,
    ImportFolderReq,
    ProjectFolderDeleteReq,
    ProjectFolderPatchReq,
    SaveFileReq,
    SessionPatchReq,
    SttAssetReq,
    UndoSessionReq,
    UpdateModelReq,
    WindowBoundsReq,
    create_app,
)
from app.ui_packer import pack_ui, resolve_ui_asset
from app.window_control import DesktopWindowController


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)
        self.headers = {"content-type": "application/json"}

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeStreamContext:
    def __init__(
        self,
        *,
        status_code: int = 200,
        json_payload: dict[str, Any] | None = None,
        sse_lines: list[str] | None = None,
        delay_per_line: float = 0.0,
    ) -> None:
        self.status_code = status_code
        self._json_payload = json_payload
        self._sse_lines = sse_lines or []
        self._delay = delay_per_line
        self.headers = {
            "content-type": "text/event-stream" if sse_lines is not None else "application/json"
        }

    def __enter__(self) -> _FakeStreamContext:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self._json_payload or {}).encode("utf-8")

    def iter_lines(self) -> Any:
        for line in self._sse_lines:
            if self._delay > 0:
                time.sleep(self._delay)
            yield line


def _fake_llama_stream(
    method: str,
    url: str,
    *,
    json: dict[str, Any],
    timeout: float = 180.0,
) -> _FakeStreamContext:
    del method, url, timeout
    has_tools = "tools" in json
    if not has_tools:
        user_msgs = [m for m in json.get("messages", []) if m.get("role") == "user"]
        last_content = user_msgs[-1]["content"] if user_msgs else ""
        has_img = isinstance(last_content, list) and any(p.get("type") == "image_url" for p in last_content)
        reply = f"Halo dari Chat Only mode! image_received={has_img}"
        return _FakeStreamContext(
            sse_lines=[
                f'data: {{"choices":[{{"delta":{{"content":"{reply}"}}}}]}}',
                "data: [DONE]",
            ]
        )

    messages = json.get("messages", [])
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    if len(tool_msgs) == 0:
        return _FakeStreamContext(
            json_payload={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": '{"path": "notes.md", "content": "# Hello\\nLine 2\\n"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        )
    if len(tool_msgs) == 1:
        return _FakeStreamContext(
            json_payload={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "run_command",
                                        "arguments": '{"command": "Write-Output sandbox-ok"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        )
    return _FakeStreamContext(
        sse_lines=[
            'data: {"choices":[{"delta":{"content":"Selesai membuat `notes.md` dan menjalankan command di dalam project."}}]}',
            "data: [DONE]",
        ]
    )


def _route_map(app: Any) -> dict[tuple[str, str], Any]:
    mapping: dict[tuple[str, str], Any] = {}
    for r in app.routes:
        methods = getattr(r, "methods", None) or set()
        path = getattr(r, "path", "")
        for m in methods:
            mapping[(m, path)] = r.endpoint
    return mapping


class AlternativesTests(unittest.TestCase):
    def test_hardware_detection_returns_valid_snapshot(self) -> None:
        hw = detect_hardware()
        self.assertGreater(hw.ram_total_gb, 0.5)
        self.assertGreaterEqual(hw.cpu_cores_logical, 1)
        if hw.gpus:
            self.assertEqual(len(hw.gpus), len({g.name for g in hw.gpus}))

    def test_llama_cpp_release_selector_handles_empty_and_cuda_pairs(self) -> None:
        import zipfile

        sample_releases = [
            {"tag_name": "v1.2.0", "draft": False, "assets": []},
            {
                "tag_name": "b13721",
                "draft": False,
                "assets": [
                    {"name": "llama-b13721-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/cuda.zip"},
                    {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/cudart.zip"},
                ],
            },
            {
                "tag_name": "b13718",
                "draft": False,
                "assets": [
                    {"name": "llama-b13718-bin-win-vulkan-x64.zip", "browser_download_url": "https://example/vulkan.zip"},
                ],
            },
        ]

        def fake_get(url: str, timeout: float = 20, follow_redirects: bool = True) -> _FakeHttpResponse:
            del url, timeout, follow_redirects
            return _FakeHttpResponse(sample_releases)  # type: ignore[arg-type]

        class _FakeZipStream:
            def __init__(self, payload_bytes: bytes) -> None:
                self._bytes = payload_bytes

            def __enter__(self) -> _FakeZipStream:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def raise_for_status(self) -> None:
                return None

            def iter_bytes(self, chunk_size: int = 1024) -> list[bytes]:
                del chunk_size
                return [self._bytes]

        def fake_stream(method: str, url: str, timeout: float = 180, follow_redirects: bool = True) -> _FakeZipStream:
            del method, timeout, follow_redirects
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                if "cudart" in url:
                    zf.writestr("cudart64_12.dll", b"dll")
                else:
                    zf.writestr("llama-server.exe", b"exe")
            return _FakeZipStream(buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            paths = AppPaths(Path(tmp) / "appdata")
            cfg = ConfigManager(paths)
            with patch("app.engine.httpx.get", side_effect=fake_get), patch("app.engine.httpx.stream", side_effect=fake_stream):
                info_vk = install_llama_cpp_release(paths, cfg, variant="vulkan")
                self.assertEqual(info_vk["tag"], "b13718")
                self.assertTrue(Path(info_vk["llama_server_path"]).exists())

                info_cu = install_llama_cpp_release(paths, cfg, variant="cuda")
                self.assertEqual(info_cu["tag"], "b13721")
                self.assertTrue((Path(info_cu["llama_server_path"]).parent / "cudart64_12.dll").exists())

    def test_real_gguf_inspection_pairing_and_disabled_states(self) -> None:
        model_root = Path(r"i:\ai_model")
        if not model_root.exists():
            self.skipTest("i:\\ai_model not present")

        qwen_gguf = model_root / "txt_txt" / "Huihui-Qwen3.5-9B-Claude-4.6-Opus-abliterated.Q8_0.gguf"
        if qwen_gguf.exists():
            meta = inspect_gguf_header(qwen_gguf)
            self.assertTrue(meta.valid, msg=meta.error)
            self.assertNotEqual(meta.architecture, "unknown")
            self.assertIsNotNone(meta.block_count)

        fake_hw_small = HardwareSnapshot(
            cpu_name="Test CPU",
            cpu_cores_physical=8,
            cpu_cores_logical=16,
            ram_total_gb=16.0,
            ram_available_gb=10.0,
            ram_used_gb=6.0,
            gpus=[GpuDevice(name="Test 8GB", vendor="AMD", vram_total_gb=8.0, backend="vulkan")],
        )
        fake_hw_small.primary_gpu = fake_hw_small.gpus[0]

        scan = scan_models([str(model_root)], fake_hw_small, context_size=16384, kv_quant="q8_0")
        gguf_models = [m for m in scan["models"] if m["format"] == "gguf"]
        self.assertGreaterEqual(len(gguf_models), 4)
        vlm_models = [
            m for m in gguf_models if any(tok in m["name"].lower() for tok in ("qwen3.5", "mimo"))
        ]
        self.assertGreaterEqual(len(vlm_models), 2)
        for m in vlm_models:
            self.assertTrue(m["supports_vision"], msg=f"Expected mmproj pairing for {m['name']}")
            if "qwen3.5" in m["name"].lower():
                self.assertIn("qwen3.5", (m["mmproj_name"] or "").lower())
            if "mimo" in m["name"].lower():
                self.assertIn("mimo", (m["mmproj_name"] or "").lower())

        fake_hw_tiny = HardwareSnapshot(
            cpu_name="Tiny CPU",
            cpu_cores_physical=2,
            cpu_cores_logical=4,
            ram_total_gb=4.0,
            ram_available_gb=2.0,
            ram_used_gb=2.0,
            gpus=[],
        )
        if qwen_gguf.exists():
            evals = evaluate_added_models(
                [
                    {"id": "m1", "name": qwen_gguf.name, "model_path": str(qwen_gguf)},
                    {"id": "m2", "name": "missing.gguf", "model_path": r"i:\ai_model\does_not_exist.gguf"},
                ],
                fake_hw_tiny,
            )
            self.assertEqual(len(evals), 2)
            self.assertTrue(evals[0]["can_run"])
            self.assertTrue(evals[0]["has_memory_warning"])
            self.assertTrue(bool(evals[0]["warning_reason"]))
            self.assertFalse(evals[1]["can_run"])
            self.assertFalse(evals[1]["runnable"])

        if qwen_gguf.exists():
            meta = inspect_gguf_header(qwen_gguf)
            fake_hw_big = HardwareSnapshot(
                cpu_name="Test CPU",
                cpu_cores_physical=8,
                cpu_cores_logical=16,
                ram_total_gb=64.0,
                ram_available_gb=50.0,
                ram_used_gb=14.0,
                gpus=[GpuDevice(name="Test 24GB", vendor="NVIDIA", vram_total_gb=24.0, vram_free_gb=23.0, backend="cuda")],
            )
            fake_hw_big.primary_gpu = fake_hw_big.gpus[0]
            fit_big = estimate_memory_fit(qwen_gguf.stat().st_size, 600_000_000, meta, fake_hw_big)
            self.assertEqual(fit_big.status, "fits_vram")

    def test_user_model_crud_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "appdata"
            app = create_app(data_dir=data_dir)
            routes = _route_map(app)

            initial = routes[("GET", "/api/models")]()
            self.assertEqual(initial["models"], [])

            models_dir = Path(tmp) / "my_models"
            models_dir.mkdir()
            safetensors_file = models_dir / "pony.safetensors"
            safetensors_file.write_bytes(b"fake-safetensors")
            mmproj_file = models_dir / "mmproj-demo-f16.gguf"
            mmproj_file.write_bytes(b"GGUF")

            with self.assertRaises(HTTPException):
                routes[("POST", "/api/models/add")](AddModelReq(model_path=str(mmproj_file)))

            dl = routes[("GET", "/api/engine/download-links")](variant="cuda")
            self.assertIn("releases_url", dl)

            real_qwen = Path(r"i:\ai_model\txt_txt\Huihui-Qwen3.5-9B-Claude-4.6-Opus-abliterated.Q8_0.gguf")
            real_mmproj = Path(r"i:\ai_model\Huihui-Qwen3.5-9B-Claude-4.6-Opus-abliterated.mmproj-Q8_0.gguf")
            if real_qwen.exists() and real_mmproj.exists():
                added_qwen = routes[("POST", "/api/models/add")](AddModelReq(model_path=str(real_qwen)))
                self.assertFalse(added_qwen["added"]["supports_vision"])
                self.assertGreaterEqual(len(added_qwen["added"]["mmproj_candidates"]), 1)

                with self.assertRaises(HTTPException):
                    routes[("PATCH", "/api/models/{model_id}")](
                        added_qwen["added"]["id"],
                        UpdateModelReq(mmproj_path=str(real_qwen)),
                    )

                matched = routes[("PATCH", "/api/models/{model_id}")](
                    added_qwen["added"]["id"],
                    UpdateModelReq(mmproj_path=str(real_mmproj)),
                )
                matched_entry = next(m for m in matched["models"] if m["id"] == added_qwen["added"]["id"])
                self.assertTrue(matched_entry["supports_vision"])
                routes[("DELETE", "/api/models/{model_id}")](added_qwen["added"]["id"])

            res = routes[("POST", "/api/models/add")](AddModelReq(model_path=str(safetensors_file)))
            self.assertEqual(len(res["models"]), 1)
            self.assertFalse(res["models"][0]["can_run"])
            self.assertIn("safetensors", res["models"][0]["disabled_reason"].lower())

            imp = routes[("POST", "/api/models/import-folder")](ImportFolderReq(folder_path=str(models_dir)))
            self.assertEqual(imp["added_count"], 0)

            m_id = res["models"][0]["id"]
            upd = routes[("PATCH", "/api/models/{model_id}")](m_id, UpdateModelReq(name="pony-custom"))
            self.assertEqual(upd["models"][0]["name"], "pony-custom")

            rem = routes[("DELETE", "/api/models/{model_id}")](m_id)
            self.assertEqual(rem["models"], [])

    def test_sandbox_isolation_and_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "my_proj"
            proj.mkdir()
            outside = Path(tmp) / "secret.txt"
            outside.write_text("TOP SECRET", encoding="utf-8")

            sb = ProjectSandbox(str(proj))
            w = sb.write_file("sub/hello.md", "# Title\nalpha beta\n")
            self.assertEqual(w["action"], "created")
            r = sb.read_file("sub/hello.md")
            self.assertIn("alpha beta", r["content"])

            e = sb.edit_file("sub/hello.md", "alpha beta", "gamma delta")
            self.assertEqual(e["action"], "edited")

            s = sb.search_text("gamma")
            self.assertEqual(len(s["matches"]), 1)

            listing = sb.list_directory(".")
            self.assertEqual(listing["entries"][0]["name"], "sub")

            with self.assertRaises(SandboxSecurityError):
                sb.read_file("../secret.txt")
            with self.assertRaises(SandboxSecurityError):
                sb.write_file(str(outside), "overwrite")
            with self.assertRaises(ValueError):
                validate_project_root(r"C:\Windows")

    def test_fallback_tool_parser(self) -> None:
        raw = 'Thinking...\n<tool_call>{"name": "read_file", "arguments": {"path": "README.md"}}</tool_call>'
        cleaned, calls = parse_fallback_tool_calls(raw)
        self.assertEqual(cleaned, "Thinking...")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")

        phase_label = _format_preparing_phase("write_file", '{"path": "src/index.html", "content": "' + ("a" * 2048))
        self.assertIn("index.html", phase_label)
        self.assertIn("KB", phase_label)
        unique_text = "".join(f"section-{i}: distinct line value {i * 7}\n" for i in range(120))
        self.assertFalse(_has_repetition_loop(unique_text))
        self.assertTrue(_has_repetition_loop(("intro " * 360) + ("<div>loop</div>\n" * 12)))

    def test_end_to_end_routes_chat_upload_project_approval_and_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "appdata"
            proj_dir = Path(tmp) / "proj"
            proj_dir.mkdir()

            app = create_app(data_dir=data_dir)
            routes = _route_map(app)

            boot = routes[("GET", "/api/bootstrap")]()
            self.assertEqual(Path(boot["cache"]["app_data_dir"]), data_dir.resolve())

            routes[("PATCH", "/api/config")](
                ConfigPatchReq(external_base_url="http://mock-llama.local:8080", require_command_approval=True)
            )

            chat_sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
            img = Image.new("RGB", (64, 64), color=(20, 120, 220))
            buf = io.BytesIO()
            img.save(buf, format="PNG")

            up_img = routes[("POST", "/api/sessions/{session_id}/upload")](
                chat_sess["id"],
                UploadFile(filename="sample.png", file=io.BytesIO(buf.getvalue())),
            )
            up_md = routes[("POST", "/api/sessions/{session_id}/upload")](
                chat_sess["id"],
                UploadFile(filename="doc.md", file=io.BytesIO(b"# Doc\nhello md")),
            )
            self.assertEqual(up_img["kind"], "image")
            self.assertEqual(up_md["kind"], "text")

            with self.assertRaises(HTTPException):
                routes[("POST", "/api/sessions/{session_id}/chat")](
                    chat_sess["id"],
                    ChatTurnReq(message="hack", attachments=[{"kind": "text", "stored_path": str(proj_dir / "x.txt")}]),
                )

            with patch("app.agent.httpx.stream", side_effect=_fake_llama_stream):
                run_res = routes[("POST", "/api/sessions/{session_id}/chat")](
                    chat_sess["id"],
                    ChatTurnReq(message="Tolong baca gambar dan md ini", attachments=[up_img, up_md]),
                )
                run_id = run_res["run_id"]
                st: dict[str, Any] = {}
                for _ in range(50):
                    st = routes[("GET", "/api/runs/{run_id}")](run_id)
                    if st["status"] in ("completed", "error"):
                        break
                    time.sleep(0.05)
                self.assertEqual(st["status"], "completed")
                self.assertIn("image_received=True", st["final_message"]["content"])

                proj_sess = routes[("POST", "/api/sessions")](
                    CreateSessionReq(mode="project", project_root=str(proj_dir))
                )
                run_proj = routes[("POST", "/api/sessions/{session_id}/chat")](
                    proj_sess["id"],
                    ChatTurnReq(message="Buat notes.md lalu jalankan echo"),
                )
                p_run_id = run_proj["run_id"]

                saw_approval = False
                for _ in range(120):
                    st = routes[("GET", "/api/runs/{run_id}")](p_run_id)
                    if st["status"] == "awaiting_approval":
                        saw_approval = True
                        self.assertEqual(st["pending_approval"]["tool"], "run_command")
                        routes[("POST", "/api/runs/{run_id}/approve")](p_run_id, ApprovalReq(approved=True))
                    elif st["status"] in ("completed", "error"):
                        break
                    time.sleep(0.05)

                self.assertTrue(saw_approval)
                self.assertEqual(st["status"], "completed", msg=st.get("error"))
                self.assertTrue((proj_dir / "notes.md").exists())
                self.assertIn("Line 2", (proj_dir / "notes.md").read_text(encoding="utf-8"))

                cmd_events = [e for e in st["events"] if e["tool"] == "run_command"]
                self.assertEqual(len(cmd_events), 1)
                self.assertEqual(cmd_events[0]["result"]["exit_code"], 0)
                self.assertIn("sandbox-ok", cmd_events[0]["result"]["stdout"])

            # 3. Verify 503 "Loading model" retries cleanly and succeeds
            attempts = {"n": 0}

            def flaky_loading_stream(method: str, url: str, *, json: dict[str, Any], timeout: float = 180.0) -> _FakeStreamContext:
                del method, url, json, timeout
                attempts["n"] += 1
                if attempts["n"] == 1:
                    return _FakeStreamContext(
                        status_code=503,
                        json_payload={"error": {"message": "Loading model", "type": "unavailable_error", "code": 503}},
                    )
                return _FakeStreamContext(
                    sse_lines=[
                        'data: {"choices":[{"delta":{"content":"Siap setelah loading!"}}]}',
                        "data: [DONE]",
                    ]
                )

            with patch("app.agent.httpx.stream", side_effect=flaky_loading_stream):
                retry_res = routes[("POST", "/api/sessions/{session_id}/chat")](
                    chat_sess["id"],
                    ChatTurnReq(message="Tes retry loading"),
                )
                r_id = retry_res["run_id"]
                st = {}
                for _ in range(80):
                    st = routes[("GET", "/api/runs/{run_id}")](r_id)
                    if st["status"] in ("completed", "error"):
                        break
                    time.sleep(0.05)
                self.assertEqual(st["status"], "completed")
                self.assertEqual(attempts["n"], 2)
                self.assertIn("Siap setelah loading", st["final_message"]["content"])

            # 4. Verify instant Stop mid-stream & anti-spam single active run guard
            def slow_stream(method: str, url: str, *, json: dict[str, Any], timeout: float = 180.0) -> _FakeStreamContext:
                del method, url, json, timeout
                return _FakeStreamContext(
                    sse_lines=[
                        'data: {"choices":[{"delta":{"content":"Bagian awal "}}]}',
                        'data: {"choices":[{"delta":{"content":"bagian kedua "}}]}',
                        'data: {"choices":[{"delta":{"content":"bagian ketiga"}}]}',
                        "data: [DONE]",
                    ],
                    delay_per_line=0.2,
                )

            with patch("app.agent.httpx.stream", side_effect=slow_stream):
                stop_res = routes[("POST", "/api/sessions/{session_id}/chat")](
                    chat_sess["id"],
                    ChatTurnReq(message="Tes stop"),
                )
                s_id = stop_res["run_id"]
                # Reject parallel spam on same session while active
                with self.assertRaises(HTTPException):
                    routes[("POST", "/api/sessions/{session_id}/chat")](
                        chat_sess["id"],
                        ChatTurnReq(message="Spam kedua"),
                    )
                time.sleep(0.15)
                routes[("POST", "/api/runs/{run_id}/stop")](s_id)
                st = {}
                for _ in range(40):
                    st = routes[("GET", "/api/runs/{run_id}")](s_id)
                    if st["status"] in ("completed", "cancelled", "error"):
                        break
                    time.sleep(0.05)
                self.assertEqual(st["status"], "cancelled")
                self.assertIn("Stopped by user", st["final_message"]["content"])

            cleared = routes[("POST", "/api/cache/clear")](ClearCacheReq(target="uploads_and_logs"))
            self.assertEqual(cleared["sizes_bytes"]["uploads"], 0)

    def test_session_pin_unread_duplicate_archive_and_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "appdata"
            proj_dir = Path(tmp) / "my_project"
            proj_dir.mkdir(parents=True, exist_ok=True)

            app = create_app(data_dir=data_dir)
            routes = _route_map(app)

            c1 = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat", title="Alpha Chat"))
            c2 = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat", title="Beta Chat"))
            p1 = routes[("POST", "/api/sessions")](
                CreateSessionReq(mode="project", project_root=str(proj_dir), title="Proj One")
            )

            # Last created session is tracked in config.json
            cfg = routes[("GET", "/api/config")]()
            self.assertEqual(cfg["last_session_id"], p1["id"])

            # Pin c1, mark unread, rename c2
            patched = routes[("PATCH", "/api/sessions/{session_id}")](
                c1["id"], SessionPatchReq(pinned=True, unread=True)
            )["session"]
            self.assertTrue(patched["pinned"])
            self.assertTrue(patched["unread"])

            renamed = routes[("PATCH", "/api/sessions/{session_id}")](
                c2["id"], SessionPatchReq(title="Beta Renamed")
            )["session"]
            self.assertEqual(renamed["title"], "Beta Renamed")

            # Upload an attachment into c1 then duplicate it
            up = routes[("POST", "/api/sessions/{session_id}/upload")](
                c1["id"], UploadFile(filename="doc.txt", file=io.BytesIO(b"hello world"))
            )
            app.state.ctx.storage.add_message(c1["id"], "user", "First message", attachments=[up])

            dup = routes[("POST", "/api/sessions/{session_id}/duplicate")](c1["id"])["session"]
            self.assertEqual(dup["title"], "Alpha Chat (Copy)")
            dup_detail = routes[("GET", "/api/sessions/{session_id}")](dup["id"])
            self.assertEqual(len(dup_detail["messages"]), 1)
            dup_att_path = Path(dup_detail["messages"][0]["attachments"][0]["stored_path"])
            self.assertTrue(dup_att_path.exists())
            self.assertEqual(dup_att_path.parent.name, dup["id"])

            # Archive Beta Renamed and search in Archive
            routes[("PATCH", "/api/sessions/{session_id}")](c2["id"], SessionPatchReq(archived=True))
            active = routes[("GET", "/api/sessions")](archived=False, q="")
            self.assertFalse(any(s["id"] == c2["id"] for s in active))

            arch = routes[("GET", "/api/sessions")](archived=True, q="Beta")
            self.assertEqual([s["id"] for s in arch], [c2["id"]])

            # Restore Beta Renamed via bulk action
            restored = routes[("POST", "/api/sessions/archive-bulk")](
                ArchiveBulkReq(action="restore", session_ids=[c2["id"]])
            )
            self.assertEqual(restored["count"], 1)
            self.assertTrue(any(s["id"] == c2["id"] for s in routes[("GET", "/api/sessions")](archived=False, q="")))

            # Archive duplicate and permanently erase it via bulk checklist
            routes[("PATCH", "/api/sessions/{session_id}")](dup["id"], SessionPatchReq(archived=True))
            erased = routes[("POST", "/api/sessions/archive-bulk")](
                ArchiveBulkReq(action="erase", session_ids=[dup["id"]])
            )
            self.assertEqual(erased["count"], 1)
            self.assertFalse(dup_att_path.parent.exists())

            # Config patch persists permissions
            updated_cfg = routes[("PATCH", "/api/config")](
                ConfigPatchReq(require_command_approval=False, require_write_approval=True)
            )
            self.assertFalse(updated_cfg["require_command_approval"])
            self.assertTrue(updated_cfg["require_write_approval"])
            reloaded = ConfigManager(AppPaths(data_dir)).get()
            self.assertFalse(reloaded["require_command_approval"])
            self.assertTrue(reloaded["require_write_approval"])

            # Verify undo-to-point removes target + subsequent messages while preserving restored attachment
            u1 = app.state.ctx.storage.add_message(c2["id"], "user", "First turn")
            a1 = app.state.ctx.storage.add_message(c2["id"], "assistant", "First reply")
            up_u2 = routes[("POST", "/api/sessions/{session_id}/upload")](
                c2["id"], UploadFile(filename="prompt_img.png", file=io.BytesIO(b"\x89PNG\r\n\x1a\n"))
            )
            self.assertIn(f"/api/uploads/{c2['id']}/", up_u2["url"])
            u2 = app.state.ctx.storage.add_message(c2["id"], "user", "Second turn", attachments=[up_u2])
            up_a2 = routes[("POST", "/api/sessions/{session_id}/upload")](
                c2["id"], UploadFile(filename="discarded.png", file=io.BytesIO(b"\x89PNG\r\n\x1a\n"))
            )
            _a2 = app.state.ctx.storage.add_message(c2["id"], "assistant", "Second reply", attachments=[up_a2])

            undo_res = routes[("POST", "/api/sessions/{session_id}/undo/{message_id}")](c2["id"], u2["id"])
            self.assertEqual(undo_res["restored"]["content"], "Second turn")
            self.assertEqual([m["id"] for m in undo_res["messages"]], [u1["id"], a1["id"]])
            self.assertTrue(Path(up_u2["stored_path"]).exists())
            self.assertFalse(Path(up_a2["stored_path"]).exists())

    def test_comfyui_detection_workflow_and_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comfy_dir = root / "ComfyUI"
            (comfy_dir / "venv" / "Scripts").mkdir(parents=True, exist_ok=True)
            (comfy_dir / "models" / "checkpoints").mkdir(parents=True, exist_ok=True)
            (comfy_dir / "models" / "loras").mkdir(parents=True, exist_ok=True)
            (comfy_dir / "main.py").write_text("# mock main", encoding="utf-8")
            (comfy_dir / "venv" / "Scripts" / "python.exe").write_bytes(b"MZ")
            (comfy_dir / "models" / "checkpoints" / "cyber.safetensors").write_bytes(b"123")
            (comfy_dir / "models" / "loras" / "detail.safetensors").write_bytes(b"456")

            extra_dir = root / "txt_img"
            extra_dir.mkdir(parents=True, exist_ok=True)
            pony = extra_dir / "pony.safetensors"
            pony.write_bytes(b"789")

            extra_lora_dir = root / "my_loras"
            extra_lora_dir.mkdir(parents=True, exist_ok=True)
            extra_lora = extra_lora_dir / "style_v2.safetensors"
            extra_lora.write_bytes(b"999")

            det = detect_comfyui_installation(
                configured_dir=str(comfy_dir),
                added_models=[{"model_path": str(extra_lora)}],
                registered_checkpoints=[str(pony)],
                registered_loras=[str(extra_lora_dir)],
            )
            self.assertTrue(det["installed"])
            self.assertIn("cyber.safetensors", det["checkpoints"])
            self.assertIn("pony.safetensors", det["checkpoints"])
            self.assertNotIn("style_v2.safetensors", det["checkpoints"])
            self.assertIn("detail.safetensors", det["loras"])
            self.assertIn("style_v2.safetensors", det["loras"])
            self.assertEqual(len(det["extra_checkpoint_dirs"]), 1)
            self.assertEqual(len(det["extra_lora_dirs"]), 1)

            paths = AppPaths(root / "appdata")
            yaml_path = write_extra_model_paths_yaml(
                paths, det["extra_checkpoint_dirs"], det["extra_lora_dirs"]
            )
            self.assertIsNotNone(yaml_path)
            yaml_text = yaml_path.read_text(encoding="utf-8")
            self.assertIn("txt_img", yaml_text)
            self.assertIn("my_loras", yaml_text)

            wf, seed = build_txt2img_workflow(
                checkpoint_name="cyber.safetensors",
                prompt="studio portrait",
                negative_prompt="blurry",
                lora_name="detail.safetensors",
                seed=42,
            )
            self.assertEqual(seed, 42)
            self.assertEqual(wf["4"]["class_type"], "CheckpointLoaderSimple")
            self.assertEqual(wf["10"]["class_type"], "LoraLoader")
            self.assertEqual(wf["3"]["inputs"]["seed"], 42)

            wf_multi, _ = build_txt2img_workflow(
                checkpoint_name="cyber.safetensors",
                prompt="multi lora portrait",
                loras=[
                    {"name": "detail.safetensors", "strength": 0.9},
                    {"name": "style_v2.safetensors", "strength": 0.6},
                ],
                seed=99,
            )
            self.assertEqual(wf_multi["10"]["class_type"], "LoraLoader")
            self.assertEqual(wf_multi["10"]["inputs"]["model"], ["4", 0])
            self.assertEqual(wf_multi["11"]["class_type"], "LoraLoader")
            self.assertEqual(wf_multi["11"]["inputs"]["model"], ["10", 0])
            self.assertEqual(wf_multi["11"]["inputs"]["strength_model"], 0.6)
            self.assertEqual(wf_multi["3"]["inputs"]["model"], ["11", 0])
            self.assertEqual(wf_multi["6"]["inputs"]["clip"], ["11", 1])

            app = create_app(data_dir=root / "appdata2")
            routes = _route_map(app)
            routes[("PATCH", "/api/config")](ConfigPatchReq(comfyui_dir=str(comfy_dir)))

            class _MockResp:
                def __init__(self, status_code: int, payload: Any = None, content: bytes = b"") -> None:
                    self.status_code = status_code
                    self._payload = payload
                    self.content = content
                    self.text = json.dumps(payload) if payload is not None else ""
                    self.headers = {"content-type": "image/png" if content else "application/json"}

                def json(self) -> Any:
                    return self._payload

            def fake_get(url: str, params: dict[str, Any] | None = None, timeout: float = 5.0):
                del params, timeout
                if url.endswith("/system_stats"):
                    return _MockResp(200, {"system": {}})
                if url.endswith("/models/checkpoints"):
                    return _MockResp(200, ["cyber.safetensors", "pony.safetensors"])
                if url.endswith("/models/loras"):
                    return _MockResp(200, ["detail.safetensors"])
                if "/history/" in url:
                    return _MockResp(
                        200,
                        {
                            "pid1": {
                                "status": {"completed": True, "status_str": "success"},
                                "outputs": {"9": {"images": [{"filename": "alt_001.png", "subfolder": "", "type": "output"}]}},
                            }
                        },
                    )
                if url.endswith("/view"):
                    return _MockResp(200, content=b"\x89PNG\r\n\x1a\n")
                return _MockResp(404, {})

            def fake_post(url: str, json: dict[str, Any] | None = None, timeout: float = 15.0):
                del url, json, timeout
                return _MockResp(200, {"prompt_id": "pid1"})

            with patch("app.comfyui.httpx.get", side_effect=fake_get), patch("app.comfyui.httpx.post", side_effect=fake_post):
                st = routes[("GET", "/api/comfyui/status")]()
                self.assertTrue(st["running"])
                self.assertEqual(Path(st["cache_dir"]), (root / "appdata2" / "comfyui").resolve())
                self.assertIn("pony.safetensors", st["checkpoints"])

                wf_resp = routes[("GET", "/api/comfyui/workflow")]()
                self.assertEqual(wf_resp["name"], "Text to Image (KSampler)")
                self.assertIn("4", wf_resp["workflow"])

                gen = routes[("POST", "/api/comfyui/generate")](
                    ComfyGenerateReq(checkpoint_name="cyber.safetensors", prompt="a cat")
                )
                self.assertEqual(gen["prompt_id"], "pid1")

                job = routes[("GET", "/api/comfyui/jobs/{prompt_id}")]("pid1")
                self.assertEqual(job["status"], "completed")
                self.assertEqual(job["images"][0]["filename"], "alt_001.png")

                img_resp = routes[("GET", "/api/comfyui/image")]("alt_001.png")
                self.assertTrue(img_resp.body.startswith(b"\x89PNG"))

                # Verify live ComfyUI probe does NOT pull unregistered sibling files from a single-file parent folder
                sib_file = extra_dir / "unrelated_sibling.safetensors"
                sib_file.write_bytes(b"999")
                routes[("PATCH", "/api/config")](
                    ConfigPatchReq(comfyui_checkpoints=[str(pony)], comfyui_dir=str(comfy_dir))
                )
                with patch(
                    "app.comfyui.httpx.get",
                    side_effect=lambda url, params=None, timeout=5.0: (
                        _MockResp(200, ["cyber.safetensors", "pony.safetensors", "unrelated_sibling.safetensors"])
                        if url.endswith("/models/checkpoints")
                        else fake_get(url, params=params, timeout=timeout)
                    ),
                ):
                    st_filtered = routes[("GET", "/api/comfyui/status")]()
                    self.assertIn("pony.safetensors", st_filtered["checkpoints"])
                    self.assertNotIn("unrelated_sibling.safetensors", st_filtered["checkpoints"])

                # Verify multiple active LoRAs chain into workflow template
                patched_multi = routes[("PATCH", "/api/config")](
                    ConfigPatchReq(
                        comfyui_active_loras=[
                            {"name": "detail.safetensors", "strength": 0.75},
                            {"name": "style_v2.safetensors", "strength": 0.55},
                        ]
                    )
                )
                self.assertEqual(len(patched_multi["comfyui_active_loras"]), 2)
                wf_multi_tpl = routes[("GET", "/api/comfyui/workflow")]()["workflow"]
                self.assertIn("10", wf_multi_tpl)
                self.assertIn("11", wf_multi_tpl)
                self.assertEqual(wf_multi_tpl["3"]["inputs"]["model"], ["11", 0])

                # Register external checkpoint + LoRA folder via API
                res_asset = routes[("POST", "/api/comfyui/assets")](
                    ComfyAssetReq(action="add", kind="lora", path=str(extra_lora_dir))
                )
                self.assertEqual(len(res_asset["config"]["comfyui_loras"]), 1)

                chat_s = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))

                # When Text to Image toggle is OFF, @comfy refuses cleanly
                with self.assertRaises(HTTPException):
                    routes[("POST", "/api/sessions/{session_id}/chat")](
                        chat_s["id"],
                        ChatTurnReq(message="@comfy direct lantern"),
                    )

                # Enable Text to Image with direct prompting (enhance=False, default) & NO LLM active
                routes[("PATCH", "/api/config")](
                    ConfigPatchReq(
                        t2i_enabled=True,
                        comfyui_enhance_prompt=False,
                        comfyui_default_checkpoint="cyber.safetensors",
                        comfyui_default_lora="detail.safetensors",
                    )
                )
                turn_direct = routes[("POST", "/api/sessions/{session_id}/chat")](
                    chat_s["id"],
                    ChatTurnReq(message="@comfy direct glowing lantern"),
                )
                st_direct: dict[str, Any] = {}
                for _ in range(60):
                    st_direct = routes[("GET", "/api/runs/{run_id}")](turn_direct["run_id"])
                    if st_direct["status"] in ("completed", "error"):
                        break
                    time.sleep(0.05)

                self.assertEqual(st_direct["status"], "completed", msg=st_direct.get("error"))
                direct_msg = st_direct["final_message"]
                self.assertIn("direct glowing lantern", direct_msg["content"])
                self.assertIn("detail.safetensors", direct_msg["content"])
                self.assertEqual(len(direct_msg["attachments"]), 1)
                self.assertEqual(direct_msg["attachments"][0]["source"], "generated")

                # Verify optional LLM prompt enhancement when comfyui_enhance_prompt=True
                routes[("PATCH", "/api/config")](
                    ConfigPatchReq(
                        external_base_url="http://127.0.0.1:9999",
                        comfyui_enhance_prompt=True,
                    )
                )

                def fake_enhance_stream(
                    method: str, url: str, *, json: dict[str, Any], timeout: float = 180.0
                ) -> _FakeStreamContext:
                    del method, url, json, timeout
                    return _FakeStreamContext(
                        sse_lines=[
                            'data: {"choices":[{"delta":{"content":"{\\"positive\\": \\"cinematic glowing cyberpunk cat, neon rain, 8k\\", \\"negative\\": \\"blurry, text\\"}"}}]}',
                            "data: [DONE]",
                        ]
                    )

                with patch("app.agent.httpx.stream", side_effect=fake_enhance_stream):
                    turn = routes[("POST", "/api/sessions/{session_id}/chat")](
                        chat_s["id"],
                        ChatTurnReq(message="@comfy kucing neon"),
                    )
                    run_id = turn["run_id"]
                    st_run: dict[str, Any] = {}
                    for _ in range(60):
                        st_run = routes[("GET", "/api/runs/{run_id}")](run_id)
                        if st_run["status"] in ("completed", "error"):
                            break
                        time.sleep(0.05)

                self.assertEqual(st_run["status"], "completed", msg=st_run.get("error"))
                final_msg = st_run["final_message"]
                self.assertIn("cinematic glowing cyberpunk cat", final_msg["content"])
                self.assertEqual(len(final_msg["attachments"]), 1)
                att = final_msg["attachments"][0]
                self.assertEqual(att["kind"], "image")
                self.assertEqual(att["source"], "generated")
                self.assertTrue(Path(att["stored_path"]).exists())

                up_fname = Path(att["stored_path"]).name
                served = routes[("GET", "/api/uploads/{session_id}/{filename}")](chat_s["id"], up_fname)
                self.assertEqual(Path(served.path).resolve(), Path(att["stored_path"]).resolve())

    def test_window_controls_and_splash_assets(self) -> None:
        ui_dir = PROJECT_DIR / "ui"
        seq1 = ui_dir / "seq1_sheet.png"
        seq2 = ui_dir / "seq2_sheet.png"
        self.assertTrue(seq1.exists())
        self.assertTrue(seq2.exists())

        with Image.open(seq1) as im1:
            self.assertEqual(im1.size, (7360, 160))
        with Image.open(seq2) as im2:
            self.assertEqual(im2.size, (3520, 80))

        html = (ui_dir / "index.html").read_text(encoding="utf-8")
        app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("active-mode-badge", html)
        self.assertNotIn("chooser-seq-canvas", html)
        self.assertNotIn("comfy-workflow-json", html)
        self.assertIn("t2i-checkpoints-list", html)
        self.assertIn("t2i-loras-list", html)
        self.assertIn("btn-reset-comfy-dir", html)
        self.assertIn("chat-empty-seq-canvas", app_js)
        self.assertIn("openConfirmDialog", app_js)
        self.assertIn("window-controls", html)
        self.assertIn("win-resize-handles", html)

        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(Path(tmp) / "appdata")
            routes = _route_map(app)
            boot = routes[("GET", "/api/bootstrap")]()
            self.assertEqual(boot["window"]["frameless"], False)
            self.assertEqual(routes[("GET", "/api/window/state")]()["frameless"], False)

            calls: list[str] = []

            class _FakeWindow:
                native = None

                def minimize(self) -> None:
                    calls.append("minimize")

                def destroy(self) -> None:
                    calls.append("destroy")

            app.state.window_controller = DesktopWindowController(
                _FakeWindow(),
                frameless=True,
                min_width=960,
                min_height=640,
            )
            st = routes[("GET", "/api/window/state")]()
            self.assertTrue(st["frameless"])
            self.assertTrue(routes[("POST", "/api/window/minimize")]()["ok"])
            self.assertIn("minimize", calls)
            self.assertFalse(routes[("POST", "/api/window/bounds")](WindowBoundsReq(x=10, y=10, width=1000, height=700))["ok"])
            close_res = routes[("POST", "/api/window/close")]()
            self.assertTrue(close_res["ok"])
            time.sleep(0.05)
            self.assertIn("destroy", calls)

    def test_agent_recovers_from_tool_json_500(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj"
            proj.mkdir()
            app = create_app(root / "appdata")
            routes = _route_map(app)
            routes[("PATCH", "/api/config")](ConfigPatchReq(external_base_url="http://127.0.0.1:9999"))
            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="project", project_root=str(proj)))

            call_idx = {"n": 0}

            def fake_stream(method: str, url: str, *, json: dict[str, Any], timeout: float = 180.0):
                del method, url, timeout
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    self.assertGreaterEqual(json.get("max_tokens", 0), 8000)
                    return _FakeStreamContext(
                        status_code=500,
                        json_payload={
                            "error": {
                                "code": 500,
                                "message": "Failed to parse tool call arguments as JSON: missing closing quote",
                            }
                        },
                    )
                return _FakeStreamContext(
                    sse_lines=[
                        'data: {"choices":[{"delta":{"content":"Split into clean modular files successfully."}}]}',
                        "data: [DONE]",
                    ]
                )

            with patch("app.agent.httpx.stream", side_effect=fake_stream):
                turn = routes[("POST", "/api/sessions/{session_id}/chat")](
                    sess["id"],
                    ChatTurnReq(message="Build landing page"),
                )
                st_run: dict[str, Any] = {}
                for _ in range(60):
                    st_run = routes[("GET", "/api/runs/{run_id}")](turn["run_id"])
                    if st_run["status"] in ("completed", "error"):
                        break
                    time.sleep(0.05)

            self.assertEqual(st_run["status"], "completed", msg=st_run.get("error"))
            self.assertEqual(call_idx["n"], 2)
            self.assertIn("Split into clean modular files", st_run["final_message"]["content"])

    def test_revert_autotitle_audio_and_embeddings(self) -> None:
        ui_dir = PROJECT_DIR / "ui"
        html = (ui_dir / "index.html").read_text(encoding="utf-8")
        css = (ui_dir / "styles.css").read_text(encoding="utf-8")
        agent_py = (PROJECT_DIR / "app" / "agent.py").read_text(encoding="utf-8")

        self.assertIn("plugin-children", html)
        self.assertIn("t2a-plugin-body", html)
        self.assertIn("embed-plugin-body", html)
        self.assertNotIn("4 GB VRAM", html)
        self.assertNotIn("4 GB VRAM", agent_py)
        self.assertIn(".activity-summary-details[open] > summary > svg", css)
        self.assertIn(".is-fluid-loading", css)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "tes"
            proj.mkdir()
            existing_file = proj / "existing.txt"
            existing_file.write_text("original content", encoding="utf-8")

            app = create_app(root / "appdata")
            routes = _route_map(app)
            routes[("PATCH", "/api/config")](
                ConfigPatchReq(
                    external_base_url="http://127.0.0.1:9999",
                    require_write_approval=False,
                    t2a_enabled=True,
                    t2a_backend="http",
                    t2a_url="http://127.0.0.1:8880",
                    embed_enabled=True,
                    embed_url="http://127.0.0.1:8081",
                )
            )
            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="project", project_root=str(proj)))
            self.assertEqual(sess["title"], "Project: tes")

            step_counter = {"n": 0}

            def fake_stream(method: str, url: str, *, json: dict[str, Any], timeout: float = 180.0):
                del method, url, timeout
                step_counter["n"] += 1
                if step_counter["n"] == 1:
                    return _FakeStreamContext(
                        json_payload={
                            "choices": [
                                {
                                    "message": {
                                        "content": "",
                                        "tool_calls": [
                                            {
                                                "id": "c_w1",
                                                "type": "function",
                                                "function": {
                                                    "name": "write_file",
                                                    "arguments": '{"path": "sub/created.txt", "content": "brand new"}',
                                                },
                                            },
                                            {
                                                "id": "c_w2",
                                                "type": "function",
                                                "function": {
                                                    "name": "edit_file",
                                                    "arguments": '{"path": "existing.txt", "old_text": "original content", "new_text": "modified content"}',
                                                },
                                            },
                                        ],
                                    }
                                }
                            ]
                        }
                    )
                return _FakeStreamContext(
                    sse_lines=[
                        'data: {"choices":[{"delta":{"content":"Created sub/created.txt and edited existing.txt."}}]}',
                        "data: [DONE]",
                    ]
                )

            class _FakePostResp:
                def __init__(self, status_code: int, payload: Any = None, content: bytes = b"") -> None:
                    self.status_code = status_code
                    self._payload = payload
                    self.content = content
                    self.text = "ok"
                    self.headers = {"content-type": "audio/wav" if content else "application/json"}

                def json(self) -> Any:
                    return self._payload

            def fake_post(url: str, json: dict[str, Any] | None = None, timeout: float = 15.0):
                del timeout
                if url.endswith("/v1/chat/completions"):
                    return _FakePostResp(200, {"choices": [{"message": {"content": "Landing Text File Update"}}]})
                if url.endswith("/v1/audio/speech"):
                    return _FakePostResp(200, content=b"RIFFdemo_wav_bytes")
                if url.endswith("/v1/embeddings"):
                    inp = (json or {}).get("input") or []
                    vecs = [[1.0, 0.0, 0.0] if "cat" in x.lower() else [0.0, 1.0, 0.0] for x in inp]
                    return _FakePostResp(
                        200,
                        {"data": [{"index": i, "embedding": v} for i, v in enumerate(vecs)]},
                    )
                return _FakePostResp(404, {})

            def fake_get(url: str, timeout: float = 2.0):
                del timeout
                if ":8880" in url or ":8081" in url:
                    return _FakePostResp(200, {"status": "ok"})
                return _FakePostResp(404, {})

            with (
                patch("app.agent.httpx.stream", side_effect=fake_stream),
                patch("app.agent.httpx.post", side_effect=fake_post),
                patch("app.audio.httpx.get", side_effect=fake_get),
                patch("app.audio.httpx.post", side_effect=fake_post),
                patch("app.embeddings.httpx.get", side_effect=fake_get),
                patch("app.embeddings.httpx.post", side_effect=fake_post),
            ):
                turn = routes[("POST", "/api/sessions/{session_id}/chat")](
                    sess["id"],
                    ChatTurnReq(message="Create sub/created.txt and update existing.txt"),
                )
                st_run: dict[str, Any] = {}
                for _ in range(60):
                    st_run = routes[("GET", "/api/runs/{run_id}")](turn["run_id"])
                    if st_run["status"] in ("completed", "error"):
                        break
                    time.sleep(0.05)

                self.assertEqual(st_run["status"], "completed", msg=st_run.get("error"))
                self.assertTrue((proj / "sub" / "created.txt").exists())
                self.assertEqual(existing_file.read_text(encoding="utf-8"), "modified content")

                # Verify AI auto-generated subject title replaced "Project: tes" ONLY after response finished
                sess_after = routes[("GET", "/api/sessions/{session_id}")](sess["id"])["session"]
                self.assertEqual(sess_after["title"], "Landing Text File Update")
                self.assertTrue(sess_after.get("auto_titled"))

                # Verify no premature fallback happened on initiation (test a fresh session canceled mid-turn / fallback last-resort)
                chat_s = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
                self.assertEqual(chat_s["title"], "New Chat")
                self.assertFalse(chat_s.get("auto_titled"))

                # Undo / revert back to turn 1 and confirm a follow-up turn does NOT overwrite the first AI title
                user_msg_id = turn["user_message"]["id"]
                preview = routes[("GET", "/api/sessions/{session_id}/undo-preview/{message_id}")](
                    sess["id"], user_msg_id
                )
                self.assertEqual(len(preview["affected_files"]), 2)
                self.assertTrue((proj / "sub" / "created.txt").exists())

                undo_res = routes[("POST", "/api/sessions/{session_id}/undo/{message_id}")](
                    sess["id"], user_msg_id, UndoSessionReq(revert_files=True)
                )
                self.assertFalse((proj / "sub" / "created.txt").exists())
                self.assertFalse((proj / "sub").exists())
                self.assertEqual(existing_file.read_text(encoding="utf-8"), "original content")
                self.assertEqual(len(undo_res["reverted_files"]), 2)
                sess_reverted = routes[("GET", "/api/sessions/{session_id}")](sess["id"])["session"]
                self.assertEqual(sess_reverted["title"], "Landing Text File Update")
                self.assertTrue(sess_reverted.get("auto_titled"))

                # Follow-up turn must keep the initial title even if AI completion runs again
                step_counter["n"] = 1
                follow_turn = routes[("POST", "/api/sessions/{session_id}/chat")](
                    sess["id"],
                    ChatTurnReq(message="New prompt after revert"),
                )
                for _ in range(60):
                    f_run = routes[("GET", "/api/runs/{run_id}")](follow_turn["run_id"])
                    if f_run["status"] in ("completed", "error"):
                        break
                    time.sleep(0.05)
                sess_after_follow = routes[("GET", "/api/sessions/{session_id}")](sess["id"])["session"]
                self.assertEqual(sess_after_follow["title"], "Landing Text File Update")

                # Verify revert_files=False keeps file modifications on disk when undoing prompt only
                step_counter["n"] = 0
                turn_keep = routes[("POST", "/api/sessions/{session_id}/chat")](
                    sess["id"],
                    ChatTurnReq(message="Create sub/created.txt and update existing.txt"),
                )
                for _ in range(60):
                    st_keep = routes[("GET", "/api/runs/{run_id}")](turn_keep["run_id"])
                    if st_keep["status"] in ("completed", "error"):
                        break
                    time.sleep(0.05)
                self.assertEqual(st_keep["status"], "completed")
                undo_keep = routes[("POST", "/api/sessions/{session_id}/undo/{message_id}")](
                    sess["id"], turn_keep["user_message"]["id"], UndoSessionReq(revert_files=False)
                )
                self.assertEqual(undo_keep["reverted_files"], [])
                self.assertTrue((proj / "sub" / "created.txt").exists())
                self.assertEqual(existing_file.read_text(encoding="utf-8"), "modified content")

                # Test @audio shortcut creates inline playable audio attachment
                t_audio = routes[("POST", "/api/sessions/{session_id}/chat")](
                    sess["id"],
                    ChatTurnReq(message="@audio hello from alternatives"),
                )
                for _ in range(60):
                    st_a = routes[("GET", "/api/runs/{run_id}")](t_audio["run_id"])
                    if st_a["status"] in ("completed", "error"):
                        break
                    time.sleep(0.05)
                self.assertEqual(st_a["status"], "completed", msg=st_a.get("error"))
                self.assertEqual(st_a["final_message"]["attachments"][0]["kind"], "audio")

                # Test /api/audio/generate & /api/embeddings/embed routes directly
                a_resp = routes[("POST", "/api/audio/generate")](AudioGenerateReq(text="hi there"))
                self.assertTrue(a_resp.body.startswith(b"RIFF"))
                e_resp = routes[("POST", "/api/embeddings/embed")](EmbedTextReq(texts=["cat", "dog"]))
                self.assertEqual(e_resp["dimensions"], 3)
                self.assertEqual(e_resp["similarity"], 0.0)

    def test_session_isolation_chatterbox_bundles_and_colab_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj_a"
            proj.mkdir()
            cb_dir = root / "txt_aud" / "id"
            cb_dir.mkdir(parents=True)
            (cb_dir / "s3gen.safetensors").write_bytes(b"s3")
            (cb_dir / "t3_cfg.safetensors").write_bytes(b"t3")
            (cb_dir / "ve.safetensors").write_bytes(b"ve")
            (cb_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            app = create_app(root / "appdata")
            routes = _route_map(app)

            # Verify remote Colab /v1 URL normalization
            routes[("PATCH", "/api/config")](
                ConfigPatchReq(external_base_url="https://demo-colab.trycloudflare.com/v1/")
            )
            self.assertEqual(app.state.ctx.engine.get_base_url(), "https://demo-colab.trycloudflare.com")

            # Verify ComfyUI-style Chatterbox bundle detection without copying weights
            a_out = routes[("POST", "/api/audio/assets")](AudioAssetReq(action="add", path=str(cb_dir)))
            bundles = a_out["audio"]["voice_bundles"]
            self.assertEqual(len(bundles), 1)
            self.assertEqual(bundles[0]["kind"], "chatterbox")
            self.assertEqual(Path(bundles[0]["path"]), cb_dir.resolve())

            # Create Project A & start slow run, then verify Chat B remains completely isolated
            s_a = routes[("POST", "/api/sessions")](CreateSessionReq(mode="project", project_root=str(proj)))
            s_b = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))

            def slow_stream(method: str, url: str, *, json: dict[str, Any], timeout: float = 180.0, **kwargs):
                del method, url, json, timeout, kwargs
                return _FakeStreamContext(
                    sse_lines=[
                        'data: {"choices":[{"delta":{"content":"Working..."}}]}',
                        "data: [DONE]",
                    ],
                    delay_per_line=0.25,
                )

            with patch("app.agent.httpx.stream", side_effect=slow_stream):
                turn_a = routes[("POST", "/api/sessions/{session_id}/chat")](
                    s_a["id"],
                    ChatTurnReq(message="Long task in project A"),
                )
                self.assertIsNotNone(turn_a["run_id"])
                sess_list = routes[("GET", "/api/sessions")]()
                by_id = {x["id"]: x for x in sess_list}
                self.assertTrue(by_id[s_a["id"]]["is_running"])
                self.assertFalse(by_id[s_b["id"]]["is_running"])

                get_a = routes[("GET", "/api/sessions/{session_id}")](s_a["id"])
                get_b = routes[("GET", "/api/sessions/{session_id}")](s_b["id"])
                self.assertIsNotNone(get_a["active_run"])
                self.assertEqual(get_a["active_run"]["session_id"], s_a["id"])
                self.assertIsNone(get_b["active_run"])

                routes[("POST", "/api/runs/{run_id}/stop")](turn_a["run_id"])
                for _ in range(40):
                    st_a = routes[("GET", "/api/runs/{run_id}")](turn_a["run_id"])
                    if st_a["status"] in ("completed", "cancelled", "error"):
                        break
                    time.sleep(0.05)

    def test_stt_manual_embeddings_audio_waveform_and_memory_handoff(self) -> None:
        import io as _io
        import wave as _wave

        def _make_wav_bytes(seconds: float, rate: int = 8000) -> bytes:
            buf = _io.BytesIO()
            with _wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(rate)
                nframes = int(seconds * rate)
                # Repeating 16-bit non-zero frame pattern cleanly in bytes
                wf.writeframes((b"\x00\x20\x00\xe0") * max(1, nframes // 2))
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            undetected_dir = root / "models_dir"
            undetected_dir.mkdir()
            (undetected_dir / "embed-nomic-text-v1.5.gguf").write_bytes(b"GGUF\x03\x00\x00\x00")

            manual_emb1 = root / "manual_e1.gguf"
            manual_emb2 = root / "manual_e2.gguf"
            manual_emb1.write_bytes(b"GGUF\x03\x00\x00\x00")
            manual_emb2.write_bytes(b"GGUF\x03\x00\x00\x00")

            stt_dir = root / "aud_txt"
            stt_dir.mkdir()
            (stt_dir / "model.bin").write_bytes(b"ct2")
            (stt_dir / "config.json").write_text("{}", encoding="utf-8")

            app = create_app(root / "appdata")
            routes = _route_map(app)
            routes[("PATCH", "/api/config")](ConfigPatchReq(model_dirs=[str(undetected_dir)], embed_enabled=True))

            # Embeddings should ignore undetected folder files and stay manual-only
            e_st0 = routes[("GET", "/api/embeddings/status")]()
            self.assertEqual(e_st0["models"], [])
            self.assertNotIn("candidates", e_st0)

            # Adding 1 manual embedding model auto-selects it cleanly
            e_add1 = routes[("POST", "/api/embeddings/assets")](EmbedAssetReq(action="add", path=str(manual_emb1)))
            self.assertEqual(len(e_add1["embeddings"]["models"]), 1)
            self.assertEqual(Path(e_add1["config"]["embed_model_path"]), manual_emb1.resolve())
            e_add2 = routes[("POST", "/api/embeddings/assets")](EmbedAssetReq(action="add", path=str(manual_emb2)))
            self.assertEqual(len(e_add2["embeddings"]["models"]), 2)

            # Verify Audio to Text requirements checklist & faster-whisper folder detection
            routes[("PATCH", "/api/config")](ConfigPatchReq(stt_enabled=True))
            stt_add = routes[("POST", "/api/stt/assets")](SttAssetReq(action="add", path=str(stt_dir)))
            self.assertTrue(stt_add["stt"]["requirements"]["model"]["ok"])
            self.assertFalse(stt_add["stt"]["requirements"]["runtime"]["ok"])

            # Verify short WAV gets lightweight waveform peaks, long WAV stays file-mode
            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
            short_up = routes[("POST", "/api/sessions/{session_id}/upload")](
                sess["id"],
                UploadFile(filename="short.wav", file=_io.BytesIO(_make_wav_bytes(2.0))),
            )
            long_up = routes[("POST", "/api/sessions/{session_id}/upload")](
                sess["id"],
                UploadFile(filename="long.wav", file=_io.BytesIO(_make_wav_bytes(75.0))),
            )
            self.assertEqual(short_up["kind"], "audio")
            self.assertEqual(short_up["display_mode"], "waveform")
            self.assertEqual(len(short_up["waveform_peaks"]), 44)
            self.assertEqual(long_up["kind"], "audio")
            self.assertEqual(long_up["display_mode"], "file")
            self.assertEqual(long_up["waveform_peaks"], [])

            # Verify remote Colab /v1/audio/transcriptions via @stt chat turn
            routes[("PATCH", "/api/config")](ConfigPatchReq(stt_backend="http", stt_url="https://colab-stt.trycloudflare.com/v1/"))

            def fake_stt_get(url: str, **kwargs):
                del kwargs
                return _FakeHttpResponse({"status": "ok"}, 200)

            def fake_stt_post(url: str, **kwargs):
                del url, kwargs
                return _FakeHttpResponse({"text": "Halo dari whisper colab", "language": "id"}, 200)

            with patch("app.stt.httpx.get", side_effect=fake_stt_get), patch("app.stt.httpx.post", side_effect=fake_stt_post):
                turn = routes[("POST", "/api/sessions/{session_id}/chat")](
                    sess["id"],
                    ChatTurnReq(message="@stt", attachments=[short_up]),
                )
                for _ in range(50):
                    r_st = routes[("GET", "/api/runs/{run_id}")](turn["run_id"])
                    if r_st["status"] in ("completed", "error"):
                        break
                    time.sleep(0.05)
                self.assertEqual(r_st["status"], "completed", msg=r_st.get("error"))
                self.assertIn("Halo dari whisper colab", r_st["final_message"]["content"])

            # Verify Memory Handoff modes (unload_llm vs keep_llm, and optional reload)
            eng = app.state.ctx.engine
            agent = app.state.ctx.agent
            fake_spec = {"model_path": "fake.gguf", "mmproj_path": None, "context_size": 4096, "gpu_layers": 10, "kv_quant": "q8_0"}
            with (
                patch.object(eng, "status", return_value={"mode": "managed", "running": True, "binary_path": ""}),
                patch.object(eng, "capture_active_spec", return_value=fake_spec),
                patch.object(eng, "stop") as m_stop,
                patch.object(eng, "restore_spec") as m_restore,
            ):
                from app.agent import RunState

                routes[("PATCH", "/api/config")](ConfigPatchReq(plugin_memory_mode="keep_llm", plugin_reload_llm_after=False))
                self.assertIsNone(agent._prepare_plugin_memory(RunState("r1", sess["id"]), is_heavy_local=True))
                m_stop.assert_not_called()

                routes[("PATCH", "/api/config")](ConfigPatchReq(plugin_memory_mode="unload_llm", plugin_reload_llm_after=False))
                sp1 = agent._prepare_plugin_memory(RunState("r2", sess["id"]), is_heavy_local=True)
                self.assertEqual(sp1, fake_spec)
                m_stop.assert_called_once()
                agent._finish_plugin_memory(RunState("r2", sess["id"]), sp1)
                m_restore.assert_not_called()

                routes[("PATCH", "/api/config")](ConfigPatchReq(plugin_reload_llm_after=True))
                agent._finish_plugin_memory(RunState("r3", sess["id"]), sp1)
                m_restore.assert_called_once_with(fake_spec)

            # UI presence sanity checks
            ui_dir = PROJECT_DIR / "ui"
            html = (ui_dir / "index.html").read_text(encoding="utf-8")
            app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
            css = (ui_dir / "styles.css").read_text(encoding="utf-8")
            self.assertIn("cfg-plugin-memory-mode", html)
            self.assertIn("stt-models-list", html)
            self.assertIn("comfy-requirements-list", html)
            self.assertIn("t2a-ref-audios-list", html)
            self.assertNotIn("cfg-embed-candidate-select", html)
            self.assertNotIn("Built-in Workflow Pipeline", html)
            self.assertIn("marquee-clip", app_js)
            self.assertIn("renderSingleChoiceModelList", app_js)
            self.assertIn("altMarqueePan", css)

            # Verify ComfyUI LiteGraph workflow writer & Reference Audio toggle list
            comfy_mock = root / "ComfyUI"
            comfy_mock.mkdir()
            (comfy_mock / "main.py").write_text("# mock", encoding="utf-8")
            from app.comfyui import write_ui_txt2img_workflow

            wf_ui = write_ui_txt2img_workflow(
                comfy_mock,
                checkpoint_name="ponyDiffusionV6XL.safetensors",
                loras=[{"name": "style.safetensors", "strength": 0.75}],
            )
            self.assertIsNotNone(wf_ui)
            self.assertTrue(wf_ui.exists())
            wf_obj = json.loads(wf_ui.read_text(encoding="utf-8"))
            self.assertIn("LoraLoader", [n["type"] for n in wf_obj["nodes"]])

            ref1 = root / "voice1.wav"
            ref2 = root / "voice2.wav"
            ref1.write_bytes(_make_wav_bytes(1.0))
            ref2.write_bytes(_make_wav_bytes(1.5))
            r_add1 = routes[("POST", "/api/audio/assets")](AudioAssetReq(action="add", kind="ref_audio", path=str(ref1)))
            self.assertEqual(len(r_add1["audio"]["ref_audios"]), 1)
            self.assertEqual(Path(r_add1["audio"]["selected_ref_audio"]), ref1.resolve())
            r_add2 = routes[("POST", "/api/audio/assets")](AudioAssetReq(action="add", kind="ref_audio", path=str(ref2)))
            self.assertEqual(len(r_add2["audio"]["ref_audios"]), 2)

    def test_model_presets_sampling_flash_attn_and_runtime_setup(self) -> None:
        import struct
        from app.agent import AgentManager, RunState
        from app.engine import LlamaEngineManager
        from app.models import normalize_model_preset
        from app.runtime_setup import find_base_python
        from app.storage import StorageManager

        def _write_min_gguf(path: Path) -> None:
            # GGUF v3 header with 0 tensors and 1 string metadata KV: general.architecture = "llama"
            key = b"general.architecture"
            val = b"llama"
            buf = bytearray()
            buf.extend(b"GGUF")
            buf.extend(struct.pack("<I", 3))
            buf.extend(struct.pack("<Q", 0))  # tensor_count
            buf.extend(struct.pack("<Q", 1))  # metadata_kv_count
            buf.extend(struct.pack("<Q", len(key)))
            buf.extend(key)
            buf.extend(struct.pack("<I", 8))  # GGUF_TYPE_STRING
            buf.extend(struct.pack("<Q", len(val)))
            buf.extend(val)
            path.write_bytes(bytes(buf))

        # 1. Preset normalization clamps & preserves engine + sampling keys
        p1 = normalize_model_preset(
            {
                "id": "p_code",
                "name": "Coding",
                "n_gpu_layers": 22,
                "ctx_size": 16384,
                "kv_cache_type": "q8_0",
                "flash_attn": True,
                "temperature": 0.3,
                "min_p": 0.05,
                "repeat_penalty": 1.05,
                "max_tokens": 2048,
                "reasoning_effort": "off",
            }
        )
        p2 = normalize_model_preset(
            {
                "id": "p_chat",
                "name": "Casual",
                "n_gpu_layers": 22,
                "ctx_size": 16384,
                "kv_cache_type": "q8_0",
                "flash_attn": True,
                "temperature": 0.9,
                "min_p": 0.08,
                "repeat_penalty": 1.08,
                "max_tokens": 512,
                "reasoning_effort": "high",
            }
        )
        self.assertEqual(p1["n_gpu_layers"], 22)
        self.assertEqual(p1["reasoning_effort"], "off")
        self.assertEqual(p2["temperature"], 0.9)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf_path = root / "test-model-Q4_K_M.gguf"
            _write_min_gguf(gguf_path)

            fake_bin = root / "llama-server.exe"
            fake_bin.write_bytes(b"MZ")

            app = create_app(root / "appdata")
            routes = _route_map(app)

            added = routes[("POST", "/api/models/add")](AddModelReq(model_path=str(gguf_path)))
            model_id = added["models"][0]["id"]
            self.assertEqual(added["models"][0]["presets"], [])

            # Save two presets via PATCH /api/models/{id}
            patched = routes[("PATCH", "/api/models/{model_id}")](
                model_id,
                UpdateModelReq(presets=[p1, p2], active_preset_id="p_code"),
            )
            m_entry = patched["models"][0]
            self.assertEqual(len(m_entry["presets"]), 2)
            self.assertEqual(m_entry["active_preset_id"], "p_code")

            # Config supports default_flash_attn toggle
            cfg_upd = routes[("PATCH", "/api/config")](ConfigPatchReq(default_flash_attn=False))
            self.assertFalse(cfg_upd["default_flash_attn"])

            # Engine passes -fa on|off, -ctk/-ctv, and reuses process on sampling-only preset switch
            eng_paths = AppPaths(root / "eng_appdata")
            cfg_mgr = ConfigManager(eng_paths)
            cfg_mgr.update({"llama_server_path": str(fake_bin)})
            mgr = LlamaEngineManager(eng_paths, cfg_mgr)
            launched_cmds: list[list[str]] = []

            class _FakePopen:
                def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
                    launched_cmds.append(list(cmd))
                    self.pid = 4242

                def poll(self) -> None:
                    return None

                def terminate(self) -> None:
                    pass

                def wait(self, timeout: int = 4) -> None:
                    pass

                def kill(self) -> None:
                    pass

            class _FakeHealthResp:
                status_code = 200

            with (
                patch("app.engine.subprocess.run") as mock_help,
                patch("app.engine.subprocess.Popen", side_effect=lambda cmd, **kw: _FakePopen(cmd, **kw)),
                patch("app.engine.httpx.get", return_value=_FakeHealthResp()),
            ):
                mock_help.return_value = type("Proc", (), {"stdout": "-fa, --flash-attn [on|off|auto]", "stderr": ""})()
                try:
                    st1 = mgr.start_model(
                        model_path=str(gguf_path),
                        context_size=16384,
                        gpu_layers=22,
                        kv_quant="q8_0",
                        flash_attn=True,
                        active_preset_id="p_code",
                        active_preset_name="Coding",
                        sampling=p1,
                    )
                    self.assertTrue(st1["running"])
                    self.assertTrue(st1["ready"])
                    self.assertFalse(st1["loading"])
                    self.assertEqual(st1["active_preset_name"], "Coding")
                    self.assertEqual(len(launched_cmds), 1)
                    self.assertIn("-fa", launched_cmds[0])
                    fa_idx = launched_cmds[0].index("-fa")
                    self.assertEqual(launched_cmds[0][fa_idx + 1], "on")

                    # Switching to p2 (same engine/memory settings, different sampling) reuses live server
                    st2 = mgr.start_model(
                        model_path=str(gguf_path),
                        context_size=16384,
                        gpu_layers=22,
                        kv_quant="q8_0",
                        flash_attn=True,
                        active_preset_id="p_chat",
                        active_preset_name="Casual",
                        sampling=p2,
                    )
                    self.assertEqual(len(launched_cmds), 1)
                    self.assertTrue(st2["ready"])
                    self.assertFalse(st2["loading"])
                    self.assertEqual(st2["active_preset_id"], "p_chat")
                    self.assertEqual(st2["active_sampling"]["temperature"], 0.9)

                    # AgentManager injects preset sampling & reasoning_effort into payload
                    storage = StorageManager(eng_paths)
                    agent = AgentManager(storage, mgr, cfg_mgr)
                    sess = storage.create_session(mode="chat")
                    storage.add_message(sess["id"], "user", "hi", [])
                    seen_payloads: list[dict[str, Any]] = []

                    def _capture_stream(method: str, url: str, *, json: dict[str, Any], timeout: float = 180.0):
                        del method, url, timeout
                        seen_payloads.append(json)
                        return _FakeStreamContext(
                            sse_lines=[
                                'data: {"choices":[{"delta":{"content":"Halo"}}]}',
                                "data: [DONE]",
                            ]
                        )

                    mgr.update_active_preset_runtime(preset_id="p_code", preset_name="Coding", sampling=p1)
                    with patch("app.agent.httpx.stream", side_effect=_capture_stream):
                        run = RunState(run_id="r_test", session_id=sess["id"], user_prompt="hi")
                        agent._execute_turn(run, sess, "http://127.0.0.1:8090")

                    self.assertEqual(len(seen_payloads), 1)
                    self.assertEqual(seen_payloads[0]["temperature"], 0.3)
                    self.assertEqual(seen_payloads[0]["min_p"], 0.05)
                    self.assertEqual(seen_payloads[0]["repeat_penalty"], 1.05)
                    self.assertEqual(seen_payloads[0]["max_tokens"], 2048)
                    self.assertEqual(seen_payloads[0]["chat_template_kwargs"], {"enable_thinking": False})
                finally:
                    mgr.stop()

            # Verify generic Audio/STT labels & runtime installer snapshot (no hardcoded Chatterbox label in UI)
            self.assertIsNotNone(find_base_python())
            t2a_st = routes[("GET", "/api/audio/status")]()
            stt_st = routes[("GET", "/api/stt/status")]()
            self.assertIn("setup_runtime", t2a_st)
            self.assertIn("setup_runtime", stt_st)
            self.assertIn("local_python_runtime", t2a_st["requirements"])
            for req_info in t2a_st["requirements"].values():
                self.assertNotIn("chatterbox", req_info["label"].lower())

            ui_dir = PROJECT_DIR / "ui"
            html = (ui_dir / "index.html").read_text(encoding="utf-8")
            app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
            self.assertNotIn("chatterbox", html.lower())
            self.assertNotIn("chatterbox", app_js.lower())
            self.assertIn('data-tab="models"', html)
            self.assertIn("model-preset-section", html)
            self.assertIn("btn-t2a-setup-venv", html)
            self.assertIn("btn-stt-setup-venv", html)
            self.assertIn("popover-flyout-menu", app_js)
            self.assertIn("openPresetFlyoutForModel", app_js)

    def test_undo_confirmation_copy_safetensors_separation_and_plugin_lock(self) -> None:
        import struct
        from app.models import analyze_safetensors_file

        def _write_safetensors_with_header(path: Path, header_obj: dict[str, Any]) -> None:
            raw_json = json.dumps(header_obj).encode("utf-8")
            path.write_bytes(struct.pack("<Q", len(raw_json)) + raw_json + b"\x00\x00")

        def _write_min_gguf(path: Path) -> None:
            key = b"general.architecture"
            val = b"llama"
            buf = bytearray(b"GGUF")
            buf.extend(struct.pack("<I", 3))
            buf.extend(struct.pack("<Q", 0))
            buf.extend(struct.pack("<Q", 1))
            buf.extend(struct.pack("<Q", len(key)))
            buf.extend(key)
            buf.extend(struct.pack("<I", 8))
            buf.extend(struct.pack("<Q", len(val)))
            buf.extend(val)
            path.write_bytes(bytes(buf))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mixed_dir = root / "mixed_weights"
            mixed_dir.mkdir()
            llm_gguf = mixed_dir / "qwen-test-Q4_K_M.gguf"
            _write_min_gguf(llm_gguf)

            lora_sf = mixed_dir / "style_lora.safetensors"
            _write_safetensors_with_header(
                lora_sf,
                {
                    "__metadata__": {"ss_network_module": "networks.lora"},
                    "lora_unet_down_blocks_0.lora_down.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 32]},
                },
            )
            ckpt_sf = mixed_dir / "base_ckpt.safetensors"
            _write_safetensors_with_header(
                ckpt_sf,
                {
                    "model.diffusion_model.input_blocks.0.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 32]},
                    "first_stage_model.encoder.conv_in.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 32]},
                },
            )

            self.assertEqual(analyze_safetensors_file(lora_sf)["role"], "lora")
            self.assertEqual(analyze_safetensors_file(ckpt_sf)["role"], "checkpoint")

            app = create_app(root / "appdata")
            routes = _route_map(app)

            # Import folder MUST import ONLY runnable .gguf, NEVER auto-add .safetensors LoRA/checkpoint
            imp = routes[("POST", "/api/models/import-folder")](ImportFolderReq(folder_path=str(mixed_dir)))
            self.assertEqual(imp["added_count"], 1)
            self.assertEqual(len(imp["models"]), 1)
            self.assertEqual(imp["models"][0]["name"], "qwen-test-Q4_K_M.gguf")
            self.assertEqual(imp["analysis"]["skipped_loras"], 1)
            self.assertEqual(imp["analysis"]["skipped_checkpoints"], 1)

            # Single-file add in Models rejects detected LoRA .safetensors
            with self.assertRaises(HTTPException):
                routes[("POST", "/api/models/add")](AddModelReq(model_path=str(lora_sf)))

            # Text to Image assets enforce role check & keep LoRA inactive until toggled by user
            with self.assertRaises(HTTPException):
                routes[("POST", "/api/comfyui/assets")](
                    ComfyAssetReq(action="add", kind="checkpoint", path=str(lora_sf))
                )
            with self.assertRaises(HTTPException):
                routes[("POST", "/api/comfyui/assets")](
                    ComfyAssetReq(action="add", kind="lora", path=str(ckpt_sf))
                )
            lora_res = routes[("POST", "/api/comfyui/assets")](
                ComfyAssetReq(action="add", kind="lora", path=str(lora_sf))
            )
            self.assertIn("style_lora.safetensors", lora_res["comfyui"]["loras"])
            self.assertEqual(lora_res["config"]["comfyui_active_loras"], [])

            dir_ckpt_res = routes[("POST", "/api/comfyui/assets")](
                ComfyAssetReq(action="add", kind="checkpoint", path=str(mixed_dir))
            )
            self.assertEqual(dir_ckpt_res["analysis"]["matched"], 1)
            self.assertEqual(dir_ckpt_res["analysis"]["skipped_opposite"], 1)
            self.assertIn("base_ckpt.safetensors", dir_ckpt_res["comfyui"]["checkpoints"])
            self.assertNotIn("style_lora.safetensors", dir_ckpt_res["comfyui"]["checkpoints"])

            # Running/busy plugins cannot be turned off via PATCH /api/config
            routes[("PATCH", "/api/config")](
                ConfigPatchReq(t2i_enabled=True, embed_enabled=True, t2a_enabled=True, stt_enabled=True)
            )
            ctx = app.state.ctx
            with patch.object(
                ctx.comfyui,
                "status",
                return_value={"running": True, "starting": False, "managed": True},
            ):
                with self.assertRaises(HTTPException):
                    routes[("PATCH", "/api/config")](ConfigPatchReq(t2i_enabled=False))

            with patch.object(
                ctx.embeddings,
                "status",
                return_value={"running": True, "mode": "managed"},
            ):
                with self.assertRaises(HTTPException):
                    routes[("PATCH", "/api/config")](ConfigPatchReq(embed_enabled=False))

            with patch.object(ctx.audio, "status", return_value={"busy": True, "setup_runtime": {"state": "idle"}}):
                with self.assertRaises(HTTPException):
                    routes[("PATCH", "/api/config")](ConfigPatchReq(t2a_enabled=False))

            with patch.object(ctx.stt, "status", return_value={"busy": True, "setup_runtime": {"state": "idle"}}):
                with self.assertRaises(HTTPException):
                    routes[("PATCH", "/api/config")](ConfigPatchReq(stt_enabled=False))

            # UI checks: header buttons removed, undo modal present, user turn has copy button
            ui_dir = PROJECT_DIR / "ui"
            html = (ui_dir / "index.html").read_text(encoding="utf-8")
            app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
            self.assertNotIn("btn-new-session", html)
            self.assertNotIn("btn-stop-engine", html)
            self.assertNotIn("btn-new-session", app_js)
            self.assertNotIn("btn-stop-engine", app_js)
            self.assertIn("undo-confirm-dialog", html)
            self.assertIn("btn-undo-keep", html)
            self.assertIn("btn-undo-revert", html)
            self.assertIn("isPluginBusy", app_js)
            user_turn_slice = app_js.split('if (m.role === "user")')[1].split("if (m.role ===")[0] if 'if (m.role === "user")' in app_js else app_js
            self.assertIn("icon-copy-btn", user_turn_slice.split("assistant-turn")[0])

    def test_fast_startup_cache_boot_loader_and_help_guide(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = create_app(root / "appdata")
            routes = _route_map(app)
            ctx = app.state.ctx

            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat", title="Cached Session"))
            ctx.storage.add_message(sess["id"], "user", "Halo cache", [])
            ctx.config.update({"last_session_id": sess["id"]})

            # Cold bootstrap builds startup_cache.json and embeds resumed_session directly
            b1 = routes[("GET", "/api/bootstrap")](fast=True)
            self.assertFalse(b1["fast_cached"])
            self.assertTrue(ctx.paths.startup_cache_path.exists())
            self.assertIsNotNone(b1["resumed_session"])
            self.assertEqual(b1["resumed_session"]["session"]["id"], sess["id"])
            self.assertEqual(b1["resumed_session"]["messages"][0]["content"], "Halo cache")

            # Warm fast bootstrap returns cached hardware/models/cache without heavy detect_hardware call
            with patch("app.server.detect_hardware", side_effect=AssertionError("Should use startup_cache.json")):
                b2 = routes[("GET", "/api/bootstrap")](fast=True)
                self.assertTrue(b2["fast_cached"])
                self.assertEqual(b2["resumed_session"]["session"]["id"], sess["id"])

            # Deferred refresh updates startup cache, and cache/clear invalidates startup_cache.json
            def_res = routes[("GET", "/api/bootstrap/deferred")]()
            self.assertIn("hardware", def_res)
            self.assertTrue(ctx.paths.startup_cache_path.exists())
            routes[("POST", "/api/cache/clear")](ClearCacheReq(target="uploads_and_logs"))
            self.assertFalse(ctx.paths.startup_cache_path.exists())

            # Guide page & every contextual ? anchor exists in guide.html
            guide_resp = routes[("GET", "/guide")]()
            ui_dir = PROJECT_DIR / "ui"
            self.assertEqual(Path(guide_resp.path).resolve(), (ui_dir / "guide.html").resolve())
            guide_html = (ui_dir / "guide.html").read_text(encoding="utf-8")
            self.assertNotIn("\u2014", guide_html)

            index_html = (ui_dir / "index.html").read_text(encoding="utf-8")
            app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
            self.assertIn('id="workspace-boot-loader"', index_html)
            self.assertIn('id="mode-chooser" class="mode-chooser hidden"', index_html)
            self.assertIn("hydrateFromBootSnapshot", app_js)

            for sec in (
                "workspace-modes",
                "models-mmproj",
                "presets",
                "plugin-t2i",
                "plugin-audio-stt",
                "plugin-embeddings-handoff",
                "settings-engine-cache",
            ):
                self.assertIn(f'data-guide="{sec}"', index_html)
                self.assertIn(f'id="{sec}"', guide_html)

    def test_comfy_chat_mode_rules_branch_short_log_and_ui_icons(self) -> None:
        from app.agent import PLUGIN_T2I_TOOL
        from app.comfyui import ComfyUIManager

        # Verify shortened inline ComfyUI startup log helper
        short_log = ComfyUIManager._shorten_comfy_log_line(
            "[2026-12-28 09:10:12] INFO C:\\Users\\DemoUser\\AppData\\Local\\Alternatives\\comfyui\\alembic\\env.py: Running upgrade to head database"
        )
        self.assertNotIn("C:\\Users", short_log)
        self.assertLessEqual(len(short_log), 48)
        self.assertIn("env.py", short_log)

        # Verify PLUGIN_T2I_TOOL schema exposes ComfyUI sampler/scheduler/steps/LoRA rule overrides
        props = PLUGIN_T2I_TOOL["function"]["parameters"]["properties"]
        for key in ("steps", "cfg", "sampler_name", "scheduler", "lora_strength", "loras", "checkpoint_name"):
            self.assertIn(key, props)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = create_app(root / "appdata")
            routes = _route_map(app)
            ctx = app.state.ctx

            routes[("PATCH", "/api/config")](
                ConfigPatchReq(
                    external_base_url="http://127.0.0.1:9999",
                    t2i_enabled=True,
                    comfyui_default_checkpoint="pony.safetensors",
                    comfyui_active_loras=[{"name": "style.safetensors", "strength": 0.85}],
                    comfyui_default_sampler="euler",
                    comfyui_default_scheduler="normal",
                    comfyui_ai_rules="Always render crisp anime lighting with 28 steps.",
                )
            )

            chat_sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat", title="Chat Draw"))
            # Add two turns so we can also test branching at msg #2
            m_u1 = ctx.storage.add_message(chat_sess["id"], "user", "Halo", [])
            m_a1 = ctx.storage.add_message(chat_sess["id"], "assistant", "Hai ada yang bisa dibantu?", [])
            m_u2 = ctx.storage.add_message(chat_sess["id"], "user", "Lanjut topik 2", [])
            ctx.storage.add_message(chat_sess["id"], "assistant", "Ini jawaban kedua", [])

            # Branch at a1 -> new session has ONLY [u1, a1] and original keeps all 4
            branched_resp = routes[("POST", "/api/sessions/{session_id}/branch/{message_id}")](
                chat_sess["id"], m_a1["id"]
            )
            branched = branched_resp["session"]
            self.assertIn("(Branch)", branched["title"])
            branched_msgs = ctx.storage.list_messages(branched["id"])
            self.assertEqual([m["content"] for m in branched_msgs], ["Halo", "Hai ada yang bisa dibantu?"])
            self.assertNotEqual(branched_msgs[0]["id"], m_u1["id"])
            self.assertEqual(len(ctx.storage.list_messages(chat_sess["id"])), 4)

            # Verify Chat Mode system prompt encourages plugin tool usage & includes AI image rules
            with patch.object(
                ctx.comfyui,
                "status",
                return_value={
                    "running": True,
                    "url": "http://127.0.0.1:8188",
                    "checkpoints": ["pony.safetensors"],
                    "loras": ["style.safetensors"],
                },
            ):
                built_msgs = ctx.agent._build_llm_messages(branched)
                sys_content = built_msgs[0]["content"]
                self.assertIn("MUST be invoked", sys_content)
                self.assertIn("Always render crisp anime lighting with 28 steps.", sys_content)
                self.assertIn("generate_image", sys_content)

                # Simulate Chat Mode turn where AI overrides steps/sampler/scheduler/lora_strength
                submitted_jobs: list[dict[str, Any]] = []
                turn_step = {"n": 0}

                def fake_stream(method: str, url: str, *, json: dict[str, Any], timeout: float = 180.0):
                    del method, url, timeout
                    turn_step["n"] += 1
                    if turn_step["n"] == 1:
                        return _FakeStreamContext(
                            json_payload={
                                "choices": [
                                    {
                                        "message": {
                                            "content": "",
                                            "tool_calls": [
                                                {
                                                    "id": "call_img1",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "generate_image",
                                                        "arguments": (
                                                            '{"prompt":"cyberpunk cat","steps":30,"cfg":5.5,'
                                                            '"sampler_name":"dpmpp_2m","scheduler":"karras","lora_strength":0.65}'
                                                        ),
                                                    },
                                                }
                                            ],
                                        }
                                    }
                                ]
                            }
                        )
                    return _FakeStreamContext(
                        sse_lines=[
                            'data: {"choices":[{"delta":{"content":"Gambar sudah dibuat dengan rule custom."}}]}',
                            "data: [DONE]",
                        ]
                    )

                def fake_gen_txt2img(payload: dict[str, Any]) -> dict[str, Any]:
                    submitted_jobs.append(dict(payload))
                    return {"prompt_id": "job_chat_mode", "seed": 777}

                with (
                    patch("app.agent.httpx.stream", side_effect=fake_stream),
                    patch.object(ctx.comfyui, "generate_txt2img", side_effect=fake_gen_txt2img),
                    patch.object(
                        ctx.comfyui,
                        "get_job",
                        return_value={
                            "status": "completed",
                            "images": [{"filename": "chat_img.png", "subfolder": "", "type": "output"}],
                        },
                    ),
                    patch.object(ctx.comfyui, "fetch_image", return_value=(b"\x89PNG\r\n\x1a\n", "image/png")),
                ):
                    run = routes[("POST", "/api/sessions/{session_id}/chat")](
                        branched["id"],
                        ChatTurnReq(message="Buatin gambar kucing cyberpunk, pakai 30 steps dpmpp_2m karras lora 0.65"),
                    )
                    st_run: dict[str, Any] = {}
                    for _ in range(60):
                        st_run = routes[("GET", "/api/runs/{run_id}")](run["run_id"])
                        if st_run["status"] in ("completed", "error"):
                            break
                        time.sleep(0.05)

                self.assertEqual(st_run["status"], "completed", msg=st_run.get("error"))
                self.assertEqual(len(submitted_jobs), 1)
                self.assertEqual(submitted_jobs[0]["steps"], 30)
                self.assertEqual(submitted_jobs[0]["cfg"], 5.5)
                self.assertEqual(submitted_jobs[0]["sampler_name"], "dpmpp_2m")
                self.assertEqual(submitted_jobs[0]["scheduler"], "karras")
                self.assertEqual(submitted_jobs[0]["loras"][0]["strength"], 0.65)
                self.assertEqual(st_run["final_message"]["attachments"][0]["kind"], "image")

            # Verify UI checks: icon-only undo, branch button, draft pencil badge, scroll keep, comfy rules fields
            ui_dir = PROJECT_DIR / "ui"
            html = (ui_dir / "index.html").read_text(encoding="utf-8")
            app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
            self.assertNotIn("<span>Undo to this point</span>", app_js)
            self.assertIn("icon-branch-btn", app_js)
            self.assertIn("draft-pencil-icon", app_js)
            self.assertIn("hasUnsentDraft", app_js)
            self.assertIn("scrolledUpBySession", app_js)
            self.assertIn("isFeedNearBottom", app_js)
            self.assertNotIn("cfg-comfy-steps", html)
            self.assertNotIn("cfg-comfy-cfg", html)
            self.assertNotIn("cfg-comfy-sampler", html)
            self.assertNotIn("cfg-comfy-scheduler", html)
            self.assertIn("cfg-comfy-ai-rules", html)

    def test_project_folder_pin_rename_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_a = root / "proj_alpha"
            proj_a.mkdir()
            source_file = proj_a / "main.py"
            source_file.write_text("print('keep me safe')\n", encoding="utf-8")

            proj_b = root / "proj_beta"
            proj_b.mkdir()

            app = create_app(root / "appdata")
            routes = _route_map(app)
            ctx = app.state.ctx

            s_a1 = routes[("POST", "/api/sessions")](CreateSessionReq(mode="project", project_root=str(proj_a)))
            s_a2 = routes[("POST", "/api/sessions")](CreateSessionReq(mode="project", project_root=str(proj_a)))
            s_b1 = routes[("POST", "/api/sessions")](CreateSessionReq(mode="project", project_root=str(proj_b)))

            # Archive s_a2 so we verify Delete Project cleans both active and archived sessions
            routes[("PATCH", "/api/sessions/{session_id}")](s_a2["id"], SessionPatchReq(archived=True))
            # Save upload inside s_a1 and record s_a1 as last_session_id
            ctx.storage.save_upload(s_a1["id"], "note.txt", b"hello")
            routes[("PATCH", "/api/config")](ConfigPatchReq(last_session_id=s_a1["id"]))
            self.assertTrue((ctx.paths.uploads_dir / s_a1["id"]).exists())

            # Rename & Pin proj_alpha
            p1 = routes[("PATCH", "/api/projects")](
                ProjectFolderPatchReq(project_root=str(proj_a), name="Client Portal", pinned=True)
            )
            key_a = p1["project_key"]
            self.assertEqual(p1["config"]["project_folders"][key_a]["name"], "Client Portal")
            self.assertTrue(p1["config"]["project_folders"][key_a]["pinned"])
            self.assertGreater(float(p1["config"]["project_folders"][key_a]["pinned_at"]), 0.0)

            # Reset name back to basename leaves pinned metadata; unpinning cleans entry
            p2 = routes[("PATCH", "/api/projects")](
                ProjectFolderPatchReq(project_root=str(proj_a), name="proj_alpha")
            )
            self.assertNotIn("name", p2["config"]["project_folders"][key_a])
            self.assertTrue(p2["config"]["project_folders"][key_a]["pinned"])
            p3 = routes[("PATCH", "/api/projects")](
                ProjectFolderPatchReq(project_root=str(proj_a), pinned=False)
            )
            self.assertNotIn(key_a, p3["config"]["project_folders"])

            # Re-pin/rename before testing delete
            routes[("PATCH", "/api/projects")](
                ProjectFolderPatchReq(project_root=str(proj_a), name="Renamed Alpha", pinned=True)
            )

            # Active run inside project blocks deletion with HTTP 400
            with patch.object(ctx.agent, "has_active_run", side_effect=lambda sid: sid == s_a1["id"]):
                with self.assertRaises(HTTPException) as ctx_err:
                    routes[("POST", "/api/projects/delete")](ProjectFolderDeleteReq(project_root=str(proj_a)))
                self.assertEqual(ctx_err.exception.status_code, 400)

            # Delete project removes both active and archived project sessions + uploads + folder config,
            # resets last_session_id, preserves proj_beta, and NEVER deletes source files on disk!
            del_res = routes[("POST", "/api/projects/delete")](ProjectFolderDeleteReq(project_root=str(proj_a)))
            self.assertTrue(del_res["deleted"])
            self.assertEqual(set(del_res["deleted_ids"]), {s_a1["id"], s_a2["id"]})
            self.assertIsNone(ctx.storage.get_session(s_a1["id"]))
            self.assertIsNone(ctx.storage.get_session(s_a2["id"]))
            self.assertIsNotNone(ctx.storage.get_session(s_b1["id"]))
            self.assertFalse((ctx.paths.uploads_dir / s_a1["id"]).exists())
            self.assertNotIn(key_a, del_res["config"]["project_folders"])
            self.assertEqual(del_res["config"]["last_session_id"], "")
            self.assertTrue(proj_a.exists())
            self.assertTrue(source_file.exists())
            self.assertEqual(source_file.read_text(encoding="utf-8"), "print('keep me safe')\n")

            # Verify UI hooks for project folder management
            ui_dir = PROJECT_DIR / "ui"
            html = (ui_dir / "index.html").read_text(encoding="utf-8")
            css = (ui_dir / "styles.css").read_text(encoding="utf-8")
            app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
            self.assertIn("id=\"project-context-menu\"", html)
            self.assertIn(".project-row-actions", css)
            self.assertIn("project-act-pin", app_js)
            self.assertIn("project-rename-input", app_js)
            self.assertIn("requestDeleteProjectFolder", app_js)

    def test_stacked_queue_coalescing_and_consecutive_user_messages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = create_app(root / "appdata")
            routes = _route_map(app)
            ctx = app.state.ctx

            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
            img_path = root / "sample.png"
            Image.new("RGB", (4, 4), color=(10, 20, 30)).save(img_path)

            # Two consecutive user messages stored in history should coalesce continuously
            ctx.storage.add_message(sess["id"], "user", "Tolong rapihin navbar", [])
            ctx.storage.add_message(
                sess["id"],
                "user",
                "Sekalian tombolnya dibikin bulat",
                [{"kind": "image", "name": "sample.png", "stored_path": str(img_path)}],
            )
            built = ctx.agent._build_llm_messages(ctx.storage.get_session(sess["id"]))
            # Expect only [system, user] with coalesced continuous text & image
            self.assertEqual([m["role"] for m in built], ["system", "user"])
            user_content = built[1]["content"]
            self.assertIsInstance(user_content, list)
            text_parts = [p["text"] for p in user_content if p.get("type") == "text"]
            img_parts = [p for p in user_content if p.get("type") == "image_url"]
            self.assertEqual(len(text_parts), 1)
            self.assertEqual(text_parts[0], "Tolong rapihin navbar\n\nSekalian tombolnya dibikin bulat")
            self.assertEqual(len(img_parts), 1)

            # Verify UI stacked queue hooks & enabled composer during generation
            ui_dir = PROJECT_DIR / "ui"
            html = (ui_dir / "index.html").read_text(encoding="utf-8")
            app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
            self.assertIn("id=\"btn-queue-msg\"", html)
            self.assertIn("drainSessionQueue", app_js)
            self.assertIn("takeNextQueuedBatch", app_js)
            self.assertIn("handleSendMessage", app_js)
            self.assertIn("handlePrimarySendOrPause", app_js)
            self.assertIn("handleStopActiveRun", app_js)
            self.assertIn("composer.disabled = false", app_js)
            self.assertNotIn("composer.disabled = true", app_js)

    def test_web_browser_plugin_and_non_t2i_plugin_safeties(self) -> None:
        # 1. URL SSRF safety check
        with self.assertRaises(ValueError):
            validate_public_url("http://127.0.0.1:8420", allow_local=False)
        with self.assertRaises(ValueError):
            validate_public_url("http://localhost:8188", allow_local=False)
        with self.assertRaises(ValueError):
            validate_public_url("http://192.168.1.50/admin", allow_local=False)
        with self.assertRaises(ValueError):
            validate_public_url("file:///etc/passwd", allow_local=True)
        self.assertEqual(
            validate_public_url("http://127.0.0.1:8188", allow_local=True),
            "http://127.0.0.1:8188",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = create_app(root / "appdata")
            routes = _route_map(app)
            ctx = app.state.ctx

            routes[("PATCH", "/api/config")](
                ConfigPatchReq(web_enabled=True, external_base_url="http://127.0.0.1:9999")
            )
            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))

            class _FakeWebResp:
                def __init__(self, text: str, url: str = "https://example.org", content_type: str = "text/html") -> None:
                    self.status_code = 200
                    self.text = text
                    self.url = url
                    self.headers = {"content-type": content_type}

                def raise_for_status(self) -> None:
                    return None

            ddg_html = (
                '<html><body><div class="result">'
                '<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fdocs">Example Docs</a>'
                '<span class="result__snippet">Clean documentation summary here.</span>'
                "</div></body></html>"
            )
            page_html = (
                "<html><head><title>Example Article</title></head>"
                "<body><script>var secret=1;</script><main><h1>Hello Web</h1><p>Readable web content.</p>"
                '<a href="/guide">Local Link</a></main></body></html>'
            )

            with (
                patch("app.browser.httpx.post", return_value=_FakeWebResp(ddg_html)),
                patch("app.browser.httpx.get", return_value=_FakeWebResp(page_html)),
            ):
                # Without an active chat LLM, web queries are not a standalone non-AI tag
                routes[("PATCH", "/api/config")](ConfigPatchReq(external_base_url=""))
                with self.assertRaises(HTTPException):
                    routes[("POST", "/api/sessions/{session_id}/chat")](
                        sess["id"], ChatTurnReq(message="@web example docs")
                    )

                # With active LLM tool-calling, web_search and web_read_page execute cleanly
                routes[("PATCH", "/api/config")](ConfigPatchReq(external_base_url="http://127.0.0.1:9999"))
                from app.agent import RunState

                web_run = RunState(run_id="r_web_tool", session_id=sess["id"])
                ws_out = ctx.agent._execute_tool(web_run, None, "web_search", {"query": "example docs"})
                self.assertTrue(any(r.get("url") == "https://example.org/docs" for r in ws_out.get("results", [])))

                wp_out = ctx.agent._execute_tool(web_run, None, "web_read_page", {"url": "https://example.org"})
                self.assertEqual(wp_out.get("title"), "Example Article")
                self.assertIn("Readable web content.", wp_out.get("content", ""))
                self.assertNotIn("var secret=1", wp_out.get("content", ""))

            # Verify Audio heavy check respects local_python backend and embedding disabled guard works
            routes[("PATCH", "/api/config")](
                ConfigPatchReq(t2a_enabled=True, t2a_backend="local_python", embed_enabled=False)
            )
            with patch.object(ctx.audio, "status", return_value={"active_backend": "local_python", "url": ""}), patch.object(
                ctx.audio, "synthesize", side_effect=RuntimeError("mock stop")
            ), patch.object(ctx.agent, "_prepare_plugin_memory", return_value=None) as prep_mock:
                ctx.agent._execute_audio_turn(
                    web_run,
                    ctx.storage.get_session(sess["id"]),
                    "@audio hello",
                    None,
                )
                prep_mock.assert_called_once()
                self.assertTrue(prep_mock.call_args.kwargs.get("is_heavy_local"))

            # Verify compute_embedding returns disabled error when embed_enabled is False
            err_res = ctx.agent._execute_tool(
                web_run,
                None,
                "compute_embedding",
                {"texts": ["hello"]},
            )
            self.assertIn("disabled", err_res.get("error", "").lower())

            # Verify UI + updated HTML guide content
            ui_dir = PROJECT_DIR / "ui"
            html = (ui_dir / "index.html").read_text(encoding="utf-8")
            app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
            guide_html = (ui_dir / "guide.html").read_text(encoding="utf-8")
            self.assertIn("id=\"cfg-web-enabled\"", html)
            self.assertIn("id=\"web-plugin-body\"", html)
            self.assertIn("renderWebPlugin", app_js)
            self.assertIn("Classifier-Free Guidance", guide_html)
            self.assertIn("KSampler", guide_html)
            self.assertIn("LoRA", guide_html)
            self.assertIn("Recommended AI Modes", guide_html)
            self.assertIn("Web Browser Plugin", guide_html)

    def test_audio_worker_reuse_fast_probe_prompt_guard_guide_and_boot_sidebar(self) -> None:
        import httpx

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = create_app(root / "appdata")
            routes = _route_map(app)
            ctx = app.state.ctx

            # 1. Fast _probe_http short-circuits on first ConnectError and caches briefly
            with patch("app.audio.httpx.get", side_effect=httpx.ConnectError("refused")) as get_mock:
                self.assertFalse(ctx.audio._probe_http("http://127.0.0.1:8880"))
                self.assertEqual(get_mock.call_count, 1)
                self.assertFalse(ctx.audio._probe_http("http://127.0.0.1:8880"))
                self.assertEqual(get_mock.call_count, 1)

            # 2. Persistent Chatterbox worker reuses process across syntheses and unloads cleanly
            bundle_dir = root / "voice_bundle"
            bundle_dir.mkdir()
            (bundle_dir / "s3gen.safetensors").write_bytes(b"s3")
            (bundle_dir / "t3_cfg.safetensors").write_bytes(b"t3")
            py_dir = root / "audio_rt" / "venv" / "Scripts"
            py_dir.mkdir(parents=True)
            py_exe = py_dir / "python.exe"
            py_exe.write_bytes(b"")

            routes[("PATCH", "/api/config")](
                ConfigPatchReq(
                    t2a_enabled=True,
                    t2a_backend="local_python",
                    t2a_runtime_dir=str(root / "audio_rt"),
                    t2a_voice_folders=[str(bundle_dir)],
                )
            )

            class _FakeWorkerProc:
                def __init__(self) -> None:
                    self._closed = False
                    self._lines = ['{"status": "ready", "device": "cpu"}\n']
                    self.stdin = io.StringIO()
                    self.stderr = io.StringIO("")
                    self.stdout = self

                def poll(self) -> int | None:
                    return 0 if self._closed else None

                def readline(self) -> str:
                    if len(self._lines) == 1:
                        return self._lines.pop(0)
                    written = self.stdin.getvalue().splitlines()
                    last_req = json.loads(written[-1])
                    Path(last_req["out_wav"]).write_bytes(b"RIFFfakewav")
                    return '{"ok": true}\n'

                def wait(self, timeout: float = 2.0) -> int:
                    self._closed = True
                    return 0

                def kill(self) -> None:
                    self._closed = True

            fake_proc = _FakeWorkerProc()
            ctx.audio.status()
            with patch("app.audio.subprocess.Popen", return_value=fake_proc) as popen_mock:
                out1 = ctx.audio.synthesize("Hello first")
                out2 = ctx.audio.synthesize("Hello second")
                self.assertEqual(popen_mock.call_count, 1)
                self.assertEqual(out1["bytes"], b"RIFFfakewav")
                self.assertEqual(out2["bytes"], b"RIFFfakewav")
                # Cancellation aborts wait promptly without hanging
                with self.assertRaises(RuntimeError):
                    ctx.audio.synthesize("Cancel me", cancel_check=lambda: True)
                ctx.audio.unload_worker()
                self.assertTrue(fake_proc._closed)

            # 3. Missing torch/chatterbox in real site-packages marks runtime incomplete cleanly
            sp_dir = root / "audio_rt" / "venv" / "Lib" / "site-packages"
            sp_dir.mkdir(parents=True)
            st_missing = ctx.audio.status()
            self.assertFalse(st_missing["packages_ok"])
            self.assertFalse(st_missing["local_python_ready"])
            self.assertIn("torch", st_missing["missing_packages"])
            (sp_dir / "torch").mkdir()
            (sp_dir / "chatterbox").mkdir()
            st_ready = ctx.audio.status()
            self.assertTrue(st_ready["packages_ok"])
            self.assertTrue(st_ready["local_python_ready"])

            # 4. Prompt hint & GET /api/sessions embeds live engine status snapshot
            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
            sess_data = routes[("GET", "/api/sessions/{session_id}")](sess["id"])
            self.assertIn("engine", sess_data)
            self.assertIn("unloading", sess_data["engine"])
            sys_prompt = ctx.agent._build_llm_messages(ctx.storage.get_session(sess["id"]))[0]["content"]
            self.assertIn("can you generate audio", sys_prompt)

            # 5. Guide HTML links, Pause-first control, & live engine pill sync checks
            ui_dir = PROJECT_DIR / "ui"
            guide_html = (ui_dir / "guide.html").read_text(encoding="utf-8")
            app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
            css = (ui_dir / "styles.css").read_text(encoding="utf-8")
            self.assertNotIn('href="/"', guide_html)
            self.assertNotIn("Open App", guide_html)
            self.assertIn("sessionCache", app_js)
            self.assertIn("btn-retry-open-session", app_js)
            self.assertIn("cacheSessionData", app_js)
            self.assertIn("syncEngineFromSnapshot", app_js)
            self.assertIn("formatActivityParts", app_js)
            self.assertIn("background: transparent;", css)
            self.assertIn(".step-verb", css)

    def test_tag_autocomplete_non_ai_pause_force_stop_audio_fallback_and_ui_vm(self) -> None:
        import shutil
        import subprocess
        import time

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = create_app(root)
            routes = _route_map(app)
            ctx = app.state.ctx

            # 1. Audio auto-fallback: when backend='auto' and local worker fails, falls back to Windows SAPI
            (root / "audio_rt" / "venv" / "Scripts").mkdir(parents=True)
            (root / "audio_rt" / "venv" / "Scripts" / "python.exe").write_text("py", encoding="utf-8")
            bundle_dir = root / "voice_bundle"
            bundle_dir.mkdir()
            (bundle_dir / "s3gen.safetensors").write_text("x", encoding="utf-8")
            (bundle_dir / "t3_cfg.safetensors").write_text("x", encoding="utf-8")
            (bundle_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            ctx.config.update(
                {
                    "t2a_enabled": True,
                    "t2a_backend": "auto",
                    "t2a_runtime_dir": str(root / "audio_rt"),
                    "t2a_voice_folders": [str(bundle_dir)],
                    "t2a_selected_bundle": str(bundle_dir),
                }
            )
            with (
                patch.object(ctx.audio, "_synthesize_chatterbox", side_effect=RuntimeError("torch broken")),
                patch.object(
                    ctx.audio,
                    "_synthesize_windows_sapi",
                    return_value={"bytes": b"RIFFfb", "filename": "fb.wav", "backend": "windows-sapi", "voice": "David"},
                ),
            ):
                fb_res = ctx.audio.synthesize("Hello fallback")
                self.assertEqual(fb_res["bytes"], b"RIFFfb")
                self.assertIn("fallback", fb_res["backend"])

            # Explicit cancel must NOT silently fall back
            with self.assertRaises(RuntimeError):
                ctx.audio.synthesize("Cancel before fallback", cancel_check=lambda: True)

            # 2. Standalone non-AI plugin turn (@audio) can be paused/force-stopped without hanging
            ctx.config.update({"t2a_enabled": True})
            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
            sess_id = sess["id"]

            def _slow_synth(*_a: Any, cancel_check: Any = None, **_kw: Any) -> dict[str, Any]:
                deadline = time.time() + 5.0
                while time.time() < deadline:
                    if cancel_check and cancel_check():
                        raise InterruptedError("Stopped by user.")
                    time.sleep(0.05)
                return {"filename": "x.wav", "bytes": b"", "backend": "sapi", "voice": "default"}

            with patch.object(ctx.audio, "synthesize", side_effect=_slow_synth):
                started = routes[("POST", "/api/sessions/{session_id}/chat")](
                    sess_id, ChatTurnReq(message="@audio slow speech synthesis")
                )
                stop_res = routes[("POST", "/api/runs/{run_id}/stop")](started["run_id"], force=False)
                self.assertTrue(stop_res["stopped"])
                for _ in range(40):
                    r_st = routes[("GET", "/api/runs/{run_id}")](started["run_id"])
                    if r_st["status"] == "cancelled":
                        break
                    time.sleep(0.05)
                self.assertEqual(r_st["status"], "cancelled")

            # Force stop also resolves an uncooperative blocking turn immediately
            blocking_evt = __import__("threading").Event()

            def _wedged_synth(*_a: Any, **_kw: Any) -> dict[str, Any]:
                blocking_evt.wait(timeout=4.0)
                return {"filename": "y.wav", "bytes": b"", "backend": "sapi", "voice": "default"}

            try:
                with patch.object(ctx.audio, "synthesize", side_effect=_wedged_synth):
                    started2 = routes[("POST", "/api/sessions/{session_id}/chat")](
                        sess_id, ChatTurnReq(message="@audio wedged speech")
                    )
                    force_res = routes[("POST", "/api/runs/{run_id}/stop")](started2["run_id"], force=True)
                    self.assertTrue(force_res["forced"])
                    r_st2 = routes[("GET", "/api/runs/{run_id}")](started2["run_id"])
                    self.assertEqual(r_st2["status"], "cancelled")
            finally:
                blocking_evt.set()

            # 3. Node VM smoke check on ui/app.js catches undeclared identifiers & verifies tag autocomplete
            node_bin = shutil.which("node")
            self.assertIsNotNone(node_bin)
            js_path = PROJECT_DIR / "ui" / "app.js"
            vm_script = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8').replace(/\nwireEvents\(\);\s*\nbootstrap\(\);\s*$/, '\n');
const noop = () => {};
const makeClassList = () => {
  const s = new Set(['hidden']);
  return {
    add: (...a) => a.forEach(x => s.add(x)),
    remove: (...a) => a.forEach(x => s.delete(x)),
    toggle: (x, f) => (f === undefined ? (s.has(x) ? s.delete(x) : s.add(x)) : (f ? s.add(x) : s.delete(x))),
    contains: (x) => s.has(x),
  };
};
const els = new Map();
const fakeEl = () => {
  const listeners = {};
  return {
    classList: makeClassList(),
    dataset: {}, style: {}, value: '', textContent: '', innerHTML: '',
    listeners,
    addEventListener: (t, fn) => { (listeners[t] ||= []).push(fn); },
    trigger: (t, ev) => (listeners[t] || []).forEach(fn => fn(ev)),
    setAttribute: noop,
    querySelectorAll: () => [], querySelector: () => fakeEl(),
    focus: noop, setSelectionRange: noop, closest: () => null,
    getContext: () => ({ clearRect: noop, drawImage: noop }),
    appendChild: noop, remove: noop, dispatchEvent: noop
  };
};
const getEl = (id) => { if (!els.has(id)) els.set(id, fakeEl()); return els.get(id); };
let fetchCalls = 0;
const ctx = {
  console, setTimeout: () => 0, clearTimeout: noop, setInterval: () => 0, clearInterval: noop,
  requestAnimationFrame: () => 0, cancelAnimationFrame: noop, performance: { now: () => 0 },
  Date, Math, JSON, Array, Object, String, Number, Boolean, RegExp, Error, Promise, Map, Set, URL,
  FormData: function(){}, AbortController: function(){ this.signal = {}; this.abort = noop; },
  Image: function(){ this.addEventListener = noop; },
  Event: function(){},
  localStorage: { getItem: () => null, setItem: noop, removeItem: noop },
  fetch: async () => { fetchCalls++; return { ok: true, headers: { get: () => 'application/json' }, json: async () => ({}) }; },
  window: { addEventListener: noop, location: { hash: '' }, innerWidth: 1200 },
  document: {
    getElementById: getEl, querySelectorAll: () => [], querySelector: () => null,
    addEventListener: noop, body: fakeEl(), documentElement: fakeEl(), createElement: fakeEl
  },
  navigator: { clipboard: { writeText: async () => {} } }
};
ctx.window.window = ctx.window;
const scriptCtx = vm.createContext(ctx);
vm.runInContext(code, scriptCtx, { filename: 'app.js' });
vm.runInContext(`
  state.config = { t2a_enabled: true, t2i_enabled: true };
  state.activeSession = { id: 's1', mode: 'chat', title: 'Test' };
  state.sessions = [state.activeSession];
  state.messages = [
    { id: 'm1', role: 'user', content: '@audio test', created_at: '2026-01-01T00:00:00Z' },
    { id: 'm2', role: 'assistant', content: 'Done', created_at: '2026-01-01T00:00:01Z' }
  ];
  wireEvents();
  renderMessages(null);
  syncComposerState();
  renderComposerModelPill();
  const inp = $('composer-input');
  const hint = $('composer-tag-hint');
  inp.value = '@au';
  inp.selectionStart = 3;
  inp.trigger('input', {});
  if (hint.dataset.tag !== '@audio') throw new Error('Expected @audio hint');
  let stopped = false;
  inp.trigger('keydown', { key: 'Enter', shiftKey: false, preventDefault: () => { stopped = true; } });
  if (!stopped || inp.value !== '@audio ') throw new Error('Autocomplete failed: ' + inp.value);
  inp.trigger('keydown', { key: 'Enter', shiftKey: false, preventDefault: () => {} });
  if (inp.value !== '@audio ') throw new Error('Bare tag should not clear/send');
`, scriptCtx);
if (fetchCalls !== 0) throw new Error('Unexpected fetchCalls: ' + fetchCalls);
"""
            vm_res = subprocess.run([node_bin, "-e", vm_script, str(js_path)], capture_output=True, text=True, timeout=15.0)
            self.assertEqual(vm_res.returncode, 0, msg=vm_res.stderr or vm_res.stdout)

    def test_emotion_auto_direct_web_ssl_fallback_runtime_verify_and_ui_polish(self) -> None:
        import os
        import shutil
        import ssl
        import subprocess
        import time
        from app.agent import PLUGIN_T2A_TOOL
        from app.runtime_setup import IsolatedRuntimeInstaller

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = create_app(root)
            ctx = app.state.ctx

            # 1. Audio Option #1: LLM tool schema exposes emotion/exaggeration/cfg_weight & backend profiles map cleanly
            props = PLUGIN_T2A_TOOL["function"]["parameters"]["properties"]
            for key in ("emotion", "exaggeration", "cfg_weight", "style_instruction", "ref_audio"):
                self.assertIn(key, props)

            ctx.config.update({"t2a_enabled": True, "t2a_backend": "sapi"})
            with patch.object(
                ctx.audio,
                "_synthesize_windows_sapi",
                return_value={"bytes": b"RIFFflirt", "filename": "a.wav", "backend": "windows-sapi", "voice": "David"},
            ) as sapi_mock:
                out = ctx.audio.synthesize("Hey there...", emotion="flirty")
                self.assertEqual(out["emotion"], "flirty")
                self.assertLess(sapi_mock.call_args[0][2], 1.0)

            # 2. Web search SSL Hostname mismatch on DDG automatically falls back to Bing/Wikipedia cleanly
            class _FakeResp:
                def __init__(self, text: str = "", json_data: Any = None) -> None:
                    self.status_code = 200
                    self.text = text
                    self._json = json_data

                def raise_for_status(self) -> None:
                    return None

                def json(self) -> Any:
                    return self._json

            bing_html = (
                '<html><body><li class="b_algo"><h2><a href="https://news.example.com/viral">Viral News</a></h2>'
                '<div class="b_caption"><p>Fallback Bing result summary</p></div></li></body></html>'
            )

            def _fake_get(url: str, **_kw: Any) -> _FakeResp:
                if "bing.com" in url:
                    return _FakeResp(bing_html)
                return _FakeResp("[]", [])

            with (
                patch(
                    "app.browser.httpx.post",
                    side_effect=ssl.SSLCertVerificationError("Hostname mismatch for html.duckduckgo.com"),
                ),
                patch("app.browser.httpx.get", side_effect=_fake_get),
            ):
                res = ctx.browser.search("viral news trending now")
                self.assertEqual(res["engine"], "bing")
                self.assertEqual(res["count"], 1)
                self.assertEqual(res["results"][0]["url"], "https://news.example.com/viral")

            # 3. Runtime installer runs import smoke verification before marking ready
            inst = IsolatedRuntimeInstaller("Test RT")
            rt_dir = root / "verify_rt"
            venv_py = rt_dir / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
            venv_py.parent.mkdir(parents=True)
            venv_py.write_text("py", encoding="utf-8")

            calls: list[list[str]] = []

            def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                calls.append(cmd)
                if "-c" in cmd:
                    return subprocess.CompletedProcess(cmd, 1, "", "ImportError: torch DLL failed")
                return subprocess.CompletedProcess(cmd, 0, "ok", "")

            with patch("app.runtime_setup.find_base_python", return_value=str(venv_py)), patch(
                "app.runtime_setup.subprocess.run", side_effect=_fake_run
            ):
                inst.start_install(rt_dir, packages=["torch"])
                for _ in range(30):
                    snap = inst.snapshot()
                    if snap["state"] in ("ready", "error"):
                        break
                    time.sleep(0.05)
                self.assertEqual(snap["state"], "error")
                self.assertIn("verification failed", snap["message"].lower())
                self.assertTrue(any("-c" in c for c in calls))

            # 4. UI assets check: no // grip, max-height inner scroll, icon-only controls, scramble, no Quick Test, hidden Ready pills
            ui_dir = PROJECT_DIR / "ui"
            html = (ui_dir / "index.html").read_text(encoding="utf-8")
            css = (ui_dir / "styles.css").read_text(encoding="utf-8")
            app_js = (ui_dir / "app.js").read_text(encoding="utf-8")
            guide_html = (ui_dir / "guide.html").read_text(encoding="utf-8")

            self.assertIn("btn-brand-scramble", html)
            self.assertNotIn("btn-t2a-test", html)
            self.assertNotIn("btn-web-test", html)
            self.assertNotIn("btn-stt-test-file", html)
            self.assertNotIn("btn-plugin-use-chat", html)
            self.assertIn("resize: none;", css)
            self.assertIn("max-height: 200px;", css)
            self.assertIn(".toggle-switch.is-setting-up", css)
            self.assertIn(".composer-icon-btn", css)
            self.assertIn("initBrandScramble", app_js)
            self.assertIn("isScrambling", app_js)
            self.assertIn("cooldownUntil", app_js)
            self.assertIn("autoResizeComposer", app_js)
            self.assertIn('href="#troubleshooting"', guide_html)
            self.assertIn('id="troubleshooting"', guide_html)
            self.assertIn("Hostname mismatch", guide_html)
            self.assertIn("Force Stop", guide_html)

            for repo_rel in (
                ".gitignore",
                "LICENSE",
                "POLICIES.md",
                "README.md",
                ".github/gitv1.png",
                ".github/alternatives-showcase.gif",
                "installer/alternatives.iss",
                "build_installer.ps1",
            ):
                self.assertTrue((PROJECT_DIR / repo_rel).is_file(), msg=f"Missing {repo_rel}")

            license_txt = (PROJECT_DIR / "LICENSE").read_text(encoding="utf-8")
            gitignore_txt = (PROJECT_DIR / ".gitignore").read_text(encoding="utf-8")
            policies_txt = (PROJECT_DIR / "POLICIES.md").read_text(encoding="utf-8")
            readme_txt = (PROJECT_DIR / "README.md").read_text(encoding="utf-8")
            self.assertIn("splash/", gitignore_txt)
            self.assertIn("demo/", gitignore_txt)
            self.assertNotIn("MIT License", license_txt)
            self.assertIn("All Rights Reserved", license_txt)
            self.assertIn("PASSIVE INTERFACE FACILITATOR", license_txt)
            iss_text = (PROJECT_DIR / "installer" / "alternatives.iss").read_text(encoding="utf-8")
            self.assertIn("LicenseFile=..\\LICENSE", iss_text)
            self.assertIn("WizardImageFile=innov1.png", iss_text)
            self.assertIn("WizardSmallImageFile=wizard-small.png", iss_text)
            self.assertTrue((PROJECT_DIR / "installer" / "innov1.png").is_file())
            self.assertTrue((PROJECT_DIR / "installer" / "wizard-small.png").is_file())
            self.assertTrue((PROJECT_DIR / "build_c_stage.py").is_file())
            self.assertIn("All Rights Reserved", policies_txt)
            self.assertIn("Local Data Storage", policies_txt)
            self.assertIn("Reporting a Vulnerability", policies_txt)
            self.assertNotIn("MIT License", readme_txt)
            self.assertIn(".github/alternatives-showcase.gif", readme_txt)

            # Verify via Node VM that Ready pills stay hidden, setup toggle gets is-setting-up, & scramble cooldown works
            node_bin = shutil.which("node")
            self.assertIsNotNone(node_bin)
            js_path = ui_dir / "app.js"
            vm_script = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8').replace(/\nwireEvents\(\);\s*\nbootstrap\(\);\s*$/, '\n');
const noop = () => {};
const makeClassList = () => {
  const s = new Set(['hidden']);
  return {
    add: (...a) => a.forEach(x => s.add(x)),
    remove: (...a) => a.forEach(x => s.delete(x)),
    toggle: (x, f) => (f === undefined ? (s.has(x) ? s.delete(x) : s.add(x)) : (f ? s.add(x) : s.delete(x))),
    contains: (x) => s.has(x),
  };
};
const els = new Map();
const fakeEl = () => {
  const listeners = {};
  const obj = {
    classList: makeClassList(),
    dataset: {}, style: {}, value: '', textContent: '', innerHTML: '', scrollHeight: 80,
    attrs: {}, checked: false, disabled: false,
    setAttribute: (k, v) => { obj.attrs[k] = v; },
    getBoundingClientRect: () => ({ width: 98 }),
    addEventListener: (t, fn) => { (listeners[t] ||= []).push(fn); },
    trigger: (t, ev) => (listeners[t] || []).forEach(fn => fn(ev)),
    querySelectorAll: () => [], querySelector: () => fakeEl(),
    focus: noop, setSelectionRange: noop, closest: () => fakeEl(),
    getContext: () => ({ clearRect: noop, drawImage: noop }),
    appendChild: noop, remove: noop, dispatchEvent: noop
  };
  return obj;
};
const getEl = (id) => { if (!els.has(id)) els.set(id, fakeEl()); return els.get(id); };
let intervalsCreated = 0;
const ctx = {
  console, setTimeout: () => 0, clearTimeout: noop,
  setInterval: () => { intervalsCreated++; return intervalsCreated; }, clearInterval: noop,
  requestAnimationFrame: () => 0, cancelAnimationFrame: noop, performance: { now: () => 0 },
  Date, Math, JSON, Array, Object, String, Number, Boolean, RegExp, Error, Promise, Map, Set, URL,
  FormData: function(){}, AbortController: function(){ this.signal = {}; this.abort = noop; },
  Image: function(){ this.addEventListener = noop; },
  Event: function(){},
  localStorage: { getItem: () => null, setItem: noop, removeItem: noop },
  fetch: async () => ({ ok: true, headers: { get: () => 'application/json' }, json: async () => ({}) }),
  window: { addEventListener: noop, location: { hash: '' }, innerWidth: 1200 },
  document: {
    getElementById: getEl, querySelectorAll: () => [], querySelector: () => null,
    addEventListener: noop, body: fakeEl(), documentElement: fakeEl(), createElement: fakeEl
  },
  navigator: { clipboard: { writeText: async () => {} } }
};
ctx.window.window = ctx.window;
const scriptCtx = vm.createContext(ctx);
vm.runInContext(code, scriptCtx, { filename: 'app.js' });
vm.runInContext(`
  initBrandScramble();
  const brandBtn = $('btn-brand-scramble');
  brandBtn.trigger('mouseenter', {});
  brandBtn.trigger('mouseenter', {});
  brandBtn.trigger('click', { preventDefault: () => {} });
`, scriptCtx);
if (intervalsCreated !== 1) throw new Error('Expected scramble to ignore overlapping hover/click, got ' + intervalsCreated);
vm.runInContext(`
  state.config = { t2i_enabled: true, t2a_enabled: true, stt_enabled: true, embed_enabled: true, web_enabled: true, ts_enabled: true };
  state.comfyui = { running: true, installed: true, checkpoints: [], loras: [], requirements: {} };
  state.audio = { ready: true, active_backend: 'sapi', sapi_voices: [], setup_runtime: { state: 'idle' }, requirements: {} };
  state.stt = { ready: true, active_backend: 'faster_whisper', models: [], setup_runtime: { state: 'idle' }, requirements: {} };
  state.embeddings = { running: true, model_path: 'm.gguf', models: [] };
  state.web = { ready: true, active_mode: 'lightweight', setup_runtime: { state: 'idle' }, requirements: {} };
  state.forecast = { ready: true, active_backend: 'statistical', local_models: [], setup_runtime: { state: 'idle' }, requirements: {} };
  renderComfyUI(); renderAudioPlugin(); renderSttPlugin(); renderEmbeddingPlugin(); renderWebPlugin(); renderForecastPlugin();
  for (const id of ['plugin-comfy-pill', 'plugin-t2a-pill', 'plugin-stt-pill', 'plugin-embed-pill', 'plugin-web-pill', 'plugin-ts-pill']) {
    if (!$(id).classList.contains('hidden')) throw new Error(id + ' should stay hidden when ready');
  }
  state.stt.ready = false;
  state.stt.setup_runtime = { state: 'creating' };
  renderSttPlugin();
  if (!$('cfg-stt-enabled').classList.contains('is-setting-up')) throw new Error('Expected is-setting-up on STT toggle');
  state.forecast.ready = false;
  state.forecast.setup_runtime = { state: 'creating' };
  renderForecastPlugin();
  if (!$('cfg-ts-enabled').classList.contains('is-setting-up')) throw new Error('Expected is-setting-up on TS toggle');
  for (const t of ['@comfy a cat', '@audio hi', '@stt', '@transcribe']) {
    if (!isExplicitPluginTag(t)) throw new Error('Expected standalone tag recognized: ' + t);
  }
  for (const t of ['@web news', '@embed hello', '@forecast 1 2 3', '@timesfm 1 2']) {
    if (isExplicitPluginTag(t)) throw new Error('Expected AI-only plugin tag not standalone: ' + t);
  }
  const customAudioHtml = renderAudioAttachmentHtml({ name: 'long.mp3', url: '/api/uploads/s1/long.mp3', kind: 'audio', display_mode: 'file' });
  if (customAudioHtml.includes('<audio controls')) throw new Error('Raw browser <audio controls> should not be rendered');
  if (!customAudioHtml.includes('audio-track-wrap') || !customAudioHtml.includes('js-save-attachment')) {
    throw new Error('Expected custom scrubber track and save button');
  }
  state.forecast = { ready: false, active_backend: 'unconfigured', detected_kind: '', local_models: [], setup_runtime: { state: 'idle' }, requirements: {} };
  renderForecastPlugin();
  if (!$('ts-runtime-setup-row').classList.contains('hidden')) {
    throw new Error('Expected ts-runtime-setup-row hidden before targeting local folder');
  }
  state.forecast = { ready: true, active_backend: 'timesfm', detected_kind: 'timesfm', local_models: [{ name: 'ts-local', kind: 'timesfm', valid: true, path: 'D:/models/ts', detail: 'Detected timesfm (config.json + weights)' }], setup_runtime: { state: 'idle' }, requirements: {} };
  renderForecastPlugin();
  if (!$('ts-models-list').innerHTML.includes('js-sc-toggle')) {
    throw new Error('Expected toggle switch even when 1 Time-Series local folder is linked');
  }
  if ($('ts-runtime-setup-row').classList.contains('hidden')) {
    throw new Error('Expected ts-runtime-setup-row visible after targeting local folder');
  }
  state.loadingModelId = null;
  state.engine = { running: true, ready: true, loading: true, unloading: false, active_model_path: 'D:/m.gguf', active_preset_name: 'Fast' };
  state.models = [{ id: 'm1', name: 'm.gguf', path: 'D:/m.gguf', runnable: true, supports_vision: false, quant: 'Q4' }];
  renderComposerModelPill();
  syncComposerState();
  if ($('model-status-hint').textContent.includes('Preparing') || $('btn-send').disabled) {
    throw new Error('Expected ready engine never stuck in Preparing memory');
  }
  autoResizeComposer();
  if ($('composer-input').style.height !== '80px') throw new Error('Expected 80px height, got ' + $('composer-input').style.height);
`, scriptCtx);
"""
            vm_res = subprocess.run([node_bin, "-e", vm_script, str(js_path)], capture_output=True, text=True, timeout=15.0)
            self.assertEqual(vm_res.returncode, 0, msg=vm_res.stderr or vm_res.stdout)

    def test_timeseries_forecast_plugin_timesfm_chronos_ui_and_guide(self) -> None:
        # 1. Free-text prompt parsing, file parsing (CSV, JSON), and PNG rendering
        vals, horizon, col_hint = parse_forecast_prompt("predict horizon=6 col=revenue 120 124 129 135", default_horizon=12)
        self.assertEqual(vals, [120.0, 124.0, 129.0, 135.0])
        self.assertEqual(horizon, 6)
        self.assertEqual(col_hint, "revenue")

        png_bytes = render_forecast_chart_png(
            [10.0, 12.0, 14.0, 16.0],
            [18.0, 20.0, 22.0, 24.0],
            [16.0, 17.5, 19.0, 20.5],
            [20.0, 22.5, 25.0, 27.5],
        )
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))
        with Image.open(io.BytesIO(png_bytes)) as chart_img:
            self.assertEqual(chart_img.size, (920, 420))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_file = root / "sales.csv"
            csv_file.write_text("date,units,revenue\n2025-01,10,200\n2025-02,12,240\n2025-03,15,310\n", encoding="utf-8")
            s_rev, lbl_rev = parse_series_from_file(csv_file, target_column="revenue")
            self.assertEqual(s_rev, [200.0, 240.0, 310.0])
            self.assertIn("revenue", lbl_rev)

            json_file = root / "metrics.json"
            json_file.write_text(json.dumps({"series": [50, 55, 62, 68]}), encoding="utf-8")
            s_json, _ = parse_series_from_file(json_file)
            self.assertEqual(s_json, [50.0, 55.0, 62.0, 68.0])

            # 2. Empty initial state: no prefilled model ID, no built-in formula fallback
            app = create_app(root / "appdata")
            routes = _route_map(app)
            ctx = app.state.ctx

            routes[("PATCH", "/api/config")](
                ConfigPatchReq(ts_enabled=True, ts_backend="auto", ts_horizon=4)
            )
            st0 = routes[("GET", "/api/forecast/status")]()
            self.assertTrue(st0["enabled"])
            self.assertEqual(st0["model_id"], "")
            self.assertEqual(st0["active_backend"], "unconfigured")
            self.assertFalse(st0["ready"])

            with self.assertRaises(HTTPException):
                routes[("POST", "/api/forecast/run")](
                    ForecastRunReq(values=[100, 106, 112, 118], horizon=3, source_label="empty-fail")
                )

            # 3. Directing an incomplete folder reports missing config.json and weights
            empty_dir = root / "models" / "incomplete-folder"
            empty_dir.mkdir(parents=True, exist_ok=True)
            bad_res = routes[("POST", "/api/forecast/assets")](
                ForecastAssetReq(action="add", path=str(empty_dir))
            )
            self.assertFalse(bad_res["forecast"]["local_models"][0]["valid"])
            self.assertIn("config.json", bad_res["forecast"]["local_models"][0]["missing"])
            routes[("POST", "/api/forecast/assets")](
                ForecastAssetReq(action="remove", path=str(empty_dir))
            )

            # 4. Directing a valid folder inspects config.json + weights and detects architecture afterwards
            local_model_dir = root / "models" / "my-ts-model"
            local_model_dir.mkdir(parents=True, exist_ok=True)
            (local_model_dir / "config.json").write_text('{"model_type":"timesfm"}', encoding="utf-8")
            (local_model_dir / "model.safetensors").write_bytes(b"weights")

            add_res = routes[("POST", "/api/forecast/assets")](
                ForecastAssetReq(action="add", path=str(local_model_dir))
            )
            self.assertEqual(len(add_res["forecast"]["local_models"]), 1)
            self.assertTrue(add_res["forecast"]["local_models"][0]["valid"])
            self.assertEqual(add_res["forecast"]["detected_kind"], "timesfm")
            self.assertEqual(add_res["config"]["ts_model_id"], str(local_model_dir.resolve()))

            # Neural worker mock with targeted Chronos folder + cancellation verification
            chronos_dir = root / "models" / "my-chronos"
            chronos_dir.mkdir(parents=True, exist_ok=True)
            (chronos_dir / "config.json").write_text('{"architectures":["ChronosBoltModelForForecasting"]}', encoding="utf-8")
            (chronos_dir / "model.safetensors").write_bytes(b"weights")

            rt_sp = ctx.paths.forecast_dir / "venv" / "Lib" / "site-packages"
            (ctx.paths.forecast_dir / "venv" / "Scripts").mkdir(parents=True, exist_ok=True)
            (ctx.paths.forecast_dir / "venv" / "Scripts" / "python.exe").write_text("", encoding="utf-8")
            for pkg_name in ("torch", "timesfm", "chronos"):
                (rt_sp / pkg_name).mkdir(parents=True, exist_ok=True)

            routes[("POST", "/api/forecast/assets")](
                ForecastAssetReq(action="add", path=str(chronos_dir))
            )

            class _FakeWorkerProc:
                def __init__(self, lines: list[str]) -> None:
                    self._lines = list(lines)
                    self.stdin = io.StringIO()
                    self.stdout = self
                    self._killed = False

                def readline(self) -> str:
                    return self._lines.pop(0) if self._lines else ""

                def poll(self) -> int | None:
                    return 0 if self._killed else None

                def wait(self, timeout: float | None = None) -> int:
                    return 0

                def kill(self) -> None:
                    self._killed = True

            fake_proc = _FakeWorkerProc(
                [
                    json.dumps({"status": "ready"}) + "\n",
                    json.dumps({"ok": True, "point": [130.0, 136.0], "q10": [125.0, 129.0], "q90": [135.0, 143.0]}) + "\n",
                ]
            )
            with patch("app.forecast.subprocess.Popen", return_value=fake_proc):
                chronos_out = ctx.forecast.forecast([110, 115, 120, 125], horizon=2)
                self.assertEqual(chronos_out["point_forecast"], [130.0, 136.0])
                self.assertIn("chronos", chronos_out["backend"].lower())

            # Remote HTTP backend verification without local weights
            routes[("POST", "/api/forecast/assets")](
                ForecastAssetReq(action="remove", path=str(local_model_dir))
            )
            routes[("POST", "/api/forecast/assets")](
                ForecastAssetReq(action="remove", path=str(chronos_dir))
            )
            ctx.forecast.unload_worker()

            class _FakeHttpResp:
                def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
                    self.status_code = status_code
                    self._payload = payload
                    self.text = json.dumps(payload)

                def json(self) -> dict[str, Any]:
                    return self._payload

            with (
                patch("app.forecast.httpx.get", return_value=_FakeHttpResp(200, {"status": "ok"})),
                patch(
                    "app.forecast.httpx.post",
                    return_value=_FakeHttpResp(
                        200,
                        {"point_forecast": [101.0, 102.0, 103.0, 104.0], "q10": [99.0, 100.0, 101.0, 102.0], "q90": [103.0, 104.0, 105.0, 106.0]},
                    ),
                ),
            ):
                routes[("PATCH", "/api/config")](ConfigPatchReq(ts_backend="http", ts_url="http://127.0.0.1:8001"))
                http_st = routes[("GET", "/api/forecast/status")]()
                self.assertEqual(http_st["active_backend"], "http")
                self.assertTrue(http_st["ready"])

                run_api = routes[("POST", "/api/forecast/run")](
                    ForecastRunReq(values=[90, 93, 96, 99], horizon=4, source_label="api-test")
                )
                self.assertEqual(run_api["point_forecast"], [101.0, 102.0, 103.0, 104.0])
                self.assertIn("http", run_api["backend"].lower())

                # Cancel check interrupts before running
                with self.assertRaises(InterruptedError):
                    ctx.forecast.forecast([10, 11, 12], horizon=2, cancel_check=lambda: True)

                # AI tool call execution verification (both inline numbers and attached CSV)
                sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
                up_att = ctx.storage.save_upload(
                    sess["id"],
                    "revenue.csv",
                    b"day,revenue\n1,500\n2,520\n3,545\n4,570\n",
                    source="upload",
                )
                ctx.storage.add_message(
                    sess["id"],
                    role="user",
                    content="Forecast revenue column",
                    attachments=[up_att],
                )

                from app.agent import RunState

                gen_atts_inline: list[dict[str, Any]] = []
                dummy_run_inline = RunState(run_id="r_ts_inline", session_id=sess["id"])
                tool_res_inline = ctx.agent._execute_tool(
                    dummy_run_inline,
                    None,
                    "forecast_timeseries",
                    {"values": [100, 105, 111, 116, 122], "horizon": 4},
                    generated_attachments=gen_atts_inline,
                )
                self.assertEqual(tool_res_inline["status"], "ok")
                self.assertEqual(len(tool_res_inline["point_forecast"]), 4)
                self.assertEqual(len(tool_res_inline["q10"]), 4)
                self.assertEqual(len(gen_atts_inline), 1)
                self.assertEqual(tool_res_inline["chart_file"], gen_atts_inline[0]["name"])

                gen_atts: list[dict[str, Any]] = []
                dummy_run = RunState(run_id="r_ts", session_id=sess["id"])
                tool_res = ctx.agent._execute_tool(
                    dummy_run,
                    None,
                    "forecast_timeseries",
                    {"file_path": "revenue.csv", "target_column": "revenue", "horizon": 2},
                    generated_attachments=gen_atts,
                )
                self.assertEqual(tool_res["status"], "ok")
                self.assertEqual(len(gen_atts), 1)
                self.assertEqual(tool_res["chart_file"], gen_atts[0]["name"])

            # 5. UI HTML & Guide HTML checks: empty by default, no built-in formula or prefilled Google/Amazon IDs
            ui_dir = PROJECT_DIR / "ui"
            idx_html = (ui_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn('id="cfg-ts-enabled"', idx_html)
            self.assertIn('id="plugin-ts-pill"', idx_html)
            self.assertIn('id="ts-plugin-body" class="plugin-children hidden"', idx_html)
            self.assertIn('Time-Series Prediction <a class="help-q-btn"', idx_html)
            self.assertIn('id="ts-runtime-setup-row" class="runtime-setup-bar hidden"', idx_html)
            self.assertNotIn("google/timesfm-2.5-200m-pytorch", idx_html)
            self.assertNotIn("amazon/chronos-bolt-small", idx_html)
            self.assertNotIn('id="ts-model-presets"', idx_html)
            self.assertNotIn('value="statistical"', idx_html)
            self.assertNotIn("Quick Test", idx_html)

            guide_html = (ui_dir / "guide.html").read_text(encoding="utf-8")
            self.assertIn('id="getting-started"', guide_html)
            self.assertIn('id="plugin-forecast"', guide_html)
            self.assertIn("llama-server.exe", guide_html)
            self.assertNotIn("Built-in Statistical Formula", guide_html)

    def test_ui_packer_downloads_profile_onboarding_and_alphabetical_plugins(self) -> None:
        import importlib.util

        self.assertEqual(APP_VERSION, "1.0.0")
        iss_text = (PROJECT_DIR / "installer" / "alternatives.iss").read_text(encoding="utf-8")
        self.assertIn('#define MyAppVersion "1.0.0"', iss_text)
        self.assertIn("AppMutex=AlternativesSingleInstanceMutex", iss_text)

        ui_dir = PROJECT_DIR / "ui"
        idx_html = (ui_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="onboarding-overlay"', idx_html)
        self.assertIn('id="onboard-slash-bg"', idx_html)
        self.assertIn('id="onboard-prompt-line"', idx_html)
        self.assertIn('id="onboard-first-name"', idx_html)
        self.assertIn('id="onboard-last-name"', idx_html)
        self.assertIn('id="onboard-welcome-brand"', idx_html)
        self.assertIn('id="chat-empty-slash-bg"', idx_html)
        self.assertIn('id="chooser-slash-bg"', idx_html)
        self.assertIn("plugin-master-card", idx_html)
        self.assertIn("plugin-toggle-hit", idx_html)
        self.assertIn("settings-app-footer", idx_html)
        self.assertNotIn("Data &amp; Cache Location", idx_html)
        self.assertNotIn('id="btn-replay-welcome"', idx_html)
        self.assertNotIn("Enable Audio to Text", idx_html)
        self.assertNotIn("Enable Text to Image", idx_html)
        self.assertNotIn('id="onboard-seq-canvas"', idx_html)
        self.assertNotIn('id="settings-app-version" class="pill', idx_html)
        self.assertIn('id="cfg-first-name"', idx_html)
        self.assertIn('id="cfg-last-name"', idx_html)
        self.assertIn('<button id="lightbox-download" type="button"', idx_html)

        # Verify alphabetical plugin order in Tab 3
        plugins_chunk = idx_html.split('id="tab-plugins"', 1)[1].split('id="tab-settings"', 1)[0]
        ordered_titles = [
            "Audio to Text",
            "Text Embedding",
            "Text to Audio",
            "Text to Image",
            "Time-Series Prediction",
            "Web Browser",
        ]
        positions = [plugins_chunk.index(f'class="title-with-help">{t} ') for t in ordered_titles]
        self.assertEqual(positions, sorted(positions), msg=f"Plugins not alphabetical: {positions}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dl_dir = root / "user_downloads"
            app = create_app(root / "appdata")
            self.assertEqual(app.version, APP_VERSION)
            routes = _route_map(app)
            ctx = app.state.ctx

            routes[("PATCH", "/api/config")](
                ConfigPatchReq(
                    user_first_name="Philip",
                    user_last_name="Dev",
                    onboarding_completed=True,
                    downloads_dir=str(dl_dir),
                )
            )
            boot = routes[("GET", "/api/bootstrap")](fast=False)
            self.assertEqual(boot["version"], "1.0.0")
            self.assertIn("install_info", boot)
            self.assertEqual(Path(boot["downloads_dir"]), dl_dir.resolve())
            self.assertEqual(boot["config"]["user_first_name"], "Philip")
            self.assertTrue(boot["config"]["onboarding_completed"])

            # Save attachment endpoint writes cleanly and avoids overwrite collision
            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
            up = ctx.storage.save_upload(sess["id"], "chart.png", b"\x89PNG\r\n\x1a\nfake", source="generated")
            s1 = routes[("POST", "/api/files/save")](SaveFileReq(url=up["url"], filename="chart.png"))
            self.assertEqual(s1["filename"], "chart.png")
            self.assertTrue(Path(s1["saved_path"]).is_file())
            s2 = routes[("POST", "/api/files/save")](SaveFileReq(url=up["url"], filename="chart.png"))
            self.assertEqual(s2["filename"], "chart (1).png")
            with self.assertRaises(HTTPException):
                routes[("POST", "/api/files/save")](SaveFileReq(url="/api/uploads/../../secret.txt"))

            # Verify pack_ui + SHA-256 tamper protection
            packed_py = root / "_ui_packed.py"
            pack_ui(project_root=PROJECT_DIR, output_path=packed_py)
            spec = importlib.util.spec_from_file_location("_test_ui_packed", packed_py)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            resolved = resolve_ui_asset("index.html", force_packed=True, packed_mod=mod)
            self.assertIsNotNone(resolved)
            assert resolved is not None
            self.assertIn(b"onboarding-overlay", resolved[0])

            # Tampered manifest must fail loudly
            mod.MASTER_DIGEST = "0" * 64
            with self.assertRaises(RuntimeError):
                resolve_ui_asset("index.html", force_packed=True, packed_mod=mod)

            # Verify consolidated Policies disclaimer, borderless welcome CSS, /welcome, /api/welcome-suggestion & merged cache
            policies_md = (PROJECT_DIR / "POLICIES.md").read_text(encoding="utf-8")
            self.assertIn("Interface Facilitator Only", policies_md)
            self.assertIn("zero involvement", policies_md.lower())

            css_txt = (ui_dir / "styles.css").read_text(encoding="utf-8")
            self.assertIn("border: none;", css_txt)
            self.assertIn(".t2i-asset-item", css_txt)
            self.assertIn(".plugin-toggle-hit", css_txt)
            self.assertIn(".toggle-switch.is-warning-hold", css_txt)
            self.assertIn(".req-item.is-optional", css_txt)
            self.assertIn(".onboard-slash-canvas", css_txt)
            self.assertIn(".chat-empty-slash-canvas", css_txt)
            self.assertIn(".onboard-prompt-line", css_txt)
            self.assertIn(".onboard-brand-hero", css_txt)
            self.assertIn(".plugin-master-card", css_txt)
            self.assertIn("alt-preboot-onboard", css_txt)
            self.assertIn(".popover-flyout-menu", css_txt)

            idx_resp = routes[("GET", "/")]()
            idx_headers = "\n".join(str(k) + ":" + str(v) for k, v in idx_resp.raw_headers)
            self.assertIn("alt_onb=1", idx_headers)

            w_resp = routes[("GET", "/welcome")]()
            self.assertEqual(Path(w_resp.path).resolve(), (ui_dir / "index.html").resolve())
            self.assertIn("welcome to alternatives", idx_html)
            app_js_txt = (ui_dir / "app.js").read_text(encoding="utf-8")
            self.assertIn('runBalancedScramble(brandEl, "welcome to alternatives"', app_js_txt)
            self.assertIn("createSlashFieldRunner", app_js_txt)
            self.assertIn("wirePluginCardAccordions", app_js_txt)
            self.assertNotIn("btn-replay-welcome", app_js_txt)

            # Merged app cache (includes ComfyUI temp clean without deleting install)
            comfy_temp = ctx.paths.comfyui_dir / "temp"
            comfy_temp.mkdir(parents=True, exist_ok=True)
            (comfy_temp / "preview.png").write_bytes(b"123456")
            c_stats = ctx.storage.get_cache_stats()
            self.assertGreaterEqual(c_stats["sizes_bytes"]["app_cache"], 6)
            ctx.storage.clear_cache("uploads_and_logs")
            self.assertFalse(comfy_temp.exists())

            # Welcome suggestion adapts to user name + recent forecast sessions & optional AI line
            sess_fc = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
            ctx.storage.update_session(sess_fc["id"], title="Predict revenue forecast CSV")
            ws = routes[("GET", "/api/welcome-suggestion")](generate=False)
            self.assertEqual(ws["topic"], "forecast")
            self.assertIn("Philip", ws["heading"])
            self.assertIn("predict", ws["heading"].lower())

            # Node VM checks for clean model popover, eye-only vision, rightward preset flyout & personalized headings
            import shutil
            import subprocess

            node_bin = shutil.which("node")
            assert node_bin is not None
            vm_check = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8').replace(/\nwireEvents\(\);\s*\nbootstrap\(\);\s*$/, '\n');
const noop = () => {};
const els = new Map();
const fakeEl = () => {
  const cls = new Set();
  return {
    classList: {
      add: (...a) => a.forEach((c) => cls.add(c)),
      remove: (...a) => a.forEach((c) => cls.delete(c)),
      toggle: (c, f) => { if (f === undefined) { if (cls.has(c)) cls.delete(c); else cls.add(c); } else if (f) cls.add(c); else cls.delete(c); },
      contains: (c) => cls.has(c),
    },
    dataset: {}, style: {}, value: '', textContent: '', innerHTML: '',
    addEventListener: noop, querySelectorAll: () => [], querySelector: () => null,
    setAttribute: noop, focus: noop,
    getContext: () => ({ clearRect: noop, drawImage: noop, setTransform: noop, fillText: noop }),
  };
};
const ctx = {
  console, setTimeout: () => 0, clearTimeout: noop, setInterval: () => 0, clearInterval: noop,
  requestAnimationFrame: () => 0, cancelAnimationFrame: noop, performance: { now: () => 0 },
  Date, Math, JSON, Array, Object, String, Number, Boolean, RegExp, Error, Promise, Map, Set, URL,
  Image: function(){ this.addEventListener = noop; }, Event: function(){},
  localStorage: { getItem: () => null, setItem: noop, removeItem: noop },
  fetch: async () => ({ ok: true, headers: { get: () => 'application/json' }, json: async () => ({}) }),
  window: { addEventListener: noop, location: { hash: '' }, innerWidth: 1200 },
  document: {
    getElementById: (id) => { if (!els.has(id)) els.set(id, fakeEl()); return els.get(id); },
    querySelectorAll: () => [], querySelector: () => null, addEventListener: noop,
    body: fakeEl(), documentElement: fakeEl(), createElement: fakeEl,
  },
  navigator: { clipboard: { writeText: async () => {} } },
};
ctx.window.window = ctx.window;
const sctx = vm.createContext(ctx);
vm.runInContext(code, sctx, { filename: 'app.js' });
vm.runInContext(`
  state.config = { user_first_name: 'Philip' };
  state.sessions = [{ id: 's1', title: 'Sales forecast predict CSV', mode: 'chat' }];
  const h = pickNextEmptyHeading();
  if (!h.includes('Philip')) throw new Error('Expected personalized name in heading: ' + h);
  state.models = [{
    id: 'm1', name: 'Qwen3-9B.gguf', path: 'D:/models/Qwen3-9B.gguf', quant: 'Q4_K_M',
    size_gb: 5.2, format: 'gguf', runnable: true, supports_vision: true, mmproj_path: 'D:/m.gguf',
    memory_estimate: { total_estimated_gb: 7.5, kv_cache_gb: 1.0, recommended_gpu_layers: 20, status: 'hybrid_ram', label: 'Hybrid GPU+RAM' },
    presets: [{ id: 'p1', name: 'Balanced', temperature: 0.6, min_p: 0.05, ctx_size: 8192, kv_cache_type: 'q8_0', flash_attn: true }],
    active_preset_id: 'p1',
  }];
  renderComposerModelPill();
  const popHtml = $('model-popover-list').innerHTML;
  if (popHtml.includes('popover-item-sub')) throw new Error('Popover should not show 2nd-line model metadata');
  if (popHtml.includes('>Vision<') || popHtml.includes('Vision</span>')) throw new Error('Popover should use eye icon only without Vision text');
  if (!popHtml.includes('vision-eye-icon') || !popHtml.includes('popover-sub-btn')) throw new Error('Expected eye icon and right preset chevron');
  if (popHtml.includes('popover-submenu')) throw new Error('Should not render downward submenu inside popover');
  renderSettingsModels();
  const tblHtml = $('settings-models-tbody').innerHTML;
  if (!tblHtml.includes('vision-eye-icon') || tblHtml.includes('Vision</span>')) throw new Error('Models table should use eye icon only');

  // Mode chooser and empty chat both manage their own slash backgrounds
  showModeChooser();
  if ($('chooser-slash-bg').classList.contains('hidden')) throw new Error('Expected chooser-slash-bg visible');
  state.activeSession = { id: 's1', mode: 'chat' };
  showChatView({ id: 's1', mode: 'chat', title: 'Test' });
  if (!$('chooser-slash-bg').classList.contains('hidden')) throw new Error('Expected chooser-slash-bg hidden in chat view');
  state.messages = [];
  renderMessages();
  if ($('chat-empty-slash-bg').classList.contains('hidden')) throw new Error('Expected empty-chat slash canvas visible');
  state.messages = [{ id: 'm_1', role: 'user', content: 'hi', created_at: '2026-12-29T00:00:00Z' }];
  renderMessages();
  if (!$('chat-empty-slash-bg').classList.contains('hidden')) throw new Error('Expected empty-chat slash canvas hidden once conversation has messages');

  // Plugin collapse state respects card minimization without toggling switch
  state.config.t2i_enabled = true;
  state.collapsedPlugins.t2i = true;
  renderComfyUI();
  if (!$('t2i-plugin-body').classList.contains('hidden')) throw new Error('Expected minimized plugin body hidden even when enabled');
  state.collapsedPlugins.t2i = false;
  renderComfyUI();
  if ($('t2i-plugin-body').classList.contains('hidden')) throw new Error('Expected maximized enabled plugin body visible');

  // Missing non-optional requirement holds toggle with is-warning-hold
  state.comfyui = { installed: false, starting: false, running: false, checkpoints: [], loras: [], requirements: { main_py: { ok: false, label: 'Core' } } };
  renderComfyUI();
  if (!$('cfg-t2i-enabled').classList.contains('is-warning-hold')) throw new Error('Expected warning hold when required setup has missing items');
  if ($('cfg-t2i-enabled').classList.contains('is-setting-up')) throw new Error('Should not spin setting-up shimmer when merely missing setup');
`, sctx);
"""
            vm_res = subprocess.run([node_bin, "-e", vm_check, str(PROJECT_DIR / "ui" / "app.js")], capture_output=True, text=True, timeout=15.0)
            self.assertEqual(vm_res.returncode, 0, msg=vm_res.stderr or vm_res.stdout)

            # Verify shutdown lifecycle stops active runs cleanly and get_default_model_dirs never walks C:\
            from app.config import get_default_model_dirs
            from app.agent import RunState

            dirs = get_default_model_dirs()
            self.assertTrue(len(dirs) >= 1)
            for d in dirs:
                self.assertNotIn(Path(d).resolve(), (Path("C:/").resolve(), Path("C:/Program Files").resolve()))

            s_run = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
            fake_run = RunState(run_id="r_close_test", session_id=s_run["id"], phase="Running...")
            with ctx.agent._lock:
                ctx.agent._runs[fake_run.run_id] = fake_run
            stopped_count = ctx.agent.shutdown_all_runs()
            self.assertEqual(stopped_count, 1)
            self.assertEqual(fake_run.status, "cancelled")
            ctx.shutdown()
            ctx.shutdown()

    def test_session_diffs_review_and_sequential_subagents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj_diff_sub"
            (proj / "src").mkdir(parents=True, exist_ok=True)
            app_txt = proj / "src" / "app.py"
            app_txt.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

            app = create_app(data_dir=root / "appdata")
            routes = _route_map(app)
            ctx = app.state.ctx

            routes[("PATCH", "/api/config")](
                ConfigPatchReq(external_base_url="http://127.0.0.1:9999", require_write_approval=False)
            )
            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="project", project_root=str(proj)))
            sid = sess["id"]

            # 1. Verify researcher sub-agent rejects write_file while coder sub-agent edits & records snapshot diffs
            from app.agent import RunState

            msg1 = ctx.storage.add_message(sid, role="user", content="Update app.py and inspect")
            run1 = RunState(run_id="r_diff1", session_id=sid, user_message_id=msg1["id"])
            ctx.storage.record_file_snapshot(sid, msg1["id"], str(proj), app_txt, "src/app.py")
            app_txt.write_text("alpha\nbeta_v2\ngamma\ndelta\n", encoding="utf-8")

            notes_txt = proj / "notes.md"
            msg2 = ctx.storage.add_message(sid, role="user", content="Run coder sub-agent for notes.md and edit app.py again")
            run2 = RunState(run_id="r_diff2", session_id=sid, user_message_id=msg2["id"])

            # Mock LLM calls for sequential sub-agents (first call invokes read_file/write_file, second returns summary)
            call_seq: list[dict[str, Any]] = []

            def _fake_stream(method: str, url: str, *, json: dict[str, Any], timeout: float = 180.0):
                del method, url, timeout
                call_seq.append(json)
                sys_txt = str((json.get("messages") or [{}])[0].get("content") or "")
                idx = len(call_seq)
                tool_names = [((t.get("function") or {}).get("name")) for t in (json.get("tools") or [])]

                if "Researcher sub-agent" in sys_txt:
                    self.assertNotIn("write_file", tool_names)
                    self.assertNotIn("spawn_subagent", tool_names)
                    if not any(m.get("role") == "tool" for m in (json.get("messages") or [])):
                        return _FakeStreamContext(
                            json_payload={
                                "choices": [
                                    {
                                        "message": {
                                            "role": "assistant",
                                            "content": "",
                                            "tool_calls": [
                                                {
                                                    "id": "sub_c1",
                                                    "type": "function",
                                                    "function": {"name": "read_file", "arguments": '{"path":"src/app.py"}'},
                                                }
                                            ],
                                        }
                                    }
                                ]
                            }
                        )
                    return _FakeStreamContext(sse_lines=['data: {"choices":[{"delta":{"content":"Read app.py cleanly."}}]}', "data: [DONE]"])

                if "Coder sub-agent" in sys_txt:
                    self.assertIn("write_file", tool_names)
                    self.assertNotIn("run_command", tool_names)
                    self.assertNotIn("spawn_subagent", tool_names)
                    if not any(m.get("role") == "tool" for m in (json.get("messages") or [])):
                        return _FakeStreamContext(
                            json_payload={
                                "choices": [
                                    {
                                        "message": {
                                            "role": "assistant",
                                            "content": "",
                                            "tool_calls": [
                                                {
                                                    "id": "sub_c2",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "write_file",
                                                        "arguments": '{"path":"notes.md","content":"line 1\\nline 2\\n"}',
                                                    },
                                                }
                                            ],
                                        }
                                    }
                                ]
                            }
                        )
                    return _FakeStreamContext(sse_lines=['data: {"choices":[{"delta":{"content":"Created notes.md."}}]}', "data: [DONE]"])

                return _FakeStreamContext(sse_lines=['data: {"choices":[{"delta":{"content":"OK"}}]}', "data: [DONE]"])

            with patch("app.agent.httpx.stream", side_effect=_fake_stream):
                ev_r: dict[str, Any] = {"step": 1, "tool": "spawn_subagent", "arguments": {}}
                res_r = ctx.agent._execute_tool(
                    run1,
                    ProjectSandbox(str(proj)),
                    "spawn_subagent",
                    {"role": "researcher", "task": "Read src/app.py", "focus_paths": ["src/app.py"]},
                    event_entry=ev_r,
                )
                self.assertEqual(res_r["status"], "ok")
                self.assertEqual(res_r["role"], "researcher")
                self.assertIn("read_file", res_r["tools_called"])
                self.assertIn("Read app.py cleanly", res_r["summary"])
                self.assertEqual(len(ev_r["sub_events"]), 1)

                # Nested spawn_subagent blocked
                nested_err = ctx.agent._execute_tool(
                    run1,
                    ProjectSandbox(str(proj)),
                    "spawn_subagent",
                    {"role": "coder", "task": "should fail"},
                    allow_subagent=False,
                )
                self.assertIn("disabled", nested_err["error"].lower())

                # Coder sub-agent records snapshot under parent msg2
                ev_c: dict[str, Any] = {"step": 2, "tool": "spawn_subagent", "arguments": {}}
                res_c = ctx.agent._execute_tool(
                    run2,
                    ProjectSandbox(str(proj)),
                    "spawn_subagent",
                    {"role": "coder", "task": "Create notes.md"},
                    event_entry=ev_c,
                )
                self.assertEqual(res_c["status"], "ok")
                self.assertTrue(notes_txt.is_file())

            # Also modify app.py in turn 2 so undo-to-turn-2 restores Turn 1's beta_v2 cleanly
            ctx.storage.record_file_snapshot(sid, msg2["id"], str(proj), app_txt, "src/app.py")
            app_txt.write_text("alpha\nbeta_v3\ngamma\ndelta\nepsilon\n", encoding="utf-8")

            # 2. Check /api/sessions/{id}/changes returns exact + / - counts and diff lines
            ch = routes[("GET", "/api/sessions/{session_id}/changes")](sid)
            self.assertEqual(ch["file_count"], 2)
            self.assertEqual(ch["total_added"], 5)   # app.py (+3 added over alpha/beta/gamma) + notes.md (+2)
            self.assertEqual(ch["total_removed"], 1) # app.py (-1 beta -> beta_v3)
            by_path = {f["path"]: f for f in ch["files"]}
            self.assertEqual(by_path["src/app.py"]["added"], 3)
            self.assertEqual(by_path["src/app.py"]["removed"], 1)
            self.assertEqual(by_path["notes.md"]["added"], 2)
            self.assertTrue(any(ln["type"] == "add" for ln in by_path["src/app.py"]["lines"]))

            # 3. Turn 2 undo preview shows Turn 2 diff only (+2 -1) and Undo reverts app.py to Turn 1's version & removes notes.md
            uprev2 = routes[("GET", "/api/sessions/{session_id}/undo-preview/{message_id}")](sid, msg2["id"])
            self.assertEqual(len(uprev2["affected_files"]), 2)
            self.assertEqual(uprev2["total_added"], 4)   # notes.md (+2) + app.py (+2 vs Turn 1)
            self.assertEqual(uprev2["total_removed"], 1) # app.py (-1 beta_v2 -> beta_v3)

            routes[("POST", "/api/sessions/{session_id}/undo/{message_id}")](
                sid, msg2["id"], UndoSessionReq(revert_files=True)
            )
            self.assertFalse(notes_txt.exists())
            self.assertEqual(app_txt.read_text(encoding="utf-8"), "alpha\nbeta_v2\ngamma\ndelta\n")

            ch_after_undo = routes[("GET", "/api/sessions/{session_id}/changes")](sid)
            self.assertEqual(ch_after_undo["file_count"], 1)
            self.assertEqual(ch_after_undo["total_added"], 2)
            self.assertEqual(ch_after_undo["total_removed"], 1)

            # 4. UI & Guide checks for Review modal, + / - diff bar, and sub-agents
            idx_html = (PROJECT_DIR / "ui" / "index.html").read_text(encoding="utf-8")
            self.assertIn('id="session-changes-bar"', idx_html)
            self.assertIn('id="btn-review-changes"', idx_html)
            self.assertIn('id="changes-review-dialog"', idx_html)
            guide_html = (PROJECT_DIR / "ui" / "guide.html").read_text(encoding="utf-8")
            self.assertIn("Sequential Sub-Agents", guide_html)

            node_bin = shutil.which("node")
            self.assertIsNotNone(node_bin)
            vm_diff_js = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8').replace(/\nwireEvents\(\);\s*\nbootstrap\(\);\s*$/, '\n');
const noop = () => {};
const makeClassList = () => {
  const s = new Set(['hidden']);
  return {
    add: (...c) => c.forEach(x => s.add(x)),
    remove: (...c) => c.forEach(x => s.delete(x)),
    toggle: (x, f) => { if (f === undefined) { if (s.has(x)) s.delete(x); else s.add(x); } else if (f) s.add(x); else s.delete(x); },
    contains: (x) => s.has(x),
  };
};
const elems = {};
const getEl = (id) => {
  if (!elems[id]) elems[id] = { id, value: '', checked: false, innerHTML: '', textContent: '', disabled: false, style: {}, dataset: {}, classList: makeClassList(), setAttribute: noop, getAttribute: () => '', appendChild: noop, focus: noop, querySelector: () => null, querySelectorAll: () => [], addEventListener: noop, getContext: () => ({ clearRect: noop, drawImage: noop, setTransform: noop, fillText: noop }), showModal: function(){ this._open = true; }, close: function(){ this._open = false; } };
  return elems[id];
};
const bt = String.fromCharCode(96);
const ctxObj = {
  testMathSample: [
    "$$x' = \\frac{k \\cdot x}{z + d}, \\quad y' = \\frac{k \\cdot y}{z + d}$$",
    "- $k$ = focal length",
    "$$\\begin{bmatrix} x' \\\\ y' \\end{bmatrix} = \\frac{k}{z+d} \\cdot \\begin{bmatrix} x \\\\ y \\end{bmatrix}$$",
    "Price: $100 dan $50; code: " + bt + "\\frac{1}{2}" + bt
  ].join("\n"),
  window: { addEventListener: noop, location: { origin: 'http://127.0.0.1:8420', hash: '' }, innerWidth: 1280, innerHeight: 800 },
  document: { getElementById: getEl, querySelector: () => null, querySelectorAll: () => [], addEventListener: noop, createElement: () => getEl('dyn_' + Math.random()), body: getEl('body'), documentElement: getEl('html') },
  localStorage: { getItem: () => null, setItem: noop, removeItem: noop },
  fetch: async () => ({ ok: true, headers: { get: () => 'application/json' }, json: async () => ({}) }),
  requestAnimationFrame: () => 0, cancelAnimationFrame: noop, performance: { now: () => 0 }, setTimeout: () => 0, clearTimeout: noop, setInterval: () => 0, clearInterval: noop,
  Image: function(){ this.addEventListener = noop; }, Event: function(){}, navigator: { clipboard: { writeText: async () => {} } },
  console, Array, Object, String, Number, Boolean, RegExp, Error, Promise, Map, Set, URL, URLSearchParams, Math, Date, JSON,
};
ctxObj.window.window = ctxObj.window;
const sctx = vm.createContext(ctxObj);
vm.runInContext(code, sctx, { filename: 'app.js' });
vm.runInContext(`
  state.activeSession = { id: 's1', mode: 'project', project_root: 'D:/proj' };
  state.sessionChanges = { file_count: 1, total_added: 2, total_removed: 1, files: [{ name: 'app.py', path: 'src/app.py', dir: 'D:/proj/src', action: 'modified', added: 2, removed: 1, lines: [{ type: 'add', text: 'x = 1' }, { type: 'del', text: 'x = 0' }] }] };
  renderSessionChangesBar();
  if ($('session-changes-bar').classList.contains('hidden')) throw new Error('Expected session-changes-bar visible');
  if ($('session-changes-added').textContent !== '+2' || $('session-changes-removed').textContent !== '-1') throw new Error('Mismatch +/- totals');
  openChangesReviewDialog(state.sessionChanges, 0);
  if (!$('review-diff-body').innerHTML.includes('is-add')) throw new Error('Expected highlighted diff line in review modal');
  const subParts = formatActivityParts({ tool: 'spawn_subagent', status: 'ok', arguments: { role: 'researcher', task: 'Inspect' }, result: { role: 'researcher', steps_used: 2 } });
  if (!subParts.verb.includes('researcher')) throw new Error('Expected sub-agent role label in activity');
`, sctx);
"""
            vm_res = subprocess.run([node_bin, "-e", vm_diff_js, str(PROJECT_DIR / "ui" / "app.js")], capture_output=True, text=True, timeout=15.0)
            self.assertEqual(vm_res.returncode, 0, msg=vm_res.stderr or vm_res.stdout)

    def test_sidebar_search_single_instance_and_notifications(self) -> None:
        import run as app_run
        import threading as py_threading
        from app.agent import RunState

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = create_app(data_dir=root / "appdata")
            routes = _route_map(app)
            ctx = app.state.ctx

            # 1. Single-instance state read/write & silent HTTP focus activation
            app_run._write_instance_state(
                ctx.paths,
                {"pid": 4242, "port": 8420, "url": "http://127.0.0.1:8420", "mode": "desktop", "hwnd": 0},
            )
            loaded_inst = app_run._read_instance_state(ctx.paths)
            self.assertIsNotNone(loaded_inst)
            self.assertEqual(loaded_inst["pid"], 4242)
            # Clear skips mismatched PID and removes matching PID
            app_run._clear_instance_state(ctx.paths, 9999)
            self.assertTrue(ctx.paths.instance_path.is_file())
            app_run._clear_instance_state(ctx.paths, 4242)
            self.assertFalse(ctx.paths.instance_path.exists())

            app_run._write_instance_state(
                ctx.paths,
                {"pid": 4242, "port": 8420, "url": "http://127.0.0.1:8420", "mode": "desktop", "hwnd": 0},
            )

            class _FakeFocusResp:
                def __enter__(self) -> _FakeFocusResp:
                    return self

                def __exit__(self, *args: object) -> None:
                    return None

                def read(self) -> bytes:
                    return b'{"ok":true,"focused":true}'

            captured_urls: list[str] = []

            def _fake_urlopen(req: Any, timeout: float = 1.0) -> _FakeFocusResp:
                del timeout
                captured_urls.append(str(req.full_url))
                return _FakeFocusResp()

            with patch.object(app_run.urllib.request, "urlopen", side_effect=_fake_urlopen):
                activated = app_run._activate_existing_instance(ctx.paths, retries=2, delay_s=0.01)
                self.assertTrue(activated)
                self.assertEqual(captured_urls, ["http://127.0.0.1:8420/api/window/focus"])

            # Fake DesktopWindowController captures bring_to_front, foreground filter & notifications
            sent_notifs: list[tuple[str, str, str]] = []

            class _FakeWinCtrl:
                def __init__(self, fg: bool = False) -> None:
                    self.window = object()
                    self._fg = fg
                    self.focused_calls = 0

                def is_foreground(self) -> bool:
                    return self._fg

                def bring_to_front(self) -> dict[str, Any]:
                    self.focused_calls += 1
                    return {"ok": True, "focused": True}

                def send_notification(self, title: str, message: str, *, level: str = "info") -> dict[str, Any]:
                    sent_notifs.append((title, message, level))
                    return {"ok": True, "sent": True}

            fake_ctrl = _FakeWinCtrl(fg=False)
            app.state.window_controller = fake_ctrl
            ctx.window_controller = fake_ctrl

            focus_res = routes[("POST", "/api/window/focus")]()
            self.assertTrue(focus_res["focused"])
            self.assertEqual(fake_ctrl.focused_calls, 1)

            test_notif_res = routes[("POST", "/api/notify/test")]()
            self.assertTrue(test_notif_res["sent"])
            self.assertEqual(len(sent_notifs), 1)
            sent_notifs.clear()

            # 2. Windows desktop notifications trigger on agent completed, error, awaiting_approval (skipped on cancelled & background+fg)
            sess = routes[("POST", "/api/sessions")](CreateSessionReq(mode="chat"))
            sid = sess["id"]
            ctx.storage.update_session(sid, title="Auth Bug Fix")

            run_ok = RunState(run_id="r_notif_ok", session_id=sid)
            ctx.agent._finalize_run(run_ok, sid, status="completed", content="**Done:** Fixed login flow.")
            self.assertEqual(len(sent_notifs), 1)
            self.assertEqual(sent_notifs[0][0], "Finished: Auth Bug Fix")
            self.assertIn("Fixed login flow", sent_notifs[0][1])
            self.assertEqual(sent_notifs[0][2], "info")

            # Background mode suppresses when window is foreground
            fake_ctrl._fg = True
            run_fg = RunState(run_id="r_notif_fg", session_id=sid)
            ctx.agent._finalize_run(run_fg, sid, status="completed", content="Silent while looking")
            self.assertEqual(len(sent_notifs), 1)

            # Always mode sends even when foreground; cancelled never sends
            routes[("PATCH", "/api/config")](ConfigPatchReq(desktop_notifications="always"))
            run_always = RunState(run_id="r_notif_always", session_id=sid)
            ctx.agent._finalize_run(run_always, sid, status="error", content="Boom", error="Engine offline")
            self.assertEqual(len(sent_notifs), 2)
            self.assertEqual(sent_notifs[1][0], "Error: Auth Bug Fix")
            self.assertEqual(sent_notifs[1][2], "error")

            run_cancel = RunState(run_id="r_notif_cancel", session_id=sid)
            ctx.agent._finalize_run(run_cancel, sid, status="cancelled", content="Stopped")
            self.assertEqual(len(sent_notifs), 2)

            # Awaiting approval notification
            run_wait = RunState(run_id="r_notif_wait", session_id=sid)
            with ctx.agent._lock:
                ctx.agent._runs[run_wait.run_id] = run_wait
            wait_box: list[bool] = []
            t = py_threading.Thread(
                target=lambda: wait_box.append(ctx.agent._wait_for_approval(run_wait, "run_command", {"command": "pytest"})),
                daemon=True,
            )
            t.start()
            for _ in range(30):
                if len(sent_notifs) >= 3:
                    break
                time.sleep(0.02)
            ctx.agent.resolve_approval(run_wait.run_id, True)
            t.join(timeout=2.0)
            self.assertEqual(wait_box, [True])
            self.assertEqual(len(sent_notifs), 3)
            self.assertEqual(sent_notifs[2][2], "warning")
            self.assertIn("run_command", sent_notifs[2][1])

            # Off mode disables notifications completely
            routes[("PATCH", "/api/config")](ConfigPatchReq(desktop_notifications="off"))
            run_off = RunState(run_id="r_notif_off", session_id=sid)
            ctx.agent._finalize_run(run_off, sid, status="completed", content="Muted")
            self.assertEqual(len(sent_notifs), 3)

            # WinRT Toast builder & DesktopWindowController dispatch (mocked subprocess, zero real popups)
            real_ctrl = DesktopWindowController(object(), frameless=True)
            xml_str = real_ctrl._build_toast_xml("A & B <Test>", "Done > 100%", icon_path=None)
            self.assertIn("A &amp; B &lt;Test&gt;", xml_str)
            self.assertIn("Done &gt; 100%", xml_str)

            class _FakePsRes:
                def __init__(self, rc: int, out: str) -> None:
                    self.returncode = rc
                    self.stdout = out
                    self.stderr = ""

            with (
                patch.object(real_ctrl, "flash_window"),
                patch.object(real_ctrl, "_ensure_toast_aumid", return_value=None),
                patch.object(real_ctrl, "is_windows_banner_likely_active", return_value=True),
                patch("app.window_control.query_windows_notification_state", return_value=5),
                patch("app.window_control.subprocess.run", return_value=_FakePsRes(0, "Setting=0\n")),
            ):
                toast_res = real_ctrl.send_notification("Alternatives", "WinRT active", wait=True)
                self.assertTrue(toast_res["sent"])
                self.assertEqual(toast_res["channel"], "winrt_toast")

            with (
                patch.object(real_ctrl, "flash_window"),
                patch.object(real_ctrl, "_ensure_toast_aumid", return_value=None),
                patch.object(real_ctrl, "is_windows_banner_likely_active", return_value=False),
                patch.object(real_ctrl, "_show_floating_toast", return_value=True) as fl_mock,
                patch("app.window_control.query_windows_notification_state", return_value=5),
                patch("app.window_control.subprocess.run", return_value=_FakePsRes(0, "Setting=0\n")),
            ):
                fl_res = real_ctrl.send_notification("Alternatives", "AtlasOS floating toast", wait=True)
                self.assertTrue(fl_res["sent"])
                self.assertEqual(fl_res["channel"], "floating_toast")
                fl_mock.assert_called_once()

            with (
                patch.object(real_ctrl, "flash_window"),
                patch.object(real_ctrl, "_ensure_toast_aumid", return_value=None),
                patch.object(real_ctrl, "is_windows_banner_likely_active", return_value=True),
                patch.object(real_ctrl, "_show_floating_toast", return_value=False),
                patch("app.window_control.subprocess.run", return_value=_FakePsRes(0, "Setting=1\n")),
            ):
                dis_res = real_ctrl.send_notification("Alternatives", "Blocked", wait=True)
                self.assertFalse(dis_res["sent"])
                self.assertEqual(dis_res["reason"], "windows_disabled")

            with (
                patch.object(real_ctrl, "flash_window"),
                patch.object(real_ctrl, "_ensure_toast_aumid", return_value=None),
                patch.object(real_ctrl, "is_windows_banner_likely_active", return_value=True),
                patch.object(real_ctrl, "_show_floating_toast", return_value=False),
                patch("app.window_control.subprocess.run", side_effect=OSError("no ps")),
                patch.object(real_ctrl, "_send_balloon_fallback", return_value={"ok": True, "sent": True, "channel": "balloon_fallback"}) as fb_mock,
            ):
                fb_res = real_ctrl.send_notification("Alternatives", "Fallback", wait=True)
                self.assertTrue(fb_res["sent"])
                self.assertEqual(fb_res["channel"], "balloon_fallback")
                fb_mock.assert_called_once()

            iss_txt = (PROJECT_DIR / "installer" / "alternatives.iss").read_text(encoding="utf-8")
            self.assertIn('AppUserModelID: "Alternatives.Desktop"', iss_txt)

            # 3. HTML, Guide, and Sidebar Search + LaTeX Math VM verification
            idx_html = (PROJECT_DIR / "ui" / "index.html").read_text(encoding="utf-8")
            self.assertIn('id="sidebar-search-input"', idx_html)
            self.assertIn('id="btn-sidebar-search-clear"', idx_html)
            self.assertIn('id="cfg-desktop-notifications"', idx_html)
            self.assertNotIn('id="btn-test-notification"', idx_html)
            guide_html = (PROJECT_DIR / "ui" / "guide.html").read_text(encoding="utf-8")
            self.assertIn("Sidebar Search, Single Instance &amp; Windows Alerts", guide_html)

            node_bin = shutil.which("node")
            self.assertIsNotNone(node_bin)
            vm_search_js = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8').replace(/\nwireEvents\(\);\s*\nbootstrap\(\);\s*$/, '\n');
const noop = () => {};
const makeClassList = () => {
  const s = new Set();
  return {
    add: (...c) => c.forEach(x => s.add(x)),
    remove: (...c) => c.forEach(x => s.delete(x)),
    toggle: (x, f) => { if (f === undefined) { if (s.has(x)) s.delete(x); else s.add(x); } else if (f) s.add(x); else s.delete(x); },
    contains: (x) => s.has(x),
  };
};
const elems = {};
const getEl = (id) => {
  if (!elems[id]) elems[id] = { id, value: '', checked: false, innerHTML: '', textContent: '', disabled: false, style: {}, dataset: {}, classList: makeClassList(), setAttribute: noop, getAttribute: () => '', appendChild: noop, focus: noop, select: noop, querySelector: () => null, querySelectorAll: () => [], addEventListener: noop, getContext: () => ({ clearRect: noop, drawImage: noop, setTransform: noop, fillText: noop }) };
  return elems[id];
};
const bt = String.fromCharCode(96);
const ctxObj = {
  testMathSample: [
    "$$x' = \\frac{k \\cdot x}{z + d}, \\quad y' = \\frac{k \\cdot y}{z + d}$$",
    "- $k$ = focal length",
    "$$\\begin{bmatrix} x' \\\\ y' \\end{bmatrix} = \\frac{k}{z+d} \\cdot \\begin{bmatrix} x \\\\ y \\end{bmatrix}$$",
    "Price: $100 dan $50; code: " + bt + "\\frac{1}{2}" + bt
  ].join("\n"),
  window: { addEventListener: noop, location: { origin: 'http://127.0.0.1:8420', hash: '' }, innerWidth: 1280, innerHeight: 800 },
  document: { getElementById: getEl, querySelector: () => null, querySelectorAll: () => [], addEventListener: noop, createElement: () => getEl('dyn_' + Math.random()), body: getEl('body'), documentElement: getEl('html') },
  localStorage: { getItem: () => null, setItem: noop, removeItem: noop },
  fetch: async () => ({ ok: true, headers: { get: () => 'application/json' }, json: async () => ({}) }),
  requestAnimationFrame: () => 0, cancelAnimationFrame: noop, performance: { now: () => 0 }, setTimeout: () => 0, clearTimeout: noop, setInterval: () => 0, clearInterval: noop,
  Image: function(){ this.addEventListener = noop; }, Event: function(){}, navigator: { clipboard: { writeText: async () => {} } },
  console, Array, Object, String, Number, Boolean, RegExp, Error, Promise, Map, Set, URL, URLSearchParams, Math, Date, JSON,
};
ctxObj.window.window = ctxObj.window;
const sctx = vm.createContext(ctxObj);
vm.runInContext(code, sctx, { filename: 'app.js' });
vm.runInContext(`
  state.config = { project_folders: {} };
  state.sessions = [
    { id: 'c1', mode: 'chat', title: 'Pinned OAuth Flow', pinned: true, updated_at: 10 },
    { id: 'c2', mode: 'chat', title: 'Grocery Notes', pinned: false, updated_at: 8 },
    { id: 'p1', mode: 'project', project_root: 'D:/repo/alpha', title: 'Fix Auth Token', pinned: false, updated_at: 9 },
    { id: 'p2', mode: 'project', project_root: 'D:/repo/alpha', title: 'CSS Cleanup', pinned: false, updated_at: 7 },
  ];
  state.collapsedProjects = { [normalizeProjectKey('D:/repo/alpha')]: true };
  state.sidebarSearchQuery = 'auth';
  renderSessions();
  const html = $('session-list').innerHTML;
  if (!html.includes('Pinned OAuth Flow')) throw new Error('Expected matching pinned chat');
  if (!html.includes('Fix Auth Token')) throw new Error('Expected matching collapsed project child when searching');
  if (html.includes('Grocery Notes') || html.includes('CSS Cleanup')) throw new Error('Non-matching sessions should be filtered out');

  state.sidebarSearchQuery = 'zzznomatch';
  renderSessions();
  if (!$('session-list').innerHTML.includes('No matching conversations')) throw new Error('Expected empty search message');

  clearSidebarSearch();
  if (state.sidebarSearchQuery !== '') throw new Error('Expected cleared search query');

  const mHtml = renderMarkdown(testMathSample);
  if (!mHtml.includes('class="math-block"') || !mHtml.includes('class="math-frac"') || !mHtml.includes('math-frac-num')) {
    throw new Error('Expected rendered LaTeX fraction block in markdown: ' + mHtml);
  }
  if (!mHtml.includes('is-bmatrix') || !mHtml.includes('math-inline') || mHtml.includes('#39;')) {
    throw new Error('Expected rendered bmatrix and inline math without split entities: ' + mHtml);
  }
  if (!mHtml.includes('$100 dan $50')) {
    throw new Error('Currency dollar values must not be treated as math: ' + mHtml);
  }
  const literalFrac = String.fromCharCode(92) + 'frac{1}{2}';
  if (!mHtml.includes('<code>' + literalFrac + '</code>')) {
    throw new Error('Inline code backticks must stay literal code: ' + mHtml);
  }
`, sctx);
"""
            vm_res = subprocess.run([node_bin, "-e", vm_search_js, str(PROJECT_DIR / "ui" / "app.js")], capture_output=True, text=True, timeout=15.0)
            self.assertEqual(vm_res.returncode, 0, msg=vm_res.stderr or vm_res.stdout)


if __name__ == "__main__":
    unittest.main()
