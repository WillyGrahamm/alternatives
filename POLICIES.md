# Policies (Terms of Use, Privacy & Security)

Unified documentation covering **Terms of Use**, **Privacy Policy**, and **Security Policy** for **alternatives** (`All Rights Reserved` under [LICENSE](LICENSE)).

---

## 1. Terms of Use

By downloading, installing, compiling, or using `alternatives`, you agree to the following terms:

### 1.1 Interface Facilitator Only & Non-Involvement Disclaimer
- `alternatives` is strictly a **passive, local user-interface and orchestration facilitator**. It operates exclusively on your computer (and optional user-specified remote endpoints) and does not host, filter, curate, supervise, or control any prompts, datasets, code, media, or external actions you initiate.
- Everything created, generated, modified, or executed using `alternatives` is initiated solely by you. **The authors, maintainers, and contributors assume zero involvement and zero liability** in any disputes, legal claims, regulatory inquiries, copyright or licensing violations, data loss, hardware strain, or third-party damages arising from what you generate or run with this interface.
- You are **explicitly warned to use this software wisely, ethically, and lawfully**, verify permissions in every folder you expose, and inspect all outputs before relying on or sharing them.

### 1.2 Proprietary License, Anti-Rebrand Rules & Warranty Disclaimer
- `alternatives` is proprietary, **All Rights Reserved** software governed by the [End-User License Agreement (LICENSE)](LICENSE). It is **not** released under an open-source MIT license.
- Free personal and internal non-commercial use of official unmodified builds is permitted. Rebranding, renaming, modifying the interface, selling, monetizing, or redistributing modified copies without prior written permission is strictly prohibited.
- THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED. Authors and contributors are not liable for any damages, hardware load, data loss, or unexpected behavior arising from running local or remote AI models, generated outputs, or shell commands.

### 1.3 Local System Actions & Project Mode
- **Project Mode** allows the AI assistant to inspect, create, edit, and execute shell commands strictly inside the project directory you select.
- Always keep file-write and command-approval prompts enabled in **Settings** when working on important directories, and keep backups of critical code or files.

### 1.4 Third-Party Models & External Services
- `alternatives` is solely an interface layer; it does not distribute AI model weights or train models.
- You are solely responsible for complying with the licenses, usage terms, and applicable laws governing any third-party weights (GGUF LLMs, Stable Diffusion / LoRA checkpoints, TTS / Whisper models, TimesFM / Chronos time-series checkpoints) or remote APIs (such as Google Colab endpoints) you connect.

### 1.5 AI Output Responsibility
- Outputs produced by local LLMs, Text to Image, Text to Audio, Audio to Text, Time-Series Prediction, or Web Browser tools may be inaccurate or unexpected. Verify code, commands, predictions, facts, and media before relying on them in production or public distribution.

---

## 2. Privacy Policy

`alternatives` is a local-first desktop AI workspace built to run offline and keep your data on your own computer.

### 2.1 Local Data Storage
All application state stays locally on your machine under `%LOCALAPPDATA%\Alternatives` (unless you customize folder paths inside Settings):
- **Conversations & Attachments:** stored locally in `history.db` and `uploads/`.
- **Settings & Model Registry:** stored locally in `config.json`.
- **Logs & Startup Cache:** stored locally in `logs/` and `startup_cache.json`.
- **Isolated Plugin Runtimes:** optional virtual environments stored in `runtime/`, `audio_runtime/`, `stt_runtime/`, `browser_runtime/`, and `forecast_runtime/`.

### 2.2 Zero Telemetry or Analytics
- `alternatives` does **not** include telemetry, usage tracking, crash-reporting beacons, ads, or account sign-ins.
- No prompts, project files, voice clips, images, or model paths are sent to `alternatives` authors or any analytics server.

### 2.3 Optional Network Connections
Outbound network traffic happens **only** when you explicitly trigger or configure an online feature:
- Downloading `llama.cpp` or ComfyUI release links opened by you.
- Creating optional isolated Python virtual environments (`pip install` from PyPI) or first-run Hugging Face model downloads configured by you.
- Using the **Web Browser** plugin through your active AI assistant (queries DuckDuckGo / Bing / Wikipedia or URLs you ask it to open).
- Connecting a remote **External URL** (such as Google Colab or your own self-hosted server). When you enter a remote URL, requests go directly to the endpoint you supplied and are governed by that host's privacy policy.

### 2.4 Deleting Your Data
You can erase uploaded temporary files and logs under **Settings -> Storage & Cache**, permanently delete archived chats under **Settings -> Archive**, or remove `%LOCALAPPDATA%\Alternatives` completely from Windows at any time.

---

## 3. Security Policy

### 3.1 Built-in Safety Boundaries
`alternatives` includes several safeguards for local AI workflows:
- **Project Mode Sandbox (`ProjectSandbox`):** filesystem inspection, edits, and tool commands are confined to the active session's authorized `project_root` via canonical `os.path.realpath` checks.
- **User Approval Gates:** `write_file`, `edit_file`, and `run_command` can require explicit interactive confirmation in the UI before executing, and pre-edit file snapshots support safe revert on Undo.
- **Web SSRF Guard:** private IP ranges, loopback addresses (`127.0.0.1`, `localhost`), and `.local` / `.internal` hostnames are blocked in Web Browser tools unless explicitly enabled in Settings.
- **Isolated Plugin Environments:** heavy Python runtimes (Text to Audio, Audio to Text, Interactive Browser) live in dedicated virtual environments separate from the desktop executable.

### 3.2 Reporting a Vulnerability
If you discover a sandbox escape, command-execution bypass, SSRF issue, or other security vulnerability:
1. Please do **not** publish exploit details publicly before a fix is available.
2. Open a private security advisory on GitHub (under the repository **Security -> Advisories** tab) or contact the maintainers with clear reproduction steps.
