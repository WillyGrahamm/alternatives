# Privacy Policy

`alternatives` is a local-first desktop AI workspace built to run offline and keep your data on your own computer.

## 1. Local Data Storage
All application state stays locally on your machine under `%LOCALAPPDATA%\Alternatives` (unless you customize folder paths inside Settings):
- **Conversations & Attachments:** stored locally in `history.db` and `uploads/`.
- **Settings & Model Registry:** stored locally in `config.json`.
- **Logs & Startup Cache:** stored locally in `logs/` and `startup_cache.json`.
- **Isolated Plugin Runtimes:** optional virtual environments stored in `runtime/`, `audio_runtime/`, `stt_runtime/`, `browser_runtime/`, and `forecast_runtime/`.

## 2. Zero Telemetry or Analytics
- `alternatives` does **not** include telemetry, usage tracking, crash-reporting beacons, ads, or account sign-ins.
- No prompts, project files, voice clips, images, or model paths are sent to `alternatives` authors or any analytics server.

## 3. Optional Network Connections
Outbound network traffic happens **only** when you explicitly trigger or configure an online feature:
- Downloading `llama.cpp` or ComfyUI release links opened by you.
- Creating optional isolated Python virtual environments (`pip install` from PyPI) or first-run Hugging Face model downloads configured by you.
- Using the **Web Browser** plugin through your active AI assistant (queries DuckDuckGo / Bing / Wikipedia or URLs you ask it to open).
- Connecting a remote **External URL** (such as Google Colab or your own self-hosted server). When you enter a remote URL, requests go directly to the endpoint you supplied and are governed by that host's privacy policy.

## 4. Deleting Your Data
You can erase uploaded temporary files and logs under **Settings -> Storage & Cache**, permanently delete archived chats under **Settings -> Archive**, or remove `%LOCALAPPDATA%\Alternatives` completely from Windows at any time.
