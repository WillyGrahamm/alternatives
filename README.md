# alternatives

An all-around native Windows AI workspace bringing local models, coding projects, images, speech, web tools, and time-series forecasting together without the clutter.

Official binary releases are published on the [**GitHub Releases**](https://github.com/WillyGrahamm/alternatives/releases) page under the [All Rights Reserved End-User License Agreement](LICENSE).

## Key Features
- **Chat Only & Sandboxed Project Mode:** Chat privately with attached `.txt`, `.md`, `.pdf`, audio, and vision (`mmproj`) files, or isolate agent file/shell tools strictly inside one selected project folder (`ProjectSandbox`) with interactive approval gates, stacked message queueing, sidebar search (`Ctrl+K`), branching, pre-turn file snapshots, per-file `+ / -` diff tracking with a `Review` modal, and Safe Undo revert.
- **Sequential Sub-Agents (Single Active Model):** In Project Mode, the assistant can delegate focused subtasks across `researcher` (read/search), `coder` (isolated edits), and `reviewer` (read + verification tests) roles sequentially using the same single loaded model with zero extra VRAM overhead.
- **In-Place Model Registry & Presets:** Index `.gguf` weights directly from disk without copying files, auto-pair `mmproj` vision adapters, inspect VRAM/RAM fit estimates, and switch named per-model presets (`temperature`, `min_p`, `repeat_penalty`, `ctx_size`, `kv_cache_type`, `flash_attn`, `n_gpu_layers`, `reasoning_effort`).
- **Rich Markdown & LaTeX Math Rendering:** Built-in offline math typography for display (`$$...$$`) and inline (`$...$`) equations, stacked fractions (`\frac`), matrices (`bmatrix`, `pmatrix`), roots, and code blocks.
- **Modular Plugins & Smart Memory Handoff:**
  - **Text to Image (ComfyUI):** Index Checkpoints & LoRAs in place with per-LoRA weights, persistent AI Image Rules, prompt enhancement, or standalone `@comfy`.
  - **Text to Audio & Audio to Text:** Windows built-in voice fallback, isolated AppData Python environments, remote Colab/HTTP URL support, waveform scrubbing, `@audio`/`@stt`, and AI emotion parameters.
  - **Text Embedding, Time-Series Prediction & Web Browser:** Local GGUF embeddings, local/Colab time-series forecasting with charts & quantiles, and built-in web search/reading plus optional Playwright browser automation.
- **Native Windows Desktop Experience:** Single-instance window redirect, native Windows alerts (WinRT toast, taskbar highlight, floating fallback banner for custom Windows setups, and subtle sound chime), and clean local storage in `%LOCALAPPDATA%\Alternatives`.

## Download & Quick Start (Windows 10 / 11 x64)
1. Download the latest release from [**Releases**](https://github.com/WillyGrahamm/alternatives/releases):
   - **`alternatives-setup.exe`** (Windows x64 installer, recommended), or
   - **`alternatives-v1.0.0-win64-portable.zip`** (portable archive: extract and run `alternatives.exe`).
2. Verify file integrity optionally using **`SHA256SUMS.txt`**.
3. Open **Settings -> GPU & Engine** to download `llama-server.exe` for your hardware (or configure an external/Colab OpenAI-compatible URL).
4. Open **Models** to register your `.gguf` model files and start a session.

## Documentation & Policies
- **In-App Guide:** Click any `?` button inside the application to open the built-in offline documentation.
- **License & EULA:** [Custom EULA (All Rights Reserved)](LICENSE)
- **Privacy Policy:** [PRIVACY.md](PRIVACY.md)
- **Terms of Use:** [TERMS.md](TERMS.md)
- **Security Policy:** [SECURITY.md](SECURITY.md)
