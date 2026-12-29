<p align="center">
  <img src=".github/gitv1.png" alt="alternatives banner" width="100%" />
</p>

# alternatives

Minimalist Windows desktop studio and project agent for running local `.gguf` AI models, ComfyUI workflows, speech synthesis, transcription, embeddings, web tools, and time-series forecasting without Ollama bloat.

<p align="center">
  <img src=".github/alternatives-showcase.gif" alt="alternatives desktop showcase" width="100%" />
</p>

## Key Features
- **Chat Only & Sandboxed Project Mode:** Chat privately with `.txt`, `.md`, `.pdf`, audio, and vision (`mmproj`) attachments, or grant scoped file/terminal access inside a single selected project folder (`ProjectSandbox`) with approval prompts, stacked message queueing, sidebar search (`Ctrl+K`), conversation branching, pre-turn file snapshots, per-file `+ / -` diff tracking with a `Review` modal, and Safe Undo revert.
- **Sequential Sub-Agents (Single Active Model):** In Project Mode, the assistant can delegate focused subtasks (`researcher`, `coder`, `reviewer`) sequentially using the same loaded model without consuming extra VRAM.
- **In-Place Model Registry & Presets:** Index `.gguf` models directly from disk (no duplicate file copies), auto-pair `mmproj` adapters, estimate VRAM/RAM fit, and save named per-model presets (`temperature`, `min_p`, `repeat_penalty`, `ctx_size`, `kv_cache_type`, `flash_attn`, `n_gpu_layers`, `reasoning_effort`).
- **Rich Markdown & LaTeX Math Rendering:** Built-in offline math typography for display (`$$...$$`) and inline (`$...$`) equations, stacked fractions (`\frac`), matrices (`bmatrix`, `pmatrix`), roots, and syntax-safe code blocks.
- **Modular Plugins & Memory Handoff:**
  - **Text to Image (ComfyUI):** Index existing Checkpoints & LoRAs in place, customize per-LoRA weights and persistent AI Image Rules, enhance prompts, or run `@comfy` standalone.
  - **Text to Audio & Audio to Text:** Windows built-in voice fallback, isolated Python runtimes with package verification, Colab/HTTP URLs, waveform player, `@audio`/`@stt`, and AI emotion auto-directing (`emotion`, `exaggeration`, `cfg_weight`).
  - **Text Embedding, Time-Series Prediction & Web Browser:** Local GGUF embeddings for semantic search, local/Colab time-series forecasting with PNG charts & quantiles, resilient web search (DuckDuckGo / Bing / Wikipedia fallback), and optional isolated Playwright automation invoked by your active chat AI.
- **Native Windows Desktop Experience & Local AppData Storage:** Single-instance window redirect, native Windows alerts (WinRT toast, taskbar highlight, floating fallback card, and subtle chime), and local data cleanly stored in `%LOCALAPPDATA%\Alternatives`.

## Quick Start (Prebuilt Releases)
1. Download the latest release ([`alternatives-setup.exe`](https://github.com/WillyGrahamm/alternatives/releases/latest) or portable `.zip`) from the [**GitHub Releases**](https://github.com/WillyGrahamm/alternatives/releases) page.
2. Run the installer (or extract the portable `.zip` and open `alternatives.exe`).
3. In **Settings -> GPU & Engine**, confirm or download `llama-server.exe` (or connect a remote/Colab OpenAI-compatible URL), then register your `.gguf` models in **Models**.

## Run From Source (Developers)
Requirements: Python 3.11+ on Windows (with Cython + GCC if compiling native `.pyd` extensions).
```powershell
pip install -r requirements.txt
python run.py           # Open frameless desktop app
python run.py --browser # Open in default web browser
```

Run automated tests:
```powershell
python -u -m unittest discover -s tests -p "test_*.py" -v
```

## Build Portable Executable & Windows Installer
Build portable `.exe` (`dist\alternatives\alternatives.exe` with compiled C `.pyd` modules via `build_c_stage.py`):
```powershell
powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
```

Build standalone Windows Installer (`installer_out\alternatives-setup.exe`, requires [Inno Setup 6](https://jrsoftware.org/isdl.php)):
```powershell
powershell -ExecutionPolicy Bypass -File .\build_installer.ps1
```

## Documentation & Policies
- **In-App Guide:** Click any `?` icon inside the app (or open `/guide`) for presets, ComfyUI internals, and troubleshooting playbooks.
- **License & EULA:** [Custom EULA (All Rights Reserved)](LICENSE)
- **Terms, Privacy & Security:** [POLICIES.md](POLICIES.md)
