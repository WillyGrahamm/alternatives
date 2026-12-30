# alternatives

Minimalist Windows desktop studio and project agent for running local `.gguf` models, ComfyUI workflows, speech tools, embeddings, web search, and time-series forecasting without bloat.

<p align="center">
  <img src=".github/alternatives-showcase.gif" alt="alternatives desktop showcase" width="100%" />
</p>

> [!WARNING]
> **Windows SmartScreen Notice:** The prebuilt `.exe` and Windows installer are not yet signed with a paid Code Signing certificate. On launch, Windows Defender SmartScreen may flag the file as an unrecognized app, mark it as potentially suspicious, or advise against running it. You can verify checksums against [`SHA256SUMS.txt`](https://github.com/WillyGrahamm/alternatives/releases/latest) (or review and run directly from source below), then choose **More info -> Run anyway** if you trust the build.

## Quick Start
1. Download [`alternatives-setup.exe`](https://github.com/WillyGrahamm/alternatives/releases/latest) (installer) or the portable `.zip` from [**GitHub Releases**](https://github.com/WillyGrahamm/alternatives/releases).
2. Open the app and confirm `llama-server.exe` (or an external/Colab OpenAI-compatible URL) in **Settings -> GPU & Engine**.
3. Register your `.gguf` models directly from disk in **Models** and start in **Chat Only** or **Project Mode**.

## Highlights
- **Private & Project Modes:** Standard document/vision/audio chat or single-folder `ProjectSandbox` with approval prompts and Safe Undo snapshots.
- **In-Place Models & Presets:** Zero duplicate model copies, auto-paired `mmproj`, VRAM/RAM fit estimates, and named presets.
- **Modular Plugins:** Optional ComfyUI (`@comfy`), TTS (`@audio`), STT (`@stt`), Text Embeddings, Time-Series Prediction, and Web Tools with memory handoff.
- **Clean Desktop UX:** Single-instance window, sequential sub-agents on one active model, stacked queue, `Ctrl+K` search, and LaTeX math rendering.

## Run & Build from Source
Requirements: Windows with Python 3.11+ (Cython + GCC for compiled `.pyd` stages).

```powershell
pip install -r requirements.txt
python run.py           # Frameless desktop app
python run.py --browser # Open in browser
```

Run tests or package releases:
```powershell
python -u -m unittest discover -s tests -p "test_*.py" -v
powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
powershell -ExecutionPolicy Bypass -File .\build_installer.ps1
```

<details>
<summary>Detailed Feature & Plugin Breakdown</summary>

- **Workspace & Project Control:** Sidebar search (`Ctrl+K`), folder pin/rename/delete, conversation branching, pre-turn file snapshots, per-file `+ / -` diffs with a `Review` modal, Safe Undo revert, and queued follow-ups while generating.
- **Sequential Sub-Agents:** In Project Mode, `researcher`, `coder`, and `reviewer` subtasks run sequentially over the same loaded LLM without extra VRAM allocation.
- **Model Presets & Math:** Per-model saved presets cover `temperature`, `min_p`, `repeat_penalty`, `ctx_size`, `kv_cache_type`, `flash_attn`, `n_gpu_layers`, and `reasoning_effort`. Responses render display/inline LaTeX math (`\frac`, `bmatrix`, `pmatrix`, roots) offline.
- **Text to Image (ComfyUI):** Index Checkpoints & LoRAs in place, customize per-LoRA weights and persistent AI Image Rules, or trigger `@comfy` directly.
- **Audio & Speech:** Windows built-in TTS fallback, isolated Python runtimes, Colab/HTTP endpoints, waveform player, `@audio` / `@stt`, and emotion auto-directing (`emotion`, `exaggeration`, `cfg_weight`).
- **Embeddings, Forecasting & Web:** Local GGUF embeddings for project search, time-series forecasting with charts & quantiles, multi-engine web search (DuckDuckGo / Bing / Wikipedia fallback), and isolated Playwright automation.
- **Desktop Storage & Alerts:** Single-instance focus redirect, WinRT/floating completion alerts, taskbar highlight, subtle chime, and AppData storage in `%LOCALAPPDATA%\Alternatives`.

</details>

## Documentation & Policies
- **In-App Guide:** Click any `?` icon (or `/guide`) for presets, ComfyUI details, and troubleshooting.
- **License & Policies:** [Custom EULA (All Rights Reserved)](LICENSE) | [Policies (Terms, Privacy & Security)](POLICIES.md)

## Support the Project
If you find **alternatives** helpful in your workflow, consider supporting future development on [Ko-fi (ko-fi.com/wg009)](https://ko-fi.com/wg009).
