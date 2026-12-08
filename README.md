# ClipForge

**ClipForge** is a local, portable Windows desktop app for turning raw gaming clips into clean highlight montages — with **Arabic + English** speech recognition, **Visual HUD/OCR & Qwen2.5-VL Vision AI** highlight detection, configurable **Montage Modes**, multi-highlight auto-splitting, fast keyboard review, smooth transitions, and balanced game/voice audio (no background music).

Everything runs 100% locally on your PC: no cloud uploads, no accounts, and no global Python, FFmpeg, or CUDA installation required for the portable bundle.

---

## Features

- **Arabic + English Local Whisper (`faster-whisper`)**: Transcribes game comms in Gulf, Egyptian, Levantine, MSA Arabic, and English completely offline (defaulting to **`large-v3-turbo`**), with RTL Arabic transcript rendering and built-in + customizable hype keywords.
- **2-Stage Visual + Audio Highlight Pipeline**:
  - **Stage 1 — Fast Visual HUD/OCR + Audio Spikes (`RapidOCR` + `OpenCV`)**: Scans gameplay frames for HUD kill feeds, damage/elimination banners, score spikes, and static menu screens alongside audio-spike detection, then runs Whisper transcription before unloading Whisper to free VRAM.
  - **Stage 2 — Local Vision AI Judge (`Qwen2.5-VL-3B` / `Qwen2.5-VL-7B` via `llama-server`)**: Inspects candidate gameplay moments visually using a bundled Vulkan-accelerated `llama.cpp` sidecar (`bin/llama/`), scoring plays, verifying action vs. menus, and generating short moment summaries.
- **Montage Modes & Multi-Highlight Splitting**: Switch between **Balanced (Plays + Funny Reactions)**, **Funny Voice / Squad Moments**, and **Pure Gameplay Skill** right from the toolbar or Settings. Long videos with multiple highlights automatically split into `#1`, `#2`, ... montage segments, and weak/boring clips below **Min Highlight Score** can be auto-skipped.
- **Fast Review & `+ Add Segment` (`Ctrl+D`)**: Preview clips with a visual waveform (amber audio spikes + cyan visual HUD/OCR markers), drag In/Out handles or tap keyboard shortcuts, or press **`Ctrl+D`** / **`+ Add Segment`** to duplicate a clip into an extra custom-trimmed segment.
- **Clean Montage Export**: Stitches kept clips into a single MP4 with configurable transitions (**Hard Cut**, **Crossfade**, **Fade to Black**), per-clip **volume leveling** (`loudnorm`), hardware encoding (**NVENC** / **AMF** / **QSV** with automatic `libx264` CPU fallback), and **no added music**.
- **Fully Portable**: Settings (`settings.json`), downloaded Whisper & Vision AI models (`models/`), thumbnails/cache (`cache/`), and bundled `ffmpeg.exe`, `ffprobe.exe`, and `bin/llama/` all live inside the ClipForge folder.

---

## Quick Start

### Option 1: Portable Windows App (Zero-Install)

1. Download **`ClipForge-v2.0.0-Windows-Portable.zip`** from **[GitHub Releases](https://github.com/AFalsharif/ClipForge/releases/latest)**.  
   *(Prebuilt binaries are published in GitHub Releases rather than Git commits due to GitHub's 100 MB file size limit; developers can also build `dist\ClipForge\` locally via `.\build\build_portable.ps1`.)*
2. **Extract All** (`ClipForge\`) anywhere on your Windows PC and double-click **`ClipForge.exe`**.
3. Click **Import** (`Ctrl+O`) or drag-and-drop your gaming clips (`.mp4`, `.mkv`, `.mov`, `.webm`, etc.).
4. Click **Analyze All** to detect highlight moments and transcribe voice reactions.
5. Review clips with keyboard shortcuts, adjust In/Out trim points if needed, and click **Export** (`Ctrl+E`).

> **Note:** On first use, open **Settings** to download your preferred Whisper model (`large-v3-turbo` recommended) and optional Qwen2.5-VL Vision AI model (`qwen2.5-vl-3b` or `qwen2.5-vl-7b`) into the portable `models/` folder.

### Option 2: Run from Source (Development `.venv`)

```powershell
# 1. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Fetch bundled FFmpeg and llama.cpp binaries into .\bin\
.\build\fetch_ffmpeg.ps1
.\build\fetch_llama.ps1

# 3. Launch ClipForge from the virtual environment
.\.venv\Scripts\python.exe -m app.main

# 4. Run the test suite
.\.venv\Scripts\pytest.exe -v tests/
```

---

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `Space` | Play / Pause current clip |
| `I` | Set trim **In** point at playhead |
| `O` | Set trim **Out** point at playhead |
| `K` | **Keep** current clip and advance |
| `S` | **Skip** current clip and advance |
| `Up` / `Down` | Select previous / next clip |
| `L` | Toggle **Loop** playback over the trimmed segment |
| `Ctrl+D` | **`+ Add Segment`** — duplicate active clip for an extra custom-trimmed segment |
| `Ctrl+O` | Import video clips |
| `Ctrl+E` | Export montage |

---

## AI Models & Montage Modes

Open **Settings** to pick and download local models into `models/`:

### Whisper Speech Models
| Model | Download Size | Best For |
| --- | --- | --- |
| **`large-v3-turbo`** (default) | ~1.5 GB | Best accuracy for Arabic dialects (Gulf, Egyptian, Levantine) and mixed Arabic + English comms; recommended on NVIDIA GPUs (CUDA is bundled). |
| **`small`** | ~500 MB | Fast analysis on CPU or GPU; good for English and clear Arabic callouts. |

### Vision AI Models (Stage 2 Qwen2.5-VL)
| Model | Download Size | Best For |
| --- | --- | --- |
| **`qwen2.5-vl-3b`** (default) | ~2.2 GB | Fast visual judging & moment summaries (6GB+ VRAM recommended). |
| **`qwen2.5-vl-7b`** | ~5.2 GB | Maximum visual accuracy for subtle HUD cues and plays (12GB+ VRAM recommended). |
| **`none`** | 0 MB | Off — runs Stage 1 Fast HUD/OCR + Audio + Whisper only. |

### Montage Modes
- **Balanced (Plays + Funny Reactions)**: Scores both visual gameplay skill and squad/voice hype.
- **Funny Voice / Squad Moments**: Prioritizes loud voice reactions, laughter, and Arabic/English callouts.
- **Pure Gameplay Skill**: Prioritizes HUD kills/feeds, combat intensity, and Qwen2.5-VL play verification.

GPU acceleration (`CUDA` for Whisper, `Vulkan` for `llama-server`) is selected automatically when supported, with automatic fallback.

---

## Rebuilding the Portable Bundle

To rebuild the self-contained `dist\ClipForge\` folder on Windows PowerShell:

```powershell
.\build\build_portable.ps1
```

This script:
1. Ensures `bin\ffmpeg.exe`, `bin\ffprobe.exe`, and `bin\llama\llama-server.exe` are present (running `build\fetch_ffmpeg.ps1` and `build\fetch_llama.ps1` if missing).
2. Builds the windowed `--onedir` bundle via `build\clipforge.spec` (bundling `faster-whisper` Silero VAD assets, `ctranslate2`, `onnxruntime`, `rapidocr`, `cv2`, `PIL`, NVIDIA `cublas`/`cudnn` DLLs, and `PySide6` QtMultimedia plugins).
3. Copies `ffmpeg.exe`, `ffprobe.exe`, and `bin\llama\*` into `dist\ClipForge\bin\` and initializes `dist\ClipForge\models\` and `dist\ClipForge\cache\`.

To package `dist\ClipForge\` into a clean distributable `.zip` for GitHub Releases (excluding `settings.json`, `cache/`, and `models/`):

```powershell
.\build\package_release.ps1 -Version v2.0.0
```

### Headless Self-Test (Frozen Executable)

You can verify the frozen portable bundle without relying on system `PATH`:

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
$env:PATH = 'C:\Windows\System32;C:\Windows'
.\dist\ClipForge\ClipForge.exe --self-test .\self_test_report.json
Get-Content .\self_test_report.json
```
