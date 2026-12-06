<p align="center">
  <img src="docs/logo.png" alt="VoiceBridge Logo" width="160" style="border-radius: 28px; box-shadow: 0 10px 30px rgba(0,0,0,0.5);">
</p>

# VoiceBridge — Speech To Text To Translate (Rust)

<p align="center">
  <a href="https://github.com/cclngit/VoiceBridge/actions/workflows/ci.yml"><img src="https://github.com/cclngit/VoiceBridge/actions/workflows/ci.yml/badge.svg?branch=main" alt="Build &amp; Release (.dmg / .deb / .exe Setup)"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-2024_Edition-orange.svg?logo=rust" alt="Rust"></a>
  <a href="https://github.com/longbridge/gpui-kit"><img src="https://img.shields.io/badge/GUI-GPUI_Accelerated-6366f1.svg" alt="GUI"></a>
  <a href="https://developer.apple.com/metal/"><img src="https://img.shields.io/badge/macOS-Metal_GPU-success.svg?logo=apple" alt="macOS"></a>
  <img src="https://img.shields.io/badge/Windows-DirectX_%7C_CUDA_%7C_ARM64-0078D4.svg?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZmZmZiI%2BPHBhdGggZD0iTTIgMmg5LjV2OS41SDJWMnptMTAuNSAwSDIydjkuNWgtOS41VjJ6TTIgMTIuNWg5LjVWMjJIMnYtOS41em0xMC41IDBIMjJWMjJoLTkuNXYtOS41eiIvPjwvc3ZnPg%3D%3D" alt="Windows">
  <img src="https://img.shields.io/badge/Linux-CUDA_%7C_Vulkan_%7C_ARM64-0ea5e9.svg?logo=linux&logoColor=white" alt="Linux">
  <a href="https://obsproject.com/"><img src="https://img.shields.io/badge/OBS-Browser_Source_Overlay-blue.svg" alt="OBS Studio"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

Real-time speech recognition and translation pipeline written in **Rust** for **macOS, Windows, and Linux** (`x86_64` & `ARM64`), running **100% locally**: audio and text never leave your machine (the only network access is the one-time download of model weights from Hugging Face, pinned and SHA-256 verified). Native **GPUI** desktop interface, local STT engines (**Whisper** via whisper.cpp, **Kyutai STT 1B** streaming), **Kyutai Hibiki** simultaneous FR→EN speech translation, in-process **MADLAD-400** text translation (400 languages), and a transparent **OBS Studio** subtitle overlay.

---

## ⚡ Key Highlights & Architecture

| Feature | Legacy Version (Python) | VoiceBridge (Rust) |
| :--- | :--- | :--- |
| **OS Support** | Environment-dependent scripts | **Native Cross-Platform**: macOS (CoreAudio/Metal), Windows (WASAPI/DirectX), Linux (ALSA/Wayland/X11) |
| **Desktop Interface** | None or basic web page | **60–120 FPS native GPUI app**, Cyber Neon Dark design, instant responsiveness |
| **STT / ASR Models** | Whisper Tiny only | **Whisper** (Metal / CUDA / Vulkan / ROCm / CPU), **Kyutai STT 1B streaming** (Candle, Metal / CUDA / CPU), optional local OpenAI-compatible server |
| **Translation** | Online APIs | **100% local**: MADLAD-400 3B in-process, Kyutai Hibiki (FR→EN speech), or a local LLM server (LM Studio / Ollama) |
| **ASR Server Lifecycle** | Manual / Separate scripts | **100% automatic start & shutdown** based on selected model (`.venv`, `python3`, `python`, `py -3`) |
| **OBS Studio Overlay** | Opaque static web page | **Dedicated transparent OBS overlay (`/obs`)**, styled from the app with a live preview (3 styles, position, size, colours, speaker names) |
| **VAD Customization** | Fixed hardcoded parameters | **Live-tunable RMS sensitivity, end-of-speech silence, and segment durations** |
| **Disk I/O** | Continuous WAV file reads/writes | **Zero disk writes**: 100% in-memory streaming (*in-memory ring buffers*) |
| **Hardware Acceleration** | PyTorch / CTranslate2 CPU | **Metal GPU (Apple Silicon)** by default on macOS, optional **CUDA / Vulkan / ROCm** + multithreaded CPU on Windows & Linux |
| **Footprint & Deployment** | 8–12 GB Python environment | **Single self-contained binary** with HTML/CSS/PNG assets embedded at compile time |

---

## 📁 Repository Structure

```text
VoiceBridge/
├── Cargo.toml                  # Cargo manifest & dependencies (gpui-kit, whisper-rs, axum, cpal, tokio)
├── Cargo.lock                  # Reproducible dependency lockfile
├── config.json                 # Active application configuration (auto-saved)
├── config.example.json         # Default configuration template
├── LICENSE                     # MIT License
├── README.md                   # Main project documentation
│
├── .github/workflows/
│   └── ci.yml                  # Multi-OS & multi-arch CI/CD (.dmg macOS, .deb Linux, .exe Windows)
├── build.rs                    # Embeds Windows application icon (.ico) into VoiceBridge.exe
├── packaging/                  # Native installer scripts & manifests
│   ├── macos/                  # Info.plist and build_dmg.sh (VoiceBridge.app + .dmg)
│   ├── linux/                  # voicebridge.desktop and build_deb.sh (.deb package via dpkg-deb)
│   └── windows/                # VoiceBridge.ico, voicebridge.rc, and installer.iss (Inno Setup .exe)
├── docs/                       # Architecture & design specifications
│   ├── DESIGN.md               # Design system (Cyber Neon Dark palette, typography, tokens)
│   └── screen.png              # Application screenshot
│
├── models/                     # Local Whisper GGML model binaries (.bin)
│   ├── .gitkeep                # Keeps directory tracked in Git
│   └── README.md               # Whisper model guide & manual download commands
│
├── scripts/                    # Utility scripts for the local ASR server
│   ├── asr_server.py           # OpenAI-compatible ASR server (PyAV shim, automatic model mapping)
│   ├── start_local_asr.sh      # Quick-start Bash script for macOS / Linux (port 8000)
│   ├── start_local_asr.bat     # Quick-start Batch script for Windows (port 8000)
│   └── README.md               # Scripts usage guide
│
└── src/                        # Modular Rust source code
    ├── main.rs                 # Entry point, Tokio runtime orchestration, and GPUI launch
    ├── config.rs               # Configuration schema & JSON persistence
    ├── audio/                  # CPAL audio module
    │   ├── capture.rs          # Input / loopback stream capture & in-memory buffers
    │   ├── hub.rs              # Several audio sources at once (one per speaker), auto-recovery
    │   ├── resampler.rs        # Real-time 16 kHz mono resampling
    │   └── mod.rs              # Device manager exports
    ├── vad/                    # Voice Activity Detection (VAD)
    │   ├── energy_vad.rs       # Adaptive RMS energy segmentation with pre-speech ring buffer
    │   └── mod.rs              # SpeechSegmenter export
    ├── stt/                    # Speech-To-Text engine
    │   ├── engine.rs           # Local Whisper GPU/CPU inference & Remote ASR client
    │   ├── models.rs           # Full catalog of local Whisper & server ASR models
    │   ├── downloader.rs       # Async streaming model downloader with live progress tracking
    │   └── mod.rs              # STT types & engine exports
    ├── translate/              # Local machine translation
    │   ├── engine.rs           # TranslationService (MADLAD-400 / local LLM / off)
    │   ├── madlad_engine.rs    # MADLAD-400 3B (quantized T5) in-process with Candle
    │   ├── hibiki_engine.rs    # Kyutai Hibiki simultaneous FR→EN speech translation
    │   ├── support.rs          # Which languages each model understands / produces
    │   └── mod.rs              # Exports
    ├── ml/                     # Candle device selection & pure-Rust SentencePiece decoder
    ├── pipeline.rs             # Audio router, VAD segment worker, streaming workers, translation queue
    ├── controller.rs           # Model download / activation shared by the GUI and the HTTP API
    ├── netpolicy.rs            # Local-only endpoint policy (loopback / LAN)
    ├── server/                 # Embedded HTTP & SSE server (Axum)
    │   ├── routes.rs           # REST endpoints, live stream SSE, and HTML handlers
    │   ├── state.rs            # Thread-safe shared state across GUI, audio, and network
    │   └── mod.rs              # Router export
    ├── web/                    # Embedded web interfaces (compiled into the binary)
    │   ├── index.html          # Web control & monitoring dashboard
    │   └── obs.html            # Transparent Browser Source overlay for OBS Studio
    └── gui/                    # Native GPUI desktop interface
        ├── app.rs              # Views (Live, Models, Languages, Audio/VAD, OBS), VU meter & event loop
        └── mod.rs              # run_gui entry point
```

---

## 🎙️ Speech Models & Automatic ASR Server Management

VoiceBridge supports two model categories with seamless switching:

### 1. Local Whisper Models (GPU / CPU Acceleration)

- **Whisper Tiny, Base, Small, Medium, Distil-Large-v3, Large-v3-Turbo, Large-v3**: Run 100% offline on your GPU (Metal, CUDA, Vulkan, ROCm) or multithreaded CPU via `whisper.cpp`.
- Downloadable in one click from the **AI Models** tab. Once downloaded, the model is automatically hot-loaded into memory and activated.
- **Resource efficiency**: Whenever a local Whisper model is active, the background Python ASR server is **automatically shut down** to free RAM and CPU/GPU resources.

### 2. Local OpenAI-Compatible ASR Server Models

- **faster-whisper (Base / Large-v3-Turbo)**: selecting them automatically spawns the bundled `scripts/asr_server.py` on `127.0.0.1:8000`.
- **Qwen3-ASR, Voxtral, Canary, VibeVoice**: require **your own** local server (vLLM, Speaches...) serving that model on `127.0.0.1:8000`; VoiceBridge only connects to it. Only loopback / LAN addresses are accepted.

### 3. Kyutai streaming engines (Candle, in-process)

- **Kyutai STT 1B (FR/EN)** — `kyutai/stt-1b-en_fr-candle`: words appear ~0.5 s after being spoken; sentences are closed by the model's semantic VAD. Real-time factor ≈ 0.45 on an Apple M4 (Metal).
- **Kyutai Hibiki 1B / 2B** — French speech → English text, simultaneous translation. Real-time factor ≈ 0.8 for the 1B model on an Apple M4. A Metal or CUDA GPU is recommended: on CPU (e.g. AMD / Intel GPUs on Windows) real time is not guaranteed.

### 4. Local translation

- **MADLAD-400 3B** (`jbochi/madlad400-3b-mt`, 4-bit, 1.6 GB): default engine, translates Whisper / Kyutai transcripts into ~400 languages in a few hundred milliseconds on GPU.
- **Local LLM**: any OpenAI-compatible chat server on this machine or the LAN (LM Studio, Ollama, llama.cpp).

### 5. Testing with a recording

`VoiceBridge --headless --input-wav speech.wav` feeds a WAV file (played in real time) instead of the microphone. Real-model tests: `VB_TEST_WAV_FR=fr.wav cargo test --release -- --ignored`.

---

## 🔒 Security

The embedded web server only accepts same-origin requests addressed to `localhost` / `127.0.0.1` (no CORS, `Origin` / `Sec-Fetch-Site` checks, DNS-rebinding protection). API keys are masked in `GET /api/config`. Binding `server.host` to `0.0.0.0` exposes the interface to your LAN.

---

## 🎛️ Audio & VAD (Voice Activity Detection) Settings

The **Audio & VAD** tab lets you fine-tune speech segmentation on the fly:

- **VAD Sensitivity (RMS Threshold)**: `0.8%` (Whispers), `1.5%` (Recommended standard), `2.5%` (Medium), `4.0%` (Loud mic or noisy environment).
- **End-of-Sentence Silence**: `400 ms` (Fast / Streaming), `700 ms` (Natural), `1000 ms` (Smooth), `1500 ms` (Long sentences).
- **Minimum Speech Duration**: `200 ms`, `350 ms`, `500 ms` (filters out clicks and brief noise).
- **Maximum Continuous Duration**: `8 s`, `15 s`, `25 s` (forces a split during uninterrupted speech).
- **Hot Reload**: Parameters propagate to the live audio segmenter within 500 ms without interrupting capture.

---

## 📺 OBS Studio Integration (Streaming & Podcasts)

To display live translated subtitles in OBS Studio:

1. In **OBS Studio**, add a **`Browser`** source (*Browser Source*).
2. Set the URL to: **`http://localhost:3000/obs`**
3. Recommended dimensions: **Width `1920`, Height `250`**.
4. The background is **100% transparent** and composites cleanly without chroma keying.

### Styling the overlay

Open the **Incrustation** tab in the app: text shown, position, size, style
(`band`, `outline`, `paper`), text and name colours, fade delay and speaker names,
with a live preview. OBS picks up changes within two seconds, no need to edit the URL.

URL parameters still work and take priority over the app settings:

- `mode=dual` (original + translation), `mode=translated`, `mode=source`.
- `theme=band` (dark band), `theme=outline` (outlined text, no background), `theme=paper` (light card).
- `pos=bottom|center|top`, `size=36` (pixels at 1080p), `fade=6` (`0` keeps the text visible).
- `speaker=false` hides the speaker names.

```text
http://localhost:3000/obs?mode=dual&theme=outline&size=40&fade=6
```

---

## 🎙️ Several speakers & virtual audio sources

The **Audio** tab lets you add sources next to the main microphone; each one is a
speaker with its own name, shown on the subtitles.

- **Windows**: any microphone, plus the sound of any output device
  (Discord, a browser, a game) captured directly in loopback.
- **macOS**: install a virtual device such as BlackHole; it appears as a microphone.
- **Linux**: PulseAudio / PipeWire "Monitor of …" devices appear as microphones.

A source that is unplugged is reported in the app and reopened automatically when it
comes back. Live models (Kyutai, Hibiki) listen to the main microphone only; Whisper
handles every source.

## 🌍 Languages and model limits

| Model | Understands | Produces |
| :--- | :--- | :--- |
| Kyutai STT (live) | French, English | text word by word |
| Whisper | 99 languages | text per sentence |
| Hibiki (live) | French only | English speech translation; other targets go through MADLAD |
| MADLAD-400 | any text | ~400 target languages |
| Local LLM | any text | depends on the model |

The **Langues** tab shows these limits for the selected mode and warns about
combinations that cannot work (for example Kyutai with a Spanish speaker).

---

## 🚀 Building & Running (macOS, Windows, Linux)

### Prerequisites by Operating System

- **Common**:
  - **Rust** (stable, 2024 edition): [rustup.rs](https://rustup.rs/)
  - **CMake** & **Clang / LLVM** (required to compile `whisper.cpp` via `whisper-rs`)
  - **Python 3** *(optional)*: only required for models backed by the local ASR server (`scripts/asr_server.py`)
- **macOS (Apple Silicon ARM64 & Intel / Universal2)**:
  - Xcode Command Line Tools: `xcode-select --install` *(Metal GPU enabled automatically)*
- **Windows 10 / 11 (x86_64 & ARM64 Copilot+ / Snapdragon X)**:
  - *Visual Studio Build Tools* (*Desktop development with C++* workload + *C++ Clang Compiler for Windows* on ARM64 + Windows SDK)
  - *CMake* and *LLVM* (`winget install Kitware.CMake LLVM.LLVM`)
- **Linux (Ubuntu / Debian — x86_64 & ARM64 / aarch64)**:
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    build-essential cmake pkg-config clang libclang-dev libssl-dev \
    libasound2-dev libwayland-dev libxkbcommon-dev libxkbcommon-x11-dev \
    libxcb1-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev \
    libxcb-shm0-dev libxcb-randr0-dev libxcb-xkb-dev libxcb-xinput-dev \
    libx11-dev libx11-xcb-dev libxrandr-dev libxi-dev libxcursor-dev \
    libfontconfig1-dev libfreetype-dev libdbus-1-dev libvulkan-dev
  ```

### Build Commands

```bash
# macOS (Metal GPU enabled by default) or Windows / Linux (multithreaded CPU by default):
cargo run --release

# Windows / Linux with NVIDIA CUDA GPU acceleration (requires CUDA Toolkit):
cargo run --release --features cuda

# Windows / Linux with universal Vulkan GPU acceleration (NVIDIA / AMD / Intel):
cargo run --release --features vulkan

# Linux with AMD ROCm / hipBLAS GPU acceleration:
cargo run --release --features hipblas

# Headless / server-only mode (without desktop GUI, e.g. remote server / Docker):
cargo run --release -- --headless
```

### Running the Compiled Binary Directly

```bash
# macOS / Linux:
./target/release/VoiceBridge

# Windows (PowerShell / CMD):
.\target\release\VoiceBridge.exe
```

> **Releases & installers (`.dmg`, `.deb`, `.exe` Setup)**: every push to `main` publishes a new release through [`.github/workflows/ci.yml`](.github/workflows/ci.yml). The `version` job runs [`scripts/bump_version.py`](scripts/bump_version.py) to bump the patch version in `Cargo.toml` / `Cargo.lock` (`[minor]` or `[major]` in the last commit message bumps those instead, `[skip release]` skips the release), commits it, tags `vX.Y.Z`, then builds and publishes the installers below with a `SHA256SUMS.txt`. Every file name ends with its version:
> - **macOS Universal (`.dmg`)**: `VoiceBridge-macos-universal-vX.Y.Z.dmg` — one app for Apple Silicon and Intel (ad-hoc signed `VoiceBridge.app`, drag to `Applications`)
> - **Linux x86_64 / ARM64 (`.deb`)**: `VoiceBridge-linux-amd64-vX.Y.Z.deb`, `VoiceBridge-linux-arm64-vX.Y.Z.deb`
> - **Windows x86_64 (`.exe`)**: `VoiceBridge-windows-x86_64-setup-vX.Y.Z.exe` — single installer for every PC: CUDA on NVIDIA (Kyutai, Hibiki, MADLAD and Whisper; CUDA runtime bundled, only the NVIDIA driver is needed), Vulkan on AMD / Intel (Whisper), CPU otherwise; ships the Vulkan loader when the PC has none
> - **Windows ARM64 (`.exe`)**: `VoiceBridge-windows-arm64-setup-vX.Y.Z.exe`
>
> **In-app updates**: at startup VoiceBridge asks GitHub Releases for the latest version (public metadata only: no audio, text or settings are sent). When one is available, the title-bar button downloads the installer, checks its SHA-256 against `SHA256SUMS.txt` and installs it — silently on Windows, then VoiceBridge relaunches; on macOS / Linux the `.dmg` / `.deb` opens in the system installer.

---

## 📜 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
