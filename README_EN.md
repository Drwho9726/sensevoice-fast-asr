# SenseVoice Fast ASR

[简体中文](README.md) | [English](README_EN.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Speed: 50–100× realtime](https://img.shields.io/badge/Speed-50--100%C3%97%20realtime-brightgreen)](#performance)
[![Privacy: 100% local](https://img.shields.io/badge/Privacy-100%25%20local-success)](#privacy)

Fast long-form audio/video to text with [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) + [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). CPU-only, local inference, no audio upload.

| ⚡ Speed | 🎯 Accuracy | 🔒 Privacy |
|---|---|---|
| **50–100× realtime** (RTF 0.01–0.02)<br>1 hour of audio in about **36–72 seconds** | Chinese / English / Japanese / Korean / Cantonese<br>punctuation + inverse text normalization | **100% local**<br>no audio upload, no telemetry |

> This repository contains only the standalone "audio/video → transcript" technology. It is not a mirror of any larger project and contains no personal data, watchlists, collectors, login scripts, or third-party MCP servers.

- Local files: mp4 / mkv / mov / mp3 / m4a / wav / flac / webm, etc.
- Network videos: Bilibili BV/URL or any URL supported by yt-dlp; audio only, temporary files removed after transcription.
- Output: Markdown / TXT / JSON (JSON includes segment timestamps).
- Fixed 24-second chunks: stable on continuous speech with no silence; streams the WAV from disk, so long recordings are not loaded into memory at once.
- Measured RTF about 0.01–0.02 (depends on CPU and content); int8 model ~239 MB, fp32 ~938 MB.

## Why it is fast

```text
input (local file / BV / URL)
  ├─ URL: yt-dlp downloads the bestaudio stream only
  ├─ ffmpeg: 16 kHz / mono / 16-bit PCM
  ├─ wave: stream 24-second chunks from disk
  ├─ sherpa-onnx + SenseVoiceSmall: decode each chunk
  └─ output md / txt / json; temporary audio removed
```

The 24-second chunk is deliberate. SenseVoice is designed for short utterances, and long continuous speech often has no silence for a VAD to split on; feeding hundreds of seconds in one go hurts accuracy. 24 seconds stays under the model's 30-second limit, keeps quality stable, and allows streaming.

## Quick start

### Required packages by scenario

| Scenario | Required packages | Install |
| :--- | :--- | :--- |
| **Local audio / video files** (`transcribe.py`) | Python `3.9+`, `numpy`, `sherpa-onnx`, `ffmpeg` | `pip install -r requirements.txt` + install `ffmpeg` |
| **URL / Bilibili BV input** (`transcribe.py URL/BV`) | Above + `yt-dlp` (included in `requirements.txt`) | `pip install -r requirements.txt` |
| **Local HTTP ASR gateway** (`gateway.py`) | Python `3.9+`, `numpy`, `sherpa-onnx` (`ffmpeg` or optional `soundfile`/`av` for non-WAV formats) | `pip install -r requirements.txt` |
| **Mode 2 real-time mic dictation** (`realtime.py`) | Python `3.9+`, `numpy`, `sherpa-onnx` + **`sounddevice`** (`libportaudio2` on Linux) | `pip install -r requirements.txt` and `pip install sounddevice` |

Model download needs access to Hugging Face (mirrors are supported).

### Windows

```powershell
git clone https://github.com/Drwho9726/sensevoice-fast-asr.git
cd sensevoice-fast-asr
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
.venv\Scripts\python transcribe.py "D:\media\lecture.mp4"
```

Install ffmpeg:

```powershell
winget install Gyan.FFmpeg
```

### macOS / Linux

```bash
git clone https://github.com/Drwho9726/sensevoice-fast-asr.git
cd sensevoice-fast-asr
bash scripts/setup.sh
.venv/bin/python transcribe.py lecture.mp3
```

```bash
# macOS
brew install ffmpeg
# Ubuntu / Debian
sudo apt install ffmpeg
```

### Manual install

```bash
python -m venv .venv

# Latest compatible versions
.venv/bin/pip install -r requirements.txt

# Or exact tested versions (Python 3.14.2)
.venv/bin/pip install -r requirements.lock

.venv/bin/python scripts/download_models.py
```

On Windows use `.venv\Scripts\` instead of `.venv/bin/`.

Detailed version matrix, ffmpeg download links and checksums: [docs/INSTALL.md](docs/INSTALL.md) (Chinese).

## Download models

The model weights are not part of the git repository. Download them before first use:

```bash
# int8, about 239 MB (default)
python scripts/download_models.py

# fp32, about 938 MB
python scripts/download_models.py --full

# China mirror
python scripts/download_models.py --endpoint https://hf-mirror.com

# proxy (replace 8080 with your proxy port)
python scripts/download_models.py --proxy http://127.0.0.1:8080
```

Downloading means you accept the [FunASR Model Open Source License Agreement](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE). See [NOTICE.md](NOTICE.md).

You can also download `model.int8.onnx` and `tokens.txt` from the [Releases](https://github.com/Drwho9726/sensevoice-fast-asr/releases) page and place them in `models/sense-voice/`. Release model assets are under the FunASR Model License, **not** the MITNC-1.0 license of this repository.

## Usage

```bash
# local file
python transcribe.py lecture.mp4

# Bilibili BV
python transcribe.py BV1xx411c7mD

# Bilibili URL
python transcribe.py "https://www.bilibili.com/video/BV1xx411c7mD"

# JSON with segment timestamps
python transcribe.py lecture.mp3 --format json

# timestamps in Markdown/TXT
python transcribe.py lecture.mp3 --timestamps

# language, threads, chunk size
python transcribe.py lecture.mp3 --language zh --threads 8 --chunk-seconds 20

# keep the original audio
python transcribe.py BV1xx411c7mD --keep-audio
```

Common options:

| Option | Default | Description |
|---|---|---|
| `--format` | `md` | `md` / `txt` / `json` |
| `--timestamps` | off | Prefix each chunk with `[mm:ss]` |
| `--language` | `auto` | `auto` / `zh` / `en` / `ja` / `ko` / `yue` |
| `--chunk-seconds` | `24` | Must be between 0 and 30 |
| `--threads` | `0` | 0 = auto (up to 8) |
| `--no-itn` | off | Disable inverse text normalization |
| `--keep-audio` | off | Keep the downloaded or source audio |
| `--sleep` | `3` | Delay before URL download; ignored for local files |
| `--cookies-from-browser` | none | Optional; read cookies from a local browser |
| `--precision` | `auto` | `auto` / `int8` / `fp32` |
| `--model-dir` | `models/sense-voice` | Model directory |
| `--ffmpeg` | auto-detect | Path to the ffmpeg executable |
| `--output` | `outputs/<date>/` | Output directory |
| `--name` / `--title` | auto | Output filename / transcript title |
| `--overwrite` | off | Overwrite an existing file instead of adding `-1` |

Default output: `outputs/<YYYY-MM-DD>/<name>.<ext>`. Existing files get `-1`, `-2` suffixes unless `--overwrite` is used.

## Output examples

Markdown:

```markdown
# BV1xx411c7mD

> Source: https://www.bilibili.com/video/BV1xx411c7mD | Duration 12:34 | Decode 11.2s | RTF 0.015 | Model model.int8.onnx | 2026-01-02T03:04:05+08:00

This is a sample transcript for format demonstration only.
```

JSON:

```json
{
  "title": "BV1xx411c7mD",
  "source": "https://www.bilibili.com/video/BV1xx411c7mD",
  "source_type": "url",
  "duration_sec": 754.2,
  "model": "model.int8.onnx",
  "timings": {
    "download_sec": 8.1,
    "ffmpeg_sec": 0.3,
    "model_load_sec": 0.9,
    "decode_sec": 11.2,
    "rtf": 0.0148
  },
  "text": "...",
  "segments": [
    {"start": 0.0, "end": 24.0, "text": "..."}
  ]
}
```

## Mode 2: Real-time streaming microphone dictation (`realtime.py`, CPU / 0 VRAM)

Built for desktop plugins, IDEs, and terminal dictation (requires optional `pip install sounddevice`):

- **`streaming` (Mode 2, default)**: Emits incremental partial transcripts every **~250 ms** (`partial`) and auto-commits phrases after natural pauses (~`1.2s` silence) or segment caps (`commit`), enabling live inline gray-text previews while speaking.
- **`batch` (Mode 1)**: Zero CPU decode while speaking; decodes once on stop (`final`).

```bash
# Interactive terminal dictation (press Enter to start/stop)
python realtime.py --mode streaming

# JSON-Lines stdin/stdout resident worker protocol (sub-50ms toggle for desktop plugins)
python realtime.py --stdio
```

## Resident local HTTP ASR gateway (`gateway.py`, v1.1.0+)

`gateway.py` runs a zero-VRAM resident CPU HTTP server (`http://127.0.0.1:8095`, auto-fallback `8095..8099`, 50–150 ms short utterance decode) exposing `GET /health`, `GET /v1/models`, `POST /transcribe`, and OpenAI Whisper-compatible `POST /v1/audio/transcriptions`:

```bash
python gateway.py
# Or reuse a shared model directory without copying weights:
python gateway.py --model-dir "<SENSEVOICE_MODEL_DIR>" --port 8095
```

## Companion open-source ecosystem

| Companion project | Integration | Combined effect |
| :--- | :--- | :--- |
| **[Drwho9726/opencode-local-addons](https://github.com/Drwho9726/opencode-local-addons)** | Share a single `model.int8.onnx` (~239 MB) weights folder, or point OpenCode's `sensevoice-mic` plugin directly to `realtime.py --stdio` | Adds a **0-VRAM, <50 ms toggle, ~250 ms live gray-text microphone** right inside **OpenCode Desktop's** composer without competing for local LLM GPU VRAM. See the [ASR Integration Guide](https://github.com/Drwho9726/opencode-local-addons/blob/main/docs/INTEGRATION_SENSEVOICE_ASR.md). |

## Performance

| Model | Size | Notes |
|---|---:|---|
| `model.int8.onnx` | ~239 MB | Default; faster, good for most use |
| `model.onnx` | ~938 MB | fp32; slightly better accuracy, slower |

Measured RTF about 0.01–0.02, depending on CPU and audio content. That is roughly **50–100× realtime**: one hour of audio in about **36–72 seconds**. Check `timings.decode_sec` / `timings.rtf` in the JSON output for your machine.

## Privacy

- Local inference by default. No audio upload, no telemetry, no external logs.
- URL mode uses yt-dlp to contact the source site; cookies are not read by default.
- `--cookies-from-browser` is optional; cookies stay in the yt-dlp subprocess and are not written by this tool.
- Transcripts may contain personal or third-party content; do not commit them to a public repository.
- `.gitignore` excludes models, audio, outputs, virtual environments and cookie files.

See [docs/PRIVACY.md](docs/PRIVACY.md) (Chinese).

## Limitations

- Languages: Chinese, English, Japanese, Korean, Cantonese (SenseVoiceSmall's supported range).
- No speaker diarization; multi-speaker audio is merged.
- 24-second boundaries may split words; adjust `--chunk-seconds`.
- Heavy noise, music and far-field recordings reduce accuracy.
- CPU only; no CUDA dependency.
- Respect the terms and copyright of Bilibili and other sites. This project is not affiliated with Bilibili.

## Development and testing

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## Third-party licenses

The first-party code in this repository is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`). Third-party components, model weights and binaries are not bundled into git; see [NOTICE.md](NOTICE.md). Scope: [docs/SCOPE.md](docs/SCOPE.md) (Chinese).

- sherpa-onnx: Apache-2.0
- SenseVoiceSmall weights: FunASR Model Open Source License Agreement (separate license; not bundled in git, release assets are marked separately)
- FFmpeg: LGPL/GPL depending on the build (not bundled)
- yt-dlp: Unlicense (pip dependency)
- NumPy: BSD-3-Clause

## FAQ

**ffmpeg not found?**
Install ffmpeg and add it to PATH, or pass `--ffmpeg`. Per-platform links and tested versions: [docs/INSTALL.md](docs/INSTALL.md).

**Missing sherpa_onnx / numpy / yt_dlp?**
Run `pip install -r requirements.txt` or `requirements.lock`, and make sure you are using the Python inside `.venv`.

**Model download is slow or returns 403?**
Try `--endpoint https://hf-mirror.com`, or add `--proxy`. The downloader supports resume and retries.

**Want fp32?**
Run `python scripts/download_models.py --full`, then use `--precision fp32`.

**Batch transcription?**
One input per invocation. Use a shell loop; the model is reloaded each time.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## Chinese README

[简体中文](README.md)
