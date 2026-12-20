# Changelog

All notable changes to this project are documented here.

## v1.2.0 — 2026-12-19

- Added `realtime.py` (Mode 2): real-time streaming & low-latency CPU microphone dictation engine (0 GPU VRAM).
- Supports two dictation modes: `streaming` (Mode 2, ~250 ms incremental partial transcript updates + silence/length auto-commit for live inline gray-text previews) and `batch` (Mode 1, zero-CPU-while-speaking one-shot decode on stop).
- Supports both interactive terminal dictation (`python realtime.py`) and JSON-Lines stdin/stdout resident worker protocol (`python realtime.py --stdio`) for desktop/IDE plugins with <50 ms toggle latency.
- Added unit tests in `tests/test_realtime.py`.

## v1.1.0 — 2026-12-17

- Added `gateway.py`: resident local HTTP ASR gateway (`127.0.0.1:8095`, auto port fallback `8095..8099`, zero extra pip dependencies beyond `requirements.txt`, pure CPU / 0 GPU VRAM).
- Supports `GET /health`, `GET /v1/models`, `POST /transcribe` (JSON base64 / multipart / raw audio), and OpenAI Whisper-compatible `POST /v1/audio/transcriptions`.
- Added in-memory PCM WAV decoding & resampling (zero subprocess overhead), optional in-process `soundfile`/`PyAV` decoding for WebM/Opus/MP3/M4A, and automatic `ffmpeg` fallback.
- Added `scripts/start_gateway.ps1`, `scripts/stop_gateway.ps1`, and unit tests in `tests/test_gateway.py`.

## v1.0.0 — 2026-11-01

- Initial open-source release.
- Fast CPU transcription with SenseVoiceSmall + sherpa-onnx.
- Fixed 24-second streaming chunks for long audio and memory-efficient decoding.
- Local audio/video files and optional URL/BV input via yt-dlp.
- Markdown, TXT and JSON output with segment timestamps.
- int8 and fp32 model download with mirror, proxy, resume and retry support.
- MIT-licensed source; model weights distributed separately under the FunASR Model License.
- Documentation: README, README_EN, docs/INSTALL, docs/PRIVACY, docs/SCOPE, NOTICE.
- GitHub Release v1.0.0 with int8 model, tokens, model license, source notes and SHA256SUMS.
