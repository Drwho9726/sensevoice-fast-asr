#!/usr/bin/env python3
"""SenseVoice Fast ASR — local HTTP gateway (resident CPU service).

Keeps SenseVoiceSmall (sherpa-onnx) hot in CPU RAM for low-latency voice input
and batch transcription across local applications without duplicating weights or
blocking GPU VRAM.

Endpoints:
  GET  /health                     Health & engine status
  GET  /v1/models                  OpenAI-compatible model list
  POST /transcribe                 JSON (base64), multipart/form-data, or raw audio
  POST /v1/audio/transcriptions    OpenAI Whisper-compatible multipart/JSON API
"""

from __future__ import annotations

import argparse
import base64
import email.policy
import io
import json
import os
import re
import signal
import socket
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
from email.parser import BytesHeaderParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from transcribe import (
    BASE,
    DEFAULT_CHUNK_SECONDS,
    DEFAULT_MODEL_DIR,
    SAMPLE_RATE,
    TranscriberError,
    __version__ as TRANSCRIBE_VERSION,
    eprint,
    find_ffmpeg,
    load_recognizer,
    resolve_model_files,
    to_wav,
)

GATEWAY_VERSION = "1.1.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8095
DEFAULT_PORT_FALLBACK_END = 8099
DEFAULT_MAX_MB = 64
DEFAULT_PORT_FILE = BASE / ".asr_port"
LOCAL_CONFIG_FILE = BASE / "gateway.local.json"
SUPPORTED_LANGUAGES = ("auto", "zh", "en", "ja", "ko", "yue")
_BOUNDARY_RE = re.compile(r'boundary=(?:"([^"]+)"|([^;\s]+))', re.IGNORECASE)
_LANGUAGE_ALIASES = {
    "": "auto",
    "auto": "auto",
    "zh": "zh",
    "zh-cn": "zh",
    "zh-hans": "zh",
    "zh-tw": "zh",
    "zh-hant": "zh",
    "chinese": "zh",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "english": "en",
    "ja": "ja",
    "jp": "ja",
    "japanese": "ja",
    "ko": "ko",
    "kr": "ko",
    "korean": "ko",
    "yue": "yue",
    "zh-hk": "yue",
    "cantonese": "yue",
}
_MIME_EXTENSIONS = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/webm": ".webm",
    "video/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/flac": ".flac",
}


def normalize_language(raw: str | None, default: str = "auto") -> str:
    """Normalize language codes like 'zh-CN' or 'en-US' to SenseVoice codes."""
    if raw is None:
        return default
    cleaned = str(raw).strip().lower().replace("_", "-")
    if not cleaned:
        return default
    if cleaned in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[cleaned]
    prefix = cleaned.split("-", 1)[0]
    if prefix in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[prefix]
    raise TranscriberError(
        f"不支持的语言：{raw}（可选：{', '.join(SUPPORTED_LANGUAGES)}）"
    )


def parse_bool(value: Any, default: bool = True) -> bool:
    """Parse booleans from JSON, form fields, or query strings."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return default


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1-D float32 audio with linear interpolation (no extra deps)."""
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    if src_rate <= 0 or dst_rate <= 0:
        raise TranscriberError(f"非法采样率：{src_rate} -> {dst_rate}")
    dst_len = max(1, int(round(samples.size * (dst_rate / float(src_rate)))))
    if dst_len == samples.size:
        return samples.astype(np.float32, copy=False)
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def decode_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode standard PCM WAV bytes in memory without spawning ffmpeg."""
    with wave.open(io.BytesIO(raw), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.getnframes()
        pcm = wav.readframes(frames)

    if channels <= 0 or rate <= 0:
        raise TranscriberError("WAV 头部无效")
    if not pcm:
        return np.zeros(0, dtype=np.float32), rate

    frame_bytes = channels * width
    pcm = pcm[: (len(pcm) // frame_bytes) * frame_bytes]
    if width == 2:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 1:
        audio = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        audio = np.frombuffer(pcm, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise TranscriberError(f"不支持的 WAV 位深：{width * 8}-bit")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio.astype(np.float32, copy=False), rate


def _decode_with_soundfile(raw: bytes) -> tuple[np.ndarray, int] | None:
    try:
        import soundfile as sf  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        data, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception:
        return None
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    return np.asarray(mono, dtype=np.float32), int(rate)


def _decode_with_pyav(raw: bytes) -> tuple[np.ndarray, int] | None:
    try:
        import av  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        chunks: list[np.ndarray] = []
        with av.open(io.BytesIO(raw)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                return None
            stream = audio_streams[0]
            for frame in container.decode(stream):
                for out_frame in resampler.resample(frame):
                    arr = out_frame.to_ndarray()
                    chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
            for out_frame in resampler.resample(None):
                arr = out_frame.to_ndarray()
                chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
        if not chunks:
            return np.zeros(0, dtype=np.float32), SAMPLE_RATE
        return np.concatenate(chunks).astype(np.float32, copy=False), SAMPLE_RATE
    except Exception:
        return None


def _guess_extension(filename: str, mime_type: str) -> str:
    ext = Path(filename).suffix.lower() if filename else ""
    if ext and re.fullmatch(r"\.[a-z0-9]{1,6}", ext):
        return ext
    clean_mime = (mime_type or "").split(";", 1)[0].strip().lower()
    return _MIME_EXTENSIONS.get(clean_mime, ".audio")


def decode_audio_bytes(
    raw: bytes,
    filename: str = "",
    mime_type: str = "",
    ffmpeg_hint: str | None = None,
) -> tuple[np.ndarray, float]:
    """Decode audio bytes into 16 kHz mono float32 samples and duration (seconds)."""
    if not raw:
        raise TranscriberError("音频数据为空")

    samples: np.ndarray | None = None
    rate = SAMPLE_RATE

    # Fast path 1: in-memory PCM WAV (zero subprocess, <1 ms).
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            samples, rate = decode_wav_bytes(raw)
        except (wave.Error, EOFError, TranscriberError):
            samples = None

    # Fast path 2: in-process soundfile (float WAV / FLAC / OGG).
    if samples is None:
        sf_result = _decode_with_soundfile(raw)
        if sf_result is not None:
            samples, rate = sf_result

    # Fast path 3: in-process PyAV (WebM/Opus/MP3/M4A/MP4/AAC).
    if samples is None:
        av_result = _decode_with_pyav(raw)
        if av_result is not None:
            samples, rate = av_result

    # Fallback 4: ffmpeg subprocess via transcribe.to_wav().
    if samples is None:
        ffmpeg = find_ffmpeg(ffmpeg_hint)
        ext = _guess_extension(filename, mime_type)
        with tempfile.TemporaryDirectory(prefix="sensevoice-gw-") as tmp:
            workdir = Path(tmp)
            src_path = workdir / f"input{ext}"
            wav_path = workdir / "audio.16k.wav"
            src_path.write_bytes(raw)
            to_wav(ffmpeg, src_path, wav_path)
            samples, rate = decode_wav_bytes(wav_path.read_bytes())

    if samples.size == 0:
        return samples, 0.0
    if rate != SAMPLE_RATE:
        samples = resample_linear(samples, rate, SAMPLE_RATE)
    duration = float(samples.size) / float(SAMPLE_RATE)
    return samples, duration


def parse_multipart_form(
    content_type: str, body: bytes
) -> tuple[dict[str, str], dict[str, tuple[str, str, bytes]]]:
    """Parse multipart/form-data preserving exact binary payloads."""
    match = _BOUNDARY_RE.search(content_type or "")
    if not match:
        raise TranscriberError("multipart/form-data 缺少 boundary")
    boundary = (match.group(1) or match.group(2) or "").encode("latin-1")
    delimiter = b"--" + boundary
    if delimiter not in body:
        raise TranscriberError("multipart/form-data 格式无效")

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, str, bytes]] = {}
    header_parser = BytesHeaderParser(policy=email.policy.default)

    parts = body.split(delimiter)
    for raw_part in parts[1:]:
        if not raw_part or raw_part.startswith(b"--"):
            continue
        if raw_part.startswith(b"\r\n"):
            raw_part = raw_part[2:]
        elif raw_part.startswith(b"\n"):
            raw_part = raw_part[1:]

        if raw_part.endswith(b"\r\n"):
            raw_part = raw_part[:-2]
        elif raw_part.endswith(b"\n"):
            raw_part = raw_part[:-1]

        sep_idx = raw_part.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx < 0:
            sep_idx = raw_part.find(b"\n\n")
            sep_len = 2
        if sep_idx < 0:
            continue

        raw_headers = raw_part[:sep_idx]
        payload = raw_part[sep_idx + sep_len :]
        headers = header_parser.parsebytes(raw_headers)
        field_name = headers.get_param("name", header="content-disposition")
        if not field_name:
            continue
        filename = headers.get_filename()
        part_ct = headers.get_content_type() or "application/octet-stream"
        if filename is not None:
            files[str(field_name)] = (str(filename), str(part_ct), payload)
        else:
            charset = headers.get_content_charset() or "utf-8"
            fields[str(field_name)] = payload.decode(charset, errors="replace")
    return fields, files


def decode_base64_audio(data: str) -> tuple[bytes, str]:
    """Decode base64 string (optionally a data: URI) into (raw_bytes, mime_type)."""
    text = (data or "").strip()
    mime = ""
    if text.startswith("data:") and "," in text:
        prefix, text = text.split(",", 1)
        mime = prefix[5:].split(";", 1)[0].strip()
    if not text:
        raise TranscriberError("audio_base64 为空")
    try:
        return base64.b64decode(text), mime
    except Exception as exc:
        raise TranscriberError(f"audio_base64 解码失败：{exc}") from exc


class SenseVoiceGatewayEngine:
    """Thread-safe resident SenseVoiceSmall recognizer pool."""

    def __init__(
        self,
        model_path: Path,
        tokens_path: Path,
        threads: int = 0,
        default_language: str = "auto",
        default_use_itn: bool = True,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        ffmpeg_hint: str | None = None,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        self.tokens_path = Path(tokens_path).resolve()
        self.threads = threads if threads > 0 else min(8, os.cpu_count() or 4)
        self.default_language = normalize_language(default_language, "auto")
        self.default_use_itn = bool(default_use_itn)
        self.chunk_seconds = float(chunk_seconds)
        self.ffmpeg_hint = ffmpeg_hint

        self._recognizers: dict[tuple[str, bool], Any] = {}
        self._load_lock = threading.Lock()
        self._decode_lock = threading.Lock()
        self.load_seconds: float | None = None
        self.started_at = time.time()
        self.request_count = 0

    def preload(self) -> float:
        """Load the default recognizer into CPU RAM before accepting requests."""
        _, elapsed = self._ensure_recognizer(self.default_language, self.default_use_itn)
        return elapsed

    def _ensure_recognizer(self, language: str, use_itn: bool) -> tuple[Any, float]:
        key = (language, use_itn)
        with self._load_lock:
            existing = self._recognizers.get(key)
            if existing is not None:
                return existing, 0.0
            recognizer, elapsed = load_recognizer(
                model_path=self.model_path,
                tokens_path=self.tokens_path,
                threads=self.threads,
                language=language,
                use_itn=use_itn,
            )
            self._recognizers[key] = recognizer
            if self.load_seconds is None:
                self.load_seconds = elapsed
            return recognizer, elapsed

    def transcribe_samples(
        self,
        samples: np.ndarray,
        language: str | None = None,
        use_itn: bool | None = None,
        chunk_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Transcribe 16 kHz mono float32 waveform."""
        lang = normalize_language(language, self.default_language)
        itn = self.default_use_itn if use_itn is None else bool(use_itn)
        chunk_sec = float(chunk_seconds if chunk_seconds is not None else self.chunk_seconds)
        if not (0 < chunk_sec <= 30):
            raise TranscriberError("chunk_seconds 必须在 0 到 30 秒之间")

        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        duration = float(audio.size) / float(SAMPLE_RATE)
        if audio.size == 0:
            return {
                "ok": True,
                "text": "",
                "language": lang,
                "use_itn": itn,
                "model": self.model_path.name,
                "duration_sec": 0.0,
                "decode_sec": 0.0,
                "rtf": None,
                "segments": [],
            }

        peak = float(np.max(np.abs(audio)))
        if peak > 1.0:
            audio = audio / peak

        recognizer, _ = self._ensure_recognizer(lang, itn)
        chunk_frames = max(1, int(round(chunk_sec * SAMPLE_RATE)))
        min_tail_frames = int(0.05 * SAMPLE_RATE)

        segments: list[dict[str, Any]] = []
        started = time.perf_counter()
        with self._decode_lock:
            for start in range(0, audio.size, chunk_frames):
                part = audio[start : start + chunk_frames]
                if start > 0 and part.size < min_tail_frames:
                    continue
                stream = recognizer.create_stream()
                stream.accept_waveform(SAMPLE_RATE, part)
                recognizer.decode_stream(stream)
                text = (stream.result.text or "").strip()
                if text:
                    segments.append(
                        {
                            "start": round(start / float(SAMPLE_RATE), 3),
                            "end": round((start + part.size) / float(SAMPLE_RATE), 3),
                            "text": text,
                        }
                    )
            self.request_count += 1
        decode_sec = time.perf_counter() - started
        rtf = (decode_sec / duration) if duration > 0 else None
        full_text = "".join(seg["text"] for seg in segments)
        return {
            "ok": True,
            "text": full_text,
            "language": lang,
            "use_itn": itn,
            "model": self.model_path.name,
            "duration_sec": round(duration, 3),
            "decode_sec": round(decode_sec, 4),
            "rtf": round(rtf, 4) if rtf is not None else None,
            "segments": segments,
        }

    def transcribe_bytes(
        self,
        raw: bytes,
        filename: str = "",
        mime_type: str = "",
        language: str | None = None,
        use_itn: bool | None = None,
        chunk_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Decode arbitrary audio bytes and transcribe them."""
        t0 = time.perf_counter()
        samples, _ = decode_audio_bytes(
            raw=raw,
            filename=filename,
            mime_type=mime_type,
            ffmpeg_hint=self.ffmpeg_hint,
        )
        audio_decode_sec = time.perf_counter() - t0
        result = self.transcribe_samples(
            samples=samples,
            language=language,
            use_itn=use_itn,
            chunk_seconds=chunk_seconds,
        )
        result["audio_decode_sec"] = round(audio_decode_sec, 4)
        return result

    def status(self, host: str, port: int) -> dict[str, Any]:
        with self._load_lock:
            ready = bool(self._recognizers)
            loaded_keys = [f"{k[0]}:itn={int(k[1])}" for k in self._recognizers]
        return {
            "ok": True,
            "ready": ready,
            "engine": "sensevoice-fast-asr",
            "version": GATEWAY_VERSION,
            "transcribe_version": TRANSCRIBE_VERSION,
            "model": self.model_path.name,
            "device": "cpu",
            "threads": self.threads,
            "language": self.default_language,
            "use_itn": self.default_use_itn,
            "loaded_profiles": loaded_keys,
            "load_seconds": (
                round(self.load_seconds, 3) if self.load_seconds is not None else None
            ),
            "host": host,
            "port": port,
            "request_count": self.request_count,
            "uptime_sec": round(time.time() - self.started_at, 1),
        }


class AsrGatewayServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: SenseVoiceGatewayEngine,
        max_bytes: int,
        quiet: bool = False,
    ) -> None:
        self.engine = engine
        self.max_bytes = max_bytes
        self.quiet = quiet
        super().__init__(server_address, AsrGatewayHandler)


class AsrGatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        server = self.server
        if isinstance(server, AsrGatewayServer) and server.quiet:
            return
        super().log_message(format, *args)

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.close_connection = True

    def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _send_text(self, text: str, status: int = 200) -> None:
        data = text.encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def do_OPTIONS(self) -> None:
        try:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self._send_cors_headers()
            self.end_headers()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        server = self.server
        assert isinstance(server, AsrGatewayServer)
        path = urllib.parse.urlparse(self.path).path.rstrip("/") or "/"
        host, port = server.server_address[:2]

        if path in ("/", "/health", "/v1/health"):
            self._send_json(server.engine.status(str(host), int(port)))
            return

        if path == "/v1/models":
            self._send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "sense-voice-small",
                            "object": "model",
                            "owned_by": "sensevoice-fast-asr",
                            "model_file": server.engine.model_path.name,
                        }
                    ],
                }
            )
            return

        self._send_json({"ok": False, "error": "Not found"}, status=404)

    def _read_body(self) -> bytes:
        server = self.server
        assert isinstance(server, AsrGatewayServer)
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise TranscriberError("缺少 Content-Length 请求头")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise TranscriberError("无效的 Content-Length") from exc
        if length <= 0:
            raise TranscriberError("请求体为空")
        if length > server.max_bytes:
            mb = server.max_bytes // (1024 * 1024)
            raise TranscriberError(f"音频体积超过上限 ({mb} MB)")
        return self.rfile.read(length)

    def do_POST(self) -> None:
        server = self.server
        assert isinstance(server, AsrGatewayServer)
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")
        if path not in ("/transcribe", "/v1/audio/transcriptions"):
            self._send_json({"ok": False, "error": "Not found"}, status=404)
            return

        qs = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items() if v}
        try:
            body = self._read_body()
            content_type = self.headers.get("Content-Type", "")
            ct_lower = content_type.split(";", 1)[0].strip().lower()

            language: str | None = qs.get("language")
            use_itn: bool | None = (
                parse_bool(qs["use_itn"]) if "use_itn" in qs else None
            )
            chunk_seconds: float | None = (
                float(qs["chunk_seconds"]) if "chunk_seconds" in qs else None
            )
            response_format = (qs.get("response_format") or "json").strip().lower()
            filename = qs.get("filename", "")
            mime_type = ct_lower
            audio_bytes: bytes

            if ct_lower == "application/json":
                try:
                    payload = json.loads(body.decode("utf-8"))
                except Exception as exc:
                    raise TranscriberError(f"JSON 解析失败：{exc}") from exc
                if not isinstance(payload, dict):
                    raise TranscriberError("JSON 请求体必须是对象")
                audio_b64 = payload.get("audio_base64") or payload.get("audio") or ""
                audio_bytes, data_mime = decode_base64_audio(str(audio_b64))
                filename = str(payload.get("filename") or filename)
                mime_type = str(payload.get("mime_type") or data_mime or "")
                if "language" in payload and payload["language"] is not None:
                    language = str(payload["language"])
                if "use_itn" in payload and payload["use_itn"] is not None:
                    use_itn = parse_bool(payload["use_itn"])
                if "chunk_seconds" in payload and payload["chunk_seconds"] is not None:
                    chunk_seconds = float(payload["chunk_seconds"])
                if "response_format" in payload and payload["response_format"]:
                    response_format = str(payload["response_format"]).strip().lower()

            elif ct_lower == "multipart/form-data":
                fields, files = parse_multipart_form(content_type, body)
                file_item = files.get("file") or files.get("audio")
                if file_item is None and files:
                    file_item = next(iter(files.values()))
                if file_item is None:
                    raise TranscriberError("multipart 请求缺少 file 字段")
                filename, mime_type, audio_bytes = file_item
                if "language" in fields and fields["language"].strip():
                    language = fields["language"]
                if "use_itn" in fields and fields["use_itn"].strip():
                    use_itn = parse_bool(fields["use_itn"])
                if "chunk_seconds" in fields and fields["chunk_seconds"].strip():
                    chunk_seconds = float(fields["chunk_seconds"])
                if "response_format" in fields and fields["response_format"].strip():
                    response_format = fields["response_format"].strip().lower()

            else:
                audio_bytes = body

            result = server.engine.transcribe_bytes(
                raw=audio_bytes,
                filename=filename,
                mime_type=mime_type,
                language=language,
                use_itn=use_itn,
                chunk_seconds=chunk_seconds,
            )
            if response_format == "text":
                self._send_text(str(result.get("text") or ""))
            else:
                self._send_json(result)
        except TranscriberError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=500)


def bind_gateway_server(
    host: str,
    port: int,
    fallback_end: int,
    engine: SenseVoiceGatewayEngine,
    max_bytes: int,
    quiet: bool = False,
) -> tuple[AsrGatewayServer, int]:
    """Bind HTTP server on port, falling back within [port, fallback_end] on conflict."""
    candidates = [port]
    if fallback_end >= port:
        candidates.extend(p for p in range(port + 1, fallback_end + 1))

    last_exc: OSError | None = None
    for candidate in candidates:
        try:
            server = AsrGatewayServer(
                (host, candidate),
                engine=engine,
                max_bytes=max_bytes,
                quiet=quiet,
            )
            return server, int(server.server_address[1])
        except OSError as exc:
            last_exc = exc
            if getattr(exc, "winerror", None) in (10013, 10048) or exc.errno in (
                98,
                48,
                13,
            ):
                continue
            raise
    raise TranscriberError(
        f"无法绑定端口 {port}..{max(candidates)}：{last_exc}"
    )


def load_local_config(path: Path = LOCAL_CONFIG_FILE) -> dict[str, Any]:
    """Load optional gitignored local overrides (e.g. shared model_dir)."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def build_parser() -> argparse.ArgumentParser:
    local_cfg = load_local_config()
    env_model_dir = (
        os.environ.get("SENSEVOICE_MODEL_DIR")
        or str(local_cfg.get("model_dir") or "").strip()
        or str(DEFAULT_MODEL_DIR)
    )
    env_port = int(os.environ.get("SENSEVOICE_PORT") or local_cfg.get("port") or DEFAULT_PORT)
    env_threads = int(os.environ.get("SENSEVOICE_THREADS") or local_cfg.get("threads") or 0)
    env_lang = str(
        os.environ.get("SENSEVOICE_LANGUAGE") or local_cfg.get("language") or "auto"
    )

    parser = argparse.ArgumentParser(
        description="SenseVoice Fast ASR 本地常驻 HTTP 网关（纯 CPU，0 显存占用）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="监听地址（默认仅本机）")
    parser.add_argument("--port", type=int, default=env_port, help="首选监听端口")
    parser.add_argument(
        "--port-fallback-end",
        type=int,
        default=DEFAULT_PORT_FALLBACK_END,
        help="端口冲突时的自动回退上限（含）",
    )
    parser.add_argument(
        "--port-file",
        default=str(DEFAULT_PORT_FILE),
        help="记录当前实际监听端口的文件路径（传入空字符串可禁用）",
    )
    parser.add_argument(
        "--model-dir",
        default=env_model_dir,
        help="模型目录（含 model.int8.onnx 或 model.onnx 与 tokens.txt）",
    )
    parser.add_argument("--model", default=None, help="直接指定 .onnx 模型路径")
    parser.add_argument("--tokens", default=None, help="直接指定 tokens.txt 路径")
    parser.add_argument(
        "--precision",
        choices=["auto", "int8", "fp32"],
        default="auto",
        help="auto 优先 int8，不存在时回退 fp32",
    )
    parser.add_argument(
        "--language",
        choices=list(SUPPORTED_LANGUAGES),
        default=env_lang if env_lang in SUPPORTED_LANGUAGES else "auto",
        help="默认识别语言",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=DEFAULT_CHUNK_SECONDS,
        help="长音频分块时长（秒，建议 <= 30）",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=env_threads,
        help="CPU 线程数；0 表示自动（最多 8）",
    )
    parser.add_argument("--no-itn", action="store_true", help="默认关闭逆文本归一化")
    parser.add_argument("--ffmpeg", default=None, help="可选 ffmpeg 可执行文件路径")
    parser.add_argument(
        "--max-mb",
        type=int,
        default=DEFAULT_MAX_MB,
        help="单次请求允许的最大音频体积（MB）",
    )
    parser.add_argument("--quiet", action="store_true", help="静默 HTTP 访问日志")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {GATEWAY_VERSION}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    port_file = Path(args.port_file).expanduser() if args.port_file else None
    server: AsrGatewayServer | None = None

    try:
        model_path, tokens_path = resolve_model_files(
            args.model_dir, args.model, args.tokens, args.precision
        )
        engine = SenseVoiceGatewayEngine(
            model_path=model_path,
            tokens_path=tokens_path,
            threads=args.threads,
            default_language=args.language,
            default_use_itn=not args.no_itn,
            chunk_seconds=args.chunk_seconds,
            ffmpeg_hint=args.ffmpeg,
        )
        load_sec = engine.preload()
        server, bound_port = bind_gateway_server(
            host=args.host,
            port=args.port,
            fallback_end=max(args.port, args.port_fallback_end),
            engine=engine,
            max_bytes=max(1, int(args.max_mb)) * 1024 * 1024,
            quiet=args.quiet,
        )
        if port_file is not None:
            port_file.parent.mkdir(parents=True, exist_ok=True)
            port_file.write_text(str(bound_port), encoding="utf-8")

        def _handle_stop(signum: int, _frame: Any) -> None:
            if server is not None:
                threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, _handle_stop)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handle_stop)

        print(
            f"[ASR Gateway] Ready on http://{args.host}:{bound_port} "
            f"(model={model_path.name}, threads={engine.threads}, "
            f"load={load_sec:.2f}s, device=cpu)",
            flush=True,
        )
        server.serve_forever(poll_interval=0.25)
    except TranscriberError as exc:
        eprint(f"错误：{exc}")
        return 1
    except OSError as exc:
        eprint(f"错误：{exc}")
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            try:
                server.server_close()
            except Exception:
                pass
        if port_file is not None:
            try:
                if port_file.exists():
                    port_file.unlink()
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
