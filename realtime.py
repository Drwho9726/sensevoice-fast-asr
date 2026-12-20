#!/usr/bin/env python3
"""SenseVoice Fast ASR — Mode 2: real-time streaming & low-latency dictation engine.

Pure CPU inference via sherpa-onnx (0 VRAM). Supports two dictation modes:
  - streaming (Mode 2, default): live microphone capture with ~250 ms incremental
    partial transcripts + silence/length auto-commit (ideal for inline gray ghost text).
  - batch (Mode 1): zero-CPU-while-speaking recording with one-shot fast decode on stop.

Interfaces:
  - Interactive CLI: `python realtime.py` (press Enter to toggle recording)
  - JSON-Lines stdio worker: `python realtime.py --stdio` (for desktop/IDE plugins)
    Commands (stdin, one JSON object per line):
      {"cmd": "start", "mode": "streaming"|"batch", "language": "auto"}
      {"cmd": "stop"}
      {"cmd": "cancel"}
      {"cmd": "ping"}
      {"cmd": "quit"}
    Events (stdout, one JSON object per line):
      {"type": "ready", "model": "...", "device": "cpu", "vram_mb": 0, "load_sec": ...}
      {"type": "state", "state": "idle"|"recording"|"stopping", "mode": "..."}
      {"type": "partial", "text": "...", "decode_ms": ...}
      {"type": "commit", "text": "...", "decode_ms": ...}
      {"type": "final", "text": "...", "decode_ms": ...}
      {"type": "cancelled"}
      {"type": "error", "message": "..."}
      {"type": "pong"}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from gateway import load_local_config, normalize_language, resample_linear
from transcribe import (
    DEFAULT_MODEL_DIR,
    SAMPLE_RATE,
    TranscriberError,
    eprint,
    load_recognizer,
    resolve_model_files,
)

REALTIME_VERSION = "1.0.0"
DEFAULT_MODE = "streaming"
DEFAULT_PARTIAL_INTERVAL = 0.25
DEFAULT_SILENCE_COMMIT_SEC = 1.2
DEFAULT_MAX_SEGMENT_SEC = 16.0
DEFAULT_VAD_THRESHOLD = 0.008
DEFAULT_FINAL_RMS_MIN = 0.003
_SPECIAL_TAG_RE = re.compile(r"<\|[^|]+\|>")


def clean_asr_text(text: str) -> str:
    """Strip any residual SenseVoice special tokens and surrounding whitespace."""
    return _SPECIAL_TAG_RE.sub("", text or "").strip()


def trim_leading_silence(
    samples: np.ndarray,
    threshold: float = DEFAULT_VAD_THRESHOLD * 0.6,
    preroll_samples: int = int(SAMPLE_RATE * 0.12),
) -> np.ndarray:
    """Trim leading silence while keeping a short pre-roll to preserve initial phonemes."""
    if samples.size == 0:
        return samples
    above = np.flatnonzero(np.abs(samples) >= threshold)
    if above.size == 0:
        return samples
    start = max(0, int(above[0]) - max(0, preroll_samples))
    return samples[start:]


class SenseVoiceCpuDecoder:
    """Thread-safe resident SenseVoiceSmall CPU decoder (0 VRAM)."""

    def __init__(
        self,
        model_path: Path,
        tokens_path: Path,
        threads: int = 0,
        default_language: str = "auto",
        use_itn: bool = True,
    ) -> None:
        self.model_path = model_path
        self.tokens_path = tokens_path
        self.threads = threads if threads > 0 else max(1, min(8, os.cpu_count() or 4))
        self.default_language = normalize_language(default_language, "auto")
        self.use_itn = bool(use_itn)
        self._lock = threading.Lock()
        self._recognizers: dict[str, Any] = {}
        self.load_sec = 0.0

    def _get_or_load(self, language: str) -> Any:
        lang = normalize_language(language, self.default_language)
        rec = self._recognizers.get(lang)
        if rec is not None:
            return rec
        rec, elapsed = load_recognizer(
            model_path=self.model_path,
            tokens_path=self.tokens_path,
            threads=self.threads,
            language=lang,
            use_itn=self.use_itn,
        )
        if not self._recognizers:
            self.load_sec = elapsed
        if len(self._recognizers) >= 4:
            self._recognizers.clear()
        self._recognizers[lang] = rec
        return rec

    def preload(self) -> float:
        with self._lock:
            self._get_or_load(self.default_language)
            return self.load_sec

    def decode(self, samples: np.ndarray, language: str | None = None) -> tuple[str, float]:
        """Decode 16 kHz mono float32 samples into text and elapsed milliseconds."""
        if samples.size == 0:
            return "", 0.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        if rms < DEFAULT_FINAL_RMS_MIN:
            return "", 0.0

        trimmed = np.ascontiguousarray(trim_leading_silence(samples), dtype=np.float32)
        if trimmed.size == 0:
            return "", 0.0

        lang = normalize_language(language, self.default_language)
        t0 = time.perf_counter()
        with self._lock:
            recognizer = self._get_or_load(lang)
            # Chunk safely if > 24s (SenseVoice 30s limit)
            max_chunk = int(SAMPLE_RATE * 24)
            parts: list[str] = []
            for start in range(0, trimmed.size, max_chunk):
                chunk = trimmed[start : min(start + max_chunk, trimmed.size)]
                if chunk.size == 0:
                    continue
                stream = recognizer.create_stream()
                stream.accept_waveform(SAMPLE_RATE, chunk)
                recognizer.decode_stream(stream)
                piece = clean_asr_text(stream.result.text)
                if piece:
                    parts.append(piece)
        decode_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sep = "" if lang in ("auto", "zh", "yue", "ja") else " "
        return sep.join(parts).strip(), decode_ms


class StreamingDictationBuffer:
    """Stateful streaming/batch dictation buffer with incremental partial & auto-commit."""

    def __init__(
        self,
        decode_fn: Callable[[np.ndarray, str], tuple[str, float]],
        emit_fn: Callable[[dict[str, Any]], None],
        mode: str = DEFAULT_MODE,
        language: str = "auto",
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        silence_commit_sec: float = DEFAULT_SILENCE_COMMIT_SEC,
        max_segment_sec: float = DEFAULT_MAX_SEGMENT_SEC,
        min_new_samples: int = int(SAMPLE_RATE * 0.12),
    ) -> None:
        self.decode_fn = decode_fn
        self.emit_fn = emit_fn
        self.mode = mode if mode in ("streaming", "batch") else DEFAULT_MODE
        self.language = language or "auto"
        self.vad_threshold = float(vad_threshold)
        self.silence_commit_sec = max(0.3, float(silence_commit_sec))
        self.max_segment_sec = max(3.0, min(26.0, float(max_segment_sec)))
        self.min_new_samples = max(160, int(min_new_samples))

        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._total_samples = 0
        self._speech_detected = False
        self._last_speech_ts = 0.0
        self._last_decoded_samples = 0
        self._last_partial_text = ""

    def push_audio(self, samples: np.ndarray, now: float | None = None) -> None:
        """Append 16 kHz mono float32 audio frames from microphone callback."""
        if samples.size == 0:
            return
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(arr * arr)))
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._chunks.append(arr.copy())
            self._total_samples += arr.size
            if rms >= self.vad_threshold:
                self._speech_detected = True
                self._last_speech_ts = ts
            elif not self._speech_detected and self._total_samples > int(SAMPLE_RATE * 1.0):
                # Keep only a rolling 0.3s pre-roll while waiting for speech so silence never accumulates
                keep = int(SAMPLE_RATE * 0.3)
                merged = np.concatenate(self._chunks)[-keep:]
                self._chunks = [merged]
                self._total_samples = merged.size

    def step(self, now: float | None = None) -> None:
        """Run one streaming tick: emit partial update and auto-commit on silence/length."""
        if self.mode != "streaming":
            return
        ts = time.monotonic() if now is None else now
        with self._lock:
            if not self._speech_detected or self._total_samples == 0:
                return
            duration = self._total_samples / float(SAMPLE_RATE)
            silence_elapsed = ts - self._last_speech_ts
            should_commit = (
                bool(self._last_partial_text) and silence_elapsed >= self.silence_commit_sec
            ) or duration >= self.max_segment_sec
            new_audio = (self._total_samples - self._last_decoded_samples) >= self.min_new_samples
            if not should_commit and not new_audio:
                return
            audio = np.concatenate(self._chunks)
            snapshot_samples = self._total_samples

        text, decode_ms = self.decode_fn(audio, self.language)

        with self._lock:
            self._last_decoded_samples = snapshot_samples
            if should_commit:
                committed = text or self._last_partial_text
                self._chunks.clear()
                self._total_samples = 0
                self._speech_detected = False
                self._last_speech_ts = 0.0
                self._last_decoded_samples = 0
                self._last_partial_text = ""
                if committed:
                    self.emit_fn({"type": "commit", "text": committed, "decode_ms": decode_ms})
                return

            if text and text != self._last_partial_text:
                self._last_partial_text = text
                self.emit_fn({"type": "partial", "text": text, "decode_ms": decode_ms})

    def finalize(self) -> tuple[str, float]:
        """Decode any remaining audio in the active buffer and reset state."""
        with self._lock:
            if self._total_samples == 0 or (self.mode == "streaming" and not self._speech_detected):
                self._chunks.clear()
                self._total_samples = 0
                self._speech_detected = False
                self._last_partial_text = ""
                return "", 0.0
            audio = np.concatenate(self._chunks)
            fallback = self._last_partial_text
            self._chunks.clear()
            self._total_samples = 0
            self._speech_detected = False
            self._last_decoded_samples = 0
            self._last_partial_text = ""

        text, decode_ms = self.decode_fn(audio, self.language)
        return (text or fallback), decode_ms


class MicrophoneRecorder:
    """Low-latency microphone capture via sounddevice (auto-resamples to 16 kHz mono)."""

    def __init__(self, device: int | str | None = None) -> None:
        self.device = device
        self._stream: Any = None
        self._src_rate = SAMPLE_RATE

    def start(self, on_samples: Callable[[np.ndarray], None]) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise TranscriberError(
                "缺少 sounddevice。请运行：pip install sounddevice"
            ) from exc

        def _callback(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
            mono = indata[:, 0] if indata.ndim > 1 else indata.reshape(-1)
            if self._src_rate != SAMPLE_RATE:
                mono = resample_linear(mono, self._src_rate, SAMPLE_RATE)
            on_samples(np.asarray(mono, dtype=np.float32))

        # Prefer direct 16 kHz capture (~35 ms startup); fall back to device native rate if needed.
        try:
            self._src_rate = SAMPLE_RATE
            stream = sd.InputStream(
                device=self.device,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=800,  # 50 ms blocks
                callback=_callback,
            )
            stream.start()
            self._stream = stream
            return
        except Exception:
            dev_info = sd.query_devices(self.device, kind="input")
            self._src_rate = int(round(float(dev_info["default_samplerate"])))
            blocksize = max(256, int(round(self._src_rate * 0.05)))
            stream = sd.InputStream(
                device=self.device,
                samplerate=self._src_rate,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                callback=_callback,
            )
            stream.start()
            self._stream = stream

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            finally:
                try:
                    stream.close()
                except Exception:
                    pass


class RealtimeController:
    """Coordinates MicrophoneRecorder + StreamingDictationBuffer + background decode loop."""

    def __init__(
        self,
        decoder: SenseVoiceCpuDecoder,
        emit_fn: Callable[[dict[str, Any]], None],
        recorder: MicrophoneRecorder | None = None,
        partial_interval: float = DEFAULT_PARTIAL_INTERVAL,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        silence_commit_sec: float = DEFAULT_SILENCE_COMMIT_SEC,
        max_segment_sec: float = DEFAULT_MAX_SEGMENT_SEC,
    ) -> None:
        self.decoder = decoder
        self.emit_fn = emit_fn
        self.recorder = recorder or MicrophoneRecorder()
        self.partial_interval = max(0.08, float(partial_interval))
        self.vad_threshold = float(vad_threshold)
        self.silence_commit_sec = float(silence_commit_sec)
        self.max_segment_sec = float(max_segment_sec)

        self._ctrl_lock = threading.Lock()
        self._buffer: StreamingDictationBuffer | None = None
        self._stop_event: threading.Event | None = None
        self._worker_thread: threading.Thread | None = None
        self._mode = DEFAULT_MODE

    def start(self, mode: str = DEFAULT_MODE, language: str | None = None) -> None:
        with self._ctrl_lock:
            if self._buffer is not None:
                return
            chosen_mode = mode if mode in ("streaming", "batch") else DEFAULT_MODE
            chosen_lang = language or self.decoder.default_language
            self._mode = chosen_mode
            buf = StreamingDictationBuffer(
                decode_fn=self.decoder.decode,
                emit_fn=self.emit_fn,
                mode=chosen_mode,
                language=chosen_lang,
                vad_threshold=self.vad_threshold,
                silence_commit_sec=self.silence_commit_sec,
                max_segment_sec=self.max_segment_sec,
            )
            stop_ev = threading.Event()
            try:
                self.recorder.start(buf.push_audio)
            except Exception as exc:
                self.emit_fn({"type": "error", "message": f"无法打开麦克风：{exc}"})
                self.emit_fn({"type": "state", "state": "idle", "mode": chosen_mode})
                return

            self._buffer = buf
            self._stop_event = stop_ev
            if chosen_mode == "streaming":
                t = threading.Thread(
                    target=self._run_loop,
                    args=(buf, stop_ev),
                    name="sensevoice-stream",
                    daemon=True,
                )
                self._worker_thread = t
                t.start()
            self.emit_fn({"type": "state", "state": "recording", "mode": chosen_mode})

    def _run_loop(self, buf: StreamingDictationBuffer, stop_ev: threading.Event) -> None:
        while not stop_ev.wait(self.partial_interval):
            try:
                buf.step()
            except Exception as exc:
                self.emit_fn({"type": "error", "message": f"流式转写异常：{exc}"})

    def stop(self) -> None:
        with self._ctrl_lock:
            buf = self._buffer
            stop_ev = self._stop_event
            worker = self._worker_thread
            mode = self._mode
            self._buffer = None
            self._stop_event = None
            self._worker_thread = None

        if buf is None:
            self.emit_fn({"type": "state", "state": "idle", "mode": mode})
            return

        self.emit_fn({"type": "state", "state": "stopping", "mode": mode})
        if stop_ev is not None:
            stop_ev.set()
        self.recorder.stop()
        if worker is not None:
            worker.join(timeout=2.0)

        try:
            text, decode_ms = buf.finalize()
            self.emit_fn({"type": "final", "text": text, "decode_ms": decode_ms})
        except Exception as exc:
            self.emit_fn({"type": "error", "message": f"最终转写失败：{exc}"})
        finally:
            self.emit_fn({"type": "state", "state": "idle", "mode": mode})

    def cancel(self) -> None:
        with self._ctrl_lock:
            buf = self._buffer
            stop_ev = self._stop_event
            worker = self._worker_thread
            mode = self._mode
            self._buffer = None
            self._stop_event = None
            self._worker_thread = None

        if buf is None:
            self.emit_fn({"type": "state", "state": "idle", "mode": mode})
            return

        if stop_ev is not None:
            stop_ev.set()
        self.recorder.stop()
        if worker is not None:
            worker.join(timeout=1.0)
        self.emit_fn({"type": "cancelled"})
        self.emit_fn({"type": "state", "state": "idle", "mode": mode})


def run_stdio_loop(controller: RealtimeController, stdin=None) -> int:
    """Process JSON-Lines commands from stdin until EOF or quit."""
    stream = sys.stdin if stdin is None else stdin
    for raw_line in stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            controller.emit_fn({"type": "error", "message": f"无效指令 JSON：{exc}"})
            continue
        if not isinstance(msg, dict):
            continue
        cmd = str(msg.get("cmd") or "").strip().lower()
        if cmd == "start":
            controller.start(
                mode=str(msg.get("mode") or DEFAULT_MODE),
                language=str(msg["language"]) if msg.get("language") else None,
            )
        elif cmd == "stop":
            controller.stop()
        elif cmd == "cancel":
            controller.cancel()
        elif cmd == "ping":
            controller.emit_fn({"type": "pong"})
        elif cmd == "quit":
            controller.cancel()
            return 0
        else:
            controller.emit_fn({"type": "error", "message": f"未知指令：{cmd}"})
    controller.cancel()
    return 0


def build_parser() -> argparse.ArgumentParser:
    local_cfg = load_local_config()
    env_model_dir = (
        os.environ.get("SENSEVOICE_MODEL_DIR")
        or str(local_cfg.get("model_dir") or "").strip()
        or str(DEFAULT_MODEL_DIR)
    )
    env_threads = int(os.environ.get("SENSEVOICE_THREADS") or local_cfg.get("threads") or 0)
    env_lang = str(os.environ.get("SENSEVOICE_LANGUAGE") or local_cfg.get("language") or "auto")

    parser = argparse.ArgumentParser(
        description="SenseVoice Fast ASR — 实时流式 & 低延迟麦克风转写引擎（纯 CPU，0 显存）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--stdio", action="store_true", help="启用 JSON-Lines stdin/stdout 常驻协议")
    parser.add_argument("--mode", choices=["streaming", "batch"], default=DEFAULT_MODE, help="识别模式：streaming=实时流式，batch=单次快录")
    parser.add_argument("--model-dir", default=env_model_dir, help="模型目录（含 model.int8.onnx 与 tokens.txt）")
    parser.add_argument("--model", default=None, help="直接指定 .onnx 模型路径")
    parser.add_argument("--tokens", default=None, help="直接指定 tokens.txt 路径")
    parser.add_argument("--precision", choices=["auto", "int8", "fp32"], default="auto")
    parser.add_argument("--language", default=env_lang, help="默认识别语言（auto/zh/en/ja/ko/yue）")
    parser.add_argument("--threads", type=int, default=env_threads, help="CPU 线程数；0 表示自动（最多 8）")
    parser.add_argument("--no-itn", action="store_true", help="关闭逆文本归一化")
    parser.add_argument("--partial-interval", type=float, default=DEFAULT_PARTIAL_INTERVAL, help="流式增量刷新间隔（秒）")
    parser.add_argument("--silence-commit-sec", type=float, default=DEFAULT_SILENCE_COMMIT_SEC, help="静音自动断句提交阈值（秒）")
    parser.add_argument("--max-segment-sec", type=float, default=DEFAULT_MAX_SEGMENT_SEC, help="单段最长时长（秒，超出自动提交）")
    parser.add_argument("--vad-threshold", type=float, default=DEFAULT_VAD_THRESHOLD, help="人声能量 RMS 门限")
    parser.add_argument("--version", action="version", version=f"%(prog)s {REALTIME_VERSION}")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(argv)

    emit_lock = threading.Lock()

    def emit_json(event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False)
        with emit_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    try:
        model_path, tokens_path = resolve_model_files(
            args.model_dir, args.model, args.tokens, args.precision
        )
        decoder = SenseVoiceCpuDecoder(
            model_path=model_path,
            tokens_path=tokens_path,
            threads=args.threads,
            default_language=args.language,
            use_itn=not args.no_itn,
        )
        load_sec = decoder.preload()

        if args.stdio:
            controller = RealtimeController(
                decoder=decoder,
                emit_fn=emit_json,
                partial_interval=args.partial_interval,
                vad_threshold=args.vad_threshold,
                silence_commit_sec=args.silence_commit_sec,
                max_segment_sec=args.max_segment_sec,
            )
            emit_json(
                {
                    "type": "ready",
                    "version": REALTIME_VERSION,
                    "model": model_path.name,
                    "threads": decoder.threads,
                    "device": "cpu",
                    "vram_mb": 0,
                    "load_sec": round(load_sec, 3),
                }
            )
            return run_stdio_loop(controller)

        # Interactive terminal mode
        def emit_cli(event: dict[str, Any]) -> None:
            etype = event.get("type")
            if etype == "partial":
                sys.stdout.write(f"\r\033[K[实时] {event.get('text', '')}")
                sys.stdout.flush()
            elif etype in ("commit", "final"):
                text = event.get("text", "")
                if text:
                    sys.stdout.write(f"\r\033[K[确定] {text}\n")
                    sys.stdout.flush()
            elif etype == "error":
                eprint(f"\n错误：{event.get('message', '')}")

        controller = RealtimeController(
            decoder=decoder,
            emit_fn=emit_cli,
            partial_interval=args.partial_interval,
            vad_threshold=args.vad_threshold,
            silence_commit_sec=args.silence_commit_sec,
            max_segment_sec=args.max_segment_sec,
        )
        print(
            f"[SenseVoice Realtime] 已就绪（model={model_path.name}, device=cpu, "
            f"vram=0MB, mode={args.mode}, load={load_sec:.2f}s）",
            flush=True,
        )
        signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
        while True:
            input("按 Enter 开始录音（Ctrl+C 退出）...")
            controller.start(mode=args.mode, language=args.language)
            input("录音中，按 Enter 停止...\n")
            controller.stop()
    except (TranscriberError, KeyboardInterrupt, EOFError) as exc:
        if isinstance(exc, TranscriberError):
            if args.stdio:
                emit_json({"type": "error", "message": str(exc)})
            else:
                eprint(f"错误：{exc}")
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
