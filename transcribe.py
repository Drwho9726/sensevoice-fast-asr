#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast long-form audio/video transcription with SenseVoice Small.

Pipeline:
    local media or URL
        -> yt-dlp downloads audio only (URL mode)
        -> ffmpeg converts to 16 kHz mono 16-bit WAV
        -> 24-second chunks are decoded by sherpa-onnx + SenseVoice Small
        -> Markdown / plain text / JSON transcript

The 24-second fixed chunking is intentional: long, continuous speech often has
no silence for a VAD to split on, while SenseVoice is designed for short
utterances. Fixed chunks keep accuracy stable and let the decoder stream the
WAV without loading the whole recording into memory.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path

__version__ = "1.0.0"

BASE = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = BASE / "models" / "sense-voice"
DEFAULT_OUTPUT_ROOT = BASE / "outputs"
SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2  # 16-bit PCM
CHANNELS = 1
DEFAULT_CHUNK_SECONDS = 24.0
DEFAULT_SLEEP_SECONDS = 3.0

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_WINDOWS_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class TranscriberError(RuntimeError):
    """A user-facing error with an actionable message."""


@dataclass(frozen=True)
class Source:
    kind: str  # "file" or "url"
    location: str  # absolute path for files, URL for network sources
    display: str  # safe, user-facing label written into the transcript
    stem: str  # suggested output file stem


def eprint(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, **kwargs)


def format_timestamp(seconds: float) -> str:
    """Render seconds as mm:ss, or hh:mm:ss when the recording is over an hour."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def chunk_ranges(total_samples: int, chunk_samples: int):
    """Yield [start, end) sample ranges covering the whole recording."""
    if chunk_samples <= 0:
        raise ValueError("chunk_samples must be positive")
    for start in range(0, max(0, total_samples), chunk_samples):
        yield start, min(start + chunk_samples, total_samples)


def guess_stem_from_url(url: str) -> str:
    """Pick a stable output name from a URL, preferring Bilibili video IDs."""
    match = re.search(r"(BV[0-9A-Za-z]+)", url)
    if match:
        return match.group(1)
    match = re.search(r"(av\d+)", url, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    leaf = Path(url.split("?", 1)[0].rstrip("/")).name
    return re.sub(r"[^\w.-]+", "_", leaf)[:80] or "transcript"


def normalize_source(raw: str) -> Source:
    """Turn a CLI argument into a local file or a downloadable URL."""
    value = raw.strip().strip('"').strip("'")
    if not value:
        raise TranscriberError("输入为空")

    path = Path(value).expanduser()
    if path.exists():
        if not path.is_file():
            raise TranscriberError(f"不是文件：{path}")
        return Source(
            kind="file",
            location=str(path.resolve()),
            display=path.name,
            stem=path.stem,
        )

    if value.lower().startswith(("http://", "https://")):
        return Source(
            kind="url",
            location=value,
            display=value,
            stem=guess_stem_from_url(value),
        )

    if re.fullmatch(r"BV[0-9A-Za-z]+", value):
        return Source(
            kind="url",
            location=f"https://www.bilibili.com/video/{value}",
            display=f"https://www.bilibili.com/video/{value}",
            stem=value,
        )

    if re.fullmatch(r"av\d+", value, re.IGNORECASE):
        return Source(
            kind="url",
            location=f"https://www.bilibili.com/video/{value.lower()}",
            display=f"https://www.bilibili.com/video/{value.lower()}",
            stem=value.lower(),
        )

    raise TranscriberError(f"找不到本地文件，也不是可识别的 URL/BV 号：{raw}")


def find_ffmpeg(explicit: str | None) -> str:
    """Locate ffmpeg without relying on a machine-specific absolute path."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    env_value = os.environ.get("FFMPEG_BIN")
    if env_value:
        candidates.append(env_value)
    candidates.extend(
        [
            str(BASE / "bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")),
            "ffmpeg",
        ]
    )

    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_dir():
            path = path / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if path.is_file():
            return str(path.resolve())
        found = shutil.which(candidate)
        if found:
            return found
    raise TranscriberError(
        "找不到 ffmpeg。请先安装 ffmpeg 并加入 PATH，或用 --ffmpeg 指定可执行文件。"
    )


def download_audio(
    url: str,
    workdir: Path,
    sleep_seconds: float,
    cookies_from_browser: str | None = None,
) -> tuple[Path, float]:
    """Download the best audio-only stream with yt-dlp."""
    try:
        import yt_dlp  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise TranscriberError(
            "缺少 yt-dlp。请运行：pip install -r requirements.txt"
        ) from exc

    if sleep_seconds > 0:
        delay = sleep_seconds + random.uniform(0, 2)
        eprint(f"等待 {delay:.1f}s 后开始下载（可用 --sleep 0 关闭）...")
        time.sleep(delay)

    outtmpl = str(workdir / "%(id)s.%(ext)s")
    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-f",
        "bestaudio/best",
        "--no-playlist",
        "--no-warnings",
        "--no-part",
        "--retries",
        "3",
        "--socket-timeout",
        "30",
        "-o",
        outtmpl,
        url,
    ]
    if cookies_from_browser:
        command.extend(["--cookies-from-browser", cookies_from_browser])

    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip()[-800:]
        raise TranscriberError(f"yt-dlp 下载失败：{tail}")

    files = [
        path
        for path in workdir.iterdir()
        if path.is_file() and not path.name.endswith((".part", ".ytdl"))
    ]
    if not files:
        raise TranscriberError("yt-dlp 没有产出音频文件")
    audio = max(files, key=lambda path: path.stat().st_size)
    return audio, time.perf_counter() - started


def to_wav(ffmpeg: str, source: Path, destination: Path) -> float:
    """Convert any input to 16 kHz mono 16-bit PCM WAV."""
    command = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vn",
        "-ac",
        str(CHANNELS),
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(destination),
    ]
    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0 or not destination.is_file():
        detail = result.stderr.decode("utf-8", errors="replace")[-800:]
        raise TranscriberError(f"ffmpeg 转码失败：{detail}")
    return time.perf_counter() - started


def resolve_model_files(
    model_dir: str | Path,
    model: str | None,
    tokens: str | None,
    precision: str,
) -> tuple[Path, Path]:
    """Resolve model.onnx / tokens.txt with a clear error if anything is missing."""
    directory = Path(model_dir).expanduser()

    if model:
        model_path = Path(model).expanduser()
        if not model_path.is_absolute() and not model_path.is_file():
            model_path = directory / model_path
    else:
        if precision == "int8":
            names = ["model.int8.onnx"]
        elif precision == "fp32":
            names = ["model.onnx"]
        else:
            names = ["model.int8.onnx", "model.onnx"]
        model_path = next(
            (directory / name for name in names if (directory / name).is_file()),
            directory / names[0],
        )

    tokens_path = (
        Path(tokens).expanduser() if tokens else directory / "tokens.txt"
    )
    if tokens and not tokens_path.is_absolute() and not tokens_path.is_file():
        tokens_path = directory / tokens_path

    if not model_path.is_file():
        raise TranscriberError(
            f"模型文件不存在：{model_path}\n"
            "请先运行：python scripts/download_models.py"
        )
    if not tokens_path.is_file():
        raise TranscriberError(
            f"tokens.txt 不存在：{tokens_path}\n"
            "请先运行：python scripts/download_models.py"
        )
    return model_path.resolve(), tokens_path.resolve()


def load_recognizer(
    model_path: Path,
    tokens_path: Path,
    threads: int,
    language: str,
    use_itn: bool,
):
    """Create a sherpa-onnx SenseVoice recognizer."""
    try:
        import sherpa_onnx
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise TranscriberError(
            "缺少 sherpa-onnx。请运行：pip install -r requirements.txt"
        ) from exc

    started = time.perf_counter()
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model_path),
        tokens=str(tokens_path),
        num_threads=max(1, threads),
        provider="cpu",
        language=language,
        use_itn=use_itn,
    )
    return recognizer, time.perf_counter() - started


def decode_wav(
    recognizer,
    wav_path: Path,
    chunk_seconds: float,
    progress: bool = True,
) -> tuple[float, list[dict], float]:
    """Decode a 16 kHz mono WAV in fixed-size chunks, streaming from disk."""
    import numpy as np

    chunk_frames = int(round(chunk_seconds * SAMPLE_RATE))
    if chunk_frames <= 0:
        raise TranscriberError("--chunk-seconds 必须大于 0")

    segments: list[dict] = []
    started = time.perf_counter()

    with wave.open(str(wav_path), "rb") as wav:
        actual = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate())
        expected = (CHANNELS, SAMPLE_WIDTH, SAMPLE_RATE)
        if actual != expected:
            raise TranscriberError(
                "内部错误：WAV 必须是 16 kHz、单声道、16-bit PCM"
            )
        total_frames = wav.getnframes()
        if total_frames <= 0:
            raise TranscriberError("音频为空，无法转写")
        duration = total_frames / SAMPLE_RATE

        position = 0
        while position < total_frames:
            frame_count = min(chunk_frames, total_frames - position)
            raw = wav.readframes(frame_count)
            if not raw:
                break
            # Guard against a truncated final frame.
            raw = raw[: len(raw) // SAMPLE_WIDTH * SAMPLE_WIDTH]
            samples = (
                np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            )

            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            recognizer.decode_stream(stream)
            text = (stream.result.text or "").strip()
            if text:
                segments.append(
                    {
                        "start": round(position / SAMPLE_RATE, 3),
                        "end": round((position + frame_count) / SAMPLE_RATE, 3),
                        "text": text,
                    }
                )

            position += frame_count
            if progress:
                eprint(
                    f"\r转写 {position / SAMPLE_RATE:.0f}s / {duration:.0f}s",
                    end="",
                    flush=True,
                )

    if progress:
        eprint()
    return duration, segments, time.perf_counter() - started


def safe_stem(name: str) -> str:
    """Make a string safe as a filename on Windows, macOS and Linux."""
    cleaned = _INVALID_FILENAME_CHARS.sub("_", name).strip().strip(".")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return "transcript"
    if cleaned.upper() in _RESERVED_WINDOWS_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned[:100]


def unique_path(path: Path, overwrite: bool) -> Path:
    """Avoid silently overwriting an existing transcript."""
    if overwrite or not path.exists():
        return path
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise TranscriberError(f"无法为输出文件找到可用名称：{path}")


def render_markdown(
    meta: dict,
    segments: list[dict],
    timestamps: bool = False,
) -> str:
    rtf = meta["timings"]["rtf"]
    rtf_text = f"{rtf:.3f}" if rtf is not None else "-"
    header = (
        f"# {meta['title']}\n\n"
        f"> 来源：{meta['source']} ｜ 时长 {format_timestamp(meta['duration_sec'])} ｜ "
        f"转写 {meta['timings']['decode_sec']:.1f}s ｜ RTF {rtf_text} ｜ "
        f"模型 {meta['model']} ｜ {meta['created_at']}\n\n"
    )
    if not segments:
        body = "（未识别到语音）"
    elif timestamps:
        body = "\n\n".join(
            f"[{format_timestamp(segment['start'])}] {segment['text']}"
            for segment in segments
        )
    else:
        body = "".join(segment["text"] for segment in segments)
    return header + body.rstrip() + "\n"


def render_json(meta: dict, segments: list[dict]) -> str:
    payload = dict(meta)
    payload["text"] = "".join(segment["text"] for segment in segments)
    payload["segments"] = segments
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def render_text(segments: list[dict], timestamps: bool = False) -> str:
    if not segments:
        return "（未识别到语音）\n"
    if timestamps:
        body = "\n\n".join(
            f"[{format_timestamp(segment['start'])}] {segment['text']}"
            for segment in segments
        )
    else:
        body = "".join(segment["text"] for segment in segments)
    return body.rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用 SenseVoice Small 快速把长音频/视频转成文字稿（本地 CPU）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input",
        help="本地音视频文件，或 B 站 BV 号/视频 URL/yt-dlp 支持的 URL",
    )
    parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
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
        "--output",
        "--outdir",
        dest="outdir",
        default=None,
        help="输出目录（默认 outputs/<日期>/）",
    )
    parser.add_argument("--name", default=None, help="输出文件名（不含扩展名）")
    parser.add_argument("--title", default=None, help="文稿标题（默认取文件名/视频 ID）")
    parser.add_argument(
        "--format",
        choices=["md", "txt", "json"],
        default="md",
        help="输出格式",
    )
    parser.add_argument(
        "--language",
        choices=["auto", "zh", "en", "ja", "ko", "yue"],
        default="auto",
        help="识别语言",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=DEFAULT_CHUNK_SECONDS,
        help="分块时长；SenseVoice 建议不超过 30 秒",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU 线程数；0 表示自动（最多 8）",
    )
    parser.add_argument(
        "--no-itn",
        action="store_true",
        help="关闭逆文本归一化（数字、日期等不自动规范化）",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="Markdown/TXT 中每块前加时间戳",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="把下载/转码前的原始音频保留到输出目录",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=DEFAULT_SLEEP_SECONDS,
        help="URL 下载前的等待秒数（本地文件忽略）",
    )
    parser.add_argument("--ffmpeg", default=None, help="ffmpeg 可执行文件路径")
    parser.add_argument(
        "--cookies-from-browser",
        default=None,
        metavar="BROWSER",
        help="可选：从本机浏览器读取 cookie（如 chrome/edge/firefox），默认不使用",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖同名输出文件（默认自动加 -1、-2 后缀）",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def run(args: argparse.Namespace) -> Path:
    if not (0 < args.chunk_seconds <= 30):
        raise TranscriberError("--chunk-seconds 必须在 0 到 30 秒之间")
    if not (args.sleep >= 0):
        raise TranscriberError("--sleep 不能为负数")
    if args.threads < 0:
        raise TranscriberError("--threads 不能为负数")

    source = normalize_source(args.input)
    ffmpeg = find_ffmpeg(args.ffmpeg)
    model_path, tokens_path = resolve_model_files(
        args.model_dir, args.model, args.tokens, args.precision
    )
    threads = args.threads if args.threads > 0 else min(8, os.cpu_count() or 4)
    outdir = (
        Path(args.outdir).expanduser()
        if args.outdir
        else DEFAULT_OUTPUT_ROOT / dt.date.today().isoformat()
    )

    recognizer, model_load_sec = load_recognizer(
        model_path=model_path,
        tokens_path=tokens_path,
        threads=threads,
        language=args.language,
        use_itn=not args.no_itn,
    )

    download_sec = 0.0
    with tempfile.TemporaryDirectory(prefix="sensevoice-") as temporary:
        workdir = Path(temporary)

        if source.kind == "url":
            eprint(f"下载音频：{source.display}")
            audio, download_sec = download_audio(
                source.location,
                workdir,
                args.sleep,
                args.cookies_from_browser,
            )
            output_stem = audio.stem
        else:
            audio = Path(source.location)
            output_stem = source.stem

        stem = safe_stem(args.name or output_stem)
        wav_path = workdir / "audio.16k.wav"
        eprint("转码为 16 kHz 单声道 WAV ...")
        ffmpeg_sec = to_wav(ffmpeg, audio, wav_path)

        eprint(f"开始转写（{model_path.name}，{threads} 线程）...")
        duration, segments, decode_sec = decode_wav(
            recognizer, wav_path, args.chunk_seconds
        )

        if args.keep_audio:
            outdir.mkdir(parents=True, exist_ok=True)
            suffix = audio.suffix or ".audio"
            keep_path = unique_path(outdir / f"{stem}{suffix}", args.overwrite)
            shutil.copy2(audio, keep_path)
            eprint(f"音频已保留：{keep_path}")

    rtf = (decode_sec / duration) if duration > 0 else None
    meta = {
        "title": args.title or stem,
        "source": source.display,
        "source_type": source.kind,
        "duration_sec": round(duration, 3),
        "model": model_path.name,
        "language": args.language,
        "chunk_seconds": args.chunk_seconds,
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "timings": {
            "download_sec": round(download_sec, 3),
            "ffmpeg_sec": round(ffmpeg_sec, 3),
            "model_load_sec": round(model_load_sec, 3),
            "decode_sec": round(decode_sec, 3),
            "rtf": round(rtf, 4) if rtf is not None else None,
        },
        "char_count": sum(len(segment["text"]) for segment in segments),
    }

    if args.format == "json":
        content = render_json(meta, segments)
    elif args.format == "md":
        content = render_markdown(meta, segments, timestamps=args.timestamps)
    else:
        content = render_text(segments, timestamps=args.timestamps)

    outdir.mkdir(parents=True, exist_ok=True)
    output_path = unique_path(outdir / f"{stem}.{args.format}", args.overwrite)
    output_path.write_text(content, encoding="utf-8")

    rtf_text = f"{rtf:.3f}" if rtf is not None else "-"
    print(
        f"✅ 完成：音频 {format_timestamp(duration)}，转写 {decode_sec:.1f}s"
        f"（RTF {rtf_text}），{meta['char_count']} 字，{len(segments)} 段"
    )
    print(f"文稿：{output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except TranscriberError as exc:
        eprint(f"错误：{exc}")
        return 1
    except OSError as exc:
        eprint(f"错误：{exc}")
        return 1
    except KeyboardInterrupt:
        eprint("已取消")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
