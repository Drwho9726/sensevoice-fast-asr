from __future__ import annotations

import json
from pathlib import Path

import pytest

import transcribe


def make_meta() -> dict:
    return {
        "title": "测试标题",
        "source": "lecture.mp3",
        "source_type": "file",
        "duration_sec": 30.0,
        "model": "model.int8.onnx",
        "language": "auto",
        "chunk_seconds": 24.0,
        "created_at": "2026-01-02T03:04:05+08:00",
        "timings": {
            "download_sec": 0.0,
            "ffmpeg_sec": 0.2,
            "model_load_sec": 0.3,
            "decode_sec": 0.6,
            "rtf": 0.02,
        },
        "char_count": 8,
    }


def test_format_timestamp() -> None:
    assert transcribe.format_timestamp(0) == "00:00"
    assert transcribe.format_timestamp(59.9) == "00:59"
    assert transcribe.format_timestamp(60) == "01:00"
    assert transcribe.format_timestamp(3661) == "01:01:01"


def test_chunk_ranges() -> None:
    assert list(transcribe.chunk_ranges(10, 4)) == [(0, 4), (4, 8), (8, 10)]
    assert list(transcribe.chunk_ranges(0, 4)) == []
    with pytest.raises(ValueError):
        list(transcribe.chunk_ranges(10, 0))


def test_guess_stem_from_url() -> None:
    assert (
        transcribe.guess_stem_from_url(
            "https://www.bilibili.com/video/BV1xx411c7mD/?spm_id_from=333.999"
        )
        == "BV1xx411c7mD"
    )
    assert transcribe.guess_stem_from_url("https://example.com/a/b.mp4?x=1") == "b.mp4"


def test_normalize_bv() -> None:
    source = transcribe.normalize_source("BV1xx411c7mD")
    assert source.kind == "url"
    assert source.location == "https://www.bilibili.com/video/BV1xx411c7mD"
    assert source.stem == "BV1xx411c7mD"
    assert source.display == source.location


def test_normalize_av() -> None:
    source = transcribe.normalize_source("AV12345")
    assert source.kind == "url"
    assert source.location == "https://www.bilibili.com/video/av12345"
    assert source.stem == "av12345"


def test_normalize_local_file(tmp_path: Path) -> None:
    media = tmp_path / "lecture.mp4"
    media.write_bytes(b"not a real video")
    source = transcribe.normalize_source(str(media))
    assert source.kind == "file"
    assert source.location == str(media.resolve())
    assert source.display == "lecture.mp4"
    assert source.stem == "lecture"


def test_normalize_missing_input() -> None:
    with pytest.raises(transcribe.TranscriberError):
        transcribe.normalize_source("definitely-not-a-real-file-or-url")


def test_safe_stem() -> None:
    cleaned = transcribe.safe_stem('a/b:c*?"<>|')
    assert cleaned.startswith("a_b_c")
    assert not any(char in cleaned for char in '/:*?"<>|')
    assert transcribe.safe_stem("CON") == "_CON"
    assert transcribe.safe_stem("   ") == "transcript"
    assert len(transcribe.safe_stem("x" * 500)) == 100


def test_unique_path(tmp_path: Path) -> None:
    target = tmp_path / "transcript.md"
    assert transcribe.unique_path(target, overwrite=False) == target
    target.write_text("first", encoding="utf-8")
    assert transcribe.unique_path(target, overwrite=False).name == "transcript-1.md"
    assert transcribe.unique_path(target, overwrite=True) == target


def test_render_markdown_without_timestamps() -> None:
    segments = [
        {"start": 0.0, "end": 24.0, "text": "你好。"},
        {"start": 24.0, "end": 30.0, "text": "世界。"},
    ]
    markdown = transcribe.render_markdown(make_meta(), segments)
    assert "# 测试标题" in markdown
    assert "你好。世界。" in markdown
    assert "[00:00]" not in markdown


def test_render_markdown_with_timestamps() -> None:
    segments = [
        {"start": 0.0, "end": 24.0, "text": "你好。"},
        {"start": 24.0, "end": 30.0, "text": "世界。"},
    ]
    markdown = transcribe.render_markdown(make_meta(), segments, timestamps=True)
    assert "[00:00] 你好。" in markdown
    assert "[00:24] 世界。" in markdown


def test_render_markdown_empty() -> None:
    assert "（未识别到语音）" in transcribe.render_markdown(make_meta(), [])


def test_render_json() -> None:
    segments = [{"start": 0.0, "end": 30.0, "text": "你好。世界。"}]
    payload = json.loads(transcribe.render_json(make_meta(), segments))
    assert payload["text"] == "你好。世界。"
    assert payload["segments"] == segments
    assert payload["title"] == "测试标题"


def test_render_text() -> None:
    segments = [
        {"start": 0.0, "end": 24.0, "text": "你好。"},
        {"start": 24.0, "end": 30.0, "text": "世界。"},
    ]
    assert transcribe.render_text(segments) == "你好。世界。\n"
    assert transcribe.render_text(segments, timestamps=True) == (
        "[00:00] 你好。\n\n[00:24] 世界。\n"
    )
    assert transcribe.render_text([]) == "（未识别到语音）\n"
