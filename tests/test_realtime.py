"""Unit tests for Mode 2 real-time streaming dictation engine (realtime.py)."""

from __future__ import annotations

import io
import json
import numpy as np

import realtime


def _speech(seconds: float, amp: float = 0.2) -> np.ndarray:
    n = int(round(realtime.SAMPLE_RATE * seconds))
    t = np.linspace(0.0, seconds, n, endpoint=False, dtype=np.float32)
    return (np.sin(2.0 * np.pi * 440.0 * t) * amp).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(round(realtime.SAMPLE_RATE * seconds)), dtype=np.float32)


def test_streaming_partial_and_silence_commit():
    events: list[dict] = []

    def fake_decode(samples: np.ndarray, _lang: str) -> tuple[str, float]:
        dur = samples.size / float(realtime.SAMPLE_RATE)
        if dur < 0.8:
            return "你好", 12.0
        return "你好世界。", 18.0

    buf = realtime.StreamingDictationBuffer(
        decode_fn=fake_decode,
        emit_fn=events.append,
        mode="streaming",
        silence_commit_sec=1.0,
    )

    buf.push_audio(_speech(0.4), now=1.0)
    buf.step(now=1.1)
    assert any(e["type"] == "partial" and e["text"] == "你好" for e in events)

    buf.push_audio(_speech(0.5), now=1.5)
    buf.step(now=1.6)
    assert any(e["type"] == "partial" and e["text"] == "你好世界。" for e in events)

    # Silence > silence_commit_sec triggers auto-commit
    buf.push_audio(_silence(0.5), now=2.6)
    buf.step(now=2.6)
    commits = [e for e in events if e["type"] == "commit"]
    assert len(commits) == 1
    assert commits[0]["text"] == "你好世界。"

    # Remaining buffer is now empty
    final_text, _ = buf.finalize()
    assert final_text == ""


def test_batch_mode_defers_decode_until_finalize():
    calls = 0
    events: list[dict] = []

    def fake_decode(_samples: np.ndarray, _lang: str) -> tuple[str, float]:
        nonlocal calls
        calls += 1
        return "单次转写结果", 15.0

    buf = realtime.StreamingDictationBuffer(
        decode_fn=fake_decode,
        emit_fn=events.append,
        mode="batch",
    )
    buf.push_audio(_speech(1.0), now=1.0)
    buf.step(now=1.3)
    assert calls == 0
    assert events == []

    text, ms = buf.finalize()
    assert calls == 1
    assert text == "单次转写结果"
    assert ms == 15.0


def test_stdio_protocol_start_stop_ping():
    events: list[dict] = []

    class FakeDecoder:
        default_language = "auto"

        def decode(self, samples: np.ndarray, _lang: str | None = None) -> tuple[str, float]:
            return ("测试成功" if samples.size > 0 else ""), 10.0

    class FakeRecorder:
        def __init__(self) -> None:
            self.cb = None
            self.started = False
            self.stopped = False

        def start(self, cb):
            self.cb = cb
            self.started = True
            cb(_speech(0.5))

        def stop(self):
            self.stopped = True

    rec = FakeRecorder()
    ctrl = realtime.RealtimeController(
        decoder=FakeDecoder(),  # type: ignore[arg-type]
        emit_fn=events.append,
        recorder=rec,  # type: ignore[arg-type]
        partial_interval=5.0,
    )
    stdin = io.StringIO(
        "\n".join(
            [
                json.dumps({"cmd": "ping"}),
                json.dumps({"cmd": "start", "mode": "batch"}),
                json.dumps({"cmd": "stop"}),
                json.dumps({"cmd": "quit"}),
            ]
        )
        + "\n"
    )
    rc = realtime.run_stdio_loop(ctrl, stdin=stdin)
    assert rc == 0
    assert rec.started and rec.stopped
    assert any(e["type"] == "pong" for e in events)
    assert any(e["type"] == "final" and e["text"] == "测试成功" for e in events)
