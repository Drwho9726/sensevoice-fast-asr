from __future__ import annotations

import base64
import io
import json
import threading
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gateway


def make_wav_bytes(
    samples: np.ndarray,
    sample_rate: int = 16000,
    channels: int = 1,
) -> bytes:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


class _FakeResult:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeStream:
    def __init__(self) -> None:
        self.frames = 0
        self.result = _FakeResult("")

    def accept_waveform(self, sample_rate: int, waveform: np.ndarray) -> None:
        assert sample_rate == gateway.SAMPLE_RATE
        self.frames += int(np.asarray(waveform).size)


class _FakeRecognizer:
    def __init__(self, label: str = "你好世界。") -> None:
        self.label = label
        self.calls = 0

    def create_stream(self) -> _FakeStream:
        return _FakeStream()

    def decode_stream(self, stream: _FakeStream) -> None:
        self.calls += 1
        stream.result = _FakeResult(self.label)


def test_normalize_language() -> None:
    assert gateway.normalize_language(None) == "auto"
    assert gateway.normalize_language("") == "auto"
    assert gateway.normalize_language("zh-CN") == "zh"
    assert gateway.normalize_language("en_US") == "en"
    assert gateway.normalize_language("yue") == "yue"
    with pytest.raises(gateway.TranscriberError):
        gateway.normalize_language("klingon")


def test_decode_wav_mono_and_resample() -> None:
    t = np.linspace(0.0, 0.5, 24000, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([tone, tone], axis=1).reshape(-1)
    wav_bytes = make_wav_bytes(stereo, sample_rate=48000, channels=2)

    samples, duration = gateway.decode_audio_bytes(wav_bytes, filename="clip.wav")
    assert samples.dtype == np.float32
    assert abs(duration - 0.5) < 0.02
    assert abs(samples.size - 8000) <= 2


def test_parse_multipart_preserves_binary_bytes() -> None:
    boundary = "----TestBoundary123"
    binary = b"RIFF\x00\x01\r\n\xff\xfeWAVEbinary\n\r\nend"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="language"\r\n\r\n'
        "zh\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + binary + f"\r\n--{boundary}--\r\n".encode("utf-8")

    fields, files = gateway.parse_multipart_form(
        f"multipart/form-data; boundary={boundary}", body
    )
    assert fields == {"language": "zh"}
    assert "file" in files
    filename, mime, payload = files["file"]
    assert filename == "clip.wav"
    assert mime == "audio/wav"
    assert payload == binary


def test_gateway_http_endpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model_file = tmp_path / "model.int8.onnx"
    tokens_file = tmp_path / "tokens.txt"
    model_file.write_bytes(b"fake-onnx")
    tokens_file.write_text("0 <blk>\n", encoding="utf-8")

    fake_rec = _FakeRecognizer("测试语音输入成功。")

    def _fake_load(**_kwargs: Any) -> tuple[_FakeRecognizer, float]:
        return fake_rec, 0.05

    monkeypatch.setattr(gateway, "load_recognizer", _fake_load)

    engine = gateway.SenseVoiceGatewayEngine(
        model_path=model_file,
        tokens_path=tokens_file,
        threads=2,
        default_language="auto",
        default_use_itn=True,
    )
    engine.preload()
    server, port = gateway.bind_gateway_server(
        host="127.0.0.1",
        port=0,
        fallback_end=0,
        engine=engine,
        max_bytes=8 * 1024 * 1024,
        quiet=True,
    )
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base_url = f"http://127.0.0.1:{port}"
    try:
        with opener.open(f"{base_url}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True
        assert health["ready"] is True
        assert health["device"] == "cpu"

        wav_bytes = make_wav_bytes(np.zeros(8000, dtype=np.float32), sample_rate=16000)

        # 1) JSON base64 /transcribe
        payload = json.dumps(
            {
                "audio_base64": "data:audio/wav;base64,"
                + base64.b64encode(wav_bytes).decode("ascii"),
                "filename": "voice.wav",
                "language": "zh-CN",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/transcribe",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["ok"] is True
        assert data["text"] == "测试语音输入成功。"
        assert data["language"] == "zh"
        assert abs(data["duration_sec"] - 0.5) < 0.01

        # 2) OpenAI-compatible multipart /v1/audio/transcriptions
        boundary = "----SenseVoiceBoundary"
        mp_body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="response_format"\r\n\r\n'
            "json\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="test.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
        req2 = urllib.request.Request(
            f"{base_url}/v1/audio/transcriptions",
            data=mp_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with opener.open(req2, timeout=5) as resp:
            data2 = json.loads(resp.read().decode("utf-8"))
        assert data2["ok"] is True
        assert data2["text"] == "测试语音输入成功。"

        # 3) Plain text output
        req3 = urllib.request.Request(
            f"{base_url}/transcribe?response_format=text",
            data=wav_bytes,
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with opener.open(req3, timeout=5) as resp:
            txt = resp.read().decode("utf-8")
        assert txt == "测试语音输入成功。"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
