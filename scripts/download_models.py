#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download the SenseVoice Small ONNX model files used by transcribe.py.

The weights are NOT part of this repository. They are downloaded from the
upstream Hugging Face repository on demand. By downloading them you agree to
the model license:

    https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE

Model card:
    https://huggingface.co/FunAudioLLM/SenseVoiceSmall

ONNX conversion used here:
    https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17
"""

from __future__ import annotations

import argparse
import http.client
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

HF_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
# Pin a revision so the expected sizes stay valid if upstream main moves.
HF_REVISION = "2365baeacb507f821a0c8120fcee3d484dba7a07"
DEFAULT_ENDPOINT = "https://huggingface.co"
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "models" / "sense-voice"

# Expected byte sizes are used as an integrity check after download.
FILES = {
    "tokens.txt": 315_894,
    "model.int8.onnx": 239_233_841,
    "model.onnx": 937_617_178,
}


def build_url(endpoint: str, filename: str) -> str:
    return f"{endpoint.rstrip('/')}/{HF_REPO}/resolve/{HF_REVISION}/{filename}"


def human_size(num_bytes: int) -> str:
    return f"{num_bytes / 1_000_000:.1f} MB"


def make_opener(proxy: str | None):
    if proxy:
        handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        return urllib.request.build_opener(handler)
    return urllib.request.build_opener()


def _download_once(
    opener,
    url: str,
    partial: Path,
    expected_size: int,
) -> int:
    """One HTTP request, resuming from an existing .part file when possible."""
    offset = partial.stat().st_size if partial.exists() else 0
    if expected_size and offset >= expected_size:
        partial.unlink()
        offset = 0

    headers = {"User-Agent": "sensevoice-fast-asr/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"

    request = urllib.request.Request(url, headers=headers)
    with opener.open(request, timeout=60) as response:
        status = getattr(response, "status", 200)
        if offset and status != 206:
            print("服务器不支持断点续传，从头下载")
            offset = 0

        content_length = int(response.headers.get("Content-Length") or 0)
        total = expected_size or (offset + content_length)
        mode = "ab" if offset else "wb"
        done = offset

        print(f"下载：{url}")
        if offset:
            print(f"续传：从 {human_size(offset)} 开始")

        with partial.open(mode) as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if total:
                    percent = done * 100 / total
                    print(
                        f"\r  {partial.name[:-5]}: "
                        f"{human_size(done)} / {human_size(total)} "
                        f"({percent:.1f}%)",
                        end="",
                        flush=True,
                    )
        print()
    return partial.stat().st_size


def download(
    opener,
    url: str,
    destination: Path,
    expected_size: int,
    force: bool,
    retries: int,
) -> None:
    if destination.exists() and not force:
        actual_size = destination.stat().st_size
        if actual_size == expected_size:
            print(f"已存在，跳过：{destination} ({human_size(actual_size)})")
            return
        print(
            f"文件大小不符，重新下载：{destination} "
            f"({human_size(actual_size)} != {human_size(expected_size)})"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if force and partial.exists():
        partial.unlink()

    started = time.perf_counter()
    last_error: object = None
    for attempt in range(1, retries + 1):
        try:
            actual_size = _download_once(opener, url, partial, expected_size)
            if expected_size and actual_size != expected_size:
                if actual_size > expected_size:
                    partial.unlink(missing_ok=True)
                raise OSError(
                    f"文件大小不符：{human_size(actual_size)} != "
                    f"{human_size(expected_size)}"
                )

            os.replace(partial, destination)
            elapsed = time.perf_counter() - started
            speed = actual_size / elapsed / 1_000_000 if elapsed else 0
            print(
                f"完成：{destination} "
                f"({human_size(actual_size)}，{speed:.1f} MB/s)"
            )
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                partial.unlink(missing_ok=True)
                last_error = exc
            elif exc.code in (401, 403, 404):
                raise SystemExit(
                    f"下载失败：HTTP {exc.code}。请检查 --endpoint"
                    "（可试 https://hf-mirror.com）或代理设置。"
                ) from exc
            else:
                last_error = exc
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            ssl.SSLError,
            http.client.HTTPException,
            OSError,
        ) as exc:
            last_error = exc

        if attempt < retries:
            wait = min(10, 2**attempt)
            print(
                f"\n下载中断：{last_error}\n"
                f"{wait}s 后重试（{attempt}/{retries}）...",
                flush=True,
            )
            time.sleep(wait)

    partial.unlink(missing_ok=True)
    raise SystemExit(
        f"下载失败（已重试 {retries} 次）：{last_error}\n"
        "如果网络需要代理，请加 --proxy http://127.0.0.1:8080（换成你的端口），"
        "或设置 HTTPS_PROXY 环境变量。"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="下载 SenseVoice Small ONNX 模型（权重不随本仓库分发）。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dest",
        default=str(DEFAULT_DEST),
        help="模型保存目录",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help="Hugging Face 端点；国内可试 https://hf-mirror.com",
    )
    parser.add_argument(
        "--proxy",
        default=None,
        metavar="URL",
        help="HTTP/HTTPS 代理，例如 http://127.0.0.1:8080（换成你的端口）",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="下载 fp32 model.onnx（约 938 MB）而不是默认的 int8（约 239 MB）",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="大文件下载中断后的重试次数（支持断点续传）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="即使本地文件已存在也重新下载",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.retries < 1:
        raise SystemExit("--retries 必须大于 0")

    destination = Path(args.dest).expanduser()
    opener = make_opener(args.proxy)

    print("SenseVoiceSmall 权重按 FunASR Model Open Source License Agreement 授权。")
    print("本仓库不包含权重；下载即表示你同意该协议：")
    print("  https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE")
    print()

    model_file = "model.onnx" if args.full else "model.int8.onnx"
    for filename in ("tokens.txt", model_file):
        download(
            opener=opener,
            url=build_url(args.endpoint, filename),
            destination=destination / filename,
            expected_size=FILES[filename],
            force=args.force,
            retries=args.retries,
        )

    print()
    print(f"模型目录：{destination}")
    print("下一步：python transcribe.py <本地文件或 BV 号>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
