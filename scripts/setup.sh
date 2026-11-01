#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "找不到 $PYTHON，请先安装 Python 3.9+。" >&2
    exit 1
fi

if [ ! -d ".venv" ]; then
    "$PYTHON" -m venv .venv
fi

VENV_PY="$ROOT/.venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install -r requirements.txt
"$VENV_PY" scripts/download_models.py "$@"

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo
    echo "警告：未检测到 ffmpeg。" >&2
    echo "  macOS:        brew install ffmpeg" >&2
    echo "  Ubuntu/Debian: sudo apt install ffmpeg" >&2
fi

echo
echo "完成。示例：.venv/bin/python transcribe.py lecture.mp3"
