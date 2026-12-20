# 安装与版本说明

本文记录“照着做就能复现”的安装步骤、实测版本和下载地址。普通使用者优先看 [README](../README.md)。

## 1. 环境要求

| 组件 | 要求 | 实测版本 |
|---|---|---|
| 操作系统 | Windows / macOS / Linux | Windows 11 x64 |
| Python | 3.9+ | 3.14.2 |
| ffmpeg | 较新的完整构建 | 9.0.2 full build |
| 磁盘 | 约 1 GB（int8 模型 + 依赖） | — |
| 网络 | 模型下载需要访问 Hugging Face 或镜像 | — |

> macOS/Linux 命令按常规环境编写，但本次只在 Windows 上实测；其他平台如遇 ffmpeg 路径问题，用 `--ffmpeg` 指定。

## 2. Python 依赖

### 方式 A：精确复现实测版本

```bash
python -m venv .venv

# Windows
.venv\Scripts\pip install -r requirements.lock

# macOS / Linux
.venv/bin/pip install -r requirements.lock
```

`requirements.lock` 固定了实测组合：

- numpy 2.5.4
- sherpa-onnx 2.0.1
- yt-dlp 2026.10.26

> `requirements.lock` 对应 Python 3.14.2。如果你用 Python 3.9–3.13，请优先用 `requirements.txt`，或按你的 Python 版本调整锁文件。

### 方式 B：兼容最新版

```bash
pip install -r requirements.txt
```

`requirements.txt` 使用最低版本约束，适合日常使用。

### 实时流式麦克风依赖（使用 `realtime.py` 模式 2 时安装）

```bash
pip install sounddevice
```

Linux（Debian / Ubuntu）如遇 PortAudio 缺失，请先安装系统库：

```bash
sudo apt install libportaudio2
```

### 开发依赖

```bash
pip install -r requirements-dev.txt
```

实测开发工具：pytest 9.x、ruff 0.17.x。

## 3. ffmpeg

ffmpeg 不是 pip 包，需要单独安装。程序按以下顺序查找：

1. `--ffmpeg <path>`
2. 环境变量 `FFMPEG_BIN`
3. 仓库内 `bin/ffmpeg.exe`（Windows）或 `bin/ffmpeg`
4. 系统 `PATH`

### Windows

```powershell
winget install Gyan.FFmpeg
```

需要固定版本时，先查看可用版本，再指定：

```powershell
winget search Gyan.FFmpeg
winget install Gyan.FFmpeg --version <version>
```

也可以下载完整构建：

- https://www.gyan.dev/ffmpeg/builds/ （选 full build）
- https://github.com/BtbN/FFmpeg-Builds/releases

解压后把 `bin\ffmpeg.exe` 加入 PATH，或运行时指定：

```powershell
python transcribe.py lecture.mp4 --ffmpeg "C:\path\to\ffmpeg.exe"
```

实测版本：**ffmpeg 9.0.2 full build**。一般较新的完整构建即可；不需要额外编译选项。

FFmpeg 许可证取决于构建：常见 Windows full build 可能包含 GPL 组件，分发时请遵守对应 LGPL/GPL 条款。本仓库不提供 ffmpeg 二进制。

### macOS

```bash
brew install ffmpeg
```

或 https://evermeet.cx/ffmpeg/ 下载静态构建。

### Linux

```bash
sudo apt install ffmpeg        # Debian / Ubuntu
sudo dnf install ffmpeg        # Fedora
```

或静态构建：https://johnvansickle.com/ffmpeg/

## 4. 模型

### 方式 A：脚本下载（推荐）

```bash
# int8，约 239 MB
python scripts/download_models.py

# fp32，约 938 MB
python scripts/download_models.py --full

# 国内镜像
python scripts/download_models.py --endpoint https://hf-mirror.com

# 代理（把 8080 换成你的代理端口）
python scripts/download_models.py --proxy http://127.0.0.1:8080
```

脚本固定了上游 revision，并校验文件大小：

- 仓库：`csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`
- revision：`2365baeacb507f821a0c8120fcee3d484dba7a07`
- `model.int8.onnx`：239,233,841 B
- `model.onnx`（fp32）：937,617,178 B
- `tokens.txt`：315,894 B

### 方式 B：从 GitHub Release 下载

在 [Releases](https://github.com/Drwho9726/sensevoice-fast-asr/releases) 下载：

- `model.int8.onnx`
- `tokens.txt`
- `SHA256SUMS`
- `MODEL_LICENSE.txt`（模型许可，不是 MITNC-1.0）
- `MODEL_SOURCE.md`（出处 / 转换版本）

把模型文件放到：

```text
models/sense-voice/
├── model.int8.onnx
├── tokens.txt
└── SHA256SUMS
```

### 校验

Linux：

```bash
cd models/sense-voice
sha256sum -c SHA256SUMS
```

macOS：

```bash
cd models/sense-voice
shasum -a 256 -c SHA256SUMS
```

Windows PowerShell：

```powershell
Get-FileHash .\model.int8.onnx -Algorithm SHA256
Get-FileHash .\tokens.txt -Algorithm SHA256
# 与 SHA256SUMS 对比
```

`SHA256SUMS` 里的值：

```text
c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51 *model.int8.onnx
f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc *tokens.txt
```

> 模型权重按 FunASR Model Open Source License Agreement v1.1 分发，不是本仓库的 MITNC-1.0 许可。详见 [NOTICE.md](../NOTICE.md) 和 Release 里的 `MODEL_LICENSE.txt`。

## 5. 快速验证

```bash
python transcribe.py --help
python scripts/download_models.py --help
```

用一小段音频测试：

```bash
python transcribe.py sample.mp3 --format json
```

输出会写到 `outputs/<日期>/`。

## 6. 常见问题

**ffmpeg 找不到**

按第 3 节安装，或用 `--ffmpeg` 指定完整路径。

**sherpa_onnx / numpy / yt_dlp 缺失**

用 `requirements.lock` 或 `requirements.txt` 安装；确认使用的是 `.venv` 里的 Python。

**模型下载 403 / SSL 中断**

换 `--endpoint https://hf-mirror.com`，或加 `--proxy`；下载器支持断点续传和重试。

**想完全离线**

从 Release 下载 int8 模型、`tokens.txt` 和 `SHA256SUMS`，再准备一个 ffmpeg 可执行文件；Python 依赖仍需 pip 安装。

**只是本地文件转写，需要 yt-dlp 吗？**

不需要。yt-dlp 只在输入是 URL / BV 号时使用；本地文件只依赖 ffmpeg + sherpa-onnx。

## 7. 版本矩阵

| 组件 | 实测版本 | 备注 |
|---|---|---|
| Python | 3.14.2 | 要求 3.9+ |
| ffmpeg | 9.0.2 full build | 建议使用较新的完整构建 |
| numpy | 2.5.4 | `requirements.lock` |
| sherpa-onnx | 2.0.1 | `requirements.lock` |
| yt-dlp | 2026.10.26 | `requirements.lock`，仅 URL 模式需要 |
| pytest | 9.x | 开发测试 |
| ruff | 0.17.x | 开发 lint |
