# SenseVoice Fast ASR（SenseVoice 极速转写）

[简体中文](README.md) | [English](README_EN.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Speed: 50–100× realtime](https://img.shields.io/badge/Speed-50--100%C3%97%20realtime-brightgreen)](#性能参考)
[![Privacy: 100% local](https://img.shields.io/badge/Privacy-100%25%20local-success)](#隐私)

把长音频 / 视频快速转成带标点的文字稿。核心是 [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) + [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)，纯本地 CPU 推理，不上传音频。

| ⚡ 速度 | 🎯 准确率 | 🔒 隐私 |
|---|---|---|
| **50–100× 实时**（RTF 0.01–0.02）<br>1 小时音频约 **36–72 秒** | 中文 / 英文 / 日文 / 韩文 / 粤语<br>带标点与数字归一化（ITN） | **100% 本地**<br>不上传音频、无遥测 |

> 本仓库只包含“音视频 → 文字稿”这一项独立技术，不是任何上层项目的镜像；不包含个人数据、关注名单、采集器、登录脚本或第三方 MCP。

- 本地文件：mp4 / mkv / mov / mp3 / m4a / wav / flac / webm 等
- 网络视频：B 站 BV 号 / URL，或其他 yt-dlp 支持的站点；只下载音频，转写完自动删除临时文件
- 输出：Markdown / TXT / JSON（JSON 含分段时间戳）
- 24 秒定长分块：长段无静音也能稳定切分；边读 WAV 边解码，长音频不整段进内存
- 实测 RTF 约 0.01–0.02（CPU 不同会有差异）；int8 模型约 239 MB，fp32 约 938 MB

> RTF = 转写耗时 ÷ 音频时长。0.02 表示 1 小时音频约 72 秒转完。

## 为什么快

```text
输入（本地文件 / BV 号 / URL）
  ├─ URL：yt-dlp 只下载 bestaudio 音频流
  ├─ ffmpeg：转成 16 kHz / 单声道 / 16-bit PCM
  ├─ wave 流式读取：每 24 秒切一块
  ├─ sherpa-onnx + SenseVoiceSmall：逐块低延迟解码
  └─ 输出 md / txt / json；临时音频自动删除
```

固定 24 秒是有意为之：SenseVoice 按短语音设计，而长段连续播报常常没有静音，VAD 切不开；整段几百秒直接送进去识别质量会下降。24 秒小于模型 30 秒上限，最稳，也方便流式读取。

## 快速开始

### 需要安装的套件（按使用场景）

| 使用场景 | 必须安装的套件 | 安装方式 |
| :--- | :--- | :--- |
| **本地音视频转写** (`transcribe.py`) | Python `3.9+`、`numpy`、`sherpa-onnx`、`ffmpeg` | `pip install -r requirements.txt` + 安装 `ffmpeg` |
| **B 站 / 网络视频直转** (`transcribe.py URL/BV`) | 同上 + `yt-dlp`（已包含在 `requirements.txt` 中） | `pip install -r requirements.txt` |
| **本地 HTTP 网关** (`gateway.py`) | Python `3.9+`、`numpy`、`sherpa-onnx`（纯 WAV 零额外依赖；WebM/MP3 等需 `ffmpeg` 或可选 `soundfile`/`av`） | `pip install -r requirements.txt` |
| **模式 2 实时麦克风流式听写** (`realtime.py`) | Python `3.9+`、`numpy`、`sherpa-onnx` + **`sounddevice`**（Linux 另需系统库 `libportaudio2`） | `pip install -r requirements.txt` 后再 `pip install sounddevice` |

模型下载需要能访问 Hugging Face（国内可用镜像）。完整版本矩阵、ffmpeg 下载地址和精确依赖见 [docs/INSTALL.md](docs/INSTALL.md)。

### Windows

```powershell
git clone https://github.com/Drwho9726/sensevoice-fast-asr.git
cd sensevoice-fast-asr
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
.venv\Scripts\python transcribe.py "D:\media\lecture.mp4"
```

ffmpeg 需单独安装：

```powershell
winget install Gyan.FFmpeg
```

### macOS / Linux

```bash
git clone https://github.com/Drwho9726/sensevoice-fast-asr.git
cd sensevoice-fast-asr
bash scripts/setup.sh
.venv/bin/python transcribe.py lecture.mp3
```

```bash
# macOS
brew install ffmpeg
# Ubuntu / Debian
sudo apt install ffmpeg
```

### 手动安装

```bash
python -m venv .venv

# 兼容最新版
.venv/bin/pip install -r requirements.txt

# 或精确复现实测版本（Python 3.14.2）
.venv/bin/pip install -r requirements.lock

.venv/bin/python scripts/download_models.py
```

Windows 把 `.venv/bin/` 换成 `.venv\Scripts\`。

## 下载模型

模型权重不随仓库分发，首次使用前下载：

```bash
# 默认 int8（约 239 MB）
python scripts/download_models.py

# fp32（约 938 MB，精度略高）
python scripts/download_models.py --full

# 国内镜像
python scripts/download_models.py --endpoint https://hf-mirror.com

# 需要代理时（把 8080 换成你的代理端口）
python scripts/download_models.py --proxy http://127.0.0.1:8080
```

下载即表示你同意 [FunASR Model Open Source License Agreement](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)。详见 [NOTICE.md](NOTICE.md)。

如果 GitHub Release 下载更快，也可以在 [Releases](https://github.com/Drwho9726/sensevoice-fast-asr/releases) 手动下载 `model.int8.onnx` 和 `tokens.txt`，放进 `models/sense-voice/`。Release 中的模型资产按 FunASR Model License 分发，**不是**本仓库的 MITNC-1.0 许可。

完整的 ffmpeg 安装、模型 revision、文件大小和 SHA256 校验方法见 [docs/INSTALL.md](docs/INSTALL.md)。

## 用法

```bash
# 本地文件
python transcribe.py lecture.mp4

# B 站 BV 号
python transcribe.py BV1xx411c7mD

# B 站完整 URL
python transcribe.py "https://www.bilibili.com/video/BV1xx411c7mD"

# 输出 JSON（含分段时间戳）
python transcribe.py lecture.mp3 --format json

# 给 Markdown 每块加时间戳
python transcribe.py lecture.mp3 --timestamps

# 指定语言、线程数、分块大小
python transcribe.py lecture.mp3 --language zh --threads 8 --chunk-seconds 20

# 保留原始音频到输出目录
python transcribe.py BV1xx411c7mD --keep-audio
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--format` | `md` | `md` / `txt` / `json` |
| `--timestamps` | 关 | Markdown/TXT 每块前加 `[mm:ss]` |
| `--language` | `auto` | `auto` / `zh` / `en` / `ja` / `ko` / `yue` |
| `--chunk-seconds` | `24` | 必须在 0–30 秒之间 |
| `--threads` | `0` | 0 表示自动（最多 8） |
| `--no-itn` | 关 | 关闭数字/日期等逆文本归一化 |
| `--keep-audio` | 关 | 保留下载或原始音频 |
| `--sleep` | `3` | URL 下载前等待秒数，本地文件忽略 |
| `--cookies-from-browser` | 无 | 可选，从本机浏览器读取 cookie |
| `--precision` | `auto` | `auto` / `int8` / `fp32` |
| `--model-dir` | `models/sense-voice` | 模型目录 |
| `--ffmpeg` | 自动查找 | 指定 ffmpeg 可执行文件 |
| `--output` | `outputs/<日期>/` | 输出目录 |
| `--name` / `--title` | 自动 | 输出文件名 / 文稿标题 |
| `--overwrite` | 关 | 允许覆盖同名输出 |

默认输出到 `outputs/<YYYY-MM-DD>/<文件名或视频 ID>.<扩展名>`。同名文件默认自动加 `-1`、`-2` 后缀，不会静默覆盖。

## 输出示例

Markdown：

```markdown
# BV1xx411c7mD

> 来源：https://www.bilibili.com/video/BV1xx411c7mD ｜ 时长 12:34 ｜ 转写 11.2s ｜ RTF 0.015 ｜ 模型 model.int8.onnx ｜ 2026-01-02T03:04:05+08:00

这是一段示例文字稿，仅用于展示输出格式。
```

JSON：

```json
{
  "title": "BV1xx411c7mD",
  "source": "https://www.bilibili.com/video/BV1xx411c7mD",
  "source_type": "url",
  "duration_sec": 754.2,
  "model": "model.int8.onnx",
  "timings": {
    "download_sec": 8.1,
    "ffmpeg_sec": 0.3,
    "model_load_sec": 0.9,
    "decode_sec": 11.2,
    "rtf": 0.0148
  },
  "text": "……",
  "segments": [
    {"start": 0.0, "end": 24.0, "text": "……"}
  ]
}
```

## 模式 2：实时流式麦克风转写（`realtime.py`，纯 CPU / 0 显存）

面向桌面插件 / IDE / 终端实时听写场景，`realtime.py` 提供两种低延迟听写模式（需可选依赖 `pip install sounddevice`）：

- **`streaming`（模式 2，默认）**：约 **250 ms** 刷新一次实时预览（`partial`），说话停顿约 `1.2s` 或达到分段上限自动断句提交（`commit`），适合在输入框内实现“边说边出灰色实时文字，停顿或停止后落字”的体验。
- **`batch`（模式 1）**：录音期间不做增量解码（0 CPU 占用），停止后一次性极速转写返回 `final`。

```bash
# 交互式终端实时听写（按 Enter 开始/停止）
python realtime.py --mode streaming

# JSON-Lines stdin/stdout 常驻协议（供桌面插件低延迟调用，无 HTTP/代理开销）
python realtime.py --stdio
```

---

## 常驻本地 HTTP 网关（原有模式，供 WebUI / Whisper 接口调用）

`gateway.py` 提供纯 CPU 常驻 HTTP 网关（模型常驻内存，首字/短语音转写通常在 **50–150 ms** 内完成，**0 显存占用**，且不引入额外第三方 pip 依赖）：

```bash
# 启动常驻网关（默认监听 http://127.0.0.1:8095，端口冲突时自动顺延至 8096..8099）
python gateway.py

# 若模型存放在共享目录，可用 --model-dir 或环境变量 SENSEVOICE_MODEL_DIR 指向，无需重复复制权重
python gateway.py --model-dir "<SENSEVOICE_MODEL_DIR>" --port 8095
```

Windows PowerShell 快捷脚本：

```powershell
.\scripts\start_gateway.ps1
.\scripts\stop_gateway.ps1
```

支持的接口：

- `GET /health`：查看网关就绪状态、加载模型名、线程数与累计请求次数。
- `GET /v1/models`：OpenAI 兼容模型列表（`sense-voice-small`）。
- `POST /transcribe`：支持 `application/json`（`{"audio_base64": "...", "language": "auto"}`）、`multipart/form-data`（`file`）或原始音频二进制（`audio/wav`、`audio/webm` 等）。
- `POST /v1/audio/transcriptions`：OpenAI Whisper 兼容接口（`multipart/form-data` 上传 `file`，可选 `language`、`response_format=json|text`）。

示例调用：

```bash
curl -s http://127.0.0.1:8095/health
curl -s -X POST http://127.0.0.1:8095/v1/audio/transcriptions -F "file=@voice.wav" -F "language=auto"
```

## 关联开源生态与组合效果

本仓库不仅可独立做长音视频转写与本地 Whisper 网关，还可与以下开源项目无缝联动：

| 关联项目 | 联动方式 | 组合效果 |
| :--- | :--- | :--- |
| **[Drwho9726/opencode-local-addons](https://github.com/Drwho9726/opencode-local-addons)** | 共享同一份 `model.int8.onnx`（~239 MB）权重目录，或直接将 OpenCode 的 `sensevoice-mic` 插件指向本仓库 `realtime.py --stdio` | 在 **OpenCode Desktop** 输入框右下角获得 **0 显存占用、<50ms 启停、~250ms 实时灰色预测文字 + 停顿自动成句** 的原生语音输入体验，完全不抢占本地大模型的 GPU 显存。详见 [ASR 联动手册](https://github.com/Drwho9726/opencode-local-addons/blob/main/docs/INTEGRATION_SENSEVOICE_ASR.md)。 |

## 性能参考

| 模型 | 体积 | 说明 |
|---|---:|---|
| `model.int8.onnx` | ~239 MB | 默认，速度快，适合大多数场景 |
| `model.onnx` | ~938 MB | fp32，精度略高，速度略慢 |

RTF 约 0.01–0.02，即约 **50–100× 实时**：1 小时音频约 **36–72 秒**。取决于 CPU 和音频内容；请以本机 JSON 输出里的 `timings.decode_sec` / `timings.rtf` 为准。

## 隐私

- 默认完全本地处理，不上传音频、不上报统计、不写外部日志。
- URL 模式会用 yt-dlp 访问目标站点；默认不读取浏览器 cookie。
- `--cookies-from-browser` 是可选功能，cookie 只在本次进程内使用，不落盘。
- 输出文稿可能包含个人信息或第三方内容，不要提交到公开仓库。
- `.gitignore` 已排除模型、音频、输出、虚拟环境和 cookie 文件。

更多见 [docs/PRIVACY.md](docs/PRIVACY.md)。

## 限制

- 语言：中文、英文、日文、韩文、粤语（SenseVoiceSmall 的支持范围）。
- 不做说话人分离；多人对话会连成一段。
- 24 秒边界可能切断词语；可用 `--chunk-seconds` 调整。
- 强噪声、音乐、远场录音效果会下降。
- 仅 CPU，不依赖 CUDA。
- B 站等站点请遵守其服务条款和版权；只转写你有权处理的内容。本项目与哔哩哔哩无关联。

## 开发与测试

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## 第三方与许可

本仓库自有代码使用 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`LicenseRef-MITNC-1.0`）。第三方组件、模型权重和二进制均不打包进 git，各自许可见 [NOTICE.md](NOTICE.md)。仓库包含/排除的范围见 [docs/SCOPE.md](docs/SCOPE.md)。

- sherpa-onnx：Apache-2.0
- SenseVoiceSmall 权重：FunASR Model Open Source License Agreement（独立许可；仓库不打包，Release 资产单独标注）
- FFmpeg：LGPL/GPL（按你的构建而定，不随仓库分发）
- yt-dlp：Unlicense（pip 依赖）
- NumPy：BSD-3-Clause

## 常见问题

**找不到 ffmpeg？**
安装 ffmpeg 并加入 PATH，或用 `--ffmpeg` 指定可执行文件。各平台下载地址和实测版本见 [docs/INSTALL.md](docs/INSTALL.md)。

**缺少 sherpa_onnx / numpy / yt_dlp？**
运行 `pip install -r requirements.txt`，并确认使用的是 `.venv` 里的 Python。

**模型下载慢或返回 403？**
试 `--endpoint https://hf-mirror.com`，或加 `--proxy http://127.0.0.1:8080`（换成你的端口）。

**想用 fp32？**
先 `python scripts/download_models.py --full`，再 `--precision fp32`。

**能批量转写吗？**
当前一次处理一个输入；可用 shell 循环。每次启动会重新加载模型。

## 版本记录

见 [CHANGELOG.md](CHANGELOG.md)。

## English

Full English documentation: [README_EN.md](README_EN.md).
