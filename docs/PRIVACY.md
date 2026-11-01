# 隐私与数据安全

这个工具的目标是**音频不出本机**。下面说明数据流向、默认行为和发布前检查。

## 数据流

| 阶段 | 数据 | 网络 | 落盘 |
|---|---|---|---|
| 本地文件输入 | 原文件 | 无 | 原文件不动 |
| URL 输入 | 音频流 | yt-dlp 访问目标站点 | 临时目录，转写结束后删除 |
| 转码 | 16 kHz 单声道 WAV | 无 | 临时目录，转写结束后删除 |
| 转写 | PCM 分块 | 无 | 仅内存 |
| 输出 | 文稿 | 无 | `outputs/<日期>/` |
| 模型下载 | ONNX 权重 | Hugging Face 或镜像 | `models/sense-voice/` |

## 默认不会做的事

- 不上传音频、文稿或任何使用数据。
- 不收集统计、设备信息或使用行为。
- 不读取浏览器 cookie（除非显式传入 `--cookies-from-browser`）。
- 不把 cookie、token 或代理设置写入输出文件。
- 不在仓库里存放真实录音、文稿、模型权重或 ffmpeg 二进制。

## URL 模式

URL 模式依赖 yt-dlp。它会在下载时访问目标站点，行为与直接在浏览器/命令行使用 yt-dlp 相同。默认不登录、不读 cookie；某些需要登录的内容可能下载失败，这时才需要可选的 `--cookies-from-browser`。

`--cookies-from-browser chrome` 会从本机浏览器读取 cookie。cookie 只传给本次 yt-dlp 子进程，不写入本工具的输出或日志。请只在你自己的账号和你有权访问的内容上使用。

## 输出文件的敏感性

文稿可能包含：

- 个人姓名、电话、地址、账号等口述信息；
- 会议、课程、医疗、法律等敏感内容；
- 第三方视频/播客的受版权保护内容。

因此：

- 不要把 `outputs/` 提交到公开仓库；
- 分享文稿前先通读并脱敏；
- 不要用真实敏感录音做示例或 issue 附件。

## 仓库卫生

`.gitignore` 已排除：

- `models/`、`bin/`、`*.onnx`、`tokens.txt`
- `outputs/`、`data/`、`tmp/`
- `*.wav`、`*.mp3`、`*.m4a`、`*.mp4`、`*.webm` 等媒体
- `.env*`、`*.cookie`、`cookies.txt`
- `.venv/`、`__pycache__/`、`.pytest_cache/`

## 发布前检查清单

在把仓库推到公开远程之前，建议运行：

```bash
# 1. 检查个人路径、凭据关键词
grep -rInE 'C:\\Users\\|/home/|SESSDATA|bili_jct|access_key|api[_-]?key|secret|password|Bearer ' . \
  --exclude-dir=.git --exclude-dir=.venv --exclude-dir=outputs

# 2. 检查被忽略但可能误加的文件
git status --ignored

# 3. 检查实际跟踪的文件清单
git ls-files

# 4. 确认没有模型、音频、文稿被跟踪
git ls-files | grep -E '\.(onnx|wav|mp3|m4a|mp4|webm)$'
```

如果第 1 步有命中，逐条确认是否为示例占位符；如果是真实路径或凭据，先删除并清理 git 历史再推送。

## 已知边界

- 临时文件使用系统临时目录；异常崩溃时可能残留，操作系统会按自身策略清理。
- 输出文件默认长期保留，由用户自行管理。
- 代理设置只通过命令行参数或环境变量传入，不写入仓库文件。
