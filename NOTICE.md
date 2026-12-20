# 第三方组件与许可说明

本仓库只包含本项目自己的代码（[MIT + NO CLAUDE License / MITNC-1.0](LICENSE)）。以下组件**不随仓库分发**，由用户自行安装或下载；使用时请遵守各自的许可证。

## 运行依赖

| 组件 | 用途 | 许可证 | 链接 |
|---|---|---|---|
| sherpa-onnx | ONNX 推理运行时 | Apache-2.0 | https://github.com/k2-fsa/sherpa-onnx |
| NumPy | PCM 数组处理 | BSD-3-Clause | https://numpy.org/ |
| yt-dlp | URL 音频下载（可选） | Unlicense | https://github.com/yt-dlp/yt-dlp |
| FFmpeg | 音视频转码 | LGPL-2.1+ / GPL（取决于构建） | https://ffmpeg.org/ |

FFmpeg 由用户自行安装，本仓库不提供二进制。若你分发的 FFmpeg 构建启用了 GPL 组件，分发时需遵守 GPL 条款。

## 模型权重

SenseVoiceSmall 模型权重**不包含在本仓库中**，由 `scripts/download_models.py` 从上游按需下载。

- 官方模型卡：https://huggingface.co/FunAudioLLM/SenseVoiceSmall
- ONNX 转换仓库：https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17
- 权重许可：FunASR Model Open Source License Agreement
  https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE
- SenseVoice 源代码：MIT License（代码许可与权重许可是分开的）

GitHub Release 中的 `model.int8.onnx` / `tokens.txt` 是第三方 SenseVoiceSmall 权重，仍按 FunASR Model Open Source License Agreement 分发，**不属于**本仓库的 MITNC-1.0 代码许可；分享或再分发时请保留出处、作者信息和模型名称。

下载或使用权重即表示你同意上述模型许可。商业使用、再分发和署名要求以该协议及模型卡为准。

## 商标与平台

本项目与哔哩哔哩（Bilibili）无关联，未获得其背书。B 站名称、商标和内容归其权利人所有。使用 URL 下载功能时，请遵守目标站点的服务条款、robots 规则和版权要求，只处理你有权访问和转写的内容。

## 引用

如果你在研究中使用 SenseVoice，请引用原论文：

```bibtex
@inproceedings{gao2023funasr,
  author={Zhifu Gao and others},
  title={FunASR: A Fundamental End-to-End Speech Recognition Toolkit},
  booktitle={INTERSPEECH},
  year={2023}
}
```
