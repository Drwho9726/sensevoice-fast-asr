param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$DownloadArgs
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) {
    throw "找不到 python，请先安装 Python 3.9+ 并加入 PATH。"
}

if (-not (Test-Path ".venv")) {
    & python -m venv .venv
}

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r requirements.txt
& $VenvPython scripts\download_models.py @DownloadArgs

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host ""
    Write-Warning "未检测到 ffmpeg。请安装：winget install Gyan.FFmpeg"
}

Write-Host ""
Write-Host "完成。示例：.venv\Scripts\python transcribe.py `"D:\media\lecture.mp4`""
