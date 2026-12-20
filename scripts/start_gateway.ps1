param(
    [int]$Port = 8095,
    [string]$HostAddr = "127.0.0.1",
    [string]$ModelDir = "",
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    $Python = $VenvPython
} else {
    $Cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $Cmd) {
        throw "找不到 Python，请先运行 scripts\setup.ps1 或安装 Python 3.9+。"
    }
    $Python = $Cmd.Source
}

$ArgsList = @("-u", (Join-Path $Root "gateway.py"), "--host", $HostAddr, "--port", "$Port")
if ($ModelDir) {
    $ArgsList += @("--model-dir", $ModelDir)
}
if ($Quiet) {
    $ArgsList += "--quiet"
}

& $Python @ArgsList
