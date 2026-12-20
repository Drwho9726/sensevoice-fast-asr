param(
    [int[]]$Ports = @(8095, 8096, 8097, 8098, 8099)
)

$Root = Split-Path -Parent $PSScriptRoot
$PortFile = Join-Path $Root ".asr_port"
if (Test-Path $PortFile) {
    $raw = (Get-Content $PortFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($raw -match '^\d+$') {
        $p = [int]$raw
        if ($Ports -notcontains $p) { $Ports += $p }
    }
}

$stopped = 0
foreach ($port in $Ports) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        if ($c.OwningProcess -gt 0) {
            taskkill /PID $c.OwningProcess /F /T 2>$null | Out-Null
            $stopped++
        }
    }
}

if (Test-Path $PortFile) {
    Remove-Item $PortFile -Force -ErrorAction SilentlyContinue
}
Write-Host "[ASR Gateway] Stopped $stopped process(es)."
