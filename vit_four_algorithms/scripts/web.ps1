param(
    [switch]$Balanced,
    [int]$Port = 7862,
    [ValidateSet('auto', 'cuda', 'cpu')][string]$Device = 'auto'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$projectPython = Join-Path $projectRoot '..\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { $projectPython = 'python' }
$webArgs = @('-m', 'skin_vit', 'web', '--port', "$Port", '--device', $Device)
if ($Balanced) { $webArgs += @('--output', (Join-Path $projectRoot 'artifacts\balanced')) }
Push-Location -LiteralPath $projectRoot
try {
    & $projectPython @webArgs
    if ($LASTEXITCODE -ne 0) { throw "Web app failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
