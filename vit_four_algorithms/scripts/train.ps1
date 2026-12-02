param(
    [switch]$Smoke,
    [switch]$Balanced,
    [switch]$Overwrite,
    [string]$Output = '',
    [int]$BatchSize = 16,
    [ValidateSet('auto', 'cuda', 'cpu')][string]$Device = 'auto'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$projectPython = Join-Path $projectRoot '..\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { $projectPython = 'python' }
$trainArgs = @('-u', '-m', 'skin_vit', 'train', '--batch-size', "$BatchSize", '--device', $Device)
if ($Smoke) { $trainArgs += '--smoke' }
if ($Balanced) { $trainArgs += '--balanced' }
if ($Overwrite) { $trainArgs += '--overwrite' }
if ($Output) { $trainArgs += @('--output', $Output) }
Push-Location -LiteralPath $projectRoot
try {
    & $projectPython @trainArgs
    if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
