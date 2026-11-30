param(
    [switch]$Smoke,
    [switch]$Balanced,
    [switch]$Overwrite,
    [int]$BatchSize = 16,
    [ValidateSet('auto', 'cuda', 'cpu')][string]$Device = 'auto'
)
$ErrorActionPreference = 'Stop'
$projectPython = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { $projectPython = 'python' }
$trainArgs = @('-u', (Join-Path $PSScriptRoot 'train.py'), '--batch-size', "$BatchSize", '--device', $Device)
if ($Smoke) { $trainArgs += '--smoke' }
if ($Balanced) { $trainArgs += '--balanced' }
if ($Overwrite) { $trainArgs += '--overwrite' }
& $projectPython @trainArgs
if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
