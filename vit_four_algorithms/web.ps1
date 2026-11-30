param(
    [int]$Port = 7862,
    [ValidateSet('auto', 'cuda', 'cpu')][string]$Device = 'auto'
)
$ErrorActionPreference = 'Stop'
$projectPython = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { $projectPython = 'python' }
& $projectPython (Join-Path $PSScriptRoot 'app.py') --port $Port --device $Device
if ($LASTEXITCODE -ne 0) { throw "Web app failed with exit code $LASTEXITCODE" }
