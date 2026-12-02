param(
    [string]$ArchivePath = '',
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$expectedHash = '05b89bc15408d4b85bccb17082364930d3f5bd4799237ec884689a0bb7560b61'
$releaseUrl = 'https://github.com/phucbeo223/MonThayNghe/releases/download/v1.1.0/ham10000-balanced-data.zip'
$datasetRoot = Join-Path $projectRoot '..\data\2'
$workspaceRoot = (Resolve-Path -LiteralPath (Join-Path $projectRoot '..')).Path
$bundleManifest = Join-Path $datasetRoot 'bundle_manifest.json'
if (-not (Test-Path -LiteralPath $bundleManifest) -or $Force) {
    if (-not $ArchivePath) {
        $downloads = Join-Path $projectRoot 'artifacts\downloads'
        New-Item -ItemType Directory -Path $downloads -Force | Out-Null
        $ArchivePath = Join-Path $downloads 'ham10000-balanced-data.zip'
        $cached = (Test-Path -LiteralPath $ArchivePath) -and ((Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant() -eq $expectedHash)
        if (-not $cached) {
            Write-Host 'Downloading balanced HAM10000 dataset from GitHub Release...'
            Invoke-WebRequest -Uri $releaseUrl -OutFile $ArchivePath -UseBasicParsing
        }
    }
    if ((Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) {
        throw 'Dataset archive SHA-256 mismatch. Extraction cancelled.'
    }
    Expand-Archive -LiteralPath $ArchivePath -DestinationPath $workspaceRoot -Force
}
$projectPython = Join-Path $workspaceRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { $projectPython = 'python' }
Push-Location -LiteralPath $projectRoot
try {
    & $projectPython -m skin_vit restore --dataset-root $datasetRoot
    if ($LASTEXITCODE -ne 0) { throw 'Balanced dataset restoration or verification failed.' }
} finally {
    Pop-Location
}
Write-Host 'Balanced dataset ready: 8020 train / 1005 validation / 990 test.'
