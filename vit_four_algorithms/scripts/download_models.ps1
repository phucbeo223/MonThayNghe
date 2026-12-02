param(
    [switch]$Balanced,
    [string]$ArchivePath = '',
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$expectedHash = '5e3140617718b2a81df4455d84a37d59943865e664f1f6ff9644a7f1ed28fe97'
$releaseUrl = 'https://github.com/phucbeo223/MonThayNghe/releases/download/v1.0.0/vit-four-algorithms-trained.zip'
$manifestPath = Join-Path $projectRoot 'artifacts\full\manifest.json'
$archiveName = 'vit-four-algorithms-trained.zip'
if ($Balanced) {
    $expectedHash = '26faa50ddaeae46d9e9a8ee77c7cf56b2943f41209acf753f3f58e2baca568a9'
    $archiveName = 'vit-four-algorithms-balanced-trained.zip'
    $releaseUrl = "https://github.com/phucbeo223/MonThayNghe/releases/download/v1.1.0/$archiveName"
    $manifestPath = Join-Path $projectRoot 'artifacts\balanced\manifest.json'
}
if ((Test-Path -LiteralPath $manifestPath) -and -not $Force) {
    Write-Host 'Models already exist. Use -Force to download and replace them.'
    return
}
if (-not $ArchivePath) {
    $downloadFolder = Join-Path $projectRoot 'artifacts\downloads'
    New-Item -ItemType Directory -Path $downloadFolder -Force | Out-Null
    $ArchivePath = Join-Path $downloadFolder $archiveName
    $cached = (Test-Path -LiteralPath $ArchivePath) -and ((Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant() -eq $expectedHash)
    if (-not $cached) {
        Write-Host 'Downloading trained models from GitHub Release...'
        Invoke-WebRequest -Uri $releaseUrl -OutFile $ArchivePath -UseBasicParsing
    }
}
$actualHash = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualHash -ne $expectedHash) {
    throw 'Archive SHA-256 mismatch. Extraction cancelled.'
}
Expand-Archive -LiteralPath $ArchivePath -DestinationPath $projectRoot -Force
if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw 'The archive did not contain the expected model manifest.'
}
if ($Balanced) { Write-Host 'Balanced models verified. Run .\scripts\web.ps1 -Balanced to start the interface.' }
else { Write-Host 'Models installed and archive SHA-256 verified. Run .\scripts\web.ps1 to start the interface.' }
