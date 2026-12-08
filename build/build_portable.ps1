[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BinDir = Join-Path $ProjectRoot 'bin'
$FfmpegSrc = Join-Path $BinDir 'ffmpeg.exe'
$FfprobeSrc = Join-Path $BinDir 'ffprobe.exe'
$LlamaDir = Join-Path $BinDir 'llama'
$LlamaServerSrc = Join-Path $LlamaDir 'llama-server.exe'
$FetchScript = Join-Path $PSScriptRoot 'fetch_ffmpeg.ps1'
$FetchLlamaScript = Join-Path $PSScriptRoot 'fetch_llama.ps1'
$SpecFile = Join-Path $PSScriptRoot 'clipforge.spec'
$PyInstaller = Join-Path $ProjectRoot '.venv\Scripts\pyinstaller.exe'
$DistRoot = Join-Path $ProjectRoot 'dist'
$WorkRoot = Join-Path $ProjectRoot 'build\pyinstaller_work'
$BundleDir = Join-Path $DistRoot 'ClipForge'

if (-not (Test-Path -LiteralPath $PyInstaller)) {
    throw "PyInstaller not found at '$PyInstaller'. Ensure the .venv virtual environment is set up."
}

if (-not (Test-Path -LiteralPath $FfmpegSrc) -or -not (Test-Path -LiteralPath $FfprobeSrc)) {
    Write-Host 'Bundled FFmpeg binaries missing; running build\fetch_ffmpeg.ps1 ...'
    & $FetchScript
    if ($LASTEXITCODE -ne 0) {
        throw "fetch_ffmpeg.ps1 failed with exit code $LASTEXITCODE."
    }
}

if (-not (Test-Path -LiteralPath $FfmpegSrc) -or -not (Test-Path -LiteralPath $FfprobeSrc)) {
    throw "Required FFmpeg binaries not found in '$BinDir'."
}

if (-not (Test-Path -LiteralPath $LlamaServerSrc)) {
    Write-Host 'Bundled llama.cpp binaries missing; running build\fetch_llama.ps1 ...'
    & $FetchLlamaScript
    if ($LASTEXITCODE -ne 0) {
        throw "fetch_llama.ps1 failed with exit code $LASTEXITCODE."
    }
}

if (-not (Test-Path -LiteralPath $LlamaServerSrc)) {
    throw "Required llama-server.exe not found in '$LlamaDir'."
}

Write-Host 'Building portable ClipForge bundle with PyInstaller ...'
& $PyInstaller --noconfirm --clean --distpath $DistRoot --workpath $WorkRoot $SpecFile
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE."
}

if (-not (Test-Path -LiteralPath $BundleDir)) {
    throw "Expected PyInstaller output directory not found: '$BundleDir'."
}

$BundleBinDir = Join-Path $BundleDir 'bin'
$BundleLlamaDir = Join-Path $BundleBinDir 'llama'
$BundleModelsDir = Join-Path $BundleDir 'models'
$BundleCacheDir = Join-Path $BundleDir 'cache'

New-Item -ItemType Directory -Path $BundleBinDir -Force | Out-Null
New-Item -ItemType Directory -Path $BundleLlamaDir -Force | Out-Null
New-Item -ItemType Directory -Path $BundleModelsDir -Force | Out-Null
New-Item -ItemType Directory -Path $BundleCacheDir -Force | Out-Null

Write-Host "Copying ffmpeg.exe and ffprobe.exe into '$BundleBinDir' ..."
Copy-Item -LiteralPath $FfmpegSrc -Destination (Join-Path $BundleBinDir 'ffmpeg.exe') -Force
Copy-Item -LiteralPath $FfprobeSrc -Destination (Join-Path $BundleBinDir 'ffprobe.exe') -Force

Write-Host "Copying llama.cpp runtime files into '$BundleLlamaDir' ..."
Copy-Item -Path (Join-Path $LlamaDir '*') -Destination $BundleLlamaDir -Recurse -Force

$TotalBytes = (Get-ChildItem -LiteralPath $BundleDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
if ($null -eq $TotalBytes) {
    $TotalBytes = 0
}
$TotalMB = [double]$TotalBytes / 1MB
$TotalGB = [double]$TotalBytes / 1GB

Write-Host ''
Write-Host '=== Portable ClipForge Build Complete ==='
Write-Host ("Portable Folder : {0}" -f $BundleDir)
Write-Host ("Executable      : {0}" -f (Join-Path $BundleDir 'ClipForge.exe'))
Write-Host ("Total Size      : {0:N2} MB ({1:N2} GB)" -f $TotalMB, $TotalGB)
