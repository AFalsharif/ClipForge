[CmdletBinding()]
param(
    [switch]$Force,
    [string]$Url = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BinDir = Join-Path $ProjectRoot 'bin'
$FfmpegDest = Join-Path $BinDir 'ffmpeg.exe'
$FfprobeDest = Join-Path $BinDir 'ffprobe.exe'

if (-not $Force -and (Test-Path -LiteralPath $FfmpegDest) -and (Test-Path -LiteralPath $FfprobeDest)) {
    Write-Host "FFmpeg binaries already exist in '$BinDir'. Use -Force to re-download."
    exit 0
}

$DownloadUrls = if (-not [string]::IsNullOrWhiteSpace($Url)) {
    @($Url)
} else {
    @(
        'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip',
        'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip'
    )
}

# Ensure TLS 1.2 is enabled for Windows PowerShell 5.1 HTTPS requests.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ('clipforge-ffmpeg-' + [System.Guid]::NewGuid().ToString('N'))
$ZipPath = Join-Path $TempDir 'ffmpeg.zip'
$ExtractDir = Join-Path $TempDir 'extracted'

$PreviousProgressPreference = $ProgressPreference
$ProgressPreference = 'SilentlyContinue'

try {
    New-Item -ItemType Directory -Path $TempDir -Force | Out-Null
    New-Item -ItemType Directory -Path $ExtractDir -Force | Out-Null

    $Downloaded = $false
    $LastError = $null

    foreach ($CandidateUrl in $DownloadUrls) {
        try {
            Write-Host "Downloading FFmpeg from $CandidateUrl ..."
            if (Test-Path -LiteralPath $ZipPath) {
                Remove-Item -LiteralPath $ZipPath -Force
            }
            Invoke-WebRequest -Uri $CandidateUrl -OutFile $ZipPath -UseBasicParsing
            $ZipInfo = Get-Item -LiteralPath $ZipPath
            if ($ZipInfo.Length -lt 1048576) {
                throw "Downloaded file is unexpectedly small ($($ZipInfo.Length) bytes)."
            }
            $Downloaded = $true
            Write-Host ("Downloaded {0:N2} MB." -f ($ZipInfo.Length / 1MB))
            break
        } catch {
            $LastError = $_
            Write-Warning "Download failed from ${CandidateUrl}: $($_.Exception.Message)"
        }
    }

    if (-not $Downloaded) {
        throw "Failed to download FFmpeg from all candidate URLs. Last error: $($LastError.Exception.Message)"
    }

    Write-Host "Extracting ffmpeg.exe and ffprobe.exe ..."
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $RequiredFiles = @('ffmpeg.exe', 'ffprobe.exe')
    $ExtractedFiles = @{}

    $Archive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($Entry in $Archive.Entries) {
            if ([string]::IsNullOrEmpty($Entry.Name)) {
                continue
            }
            $LowerName = $Entry.Name.ToLowerInvariant()
            if ($RequiredFiles -contains $LowerName -and -not $ExtractedFiles.ContainsKey($LowerName)) {
                $TempTarget = Join-Path $ExtractDir $LowerName
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($Entry, $TempTarget, $true)
                $ExtractedFiles[$LowerName] = $TempTarget
            }
            if ($ExtractedFiles.Count -eq $RequiredFiles.Count) {
                break
            }
        }
    } finally {
        $Archive.Dispose()
    }

    foreach ($Req in $RequiredFiles) {
        if (-not $ExtractedFiles.ContainsKey($Req)) {
            throw "Archive did not contain required binary '$Req'."
        }
    }

    if (-not (Test-Path -LiteralPath $BinDir)) {
        New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
    }

    Copy-Item -LiteralPath $ExtractedFiles['ffmpeg.exe'] -Destination $FfmpegDest -Force
    Copy-Item -LiteralPath $ExtractedFiles['ffprobe.exe'] -Destination $FfprobeDest -Force

    Write-Host "Installed FFmpeg binaries to '$BinDir':"
    Get-Item -LiteralPath $FfmpegDest, $FfprobeDest | ForEach-Object {
        Write-Host ("  - {0} ({1:N2} MB)" -f $_.FullName, ($_.Length / 1MB))
    }
} finally {
    $ProgressPreference = $PreviousProgressPreference
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
