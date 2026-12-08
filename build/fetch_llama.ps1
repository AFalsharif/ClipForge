[CmdletBinding()]
param(
    [switch]$Force,
    [string]$Url = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BinDir = Join-Path $ProjectRoot 'bin'
$LlamaDir = Join-Path $BinDir 'llama'
$ServerDest = Join-Path $LlamaDir 'llama-server.exe'

if (-not $Force -and (Test-Path -LiteralPath $ServerDest)) {
    Write-Host "llama.cpp binaries already exist in '$LlamaDir'. Use -Force to re-download."
    exit 0
}

# Ensure TLS 1.2 is enabled for Windows PowerShell 5.1 HTTPS requests.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$UserAgent = 'ClipForge-FetchLlama/1.0 (+https://github.com/ggml-org/llama.cpp)'
$ReleasesApi = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15'

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ('clipforge-llama-' + [System.Guid]::NewGuid().ToString('N'))
$ZipPath = Join-Path $TempDir 'llama-vulkan.zip'
$ExtractDir = Join-Path $TempDir 'extracted'

$PreviousProgressPreference = $ProgressPreference
$ProgressPreference = 'SilentlyContinue'

try {
    New-Item -ItemType Directory -Path $TempDir -Force | Out-Null
    New-Item -ItemType Directory -Path $ExtractDir -Force | Out-Null

    $DownloadUrl = $Url
    $AssetName = 'custom-url'

    if ([string]::IsNullOrWhiteSpace($DownloadUrl)) {
        Write-Host "Querying recent llama.cpp releases from $ReleasesApi ..."
        $ApiHeaders = @{
            'User-Agent' = $UserAgent
            'Accept'     = 'application/vnd.github+json'
        }
        $Releases = Invoke-RestMethod -Uri $ReleasesApi -Headers $ApiHeaders -UseBasicParsing
        if (-not $Releases) {
            throw 'GitHub releases response was empty.'
        }

        $SelectedRelease = $null
        $Asset = $null
        foreach ($Release in @($Releases)) {
            if (-not $Release) {
                continue
            }
            if (($Release.PSObject.Properties.Name -contains 'draft') -and [bool]$Release.draft) {
                continue
            }
            if (-not ($Release.PSObject.Properties.Name -contains 'assets') -or -not $Release.assets) {
                continue
            }

            $MatchingAsset = @($Release.assets) |
                Where-Object {
                    $_ -and ($_.PSObject.Properties.Name -contains 'name') -and ($_.name -like '*-bin-win-vulkan-x64.zip')
                } |
                Select-Object -First 1

            if ($MatchingAsset) {
                $SelectedRelease = $Release
                $Asset = $MatchingAsset
                break
            }
        }

        if (-not $Asset -or -not $SelectedRelease) {
            throw "No '*-bin-win-vulkan-x64.zip' asset found in the latest 15 non-draft llama.cpp releases."
        }

        $AssetName = $Asset.name
        $DownloadUrl = $Asset.browser_download_url
        $TagName = if ($SelectedRelease.PSObject.Properties.Name -contains 'tag_name') { $SelectedRelease.tag_name } else { 'unknown' }
        Write-Host "Found release $TagName asset: $AssetName"
    }

    Write-Host "Downloading $AssetName from $DownloadUrl ..."
    $DownloadHeaders = @{
        'User-Agent' = $UserAgent
    }
    Invoke-WebRequest -Uri $DownloadUrl -Headers $DownloadHeaders -OutFile $ZipPath -UseBasicParsing

    $ZipInfo = Get-Item -LiteralPath $ZipPath
    if ($ZipInfo.Length -lt 1048576) {
        throw "Downloaded file is unexpectedly small ($($ZipInfo.Length) bytes)."
    }
    Write-Host ("Downloaded {0:N2} MB." -f ($ZipInfo.Length / 1MB))

    Write-Host 'Extracting llama-server.exe, llama-mtmd-cli.exe (if present), and companion .dll/.spv files ...'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $ExtractedCount = 0

    $Archive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($Entry in $Archive.Entries) {
            if ([string]::IsNullOrEmpty($Entry.Name)) {
                continue
            }
            $LowerName = $Entry.Name.ToLowerInvariant()
            $Ext = [System.IO.Path]::GetExtension($LowerName)
            $ShouldExtract = ($LowerName -eq 'llama-server.exe') -or
                             ($LowerName -eq 'llama-mtmd-cli.exe') -or
                             ($Ext -eq '.dll') -or
                             ($Ext -eq '.spv')
            if ($ShouldExtract) {
                $TempTarget = Join-Path $ExtractDir $Entry.Name
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($Entry, $TempTarget, $true)
                $ExtractedCount++
            }
        }
    } finally {
        $Archive.Dispose()
    }

    if ($ExtractedCount -eq 0) {
        throw 'No matching llama.cpp runtime files were found in the archive.'
    }

    $ExtractedServer = Join-Path $ExtractDir 'llama-server.exe'
    if (-not (Test-Path -LiteralPath $ExtractedServer)) {
        throw "Archive did not contain required binary 'llama-server.exe'."
    }

    if (-not (Test-Path -LiteralPath $LlamaDir)) {
        New-Item -ItemType Directory -Path $LlamaDir -Force | Out-Null
    } else {
        Get-ChildItem -LiteralPath $LlamaDir -File | Remove-Item -Force
    }

    Get-ChildItem -LiteralPath $ExtractDir -File | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $LlamaDir $_.Name) -Force
    }

    Write-Host "Verifying '--mmproj' support in llama-server.exe --help ..."
    $PrevErrPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $HelpOutput = & $ServerDest --help 2>&1
        $HelpExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $PrevErrPref
    }

    if ($HelpExitCode -ne 0) {
        throw "llama-server.exe --help failed with exit code $HelpExitCode."
    }

    $HelpText = ($HelpOutput | ForEach-Object { $_.ToString() }) -join "`n"
    if ($HelpText -notmatch '--mmproj') {
        throw "Verification failed: 'llama-server.exe --help' does not mention '--mmproj' (multimodal vision projector support)."
    }

    Write-Host "Installed llama.cpp runtime files to '$LlamaDir':"
    Get-ChildItem -LiteralPath $LlamaDir -File | Sort-Object Name | ForEach-Object {
        Write-Host ("  - {0} ({1:N2} MB)" -f $_.Name, ($_.Length / 1MB))
    }
    Write-Host 'Verified: llama-server.exe --help includes --mmproj.'
} finally {
    $ProgressPreference = $PreviousProgressPreference
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
