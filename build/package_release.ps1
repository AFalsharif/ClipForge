[CmdletBinding()]
param(
    [string]$Version = 'v2.0.0'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DistRoot = Join-Path $ProjectRoot 'dist'
$SourceDir = Join-Path $DistRoot 'ClipForge'
$ExePath = Join-Path $SourceDir 'ClipForge.exe'
$VenvPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$OutZip = Join-Path $DistRoot ("ClipForge-{0}-Windows-Portable.zip" -f $Version)

if (-not (Test-Path -LiteralPath $ExePath)) {
    throw "Portable build not found at '$ExePath'. Run .\build\build_portable.ps1 first."
}
if (-not (Test-Path -LiteralPath $VenvPython)) {
    throw "Virtual environment python not found at '$VenvPython'."
}

$PyScript = @'
import sys
import zipfile
from pathlib import Path

source_dir = Path(sys.argv[1]).resolve()
out_zip = Path(sys.argv[2]).resolve()
out_zip.parent.mkdir(parents=True, exist_ok=True)
if out_zip.exists():
    out_zip.unlink()

files_to_pack = []
for item in sorted(source_dir.rglob("*")):
    if not item.is_file():
        continue
    rel = item.relative_to(source_dir)
    parts = rel.parts
    if parts == ("settings.json",):
        continue
    if parts and parts[0] in ("cache", "models"):
        continue
    files_to_pack.append((item, rel))

total = len(files_to_pack)
print(f"Packaging {total} files from '{source_dir}' into '{out_zip}'...", flush=True)

with zipfile.ZipFile(
    out_zip,
    mode="w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6,
    allowZip64=True,
) as zf:
    # Ensure clean empty portable directories exist on extraction
    for empty_dir in ("ClipForge/models/", "ClipForge/cache/"):
        info = zipfile.ZipInfo(empty_dir)
        info.external_attr = 0o40755 << 16
        zf.writestr(info, b"")

    for idx, (full_path, rel) in enumerate(files_to_pack, start=1):
        arcname = "ClipForge/" + rel.as_posix()
        zf.write(full_path, arcname=arcname)
        if idx % 50 == 0 or idx == total:
            print(f"  Packed {idx}/{total} files...", flush=True)

size_bytes = out_zip.stat().st_size
size_mb = size_bytes / (1024 * 1024)
size_gb = size_bytes / (1024 * 1024 * 1024)
print(f"Archive ready: {out_zip}", flush=True)
print(f"Final size: {size_bytes} bytes ({size_mb:.2f} MB / {size_gb:.2f} GB)", flush=True)
'@

$PyScript | & $VenvPython - $SourceDir $OutZip
if ($LASTEXITCODE -ne 0) {
    throw "Python zip packaging failed with exit code $LASTEXITCODE."
}
