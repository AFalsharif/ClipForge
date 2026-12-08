# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir specification for portable ClipForge (Windows)."""

from __future__ import annotations

import sysconfig
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

PROJECT_ROOT = Path(SPECPATH).resolve().parent
ENTRY_SCRIPT = PROJECT_ROOT / "app" / "main.py"


def _find_site_packages() -> list[Path]:
    candidates: list[Path] = []
    paths = sysconfig.get_paths()
    for key in ("platlib", "purelib"):
        val = paths.get(key)
        if val:
            p = Path(val).resolve()
            if p.is_dir() and p not in candidates:
                candidates.append(p)
    venv_sp = (PROJECT_ROOT / ".venv" / "Lib" / "site-packages").resolve()
    if venv_sp.is_dir() and venv_sp not in candidates:
        candidates.append(venv_sp)
    return candidates


def _collect_nvidia_cuda_dlls() -> list[tuple[str, str]]:
    """Collect NVIDIA cuBLAS and cuDNN DLLs preserving nvidia/<pkg>/bin layout."""
    collected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    rel_dirs = (
        Path("nvidia") / "cublas" / "bin",
        Path("nvidia") / "cudnn" / "bin",
    )
    for sp in _find_site_packages():
        for rel in rel_dirs:
            src_dir = sp / rel
            if not src_dir.is_dir():
                continue
            dest = str(rel).replace("\\", "/")
            for dll in sorted(src_dir.glob("*.dll")):
                key = (dll.name.lower(), dest)
                if key not in seen:
                    seen.add(key)
                    collected.append((str(dll), dest))
    return collected


def _collect_pyside6_multimedia() -> list[tuple[str, str]]:
    """Collect QtMultimedia backend plugins and FFmpeg backend DLLs from PySide6."""
    collected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for sp in _find_site_packages():
        pyside_dir = sp / "PySide6"
        if not pyside_dir.is_dir():
            continue

        mm_plugins = pyside_dir / "plugins" / "multimedia"
        if mm_plugins.is_dir():
            for dll in sorted(mm_plugins.glob("*.dll")):
                key = (dll.name.lower(), "PySide6/plugins/multimedia")
                if key not in seen:
                    seen.add(key)
                    collected.append((str(dll), "PySide6/plugins/multimedia"))

        for pattern in ("avcodec-*.dll", "avformat-*.dll", "avutil-*.dll", "swresample-*.dll", "swscale-*.dll"):
            for dll in sorted(pyside_dir.glob(pattern)):
                key = (dll.name.lower(), "PySide6")
                if key not in seen:
                    seen.add(key)
                    collected.append((str(dll), "PySide6"))
    return collected


datas: list[tuple[str, str]] = []
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = []

# Bundled assets (including Silero VAD ONNX model inside faster_whisper/assets and RapidOCR models/configs)
datas += collect_data_files("faster_whisper")
datas += collect_data_files("ctranslate2")
datas += collect_data_files("onnxruntime")
datas += collect_data_files("rapidocr")
datas += collect_data_files("cv2")
datas += collect_data_files("PIL")

# Native runtime libraries for faster-whisper / CTranslate2 / ONNX Runtime / OpenCV
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("onnxruntime")
binaries += collect_dynamic_libs("cv2")

# Bundled NVIDIA CUDA DLLs in _internal/nvidia/{cublas,cudnn}/bin
binaries += _collect_nvidia_cuda_dlls()

# QtMultimedia plugins and FFmpeg runtime DLLs for video playback
binaries += _collect_pyside6_multimedia()

# Ensure all application modules and key runtime imports are discovered
hiddenimports += collect_submodules("app")
hiddenimports += collect_submodules("rapidocr")
hiddenimports += [
    "faster_whisper",
    "faster_whisper.vad",
    "ctranslate2",
    "onnxruntime",
    "onnxruntime.capi",
    "onnxruntime.capi._pybind_state",
    "tokenizers",
    "huggingface_hub",
    "av",
    "cv2",
    "PIL",
    "PIL.Image",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
]

excludes = [
    "torch",
    "torchaudio",
    "torchvision",
    "tensorflow",
    "matplotlib",
    "tkinter",
    "_tkinter",
    "pytest",
    "_pytest",
    "IPython",
    "jupyter",
    "notebook",
    "pandas",
    "PyQt5",
    "PyQt6",
    "PySide2",
]

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ClipForge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ClipForge",
)
