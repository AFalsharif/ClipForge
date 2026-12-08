"""Portable path resolution, CUDA DLL registration, and persistent settings."""

from __future__ import annotations

import importlib.util
import json
import os
import site
import sys
import sysconfig
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


def _resolve_app_root() -> Path:
    """Return the portable application root for dev mode or PyInstaller --onedir."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_ROOT: Path = _resolve_app_root()
BIN_DIR: Path = APP_ROOT / "bin"
LLAMA_DIR: Path = BIN_DIR / "llama"
MODELS_DIR: Path = APP_ROOT / "models"
CACHE_DIR: Path = APP_ROOT / "cache"
SETTINGS_FILE: Path = APP_ROOT / "settings.json"

# Keep os.add_dll_directory handles alive for the lifetime of the process.
# Dropping a handle causes Windows/Python to unregister the DLL directory.
_REGISTERED_DLL_DIRS: dict[Path, Any] = {}

DEFAULT_ARABIC_KEYWORDS: tuple[str, ...] = (
    # Gulf
    "كفو",
    "يا ساتر",
    "والله",
    "ابلع",
    "ديم",
    "يا ولد",
    "شيل",
    "طاح",
    "وحش",
    # Egyptian
    "يا نهار ابيض",
    "جامد",
    "عاش",
    "ايه ده",
    "حلوة",
    # Levantine
    "يا زلمة",
    "ولك",
    "فنان",
    "رهيب",
    "مستحيل",
    # Pan-Arabic / MSA gaming
    "قتلته",
    "فزنا",
    "هيدشوت",
    "كلتش",
    "اسطوري",
    "لقطة",
    "خلاص",
    # Conversational clip-intent & reaction phrases (Gulf / Saudi / Egyptian / Levantine)
    "أصور",
    "صور اللقطة",
    "اللقطة",
    "سجل",
    "أحرجتني",
    "وش سويت",
    "ايش سويت",
    "شوف شوف",
    "يا مجنون",
    "يمه",
    "يا رب",
    "لا مستحيل",
    "والله حرام",
    "فطست",
    "مت ضحك",
    "يا عيال",
)

DEFAULT_ENGLISH_KEYWORDS: tuple[str, ...] = (
    "clip that",
    "clip it",
    "let's go",
    "no way",
    "clutch",
    "ace",
    "headshot",
    "insane",
    "oh my god",
    "what a shot",
    "team wipe",
    "squad wipe",
    "one tap",
    "clean",
    "massive",
    "gg",
)


def _candidate_nvidia_bin_dirs() -> list[Path]:
    """Collect candidate paths for bundled nvidia/cublas/bin and nvidia/cudnn/bin."""
    subpaths = (
        Path("nvidia") / "cublas" / "bin",
        Path("nvidia") / "cudnn" / "bin",
    )
    roots: list[Path] = []

    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass))
        roots.append(APP_ROOT / "_internal")
        roots.append(APP_ROOT)

    # Check active Python environment site-packages
    try:
        for sp in site.getsitepackages():
            roots.append(Path(sp))
    except Exception:
        pass

    try:
        user_sp = site.getusersitepackages()
        if user_sp:
            roots.append(Path(user_sp))
    except Exception:
        pass

    try:
        paths = sysconfig.get_paths()
        for key in ("platlib", "purelib"):
            val = paths.get(key)
            if val:
                roots.append(Path(val))
    except Exception:
        pass

    roots.append(Path(sys.prefix) / "Lib" / "site-packages")

    candidates: list[Path] = []
    for root in roots:
        for sub in subpaths:
            candidates.append(root / sub)

    # Also query importlib directly in case packages live on a custom sys.path entry
    for pkg_name in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                candidates.append(Path(loc) / "bin")

    # Deduplicate while preserving order
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        key = os.path.normcase(str(resolved))
        if key not in seen:
            seen.add(key)
            unique.append(resolved)

    return unique


def register_cuda_dll_paths() -> list[Path]:
    """Register bundled NVIDIA cuBLAS/cuDNN DLL directories for the process.

    Locates ``nvidia/cublas/bin`` and ``nvidia/cudnn/bin`` inside either a frozen
    PyInstaller ``_internal`` directory or active site-packages, registers each
    existing directory via ``os.add_dll_directory(...)``, and prepends it to
    ``os.environ["PATH"]``. Safe to call on CPU-only machines or repeatedly.
    """
    existing_dirs = [d for d in _candidate_nvidia_bin_dirs() if d.is_dir()]
    registered: list[Path] = []

    current_path = os.environ.get("PATH", "")
    path_entries = [p for p in current_path.split(os.pathsep) if p]
    normalized_path_entries = {
        os.path.normcase(os.path.normpath(p)) for p in path_entries
    }
    to_prepend: list[str] = []

    for dll_dir in existing_dirs:
        if dll_dir not in _REGISTERED_DLL_DIRS:
            handle: Any = None
            if hasattr(os, "add_dll_directory"):
                try:
                    handle = os.add_dll_directory(str(dll_dir))
                except OSError:
                    continue
            _REGISTERED_DLL_DIRS[dll_dir] = handle

        dir_str = str(dll_dir)
        norm_dir = os.path.normcase(os.path.normpath(dir_str))
        if norm_dir not in normalized_path_entries:
            to_prepend.append(dir_str)
            normalized_path_entries.add(norm_dir)

        registered.append(dll_dir)

    if to_prepend:
        os.environ["PATH"] = os.pathsep.join(to_prepend + path_entries)

    return registered


@dataclass
class AppSettings:
    """User-configurable ClipForge settings persisted as portable JSON."""

    whisper_model: str = "large-v3-turbo"
    vision_model: str = "qwen2.5-vl-3b"
    montage_mode: str = "balanced"
    min_highlight_score: float = 4.5
    auto_skip_weak_clips: bool = True
    multi_highlight_split: bool = True
    language_mode: str = "auto"
    compute_device: str = "auto"
    audio_track_index: int | None = None
    lead_in_sec: float = 8.0
    tail_sec: float = 3.5
    min_clip_sec: float = 6.0
    max_clip_sec: float = 18.0
    custom_arabic_keywords: list[str] = field(
        default_factory=lambda: list(DEFAULT_ARABIC_KEYWORDS)
    )
    custom_english_keywords: list[str] = field(
        default_factory=lambda: list(DEFAULT_ENGLISH_KEYWORDS)
    )
    target_width: int = 1920
    target_height: int = 1080
    target_fps: int = 60
    transition: str = "crossfade"
    transition_sec: float = 0.35
    volume_leveling: bool = True
    encoder: str = "auto"

    @classmethod
    def load(cls, path: Path | str | None = None) -> "AppSettings":
        """Load settings from JSON file, returning defaults if the file does not exist."""
        target = Path(path) if path is not None else SETTINGS_FILE
        if not target.is_file():
            return cls()

        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return cls()

        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_names}
        return cls(**filtered)

    def save(self, path: Path | str | None = None) -> Path:
        """Persist settings to JSON file (UTF-8, readable Arabic text)."""
        target = Path(path) if path is not None else SETTINGS_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(asdict(self), ensure_ascii=False, indent=2)
        target.write_text(payload + "\n", encoding="utf-8")
        return target


__all__ = [
    "APP_ROOT",
    "BIN_DIR",
    "LLAMA_DIR",
    "MODELS_DIR",
    "CACHE_DIR",
    "SETTINGS_FILE",
    "DEFAULT_ARABIC_KEYWORDS",
    "DEFAULT_ENGLISH_KEYWORDS",
    "AppSettings",
    "register_cuda_dll_paths",
]
