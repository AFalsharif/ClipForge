"""Portable faster-whisper model management, CUDA/CPU selection, and transcription."""

from __future__ import annotations

import gc
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

import app.config as app_config
from app.config import register_cuda_dll_paths
from app.models.clip_item import TranscriptSegment

logger = logging.getLogger(__name__)

# Optional override hook for testing; when None, lazily imports faster_whisper.WhisperModel.
WhisperModel: Any = None

_REQUIRED_MODEL_FILES: tuple[str, ...] = ("model.bin", "config.json")
_MODEL_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
)
_SUPPORTED_DEVICES: frozenset[str] = frozenset({"auto", "cuda", "cpu"})
_LANGUAGE_MODE_MAP: dict[str, str | None] = {
    "auto": None,
    "ar": "ar",
    "en": "en",
}


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a portable faster-whisper CTranslate2 model."""

    key: str
    repo_id: str
    display_name: str
    approx_size_mb: int
    description: str


# Canonical HuggingFace CTranslate2 repositories verified against faster_whisper.utils._MODELS (1.2.1).
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "small": ModelSpec(
        key="small",
        repo_id="Systran/faster-whisper-small",
        display_name="Whisper Small (Fast)",
        approx_size_mb=500,
        description="Fast multilingual model (~500 MB) for quick Arabic/English transcription.",
    ),
    "large-v3-turbo": ModelSpec(
        key="large-v3-turbo",
        repo_id="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        display_name="Whisper Large-v3 Turbo (Best Arabic)",
        approx_size_mb=1500,
        description="High-accuracy multilingual model (~1.5 GB) with best Arabic dialect accuracy.",
    ),
}


def _get_model_spec(model_key: str) -> ModelSpec:
    spec = MODEL_REGISTRY.get(model_key)
    if spec is None:
        valid = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(
            f"Unsupported Whisper model '{model_key}'. Choose one of: {valid}."
        )
    return spec


def _resolve_models_dir(models_dir: Path | str | None) -> Path:
    if models_dir is not None:
        return Path(models_dir)
    return app_config.MODELS_DIR


def get_model_dir(model_key: str, models_dir: Path | str | None = None) -> Path:
    """Return the portable local directory for a registered Whisper model."""
    _get_model_spec(model_key)
    return _resolve_models_dir(models_dir) / model_key


def is_model_downloaded(model_key: str, models_dir: Path | str | None = None) -> bool:
    """Return True if the model folder exists locally with model.bin and config.json."""
    if model_key not in MODEL_REGISTRY:
        return False
    model_dir = _resolve_models_dir(models_dir) / model_key
    if not model_dir.is_dir():
        return False
    return all((model_dir / filename).is_file() for filename in _REQUIRED_MODEL_FILES)


def _build_download_tqdm_class(
    spec: ModelSpec,
    progress_callback: Callable[[float, str], None] | None,
) -> type:
    """Build a silent huggingface_hub tqdm subclass that forwards progress callbacks."""
    from huggingface_hub.utils import tqdm as hf_tqdm

    lock = threading.Lock()
    state: dict[str, Any] = {
        "max_progress": 0.0,
        "has_byte_bar": False,
    }

    class _PortableProgressTqdm(hf_tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._bar_name: str = str(kwargs.get("name") or "")
            self._bar_unit: str = str(kwargs.get("unit") or "")
            self._bar_desc: str = str(kwargs.get("desc") or "")
            self._tracked_n: float = float(kwargs.get("initial") or 0)
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

        def _emit(self) -> None:
            if progress_callback is None:
                return
            if self._bar_name.endswith(".transfer"):
                return
            total = self.total
            if not total or total <= 0:
                return
            is_byte_bar = self._bar_unit == "B" or "snapshot_download" in self._bar_name
            fraction = max(0.0, min(1.0, self._tracked_n / float(total)))
            with lock:
                if is_byte_bar:
                    state["has_byte_bar"] = True
                elif state["has_byte_bar"]:
                    # Prefer byte-level progress once byte totals are known.
                    return
                if fraction < state["max_progress"]:
                    return
                state["max_progress"] = fraction
            if is_byte_bar:
                done_mb = self._tracked_n / (1024 * 1024)
                total_mb = float(total) / (1024 * 1024)
                msg = f"Downloading {spec.display_name}: {done_mb:.1f} / {total_mb:.1f} MB"
            else:
                msg = self._bar_desc or f"Downloading {spec.display_name}..."
            progress_callback(fraction, msg)

        def update(self, n: int | float | None = 1) -> bool | None:
            if n is not None:
                self._tracked_n += float(n)
                if self.disable:
                    self.n = self._tracked_n
            self._emit()
            return super().update(n)

    return _PortableProgressTqdm


def download_model(
    model_key: str,
    models_dir: Path | str | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> Path:
    """Download a CTranslate2 Whisper model strictly into ``models_dir / model_key``.

    Never writes to the user's global HuggingFace cache directory; all downloaded files
    and hub metadata live inside the portable target folder.
    """
    import huggingface_hub

    spec = _get_model_spec(model_key)
    target_dir = _resolve_models_dir(models_dir) / model_key
    target_dir.mkdir(parents=True, exist_ok=True)
    portable_cache_dir = target_dir / ".hf_cache"

    if progress_callback is not None:
        progress_callback(0.0, f"Starting download for {spec.display_name}...")

    tqdm_cls = _build_download_tqdm_class(spec, progress_callback)
    huggingface_hub.snapshot_download(
        repo_id=spec.repo_id,
        local_dir=str(target_dir),
        cache_dir=str(portable_cache_dir),
        allow_patterns=list(_MODEL_ALLOW_PATTERNS),
        tqdm_class=tqdm_cls,
    )

    if progress_callback is not None:
        progress_callback(1.0, f"Model '{model_key}' ready")

    return target_dir


def resolve_device_and_compute_type(
    preferred_device: str = "auto",
) -> tuple[str, str]:
    """Select the optimal CTranslate2 device and compute_type for Whisper inference.

    Calls :func:`register_cuda_dll_paths` before querying CTranslate2 CUDA availability.
    Returns ``("cuda", "float16")`` (or ``("cuda", "int8_float16")`` if float16 is not
    supported) when CUDA is available and allowed, otherwise ``("cpu", "int8")``.
    """
    pref = (preferred_device or "auto").strip().lower()
    if pref not in _SUPPORTED_DEVICES:
        valid = ", ".join(sorted(_SUPPORTED_DEVICES))
        raise ValueError(
            f"Unsupported compute device '{preferred_device}'. Choose one of: {valid}."
        )

    register_cuda_dll_paths()

    if pref == "cpu":
        return ("cpu", "int8")

    try:
        import ctranslate2

        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        logger.warning("CUDA device detection failed; falling back to CPU: %s", exc)
        return ("cpu", "int8")

    if cuda_count <= 0:
        return ("cpu", "int8")

    try:
        supported_types = set(ctranslate2.get_supported_compute_types("cuda"))
    except Exception as exc:
        logger.warning(
            "Failed to query CUDA compute types; falling back to CPU: %s", exc
        )
        return ("cpu", "int8")

    if "float16" in supported_types:
        return ("cuda", "float16")
    if "int8_float16" in supported_types:
        return ("cuda", "int8_float16")
    if "float32" in supported_types:
        return ("cuda", "float32")
    return ("cpu", "int8")


def _load_whisper_model_class() -> Any:
    if WhisperModel is not None:
        return WhisperModel
    register_cuda_dll_paths()
    from faster_whisper import WhisperModel as _WhisperModel

    return _WhisperModel


def _map_language_mode(language_mode: str) -> str | None:
    mode = (language_mode or "auto").strip().lower()
    if mode not in _LANGUAGE_MODE_MAP:
        valid = ", ".join(sorted(_LANGUAGE_MODE_MAP.keys()))
        raise ValueError(
            f"Unsupported language_mode '{language_mode}'. Choose one of: {valid}."
        )
    return _LANGUAGE_MODE_MAP[mode]


def _load_audio_16k_float32(wav_path: Path) -> np.ndarray:
    """Load a PCM/float WAV file into a contiguous 16 kHz mono float32 ndarray in [-1, 1].

    Bypasses PyAV (`av.open`), avoiding compatibility issues between faster-whisper and PyAV >= 17.
    """
    sample_rate, samples = wavfile.read(str(wav_path))
    arr = np.asarray(samples)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    if arr.dtype == np.uint8:
        audio = (arr.astype(np.float32) - 128.0) / 128.0
    elif arr.dtype == np.int16:
        audio = arr.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        audio = arr.astype(np.float32) / 2147483648.0
    elif np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        audio = arr.astype(np.float32) / scale
    else:
        audio = arr.astype(np.float32, copy=False)

    if audio.ndim > 1:
        audio = audio.mean(axis=1, dtype=np.float32)

    sr = int(sample_rate)
    if sr > 0 and sr != 16000:
        divisor = math.gcd(16000, sr)
        audio = resample_poly(audio, 16000 // divisor, sr // divisor).astype(
            np.float32, copy=False
        )

    return np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)


def _confidence_from_avg_logprob(avg_logprob: Any) -> float | None:
    if avg_logprob is None:
        return None
    try:
        value = float(avg_logprob)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return max(0.0, min(1.0, math.exp(value)))


class WhisperEngine:
    """Manages a cached faster-whisper WhisperModel with portable storage and GPU fallback."""

    def __init__(self) -> None:
        self._model: Any = None
        self.active_model_key: str | None = None
        self.active_device: str | None = None
        self.active_compute_type: str | None = None
        self._active_models_dir: Path | None = None
        self._requested_device: str | None = None

    def load_model(
        self,
        model_key: str = "small",
        device: str = "auto",
        models_dir: Path | str | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> Any:
        """Load (or return cached) WhisperModel from ``models_dir / model_key``.

        Downloads the model into ``models_dir / model_key`` if not yet present locally.
        If CUDA initialization raises a runtime error, falls back cleanly to ``("cpu", "int8")``.
        """
        _get_model_spec(model_key)
        base_models_dir = _resolve_models_dir(models_dir)
        resolved_base = base_models_dir.resolve()
        normalized_device = (device or "auto").strip().lower()
        target_device, compute_type = resolve_device_and_compute_type(normalized_device)

        if (
            self._model is not None
            and self.active_model_key == model_key
            and self._active_models_dir == resolved_base
            and (
                (
                    self.active_device == target_device
                    and self.active_compute_type == compute_type
                )
                or self._requested_device == normalized_device
            )
        ):
            return self._model

        if self._model is not None:
            self.unload()

        model_dir = base_models_dir / model_key
        if not is_model_downloaded(model_key, models_dir=base_models_dir):
            model_dir = download_model(
                model_key,
                models_dir=base_models_dir,
                progress_callback=progress_callback,
            )

        model_cls = _load_whisper_model_class()

        actual_device = target_device
        actual_compute_type = compute_type
        try:
            model = model_cls(
                str(model_dir),
                device=target_device,
                compute_type=compute_type,
                local_files_only=True,
            )
        except (RuntimeError, OSError) as exc:
            if target_device != "cuda":
                raise
            logger.warning(
                "CUDA WhisperModel init failed for '%s' (%s); falling back to CPU int8.",
                model_key,
                exc,
            )
            actual_device = "cpu"
            actual_compute_type = "int8"
            model = model_cls(
                str(model_dir),
                device=actual_device,
                compute_type=actual_compute_type,
                local_files_only=True,
            )

        self._model = model
        self.active_model_key = model_key
        self.active_device = actual_device
        self.active_compute_type = actual_compute_type
        self._active_models_dir = resolved_base
        self._requested_device = normalized_device
        return model

    def transcribe(
        self,
        wav_path: str | Path,
        language_mode: str = "auto",
        model_key: str = "small",
        device: str = "auto",
        models_dir: Path | str | None = None,
    ) -> list[TranscriptSegment]:
        """Transcribe a mono WAV file into timestamped :class:`TranscriptSegment` items."""
        lang = _map_language_mode(language_mode)
        audio = _load_audio_16k_float32(Path(wav_path))
        model = self.load_model(
            model_key=model_key,
            device=device,
            models_dir=models_dir,
        )

        def _run_transcribe(active_model: Any) -> list[TranscriptSegment]:
            segments_iter, info = active_model.transcribe(
                audio,
                language=lang,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                beam_size=5,
            )
            detected_lang = getattr(info, "language", None) or lang
            results: list[TranscriptSegment] = []
            for seg in segments_iter:
                text = str(getattr(seg, "text", "") or "").strip()
                if not text:
                    continue
                results.append(
                    TranscriptSegment(
                        start=float(seg.start),
                        end=float(seg.end),
                        text=text,
                        language=detected_lang,
                        confidence=_confidence_from_avg_logprob(
                            getattr(seg, "avg_logprob", None)
                        ),
                    )
                )
            return results

        try:
            return _run_transcribe(model)
        except (RuntimeError, OSError) as exc:
            if self.active_device != "cuda":
                raise
            logger.warning(
                "CUDA transcription failed (%s); reloading model on CPU int8 and retrying.",
                exc,
            )
            fallback_model = self.load_model(
                model_key=model_key,
                device="cpu",
                models_dir=models_dir,
            )
            return _run_transcribe(fallback_model)

    def unload(self) -> None:
        """Release the cached WhisperModel reference and reset active state."""
        self._model = None
        self.active_model_key = None
        self.active_device = None
        self.active_compute_type = None
        self._active_models_dir = None
        self._requested_device = None
        gc.collect()


__all__ = [
    "MODEL_REGISTRY",
    "ModelSpec",
    "WhisperEngine",
    "download_model",
    "get_model_dir",
    "is_model_downloaded",
    "resolve_device_and_compute_type",
]
