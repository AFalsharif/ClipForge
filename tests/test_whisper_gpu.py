"""Tests for portable faster-whisper model management, CUDA/CPU fallback, and ONNX VAD."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.io import wavfile

import app.ml.whisper_engine as whisper_engine
from app.ml.whisper_engine import (
    MODEL_REGISTRY,
    ModelSpec,
    WhisperEngine,
    _load_audio_16k_float32,
    download_model,
    is_model_downloaded,
    resolve_device_and_compute_type,
)
from app.models.clip_item import TranscriptSegment


def _create_fake_local_model(models_dir: Path, model_key: str) -> Path:
    model_dir = models_dir / model_key
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.bin").write_bytes(b"fake-ct2-weights")
    (model_dir / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    return model_dir


def test_model_registry_canonical_repos() -> None:
    import faster_whisper.utils as fw_utils

    assert "small" in MODEL_REGISTRY
    assert "large-v3-turbo" in MODEL_REGISTRY

    for key in ("small", "large-v3-turbo"):
        spec = MODEL_REGISTRY[key]
        assert isinstance(spec, ModelSpec)
        assert spec.key == key
        assert spec.repo_id == fw_utils._MODELS[key]
        assert spec.display_name
        assert spec.approx_size_mb > 0

    assert MODEL_REGISTRY["small"].repo_id == "Systran/faster-whisper-small"
    assert (
        MODEL_REGISTRY["large-v3-turbo"].repo_id
        == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
    )


def test_is_model_downloaded_checks_required_files(tmp_path: Path) -> None:
    assert not is_model_downloaded("small", models_dir=tmp_path)
    assert not is_model_downloaded("large-v3-turbo", models_dir=tmp_path)
    assert not is_model_downloaded("nonexistent-model", models_dir=tmp_path)

    model_dir = tmp_path / "small"
    model_dir.mkdir()
    assert not is_model_downloaded("small", models_dir=tmp_path)

    # Only model.bin present -> still incomplete
    (model_dir / "model.bin").write_bytes(b"weights")
    assert not is_model_downloaded("small", models_dir=tmp_path)

    # Both model.bin and config.json present -> downloaded
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    assert is_model_downloaded("small", models_dir=tmp_path)

    # Removing model.bin makes it incomplete again
    (model_dir / "model.bin").unlink()
    assert not is_model_downloaded("small", models_dir=tmp_path)


def test_download_model_uses_portable_dir_and_reports_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    captured_kwargs: dict[str, Any] = {}
    progress_events: list[tuple[float, str]] = []

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        captured_kwargs["repo_id"] = repo_id
        captured_kwargs.update(kwargs)

        tqdm_cls = kwargs.get("tqdm_class")
        assert tqdm_cls is not None
        bar = tqdm_cls(
            name="huggingface_hub.snapshot_download",
            desc="Reconstructing",
            total=1000,
            initial=0,
            unit="B",
        )
        bar.update(250)
        bar.update(500)
        bar.update(250)
        bar.close()

        local_dir = Path(kwargs["local_dir"])
        (local_dir / "model.bin").write_bytes(b"weights")
        (local_dir / "config.json").write_text("{}", encoding="utf-8")
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    result_dir = download_model(
        "small",
        models_dir=tmp_path,
        progress_callback=lambda frac, msg: progress_events.append((frac, msg)),
    )

    expected_dir = tmp_path / "small"
    assert result_dir == expected_dir
    assert captured_kwargs["repo_id"] == "Systran/faster-whisper-small"
    assert Path(captured_kwargs["local_dir"]) == expected_dir
    assert Path(captured_kwargs["cache_dir"]).is_relative_to(expected_dir)
    assert "model.bin" in captured_kwargs["allow_patterns"]
    assert "config.json" in captured_kwargs["allow_patterns"]
    assert is_model_downloaded("small", models_dir=tmp_path)

    assert len(progress_events) >= 4
    assert progress_events[0][0] == 0.0
    assert progress_events[-1][0] == 1.0
    fractions = [f for f, _ in progress_events]
    assert fractions == sorted(fractions)
    assert any(0.2 <= f <= 0.3 for f in fractions)
    assert any(0.7 <= f <= 0.8 for f in fractions)

    with pytest.raises(ValueError):
        download_model("unsupported-model", models_dir=tmp_path)


def test_resolve_device_and_compute_type_gpu_and_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auto_device, auto_compute = resolve_device_and_compute_type("auto")
    assert auto_device == "cuda"
    assert auto_compute in ("float16", "int8_float16")

    cuda_device, cuda_compute = resolve_device_and_compute_type("cuda")
    assert cuda_device == "cuda"
    assert cuda_compute in ("float16", "int8_float16")

    assert resolve_device_and_compute_type("cpu") == ("cpu", "int8")

    # Simulate GPU without float16 support -> int8_float16
    import ctranslate2

    monkeypatch.setattr(
        ctranslate2, "get_supported_compute_types", lambda dev: {"int8_float16", "int8"}
    )
    assert resolve_device_and_compute_type("auto") == ("cuda", "int8_float16")

    # Simulate CPU-only machine -> ("cpu", "int8")
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 0)
    assert resolve_device_and_compute_type("auto") == ("cpu", "int8")


def test_silero_onnx_vad_loads_without_pytorch() -> None:
    from faster_whisper.vad import SileroVADModel, get_vad_model

    vad_model = get_vad_model()
    assert isinstance(vad_model, SileroVADModel)
    assert "torch" not in sys.modules


def test_whisper_engine_transcribe_language_modes_and_segment_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _create_fake_local_model(tmp_path, "small")
    init_calls: list[dict[str, Any]] = []
    transcribe_calls: list[dict[str, Any]] = []

    class FakeWhisperModel:
        def __init__(
            self,
            model_size_or_path: str,
            device: str = "auto",
            compute_type: str = "default",
            local_files_only: bool = False,
            **kwargs: Any,
        ) -> None:
            init_calls.append(
                {
                    "path": model_size_or_path,
                    "device": device,
                    "compute_type": compute_type,
                    "local_files_only": local_files_only,
                }
            )

        def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Any, Any]:
            transcribe_calls.append({"audio": audio, **kwargs})
            segments = iter(
                [
                    SimpleNamespace(
                        start=1.25,
                        end=3.5,
                        text="  والله كفووو  ",
                        avg_logprob=-0.2,
                    ),
                    SimpleNamespace(
                        start=3.6,
                        end=4.0,
                        text="   ",
                        avg_logprob=-0.5,
                    ),
                    SimpleNamespace(
                        start=5.0,
                        end=6.8,
                        text="clip that!",
                        avg_logprob=None,
                    ),
                ]
            )
            info = SimpleNamespace(language=kwargs["language"] or "ar")
            return segments, info

    monkeypatch.setattr(whisper_engine, "WhisperModel", FakeWhisperModel)

    engine = WhisperEngine()
    wav_file = tmp_path / "sample.wav"
    wavfile.write(str(wav_file), 16000, np.array([0, 16384, -16384, 8192], dtype=np.int16))

    # 1. auto -> language=None
    segs_auto = engine.transcribe(
        wav_file,
        language_mode="auto",
        model_key="small",
        device="cpu",
        models_dir=tmp_path,
    )
    assert len(init_calls) == 1
    assert Path(init_calls[0]["path"]) == model_dir
    assert init_calls[0]["device"] == "cpu"
    assert init_calls[0]["compute_type"] == "int8"
    assert init_calls[0]["local_files_only"] is True
    assert engine.active_model_key == "small"
    assert engine.active_device == "cpu"
    assert engine.active_compute_type == "int8"

    passed_audio = transcribe_calls[-1]["audio"]
    assert isinstance(passed_audio, np.ndarray)
    assert passed_audio.dtype == np.float32
    assert passed_audio.ndim == 1
    assert passed_audio.size == 4
    assert transcribe_calls[-1]["language"] is None
    assert transcribe_calls[-1]["vad_filter"] is True
    assert transcribe_calls[-1]["vad_parameters"] == {"min_silence_duration_ms": 400}
    assert transcribe_calls[-1]["beam_size"] == 5

    assert len(segs_auto) == 2
    assert all(isinstance(s, TranscriptSegment) for s in segs_auto)
    assert segs_auto[0].start == 1.25
    assert segs_auto[0].end == 3.5
    assert segs_auto[0].text == "والله كفووو"
    assert segs_auto[0].language == "ar"
    assert segs_auto[0].confidence == pytest.approx(math.exp(-0.2), rel=1e-6)
    assert segs_auto[1].text == "clip that!"
    assert segs_auto[1].confidence is None

    # 2. ar -> language="ar" (reuses cached model!)
    segs_ar = engine.transcribe(
        wav_file,
        language_mode="ar",
        model_key="small",
        device="cpu",
        models_dir=tmp_path,
    )
    assert len(init_calls) == 1
    assert transcribe_calls[-1]["language"] == "ar"
    assert segs_ar[0].language == "ar"

    # 3. en -> language="en" (still cached!)
    segs_en = engine.transcribe(
        wav_file,
        language_mode="en",
        model_key="small",
        device="cpu",
        models_dir=tmp_path,
    )
    assert len(init_calls) == 1
    assert transcribe_calls[-1]["language"] == "en"
    assert segs_en[0].language == "en"

    # 4. unload resets state
    engine.unload()
    assert engine.active_model_key is None
    assert engine.active_device is None
    assert engine.active_compute_type is None


def test_whisper_engine_cuda_to_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _create_fake_local_model(tmp_path, "small")
    attempts: list[tuple[str, str]] = []

    class FlakyCudaWhisperModel:
        def __init__(
            self,
            model_size_or_path: str,
            device: str = "auto",
            compute_type: str = "default",
            local_files_only: bool = False,
            **kwargs: Any,
        ) -> None:
            attempts.append((device, compute_type))
            if device == "cuda":
                raise RuntimeError("Simulated CUDA runtime initialization failure")
            self.device = device

        def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Any, Any]:
            return (
                iter(
                    [
                        SimpleNamespace(
                            start=0.0,
                            end=1.5,
                            text="  كفو يا وحش ",
                            avg_logprob=-0.1,
                        )
                    ]
                ),
                SimpleNamespace(language="ar"),
            )

    monkeypatch.setattr(whisper_engine, "WhisperModel", FlakyCudaWhisperModel)
    monkeypatch.setattr(
        whisper_engine,
        "resolve_device_and_compute_type",
        lambda preferred="auto": ("cuda", "float16")
        if preferred != "cpu"
        else ("cpu", "int8"),
    )

    engine = WhisperEngine()
    clip_wav = tmp_path / "clip.wav"
    wavfile.write(str(clip_wav), 16000, np.zeros(1600, dtype=np.int16))
    segments = engine.transcribe(
        clip_wav,
        language_mode="auto",
        model_key="small",
        device="auto",
        models_dir=tmp_path,
    )

    assert attempts == [("cuda", "float16"), ("cpu", "int8")]
    assert engine.active_model_key == "small"
    assert engine.active_device == "cpu"
    assert engine.active_compute_type == "int8"
    assert len(segments) == 1
    assert segments[0].text == "كفو يا وحش"
    assert segments[0].language == "ar"


def test_load_audio_16k_float32_formats_resampling_and_empty(tmp_path: Path) -> None:
    # 1. int16 mono 16 kHz
    int16_wav = tmp_path / "int16_16k.wav"
    wavfile.write(
        str(int16_wav),
        16000,
        np.array([-32768, 0, 16384, 32767], dtype=np.int16),
    )
    arr_i16 = _load_audio_16k_float32(int16_wav)
    assert arr_i16.dtype == np.float32
    assert arr_i16.ndim == 1
    assert arr_i16.shape == (4,)
    assert np.all((arr_i16 >= -1.0) & (arr_i16 <= 1.0))
    assert arr_i16[0] == pytest.approx(-1.0, abs=1e-5)
    assert arr_i16[2] == pytest.approx(0.5, abs=1e-5)

    # 2. int32 stereo 48 kHz -> downmixed to mono and resampled 3:1 to 16 kHz
    int32_wav = tmp_path / "int32_stereo_48k.wav"
    stereo = np.column_stack(
        [
            np.full(4800, 2**30, dtype=np.int32),
            np.full(4800, 0, dtype=np.int32),
        ]
    )
    wavfile.write(str(int32_wav), 48000, stereo)
    arr_i32 = _load_audio_16k_float32(int32_wav)
    assert arr_i32.dtype == np.float32
    assert arr_i32.ndim == 1
    assert arr_i32.shape == (1600,)
    assert np.all((arr_i32 >= -1.0) & (arr_i32 <= 1.0))
    # Mid-section average of (0.5, 0.0) == 0.25
    assert float(np.median(arr_i32[100:-100])) == pytest.approx(0.25, abs=1e-2)

    # 3. uint8 mono 16 kHz
    uint8_wav = tmp_path / "uint8_16k.wav"
    wavfile.write(str(uint8_wav), 16000, np.array([0, 128, 255], dtype=np.uint8))
    arr_u8 = _load_audio_16k_float32(uint8_wav)
    assert arr_u8.dtype == np.float32
    assert arr_u8[0] == pytest.approx(-1.0, abs=1e-5)
    assert arr_u8[1] == pytest.approx(0.0, abs=1e-5)
    assert arr_u8[2] == pytest.approx(127.0 / 128.0, abs=1e-5)

    # 4. float32 mono 16 kHz
    float_wav = tmp_path / "float32_16k.wav"
    wavfile.write(str(float_wav), 16000, np.array([-0.5, 0.25, 0.75], dtype=np.float32))
    arr_f32 = _load_audio_16k_float32(float_wav)
    assert arr_f32.dtype == np.float32
    assert np.allclose(arr_f32, np.array([-0.5, 0.25, 0.75], dtype=np.float32))

    # 5. Empty WAV -> empty float32 array
    empty_wav = tmp_path / "empty.wav"
    wavfile.write(str(empty_wav), 16000, np.zeros(0, dtype=np.int16))
    arr_empty = _load_audio_16k_float32(empty_wav)
    assert arr_empty.dtype == np.float32
    assert arr_empty.shape == (0,)
