"""Tests for ClipForge v2 GGUF Vision-Language engine, filmstrip builder, and download logic."""

from __future__ import annotations

import io
import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import app.config as app_config
import app.ml.vlm_engine as vlm_engine
from app.media.ffmpeg_utils import get_ffmpeg_path
from app.ml.vlm_engine import (
    VISION_MODEL_REGISTRY,
    VisionModelSpec,
    VlmEngine,
    build_candidate_filmstrip,
    download_vision_model,
    get_llama_server_path,
    is_vision_model_downloaded,
)
from app.models.clip_item import HighlightCandidate, TranscriptSegment, VisualEvent


class _InProcessHttpResponse:
    """Minimal urllib response wrapper for in-process mock HTTP testing."""

    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._bio = io.BytesIO(body)

    def read(self) -> bytes:
        return self._bio.read()

    def __enter__(self) -> "_InProcessHttpResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _generate_synthetic_video(out_path: Path, duration_sec: float = 6.0) -> Path:
    """Create a real synthetic 6s MP4 clip using the bundled ffmpeg binary."""
    ffmpeg = get_ffmpeg_path()
    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=640x360:rate=24:duration={duration_sec:.2f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"ffmpeg synthetic clip failed: {proc.stderr}"
    assert out_path.is_file() and out_path.stat().st_size > 0
    return out_path


def test_vision_model_registry_specs() -> None:
    assert "qwen2.5-vl-3b" in VISION_MODEL_REGISTRY
    assert "qwen2.5-vl-7b" in VISION_MODEL_REGISTRY

    s3 = VISION_MODEL_REGISTRY["qwen2.5-vl-3b"]
    s7 = VISION_MODEL_REGISTRY["qwen2.5-vl-7b"]
    for spec in (s3, s7):
        assert isinstance(spec, VisionModelSpec)
        assert spec.description

    assert s3.repo_id == "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF"
    assert s3.display_name == "Qwen2.5-VL-3B (Fast — ~2.2 GB, 6GB+ VRAM)"
    assert s3.approx_size_mb == 2200
    assert s3.model_filename == "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
    assert s3.mmproj_filename == "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"
    assert s3.min_vram_gb == 6

    assert s7.repo_id == "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF"
    assert s7.display_name == "Qwen2.5-VL-7B (Best Visual Accuracy — ~5.2 GB, 12GB+ VRAM)"
    assert s7.approx_size_mb == 5200
    assert s7.model_filename == "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
    assert s7.mmproj_filename == "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf"
    assert s7.min_vram_gb == 12


def test_get_llama_server_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llama_dir = tmp_path / "bin" / "llama"
    monkeypatch.setattr(app_config, "LLAMA_DIR", llama_dir)

    with pytest.raises(FileNotFoundError):
        get_llama_server_path()

    llama_dir.mkdir(parents=True, exist_ok=True)
    exe_path = llama_dir / "llama-server.exe"
    exe_path.write_bytes(b"fake-llama-server")

    assert get_llama_server_path() == exe_path


def test_is_vision_model_downloaded_states(tmp_path: Path) -> None:
    assert not is_vision_model_downloaded("qwen2.5-vl-3b", models_dir=tmp_path)
    assert not is_vision_model_downloaded("none", models_dir=tmp_path)

    model_dir = tmp_path / "qwen2.5-vl-3b"
    model_dir.mkdir()
    assert not is_vision_model_downloaded("qwen2.5-vl-3b", models_dir=tmp_path)

    # Zero-byte files should not count as downloaded
    (model_dir / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf").write_bytes(b"")
    (model_dir / "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf").write_bytes(b"")
    assert not is_vision_model_downloaded("qwen2.5-vl-3b", models_dir=tmp_path)

    # Only main gguf present -> partial
    (model_dir / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf").write_bytes(b"main-weights")
    assert not is_vision_model_downloaded("qwen2.5-vl-3b", models_dir=tmp_path)

    # Both main + mmproj (including HF uppercase F16 variant) -> downloaded
    (model_dir / "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf").unlink()
    (model_dir / "mmproj-Qwen2.5-VL-3B-Instruct-F16.gguf").write_bytes(b"mmproj-weights")
    assert is_vision_model_downloaded("qwen2.5-vl-3b", models_dir=tmp_path)

    # Removing main gguf makes it partial again
    (model_dir / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf").unlink()
    assert not is_vision_model_downloaded("qwen2.5-vl-3b", models_dir=tmp_path)


def test_download_vision_model_selects_only_two_ggufs_and_reports_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    captured_kwargs: dict[str, Any] = {}
    listed_repos: list[str] = []
    progress_events: list[tuple[float, str]] = []

    class FakeHfApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            listed_repos.append(repo_id)
            return [
                "README.md",
                "Qwen2.5-VL-3B-Instruct-F16.gguf",
                "Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
                "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
                "Qwen2.5-VL-3B-Instruct-Q5_K_M.gguf",
                "mmproj-Qwen2.5-VL-3B-Instruct-F16.gguf",
                "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
            ]

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        captured_kwargs["repo_id"] = repo_id
        captured_kwargs.update(kwargs)

        tqdm_cls = kwargs.get("tqdm_class")
        assert tqdm_cls is not None
        bar = tqdm_cls(
            name="huggingface_hub.snapshot_download",
            desc="Downloading",
            total=1000,
            initial=0,
            unit="B",
        )
        bar.update(300)
        bar.update(700)
        bar.close()

        local_dir = Path(kwargs["local_dir"])
        for fname in kwargs["allow_patterns"]:
            (local_dir / fname).write_bytes(b"gguf-bytes")
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    out_dir = download_vision_model(
        "qwen2.5-vl-3b",
        models_dir=tmp_path,
        progress_callback=lambda frac, msg: progress_events.append((frac, msg)),
    )

    assert listed_repos == ["ggml-org/Qwen2.5-VL-3B-Instruct-GGUF"]
    assert out_dir == tmp_path / "qwen2.5-vl-3b"
    assert captured_kwargs["local_dir"] == str(tmp_path / "qwen2.5-vl-3b")
    assert captured_kwargs["cache_dir"] == str(tmp_path / "qwen2.5-vl-3b" / ".hf_cache")
    assert captured_kwargs["allow_patterns"] == [
        "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        "mmproj-Qwen2.5-VL-3B-Instruct-F16.gguf",
    ]
    assert is_vision_model_downloaded("qwen2.5-vl-3b", models_dir=tmp_path)

    fractions = [frac for frac, _ in progress_events]
    assert fractions[0] == 0.0
    assert fractions[-1] == 1.0
    assert fractions == sorted(fractions)


def test_download_vision_model_mmproj_q8_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    captured: dict[str, Any] = {}

    class FakeHfApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            return [
                "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                "Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
                "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
            ]

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        captured.update(kwargs)
        return str(kwargs["local_dir"])

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    download_vision_model("qwen2.5-vl-7b", models_dir=tmp_path)
    assert captured["allow_patterns"] == [
        "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
    ]


def test_build_candidate_filmstrip_on_synthetic_clip(tmp_path: Path) -> None:
    clip_path = _generate_synthetic_video(tmp_path / "synthetic_6s.mp4", duration_sec=6.0)
    out_jpg = tmp_path / "filmstrip.jpg"

    result_path, span_start, span_end = build_candidate_filmstrip(
        file_path=clip_path,
        anchor_time=3.0,
        duration=6.0,
        out_jpg=out_jpg,
        pre_sec=12.0,
        post_sec=6.0,
    )

    assert result_path == out_jpg
    assert out_jpg.is_file() and out_jpg.stat().st_size > 0
    assert span_start == 0.0
    assert span_end == 6.0

    with Image.open(out_jpg) as img:
        assert img.size == (1280, 720)
        assert img.format == "JPEG"

    # Non-edge span test
    out_jpg_2 = tmp_path / "filmstrip_mid.jpg"
    _, span_start_2, span_end_2 = build_candidate_filmstrip(
        file_path=clip_path,
        anchor_time=3.5,
        duration=6.0,
        out_jpg=out_jpg_2,
        pre_sec=1.5,
        post_sec=1.0,
    )
    assert span_start_2 == pytest.approx(2.0)
    assert span_end_2 == pytest.approx(4.5)


def test_vlm_engine_judge_candidate_and_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_path = _generate_synthetic_video(tmp_path / "clip_6s.mp4", duration_sec=6.0)
    captured_requests: list[dict[str, Any]] = []
    captured_headers: list[dict[str, str]] = []
    health_checks: list[str] = []

    def fake_urlopen(
        req: urllib.request.Request, timeout: float = 0.0
    ) -> _InProcessHttpResponse:
        url = req.full_url
        if url.endswith("/health"):
            health_checks.append(url)
            return _InProcessHttpResponse(200, b'{"status":"ok"}')
        if url.endswith("/v1/chat/completions"):
            assert req.get_method() == "POST"
            captured_headers.append({k.lower(): v for k, v in req.header_items()})
            assert req.data is not None
            captured_requests.append(json.loads(req.data.decode("utf-8")))

            fenced_json = (
                "```json\n"
                '{"is_highlight": true, "score": 14.2, "category": "clutch", '
                '"trim_start": -3.0, "trim_end": 0.5, '
                '"summary": "Insane clutch reaction in Arabic squad comms."}\n'
                "```"
            )
            resp_payload = {
                "id": "chatcmpl-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": fenced_json},
                    }
                ],
            }
            return _InProcessHttpResponse(200, json.dumps(resp_payload).encode("utf-8"))
        return _InProcessHttpResponse(404, b"")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    class FakeProcess:
        def __init__(self) -> None:
            self.terminated = False
            self.killed = False
            self._running = True

        def poll(self) -> int | None:
            return None if self._running else 0

        def terminate(self) -> None:
            self.terminated = True
            self._running = False

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            self.killed = True
            self._running = False

    fake_proc = FakeProcess()
    engine = VlmEngine()

    def fake_start_server(
        model_key: str,
        models_dir: Path | str | None = None,
    ) -> int:
        port = 43210
        assert engine._wait_for_health(port, fake_proc, timeout_sec=2.0) is True
        engine._process = fake_proc
        engine._port = port
        engine.active_model_key = model_key
        return port

    engine._start_server = fake_start_server  # type: ignore[method-assign]

    candidate = HighlightCandidate(
        start=1.0,
        end=5.0,
        score=7.2,
        peak_time=3.0,
        reasons=["Audio spike +3.2σ", "Arabic keyword"],
        matched_keywords=["كفو", "clip that"],
    )
    transcript = [
        TranscriptSegment(
            start=2.0,
            end=4.2,
            text="كفو يا ولد clip that right now!",
            language="ar",
        )
    ]
    visual_events = [
        VisualEvent(time=2.8, kind="kill_feed", score=0.95, label="Headshot")
    ]

    result = engine.judge_candidate(
        file_path=clip_path,
        duration=6.0,
        candidate=candidate,
        transcript=transcript,
        visual_events=visual_events,
        montage_mode="funny_voice",
        model_key="qwen2.5-vl-3b",
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
    )

    assert health_checks == ["http://127.0.0.1:43210/health"]
    assert result["is_highlight"] is True
    # Clamped from 14.2 -> 10.0
    assert result["score"] == 10.0
    assert result["category"] == "clutch"
    # trim_start=-3.0 clamped to 0.0, trim_end=0.5 expanded to >= 4.0s
    assert result["trim_start"] == 0.0
    assert result["trim_end"] == 4.0
    assert "clutch" in result["summary"].lower()

    assert len(captured_requests) == 1
    assert captured_headers[0].get("content-type") == "application/json"
    req_body = captured_requests[0]
    assert req_body["model"] == "qwen2.5-vl-3b"
    user_content = req_body["messages"][1]["content"]
    text_part = next(p["text"] for p in user_content if p["type"] == "text")
    image_part = next(p for p in user_content if p["type"] == "image_url")

    assert "كفو يا ولد" in text_part
    assert "clip that right now!" in text_part
    assert "kill_feed" in text_part
    assert "Headshot" in text_part
    assert "funny_voice" in text_part
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")

    engine.unload()
    assert fake_proc.terminated is True
    assert engine._process is None
    assert engine._port is None
    assert engine.active_model_key is None


def test_vlm_engine_gpu_failure_falls_back_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llama_dir = tmp_path / "bin" / "llama"
    llama_dir.mkdir(parents=True)
    (llama_dir / "llama-server.exe").write_bytes(b"exe")
    monkeypatch.setattr(app_config, "LLAMA_DIR", llama_dir)

    models_dir = tmp_path / "models"
    m_dir = models_dir / "qwen2.5-vl-3b"
    m_dir.mkdir(parents=True)
    (m_dir / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf").write_bytes(b"main")
    (m_dir / "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf").write_bytes(b"mmproj")

    health_urls: list[str] = []

    def fake_urlopen(
        req: urllib.request.Request, timeout: float = 0.0
    ) -> _InProcessHttpResponse:
        health_urls.append(req.full_url)
        return _InProcessHttpResponse(200, b'{"status":"ok"}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    spawned_cmds: list[list[str]] = []

    class FakeProc:
        def __init__(self, alive: bool) -> None:
            self.alive = alive
            self.terminated = False

        def poll(self) -> int | None:
            return None if self.alive else 1

        def terminate(self) -> None:
            self.terminated = True
            self.alive = False

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            self.alive = False

    engine = VlmEngine()
    engine._startup_timeout_sec = 2.0

    port_iter = iter([44101, 44102])
    monkeypatch.setattr(vlm_engine, "_find_free_port", lambda: next(port_iter))

    procs: list[FakeProc] = []

    def fake_spawn(cmd: list[str]) -> Any:
        spawned_cmds.append(cmd)
        is_gpu = "-ngl" in cmd and cmd[cmd.index("-ngl") + 1] == "99"
        proc = FakeProc(alive=not is_gpu)
        procs.append(proc)
        return proc

    engine._spawn_server = fake_spawn  # type: ignore[method-assign]

    port = engine._start_server("qwen2.5-vl-3b", models_dir=models_dir)
    assert port == 44102
    assert len(spawned_cmds) == 2
    assert spawned_cmds[0][spawned_cmds[0].index("-ngl") + 1] == "99"
    assert spawned_cmds[1][spawned_cmds[1].index("-ngl") + 1] == "0"
    assert engine._active_ngl == 0
    assert health_urls == ["http://127.0.0.1:44102/health"]

    engine.unload()
    assert procs[-1].terminated is True
    assert engine._process is None
    assert engine._port is None
    assert engine.active_model_key is None
