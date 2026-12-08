"""Portable GGUF Vision-Language engine (llama-server + filmstrip builder)."""

from __future__ import annotations

import atexit
import base64
import gc
import json
import logging
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont, ImageOps

import app.config as app_config
from app.media.ffmpeg_utils import get_ffmpeg_path
from app.models.clip_item import HighlightCandidate, TranscriptSegment, VisualEvent

logger = logging.getLogger(__name__)

_FILMSTRIP_COLS: int = 4
_FILMSTRIP_ROWS: int = 2
_FILMSTRIP_CELL_W: int = 320
_FILMSTRIP_CELL_H: int = 360
_FILMSTRIP_WIDTH: int = _FILMSTRIP_COLS * _FILMSTRIP_CELL_W
_FILMSTRIP_HEIGHT: int = _FILMSTRIP_ROWS * _FILMSTRIP_CELL_H
_FILMSTRIP_FRAMES: int = _FILMSTRIP_COLS * _FILMSTRIP_ROWS

_SUPPORTED_MONTAGE_MODES: frozenset[str] = frozenset(
    {"balanced", "funny_voice", "gameplay_skill"}
)

_MONTAGE_MODE_INSTRUCTIONS: dict[str, str] = {
    "balanced": (
        "Balanced mode: value both skilled gameplay plays (kills, clutches, multi-kills, "
        "close escapes) AND funny or hype squad voice reactions equally."
    ),
    "funny_voice": (
        "Funny Voice / Squad Moments mode: prioritize comedic timing, laughter, screaming, "
        "chaotic squad banter (Arabic or English), and hilarious fails over mechanical skill."
    ),
    "gameplay_skill": (
        "Pure Gameplay Skill mode: prioritize crisp mechanical skill, headshots, clutches, "
        "multi-kills, and high-stakes action; score pure lobby/menu chatter low."
    ),
}


@dataclass(frozen=True)
class VisionModelSpec:
    """Metadata for a portable GGUF Vision-Language model."""

    key: str
    repo_id: str
    display_name: str
    approx_size_mb: int
    model_filename: str
    mmproj_filename: str
    min_vram_gb: int
    description: str


VISION_MODEL_REGISTRY: dict[str, VisionModelSpec] = {
    "qwen2.5-vl-3b": VisionModelSpec(
        key="qwen2.5-vl-3b",
        repo_id="ggml-org/Qwen2.5-VL-3B-Instruct-GGUF",
        display_name="Qwen2.5-VL-3B (Fast — ~2.2 GB, 6GB+ VRAM)",
        approx_size_mb=2200,
        model_filename="Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        mmproj_filename="mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf",
        min_vram_gb=6,
        description=(
            "Fast local vision-language judge (~2.2 GB) suitable for 6GB+ VRAM GPUs."
        ),
    ),
    "qwen2.5-vl-7b": VisionModelSpec(
        key="qwen2.5-vl-7b",
        repo_id="ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
        display_name="Qwen2.5-VL-7B (Best Visual Accuracy — ~5.2 GB, 12GB+ VRAM)",
        approx_size_mb=5200,
        model_filename="Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        mmproj_filename="mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf",
        min_vram_gb=12,
        description=(
            "High-accuracy local vision-language judge (~5.2 GB) for 12GB+ VRAM GPUs."
        ),
    ),
}


def _get_vision_model_spec(model_key: str) -> VisionModelSpec:
    spec = VISION_MODEL_REGISTRY.get(model_key)
    if spec is None:
        valid = ", ".join(sorted(VISION_MODEL_REGISTRY.keys()))
        raise ValueError(
            f"Unsupported vision model '{model_key}'. Choose one of: {valid}."
        )
    return spec


def _resolve_models_dir(models_dir: Path | str | None) -> Path:
    if models_dir is not None:
        return Path(models_dir)
    return app_config.MODELS_DIR


def get_llama_server_path() -> Path:
    """Resolve bundled llama-server.exe strictly from ``LLAMA_DIR``."""
    llama_dir = app_config.LLAMA_DIR
    candidate = llama_dir / "llama-server.exe"
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Bundled llama-server binary not found at '{candidate}'. "
            f"Place llama-server.exe in '{llama_dir}' (e.g., run build/fetch_llama.ps1)."
        )
    return candidate


def _iter_gguf_files(target_dir: Path) -> list[Path]:
    """Return non-empty ``.gguf`` files inside ``target_dir``, ignoring ``.hf_cache``."""
    if not target_dir.is_dir():
        return []
    found: list[Path] = []
    for path in sorted(target_dir.rglob("*.gguf")):
        try:
            rel_parts = path.relative_to(target_dir).parts
        except ValueError:
            rel_parts = path.parts
        if ".hf_cache" in rel_parts:
            continue
        try:
            if path.is_file() and path.stat().st_size > 0:
                found.append(path)
        except OSError:
            continue
    return found


def _resolve_vision_model_files(
    model_key: str,
    models_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    """Locate the main model ``.gguf`` and ``mmproj*.gguf`` files for ``model_key``."""
    spec = _get_vision_model_spec(model_key)
    target_dir = _resolve_models_dir(models_dir) / model_key
    ggufs = _iter_gguf_files(target_dir)

    main_files = [
        p for p in ggufs if not p.name.lower().startswith("mmproj")
    ]
    mmproj_files = [
        p for p in ggufs if p.name.lower().startswith("mmproj")
    ]

    exact_main = target_dir / spec.model_filename
    if exact_main.is_file() and exact_main.stat().st_size > 0:
        chosen_main = exact_main
    elif main_files:
        q4_matches = [p for p in main_files if "q4_k_m" in p.name.lower()]
        chosen_main = q4_matches[0] if q4_matches else main_files[0]
    else:
        raise FileNotFoundError(
            f"Main GGUF file for vision model '{model_key}' not found in '{target_dir}'."
        )

    exact_mmproj = target_dir / spec.mmproj_filename
    if exact_mmproj.is_file() and exact_mmproj.stat().st_size > 0:
        chosen_mmproj = exact_mmproj
    elif mmproj_files:
        f16_matches = [p for p in mmproj_files if "f16" in p.name.lower()]
        q8_matches = [p for p in mmproj_files if "q8_0" in p.name.lower()]
        if f16_matches:
            chosen_mmproj = f16_matches[0]
        elif q8_matches:
            chosen_mmproj = q8_matches[0]
        else:
            chosen_mmproj = mmproj_files[0]
    else:
        raise FileNotFoundError(
            f"mmproj GGUF file for vision model '{model_key}' not found in '{target_dir}'."
        )

    return chosen_main, chosen_mmproj


def is_vision_model_downloaded(
    model_key: str,
    models_dir: Path | str | None = None,
) -> bool:
    """Return True if ``models_dir / model_key`` has both a main ``.gguf`` and ``mmproj*.gguf``."""
    if model_key not in VISION_MODEL_REGISTRY:
        return False
    target_dir = _resolve_models_dir(models_dir) / model_key
    if not target_dir.is_dir():
        return False
    try:
        _resolve_vision_model_files(model_key, models_dir=models_dir)
        return True
    except FileNotFoundError:
        return False


def _select_repo_gguf_files(
    repo_files: Sequence[str],
    spec: VisionModelSpec,
) -> tuple[str, str]:
    """Select the exact ``Q4_K_M`` main GGUF and ``mmproj`` (f16 else Q8_0) filenames."""
    ggufs = [
        f
        for f in repo_files
        if isinstance(f, str) and f.lower().endswith(".gguf")
    ]

    main_cands = [f for f in ggufs if "mmproj" not in Path(f).name.lower()]
    q4_cands = [f for f in main_cands if "q4_k_m" in Path(f).name.lower()]

    chosen_main: str | None = None
    for candidate_pool in (q4_cands, main_cands):
        if not candidate_pool:
            continue
        exact_ci = [
            f
            for f in candidate_pool
            if Path(f).name.lower() == spec.model_filename.lower()
        ]
        if exact_ci:
            chosen_main = sorted(exact_ci, key=len)[0]
            break
        chosen_main = sorted(candidate_pool, key=lambda s: (len(Path(s).parts), s))[0]
        break
    if chosen_main is None:
        chosen_main = spec.model_filename

    mmproj_cands = [f for f in ggufs if "mmproj" in Path(f).name.lower()]
    chosen_mmproj: str | None = None
    if mmproj_cands:
        exact_mm_ci = [
            f
            for f in mmproj_cands
            if Path(f).name.lower() == spec.mmproj_filename.lower()
        ]
        f16_cands = [f for f in mmproj_cands if "f16" in Path(f).name.lower()]
        q8_cands = [f for f in mmproj_cands if "q8_0" in Path(f).name.lower()]
        if exact_mm_ci:
            chosen_mmproj = sorted(exact_mm_ci, key=len)[0]
        elif f16_cands:
            chosen_mmproj = sorted(f16_cands, key=lambda s: (len(Path(s).parts), s))[0]
        elif q8_cands:
            chosen_mmproj = sorted(q8_cands, key=lambda s: (len(Path(s).parts), s))[0]
        else:
            chosen_mmproj = sorted(mmproj_cands, key=lambda s: (len(Path(s).parts), s))[0]
    if chosen_mmproj is None:
        chosen_mmproj = spec.mmproj_filename

    return chosen_main, chosen_mmproj


def _build_download_tqdm_class(
    spec: VisionModelSpec,
    progress_callback: Callable[[float, str], None] | None,
) -> type:
    """Build a silent huggingface_hub tqdm subclass that forwards monotonic progress."""
    from huggingface_hub.utils import tqdm as hf_tqdm

    lock = threading.Lock()
    state: dict[str, Any] = {
        "max_progress": 0.0,
        "has_byte_bar": False,
    }

    class _PortableVisionProgressTqdm(hf_tqdm):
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

    return _PortableVisionProgressTqdm


def download_vision_model(
    model_key: str,
    models_dir: Path | str | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> Path:
    """Download ONLY the selected Q4_K_M GGUF and mmproj GGUF into ``models_dir / model_key``."""
    import huggingface_hub

    spec = _get_vision_model_spec(model_key)
    target_dir = _resolve_models_dir(models_dir) / model_key
    target_dir.mkdir(parents=True, exist_ok=True)
    portable_cache_dir = target_dir / ".hf_cache"

    if progress_callback is not None:
        progress_callback(0.0, f"Resolving files for {spec.display_name}...")

    try:
        repo_files = huggingface_hub.HfApi().list_repo_files(spec.repo_id)
        main_file, mmproj_file = _select_repo_gguf_files(repo_files, spec)
    except Exception as exc:
        logger.warning(
            "Failed to list repo files for '%s' (%s); falling back to default filenames.",
            spec.repo_id,
            exc,
        )
        main_file, mmproj_file = spec.model_filename, spec.mmproj_filename

    if progress_callback is not None:
        progress_callback(0.0, f"Starting download for {spec.display_name}...")

    tqdm_cls = _build_download_tqdm_class(spec, progress_callback)
    huggingface_hub.snapshot_download(
        repo_id=spec.repo_id,
        local_dir=str(target_dir),
        cache_dir=str(portable_cache_dir),
        allow_patterns=[main_file, mmproj_file],
        tqdm_class=tqdm_cls,
    )

    if progress_callback is not None:
        progress_callback(1.0, f"Vision model '{model_key}' ready")

    return target_dir


def _subprocess_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kwargs


def _load_badge_font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_candidate_filmstrip(
    file_path: str | Path,
    anchor_time: float,
    duration: float,
    out_jpg: str | Path,
    pre_sec: float = 12.0,
    post_sec: float = 6.0,
) -> tuple[Path, float, float]:
    """Extract 8 frames around ``anchor_time`` and compose a 2x4 ``1280x720`` JPEG filmstrip."""
    src = Path(file_path)
    if not src.is_file():
        raise FileNotFoundError(f"Media file not found: '{src}'")

    dur = max(0.0, float(duration))
    anchor = max(0.0, float(anchor_time))
    pre = max(0.0, float(pre_sec))
    post = max(0.0, float(post_sec))

    if dur > 0.0:
        anchor = min(anchor, dur)
        span_start = max(0.0, anchor - pre)
        span_end = min(dur, anchor + post)
        if span_end <= span_start:
            span_end = dur
            span_start = max(0.0, min(span_start, max(0.0, dur - 0.5)))
            if span_end <= span_start:
                span_start = 0.0
                span_end = dur
    else:
        span_start = max(0.0, anchor - pre)
        span_end = max(span_start + 1.0, anchor + post)

    span_len = max(1e-3, span_end - span_start)
    timestamps = [
        span_start + span_len * (idx + 0.5) / _FILMSTRIP_FRAMES
        for idx in range(_FILMSTRIP_FRAMES)
    ]

    ffmpeg = get_ffmpeg_path()
    out_path = Path(out_jpg)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    canvas = Image.new("RGB", (_FILMSTRIP_WIDTH, _FILMSTRIP_HEIGHT), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font = _load_badge_font(size=14)

    with tempfile.TemporaryDirectory(prefix="clipforge_filmstrip_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        last_valid_img: Image.Image | None = None

        for idx, ts in enumerate(timestamps):
            seek_ts = max(0.0, min(ts, max(0.0, dur - 0.04))) if dur > 0.0 else max(0.0, ts)
            frame_path = tmp_root / f"frame_{idx}.jpg"
            attempts = [seek_ts] if seek_ts == 0.0 else [seek_ts, max(0.0, seek_ts - 0.5), 0.0]

            extracted = False
            for candidate_ts in attempts:
                cmd = [
                    str(ffmpeg),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    f"{candidate_ts:.3f}",
                    "-i",
                    str(src),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(frame_path),
                ]
                proc = subprocess.run(cmd, check=False, timeout=20, **_subprocess_kwargs())
                if (
                    proc.returncode == 0
                    and frame_path.is_file()
                    and frame_path.stat().st_size > 0
                ):
                    extracted = True
                    break

            frame_img: Image.Image | None = None
            if extracted:
                with Image.open(frame_path) as loaded:
                    frame_img = loaded.convert("RGB")
                last_valid_img = frame_img.copy()
            elif last_valid_img is not None:
                frame_img = last_valid_img.copy()

            if frame_img is None:
                raise RuntimeError(
                    f"Failed to extract filmstrip frame at t={ts:.2f}s from '{src}'."
                )

            col = idx % _FILMSTRIP_COLS
            row = idx // _FILMSTRIP_COLS
            cell_x = col * _FILMSTRIP_CELL_W
            cell_y = row * _FILMSTRIP_CELL_H

            fitted = ImageOps.contain(
                frame_img,
                (_FILMSTRIP_CELL_W, _FILMSTRIP_CELL_H),
                Image.Resampling.BILINEAR,
            )
            paste_x = cell_x + (_FILMSTRIP_CELL_W - fitted.width) // 2
            paste_y = cell_y + (_FILMSTRIP_CELL_H - fitted.height) // 2
            canvas.paste(fitted, (paste_x, paste_y))

            badge_text = f"[t={ts:.1f}s]"
            tx, ty = cell_x + 6, cell_y + 6
            bbox = draw.textbbox((tx, ty), badge_text, font=font)
            pad = 3
            draw.rectangle(
                (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
                fill=(0, 0, 0),
            )
            draw.text((tx, ty), badge_text, fill=(255, 225, 0), font=font)

        if last_valid_img is not None:
            last_valid_img.close()

    canvas.save(out_path, format="JPEG", quality=88)
    canvas.close()
    return out_path, span_start, span_end


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _terminate_process(proc: Any) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
    except OSError:
        pass


def _parse_vlm_json(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from VLM output, stripping markdown code fences if present."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty VLM response content.")

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Could not parse JSON object from VLM output: {raw_text[:200]!r}")


def _clamp_judge_result(
    parsed: dict[str, Any],
    duration: float,
    candidate: HighlightCandidate,
) -> dict[str, Any]:
    dur = max(0.0, float(duration))

    raw_score = parsed.get("score", candidate.score)
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        score = float(candidate.score)
    score = max(0.0, min(10.0, score))

    def _coerce_float(val: Any, fallback: float) -> float:
        try:
            num = float(val)
            return num if num == num else fallback
        except (TypeError, ValueError):
            return fallback

    trim_start = _coerce_float(parsed.get("trim_start"), float(candidate.start))
    trim_end = _coerce_float(parsed.get("trim_end"), float(candidate.end))

    if dur > 0.0:
        trim_start = max(0.0, min(trim_start, dur))
        trim_end = max(0.0, min(trim_end, dur))
    else:
        trim_start = max(0.0, trim_start)
        trim_end = max(trim_start, trim_end)

    if trim_end < trim_start:
        trim_start, trim_end = trim_end, trim_start

    if dur >= 4.0 and (trim_end - trim_start) < 4.0:
        deficit = 4.0 - (trim_end - trim_start)
        trim_start = max(0.0, trim_start - deficit * 0.5)
        trim_end = min(dur, trim_end + deficit * 0.5)
        if (trim_end - trim_start) < 4.0:
            if trim_start <= 0.0:
                trim_end = min(dur, 4.0)
            else:
                trim_start = max(0.0, trim_end - 4.0)
    elif 0.0 < dur < 4.0 and trim_end <= trim_start:
        trim_start = 0.0
        trim_end = dur

    raw_is_highlight = parsed.get("is_highlight")
    if isinstance(raw_is_highlight, bool):
        is_highlight = raw_is_highlight
    elif isinstance(raw_is_highlight, str):
        is_highlight = raw_is_highlight.strip().lower() in {"true", "1", "yes"}
    else:
        is_highlight = score >= 4.5

    category = str(parsed.get("category") or candidate.category or "highlight").strip()
    if not category:
        category = "highlight"
    summary = str(parsed.get("summary") or "").strip()

    return {
        "is_highlight": is_highlight,
        "score": round(score, 2),
        "category": category,
        "trim_start": round(trim_start, 3),
        "trim_end": round(trim_end, 3),
        "summary": summary,
    }


class VlmEngine:
    """Manages a single lazy ``llama-server.exe`` child process for multimodal judging."""

    def __init__(self) -> None:
        self._process: Any = None
        self._port: int | None = None
        self.active_model_key: str | None = None
        self._active_models_dir: Path | None = None
        self._active_ngl: int | None = None
        self._atexit_registered: bool = False
        self._startup_timeout_sec: float = 90.0
        self._request_timeout_sec: float = 120.0

    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.unload)
            self._atexit_registered = True

    def _wait_for_health(self, port: int, proc: Any, timeout_sec: float) -> bool:
        deadline = time.monotonic() + max(1.0, float(timeout_sec))
        url = f"http://127.0.0.1:{port}/health"
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return False
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    if 200 <= resp.status < 300:
                        return True
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(0.25)
        return False

    def _spawn_server(self, cmd: list[str]) -> subprocess.Popen[Any]:
        kwargs: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        return subprocess.Popen(cmd, **kwargs)

    def _start_server(
        self,
        model_key: str,
        models_dir: Path | str | None = None,
    ) -> int:
        _get_vision_model_spec(model_key)
        server_path = get_llama_server_path()
        main_gguf, mmproj_gguf = _resolve_vision_model_files(
            model_key, models_dir=models_dir
        )
        resolved_dir = _resolve_models_dir(models_dir).resolve()
        self._register_atexit()

        for ngl in (99, 0):
            port = _find_free_port()
            cmd = [
                str(server_path),
                "-m",
                str(main_gguf),
                "--mmproj",
                str(mmproj_gguf),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-ngl",
                str(ngl),
                "-c",
                "4096",
            ]
            proc = self._spawn_server(cmd)
            if self._wait_for_health(port, proc, timeout_sec=self._startup_timeout_sec):
                self._process = proc
                self._port = port
                self.active_model_key = model_key
                self._active_models_dir = resolved_dir
                self._active_ngl = ngl
                return port

            _terminate_process(proc)
            if ngl == 99:
                logger.warning(
                    "llama-server GPU startup (-ngl 99) failed for '%s'; retrying CPU fallback (-ngl 0).",
                    model_key,
                )

        raise RuntimeError(
            f"Failed to start llama-server for vision model '{model_key}' "
            "(both -ngl 99 and -ngl 0 attempts failed)."
        )

    def _ensure_server(
        self,
        model_key: str,
        models_dir: Path | str | None = None,
    ) -> int:
        _get_vision_model_spec(model_key)
        resolved_dir = _resolve_models_dir(models_dir).resolve()
        if (
            self._process is not None
            and self._process.poll() is None
            and self._port is not None
            and self.active_model_key == model_key
            and (self._active_models_dir is None or self._active_models_dir == resolved_dir)
        ):
            return int(self._port)

        if self._process is not None:
            self.unload()

        port = self._start_server(model_key, models_dir=models_dir)
        if port is None:
            port = self._port
        if port is None:
            raise RuntimeError("VlmEngine failed to initialize server port.")
        if self.active_model_key is None:
            self.active_model_key = model_key
        if self._active_models_dir is None:
            self._active_models_dir = resolved_dir
        return int(port)

    def _build_prompts(
        self,
        duration: float,
        candidate: HighlightCandidate,
        transcript: Sequence[TranscriptSegment],
        visual_events: Sequence[VisualEvent],
        span_start: float,
        span_end: float,
        montage_mode: str,
    ) -> tuple[str, str]:
        mode = (montage_mode or "balanced").strip().lower()
        if mode not in _SUPPORTED_MONTAGE_MODES:
            mode = "balanced"
        mode_guidance = _MONTAGE_MODE_INSTRUCTIONS[mode]

        nearby_transcript = [
            seg
            for seg in transcript
            if seg.end >= (span_start - 2.0) and seg.start <= (span_end + 2.0)
        ]
        transcript_lines = [
            f"[{seg.start:.1f}s-{seg.end:.1f}s] {seg.text.strip()}"
            for seg in nearby_transcript
            if (seg.text or "").strip()
        ]
        transcript_block = "\n".join(transcript_lines) if transcript_lines else "(none)"

        nearby_visual = [
            ev
            for ev in visual_events
            if (span_start - 2.0) <= ev.time <= (span_end + 2.0)
        ]
        visual_lines = [
            f"[{ev.time:.1f}s] {ev.kind} (score={ev.score:.2f})"
            + (f": {ev.label}" if ev.label else "")
            for ev in nearby_visual
        ]
        visual_block = "\n".join(visual_lines) if visual_lines else "(none)"

        reasons_str = ", ".join(candidate.reasons) if candidate.reasons else "none"
        keywords_str = (
            ", ".join(candidate.matched_keywords)
            if candidate.matched_keywords
            else "none"
        )

        system_prompt = (
            "You are ClipForge's multimodal gaming montage editor. "
            "Inspect the 2x4 chronological filmstrip (8 frames left-to-right, top-to-bottom, "
            "with yellow [t=...s] timestamps) together with the speech transcript and HUD/OCR events. "
            f"{mode_guidance} "
            "Respond ONLY with a single JSON object containing exact keys: "
            '{"is_highlight": bool, "score": float (0.0-10.0), "category": str, '
            '"trim_start": float, "trim_end": float, "summary": str}.'
        )

        user_prompt = (
            f"Clip duration: {duration:.2f}s\n"
            f"Filmstrip span: {span_start:.2f}s to {span_end:.2f}s\n"
            f"Candidate window: {candidate.start:.2f}s to {candidate.end:.2f}s "
            f"(preliminary score={candidate.score:.2f}, peak={candidate.peak_time})\n"
            f"Montage mode: {mode}\n"
            f"Candidate reasons: {reasons_str}\n"
            f"Matched keywords: {keywords_str}\n\n"
            f"Transcript (Arabic/English):\n{transcript_block}\n\n"
            f"Visual HUD/OCR events:\n{visual_block}\n\n"
            "Return strict JSON with refined trim_start and trim_end (in seconds within [0, duration]), "
            "score (0.0 to 10.0), is_highlight, category (e.g. gameplay_play, funny_reaction, clutch, filler), "
            "and a concise 1-sentence summary."
        )
        return system_prompt, user_prompt

    def judge_candidate(
        self,
        file_path: str | Path,
        duration: float,
        candidate: HighlightCandidate,
        transcript: Sequence[TranscriptSegment],
        visual_events: Sequence[VisualEvent],
        montage_mode: str = "balanced",
        model_key: str = "qwen2.5-vl-3b",
        models_dir: Path | str | None = None,
        cache_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Judge a candidate highlight window using a 2x4 filmstrip and multimodal prompt."""
        anchor_time = (
            float(candidate.peak_time)
            if candidate.peak_time is not None
            else (float(candidate.start) + float(candidate.end)) * 0.5
        )

        base_cache = Path(cache_dir) if cache_dir is not None else app_config.CACHE_DIR
        filmstrip_dir = base_cache / "vlm_filmstrips"
        filmstrip_path = filmstrip_dir / f"filmstrip_{uuid4().hex[:12]}.jpg"

        try:
            jpg_path, span_start, span_end = build_candidate_filmstrip(
                file_path=file_path,
                anchor_time=anchor_time,
                duration=duration,
                out_jpg=filmstrip_path,
            )
            b64_jpeg = base64.b64encode(jpg_path.read_bytes()).decode("ascii")
        finally:
            try:
                if filmstrip_path.is_file():
                    filmstrip_path.unlink()
            except OSError:
                pass

        system_prompt, user_prompt = self._build_prompts(
            duration=duration,
            candidate=candidate,
            transcript=transcript,
            visual_events=visual_events,
            span_start=span_start,
            span_end=span_end,
            montage_mode=montage_mode,
        )

        port = self._ensure_server(model_key=model_key, models_dir=models_dir)
        payload = {
            "model": model_key,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64_jpeg}",
                            },
                        },
                    ],
                },
            ],
            "temperature": 0.1,
            "max_tokens": 350,
        }

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._request_timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        choices = body.get("choices") or []
        if not choices:
            raise ValueError(f"VLM response missing choices: {body!r}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content_text = "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        else:
            content_text = str(content or "")

        parsed = _parse_vlm_json(content_text)
        return _clamp_judge_result(parsed, duration=duration, candidate=candidate)

    def unload(self) -> None:
        """Terminate the running llama-server subprocess and release process state."""
        proc = self._process
        self._process = None
        self._port = None
        self.active_model_key = None
        self._active_models_dir = None
        self._active_ngl = None
        _terminate_process(proc)
        gc.collect()


__all__ = [
    "VISION_MODEL_REGISTRY",
    "VisionModelSpec",
    "VlmEngine",
    "build_candidate_filmstrip",
    "download_vision_model",
    "get_llama_server_path",
    "is_vision_model_downloaded",
]
