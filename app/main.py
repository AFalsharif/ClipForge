"""ClipForge desktop application entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# CRITICAL: Register bundled NVIDIA cuBLAS/cuDNN DLL directories BEFORE importing
# ctranslate2, faster_whisper, or any module that may touch them.
from app.config import APP_ROOT, register_cuda_dll_paths

register_cuda_dll_paths()


def _run_self_test(output_path: str) -> int:
    """Run portable runtime self-checks and write a UTF-8 JSON report."""
    errors: list[str] = []
    result: dict[str, Any] = {
        "ok": False,
        "frozen": bool(getattr(sys, "frozen", False)),
        "app_root": str(APP_ROOT),
        "ffmpeg_path": None,
        "ffprobe_path": None,
        "cuda_dll_dirs": [],
        "cuda_device_count": 0,
        "vad_loaded": False,
        "rapidocr_ok": False,
        "llama_server_path": None,
        "encoders": [],
        "window_ok": False,
        "errors": errors,
    }

    try:
        result["cuda_dll_dirs"] = [str(p) for p in register_cuda_dll_paths()]
    except Exception as exc:  # pragma: no cover - defensive
        errors.append(f"register_cuda_dll_paths failed: {exc!r}")

    try:
        from app.media.ffmpeg_utils import (
            detect_available_encoders,
            get_ffmpeg_path,
            get_ffprobe_path,
        )

        result["ffmpeg_path"] = str(get_ffmpeg_path())
        result["ffprobe_path"] = str(get_ffprobe_path())
        result["encoders"] = list(detect_available_encoders())
        if not result["encoders"]:
            errors.append("detect_available_encoders returned an empty list")
    except Exception as exc:
        errors.append(f"ffmpeg/encoder check failed: {exc!r}")

    try:
        import ctranslate2

        result["cuda_device_count"] = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        errors.append(f"ctranslate2 cuda check failed: {exc!r}")

    try:
        from faster_whisper.vad import get_vad_model

        vad_model = get_vad_model()
        result["vad_loaded"] = vad_model is not None
        if not result["vad_loaded"]:
            errors.append("get_vad_model() returned None")
    except Exception as exc:
        errors.append(f"faster_whisper VAD check failed: {exc!r}")

    try:
        from rapidocr import RapidOCR

        ocr = RapidOCR()
        result["rapidocr_ok"] = ocr is not None
        if not result["rapidocr_ok"]:
            errors.append("RapidOCR() returned None")
    except Exception as exc:
        errors.append(f"rapidocr check failed: {exc!r}")

    try:
        from app.ml.vlm_engine import get_llama_server_path

        llama_path = get_llama_server_path()
        result["llama_server_path"] = str(llama_path) if llama_path is not None else None
        if getattr(sys, "frozen", False) and not result["llama_server_path"]:
            errors.append("llama-server.exe not found in frozen bundle")
    except Exception as exc:
        if getattr(sys, "frozen", False):
            errors.append(f"llama_server check failed: {exc!r}")

    try:
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication

        from app.ui.main_window import MainWindow
        from app.ui.styles import apply_theme

        app = QApplication.instance()
        owns_app = app is None
        if app is None:
            app = QApplication([sys.argv[0]])
        app.setApplicationName("ClipForge")
        apply_theme(app)

        window = MainWindow(detect_encoders=False)
        window.show()

        if owns_app:
            def _finish_self_test() -> None:
                window.close()
                app.quit()

            QTimer.singleShot(250, _finish_self_test)
            rc = int(app.exec())
            if rc != 0:
                errors.append(f"QApplication.exec() exited with code {rc}")
        else:
            app.processEvents()
            window.close()

        result["window_ok"] = True
    except Exception as exc:
        errors.append(f"MainWindow check failed: {exc!r}")

    result["ok"] = (
        not errors
        and bool(result["ffmpeg_path"])
        and bool(result["ffprobe_path"])
        and bool(result["vad_loaded"])
        and bool(result["rapidocr_ok"])
        and bool(result["encoders"])
        and bool(result["window_ok"])
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if result["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clipforge", description="ClipForge gaming montage editor")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Build the main window, process events briefly, print SMOKE OK, and exit 0.",
    )
    parser.add_argument(
        "--self-test",
        metavar="JSON_PATH",
        default=None,
        help="Run portable runtime self-checks, write JSON report to JSON_PATH, and exit.",
    )
    args = parser.parse_args(argv)

    if args.self_test is not None:
        return _run_self_test(args.self_test)

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from app.ui.main_window import MainWindow
    from app.ui.styles import apply_theme

    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication([sys.argv[0]])
    app.setApplicationName("ClipForge")
    apply_theme(app)

    window = MainWindow(detect_encoders=not args.smoke_test)
    window.show()

    if args.smoke_test:
        def _finish_smoke() -> None:
            window.close()
            print("SMOKE OK", flush=True)
            app.quit()

        QTimer.singleShot(1000, _finish_smoke)
        rc = app.exec() if owns_app else 0
        return int(rc)

    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
