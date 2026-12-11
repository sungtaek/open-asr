from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.asr_engine import BaseASREngine, create_engine
from app.audio import decode_audio_file_bytes
from app.config import (
    SUPPORTED_LANGUAGES,
    SUPPORTED_TRANSCRIPT_MODES,
    Settings,
    get_settings,
    normalize_language,
    normalize_transcript_mode,
)
from app.streaming import StreamingConfig, StreamingCoordinator, StreamingSession

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


def create_app(
    settings: Settings | None = None,
    engine: BaseASREngine | None = None,
) -> FastAPI:
    """Create the FastAPI GPU streaming ASR application."""
    cfg = settings or get_settings()
    asr_engine = engine or create_engine(cfg)
    gpu_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        app.state.engine = asr_engine
        app.state.gpu_lock = gpu_lock

        if not asr_engine.is_loaded:
            await asyncio.to_thread(asr_engine.load)
        try:
            yield
        finally:
            await asyncio.to_thread(asr_engine.unload)

    app = FastAPI(
        title="Cohere Transcribe 2 GPU Streaming ASR",
        description=(
            "FastAPI real-time streaming ASR service powered by Cohere Transcribe 2 on GPU. "
            "Accumulates 0.5s audio chunks and re-transcribes the concatenated active window."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Web UI not found")
        return FileResponse(index_path)

    @app.get("/samples")
    async def list_samples() -> JSONResponse:
        """List built-in sample audio files available for browser streaming tests."""
        items: list[dict[str, Any]] = []
        if SAMPLES_DIR.exists():
            import soundfile as sf

            for path in sorted(SAMPLES_DIR.iterdir()):
                if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
                    continue
                duration_sec = None
                try:
                    info = sf.info(str(path))
                    duration_sec = round(info.duration, 2)
                except Exception:
                    pass
                items.append(
                    {
                        "name": path.name,
                        "url": f"/samples/{path.name}",
                        "duration_seconds": duration_sec,
                    }
                )
        return JSONResponse({"samples": items})

    @app.get("/samples/{filename}")
    async def get_sample(filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        target = (SAMPLES_DIR / filename).resolve()
        if not target.is_file() or target.parent != SAMPLES_DIR.resolve():
            raise HTTPException(status_code=404, detail="Sample file not found")
        return FileResponse(target)

    @app.get("/health")
    async def health() -> JSONResponse:
        info = asr_engine.device_info()
        return JSONResponse(
            {
                "status": "ok" if asr_engine.is_loaded else "loading",
                "gpu": info,
                "defaults": {
                    "language": cfg.default_language or "auto",
                    "transcript_mode": cfg.default_transcript_mode,
                    "sample_rate": cfg.sample_rate,
                    "step_seconds": cfg.step_seconds,
                    "min_audio_seconds": cfg.min_audio_seconds,
                    "max_window_seconds": cfg.max_window_seconds,
                    "silence_rms_threshold": cfg.silence_rms_threshold,
                    "silence_commit_seconds": cfg.silence_commit_seconds,
                    "word_timestamps": cfg.word_timestamps,
                },
                "supported_languages": sorted(SUPPORTED_LANGUAGES),
                "supported_transcript_modes": sorted(SUPPORTED_TRANSCRIPT_MODES),
            }
        )

    @app.post("/transcribe")
    async def transcribe_file(
        file: UploadFile = File(...),
        language: str | None = Form(default=None),
        transcript_mode: str | None = Form(default=None),
        word_timestamps: bool = Form(default=False),
    ) -> JSONResponse:
        """One-shot audio file transcription endpoint (WAV/FLAC/OGG)."""
        if not asr_engine.is_loaded:
            raise HTTPException(status_code=503, detail="ASR model is not loaded yet.")

        try:
            lang = normalize_language(language if language is not None else cfg.default_language)
            mode = normalize_transcript_mode(transcript_mode or cfg.default_transcript_mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        try:
            audio_16k = await asyncio.to_thread(decode_audio_file_bytes, raw_bytes, cfg.sample_rate)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode audio file: {exc}") from exc

        async with gpu_lock:
            result = await asyncio.to_thread(
                asr_engine.transcribe,
                audio_16k,
                lang,
                mode,
                word_timestamps,
            )

        payload: dict[str, Any] = {
            "text": result.text,
            "audio_seconds": result.audio_seconds,
            "inference_ms": result.inference_ms,
            "rtf": result.rtf,
            "language": lang or "auto",
            "transcript_mode": mode,
        }
        if result.words is not None:
            payload["words"] = result.words
        return JSONResponse(payload)

    @app.websocket("/ws/transcribe")
    async def ws_transcribe(
        websocket: WebSocket,
        language: str | None = Query(default=None),
        transcript_mode: str | None = Query(default=None),
        step_sec: float | None = Query(default=None, gt=0.05, le=10.0),
        min_audio_sec: float | None = Query(default=None, gt=0.05, le=10.0),
        max_window_sec: float | None = Query(default=None, ge=2.0, le=35.0),
        silence_rms: float | None = Query(default=None, ge=0.0, le=1.0),
        silence_commit_sec: float | None = Query(default=None, ge=0.0, le=15.0),
        sample_rate: int = Query(default=16000, ge=8000, le=96000),
        pcm_format: Literal["int16", "float32"] = Query(default="int16"),
        word_timestamps: bool | None = Query(default=None),
    ) -> None:
        """Real-time streaming ASR over WebSocket.

        Protocol:
        - Client sends binary frames of raw PCM audio (default: 16kHz mono int16 little-endian,
          e.g. 0.5s = 8,000 samples = 16,000 bytes).
        - Every `step_sec` (default 0.5s) of new audio, the server concatenates the active
          buffer and calls Cohere Transcribe 2 on GPU, emitting JSON `partial` / `final` events.
        - Client may send JSON text control frames:
          `{"type": "flush"}`, `{"type": "finalize"}`, `{"type": "reset"}`,
          or `{"type": "config", ...}`.
        """
        await websocket.accept()

        if not asr_engine.is_loaded:
            await websocket.send_json({"type": "error", "message": "ASR model is not loaded."})
            await websocket.close(code=1013)
            return

        try:
            session_config = StreamingConfig(
                sample_rate=sample_rate,
                pcm_format=pcm_format,
                language=language if language is not None else cfg.default_language,
                transcript_mode=transcript_mode or cfg.default_transcript_mode,
                step_seconds=step_sec if step_sec is not None else cfg.step_seconds,
                min_audio_seconds=min_audio_sec if min_audio_sec is not None else cfg.min_audio_seconds,
                max_window_seconds=max_window_sec if max_window_sec is not None else cfg.max_window_seconds,
                silence_rms_threshold=silence_rms if silence_rms is not None else cfg.silence_rms_threshold,
                silence_commit_seconds=(
                    silence_commit_sec if silence_commit_sec is not None else cfg.silence_commit_seconds
                ),
                word_timestamps=word_timestamps if word_timestamps is not None else cfg.word_timestamps,
            )
        except ValueError as exc:
            await websocket.send_json({"type": "error", "message": str(exc)})
            await websocket.close(code=1008)
            return

        send_lock = asyncio.Lock()

        async def safe_send_json(message: dict[str, Any]) -> None:
            async with send_lock:
                try:
                    await websocket.send_json(message)
                except Exception:
                    pass

        session = StreamingSession(session_config)
        coordinator = StreamingCoordinator(
            session=session,
            engine=asr_engine,
            gpu_lock=gpu_lock,
            send_json=safe_send_json,
        )
        coordinator.start()

        await safe_send_json(
            {
                "type": "ready",
                "config": {
                    "sample_rate": session_config.sample_rate,
                    "pcm_format": session_config.pcm_format,
                    "language": session_config.language or "auto",
                    "transcript_mode": session_config.transcript_mode,
                    "step_seconds": session_config.step_seconds,
                    "min_audio_seconds": session_config.min_audio_seconds,
                    "max_window_seconds": session_config.max_window_seconds,
                    "silence_rms_threshold": session_config.silence_rms_threshold,
                    "silence_commit_seconds": session_config.silence_commit_seconds,
                    "word_timestamps": session_config.word_timestamps,
                },
                "gpu": asr_engine.device_info(),
            }
        )

        try:
            while True:
                message = await websocket.receive()
                msg_type = message.get("type")
                if msg_type == "websocket.disconnect":
                    break

                binary_data = message.get("bytes")
                if binary_data is not None:
                    coordinator.feed_pcm_bytes(binary_data)
                    continue

                text_data = message.get("text")
                if text_data is not None:
                    try:
                        cmd = json.loads(text_data)
                    except json.JSONDecodeError:
                        await safe_send_json({"type": "error", "message": "Invalid JSON control frame."})
                        continue

                    action = cmd.get("type")
                    if action == "flush":
                        await coordinator.flush(finalize=False)
                    elif action == "finalize":
                        await coordinator.flush(finalize=True)
                    elif action == "reset":
                        session.reset()
                        await safe_send_json({"type": "reset", "text": "", "committed_text": "", "partial_text": ""})
                    elif action == "config":
                        try:
                            if "language" in cmd:
                                session.config.language = normalize_language(cmd["language"])
                            if "transcript_mode" in cmd:
                                session.config.transcript_mode = normalize_transcript_mode(cmd["transcript_mode"])
                            if "step_sec" in cmd:
                                val = float(cmd["step_sec"])
                                if val <= 0:
                                    raise ValueError("step_sec must be > 0")
                                session.config.step_seconds = val
                            if "max_window_sec" in cmd:
                                val = float(cmd["max_window_sec"])
                                if val < session.config.min_audio_seconds:
                                    raise ValueError("max_window_sec must be >= min_audio_seconds")
                                session.config.max_window_seconds = val
                            if "silence_commit_sec" in cmd:
                                val = float(cmd["silence_commit_sec"])
                                if val < 0:
                                    raise ValueError("silence_commit_sec must be >= 0")
                                session.config.silence_commit_seconds = val
                            if "word_timestamps" in cmd:
                                session.config.word_timestamps = bool(cmd["word_timestamps"])
                            await safe_send_json(
                                {
                                    "type": "config_updated",
                                    "config": {
                                        "language": session.config.language or "auto",
                                        "transcript_mode": session.config.transcript_mode,
                                        "step_seconds": session.config.step_seconds,
                                        "max_window_seconds": session.config.max_window_seconds,
                                        "silence_commit_seconds": session.config.silence_commit_seconds,
                                        "word_timestamps": session.config.word_timestamps,
                                    },
                                }
                            )
                        except (TypeError, ValueError) as exc:
                            await safe_send_json({"type": "error", "message": f"Invalid config: {exc}"})
                    else:
                        await safe_send_json({"type": "error", "message": f"Unknown control action: {action}"})
        except WebSocketDisconnect:
            pass
        finally:
            await coordinator.close()

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )
