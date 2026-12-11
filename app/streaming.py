from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal

import numpy as np

from app.asr_engine import BaseASREngine, TranscriptionResult
from app.audio import TARGET_SAMPLE_RATE, compute_rms, pcm_bytes_to_float32, resample_audio
from app.config import normalize_language, normalize_transcript_mode

logger = logging.getLogger(__name__)


@dataclass
class StreamingConfig:
    """Per-session streaming configuration."""

    sample_rate: int = TARGET_SAMPLE_RATE
    pcm_format: Literal["int16", "float32"] = "int16"
    language: str | None = "ko"
    transcript_mode: str = "verbatim"
    step_seconds: float = 0.5
    min_audio_seconds: float = 0.5
    max_window_seconds: float = 25.0
    silence_rms_threshold: float = 0.005
    silence_commit_seconds: float = 1.0
    word_timestamps: bool = False

    def __post_init__(self) -> None:
        self.language = normalize_language(self.language)
        self.transcript_mode = normalize_transcript_mode(self.transcript_mode)
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.pcm_format not in ("int16", "float32"):
            raise ValueError("pcm_format must be 'int16' or 'float32'")
        if self.step_seconds <= 0:
            raise ValueError("step_seconds must be positive")
        if self.min_audio_seconds <= 0:
            raise ValueError("min_audio_seconds must be positive")
        if self.max_window_seconds < self.min_audio_seconds:
            raise ValueError("max_window_seconds must be >= min_audio_seconds")
        if self.silence_commit_seconds < 0:
            raise ValueError("silence_commit_seconds must be >= 0")

    @property
    def step_samples(self) -> int:
        return max(1, int(round(self.step_seconds * TARGET_SAMPLE_RATE)))

    @property
    def min_audio_samples(self) -> int:
        return max(1, int(round(self.min_audio_seconds * TARGET_SAMPLE_RATE)))

    @property
    def max_window_samples(self) -> int:
        return max(1, int(round(self.max_window_seconds * TARGET_SAMPLE_RATE)))

    @property
    def silence_commit_samples(self) -> int:
        return int(round(self.silence_commit_seconds * TARGET_SAMPLE_RATE))


@dataclass
class BufferSnapshot:
    audio_16k: np.ndarray
    consumed_samples: int
    should_commit: bool
    commit_reason: str | None
    generation: int = 0


class StreamingSession:
    """Accumulates 0.5s streaming chunks and manages concatenated re-transcription state.

    Because Cohere Transcribe 2 is a full-utterance ASR model, incoming audio chunks
    are concatenated into an active window and re-transcribed whenever at least
    `step_seconds` (default 0.5s) of new audio has arrived.

    To keep latency bounded during long conversations:
    - Trailing silence exceeding `silence_commit_seconds` commits the current utterance
      and starts a fresh active buffer.
    - Reaching `max_window_seconds` (default 25s, below Cohere's 35s internal chunk split)
      commits the window and trims consumed samples while preserving any audio that arrived
      during GPU inference.
    """

    def __init__(self, config: StreamingConfig) -> None:
        self.config = config
        self._chunks: list[np.ndarray] = []
        self._buffer_samples: int = 0
        self._pending_new_samples: int = 0
        self._total_samples: int = 0
        self._committed_segments: list[str] = []
        self._partial_text: str = ""
        self._has_speech: bool = False
        self._trailing_silence_samples: int = 0
        self._revision: int = 0
        self._generation: int = 0

    @property
    def buffer_seconds(self) -> float:
        return self._buffer_samples / float(TARGET_SAMPLE_RATE)

    @property
    def total_audio_seconds(self) -> float:
        return self._total_samples / float(TARGET_SAMPLE_RATE)

    @property
    def committed_text(self) -> str:
        return " ".join(seg for seg in self._committed_segments if seg).strip()

    @property
    def full_text(self) -> str:
        parts = [self.committed_text, self._partial_text]
        return " ".join(p for p in parts if p).strip()

    @property
    def has_buffered_audio(self) -> bool:
        return self._buffer_samples > 0

    def append_pcm_bytes(self, data: bytes) -> float:
        """Decode raw PCM bytes, resample to 16kHz if needed, and append to active buffer."""
        raw = pcm_bytes_to_float32(data, pcm_format=self.config.pcm_format)
        if raw.size == 0:
            return 0.0
        chunk_16k = resample_audio(raw, orig_sr=self.config.sample_rate, target_sr=TARGET_SAMPLE_RATE)
        return self.append_audio(chunk_16k)

    def append_audio(self, chunk_16k: np.ndarray) -> float:
        """Append 16kHz mono float32 samples into the active buffer and return chunk RMS."""
        arr = np.ascontiguousarray(chunk_16k, dtype=np.float32)
        if arr.size == 0:
            return 0.0

        rms = compute_rms(arr)
        is_speech = self.config.silence_rms_threshold <= 0.0 or rms >= self.config.silence_rms_threshold

        self._chunks.append(arr)
        self._buffer_samples += arr.size
        self._pending_new_samples += arr.size
        self._total_samples += arr.size

        if is_speech:
            self._has_speech = True
            self._trailing_silence_samples = 0
        else:
            if self._has_speech:
                self._trailing_silence_samples += arr.size
            else:
                # Keep at most 0.5s of pre-roll silence before the speaker starts talking
                pre_roll_limit = int(0.5 * TARGET_SAMPLE_RATE)
                if self._buffer_samples > pre_roll_limit:
                    self._drop_prefix(self._buffer_samples - pre_roll_limit)
                    self._pending_new_samples = min(self._pending_new_samples, self._buffer_samples)

        return rms

    def should_infer(self, force: bool = False) -> bool:
        """Return True when enough new audio has accumulated to run re-transcription."""
        if self._buffer_samples == 0:
            return False
        if force:
            return self._has_speech or self.config.silence_rms_threshold <= 0.0
        if not self._has_speech and self.config.silence_rms_threshold > 0.0:
            return False
        return (
            self._buffer_samples >= self.config.min_audio_samples
            and self._pending_new_samples >= self.config.step_samples
        )

    def snapshot_for_inference(self, force_commit: bool = False) -> BufferSnapshot | None:
        """Concatenate the active window audio for GPU inference and reset pending counter."""
        if self._buffer_samples == 0:
            return None

        audio = self._concat_buffer()
        consumed = int(audio.size)
        self._pending_new_samples = 0

        commit = force_commit
        reason: str | None = "flush" if force_commit else None

        if not commit and consumed >= self.config.max_window_samples:
            commit = True
            reason = "max_window"
        elif (
            not commit
            and self.config.silence_commit_samples > 0
            and self._has_speech
            and self._trailing_silence_samples >= self.config.silence_commit_samples
        ):
            commit = True
            reason = "silence"

        return BufferSnapshot(
            audio_16k=audio,
            consumed_samples=consumed,
            should_commit=commit,
            commit_reason=reason,
            generation=self._generation,
        )

    def apply_result(
        self,
        snapshot: BufferSnapshot,
        result: TranscriptionResult,
        finalized: bool = False,
    ) -> dict[str, Any] | None:
        """Update committed/partial state after inference finishes and build WebSocket payload."""
        if snapshot.generation != self._generation:
            return None

        text = result.text.strip()
        self._revision += 1

        if snapshot.should_commit:
            if text:
                self._committed_segments.append(text)
            self._partial_text = ""
            # Drop only the samples that were included in this snapshot; preserve audio
            # that arrived concurrently while the GPU was running inference.
            self._drop_prefix(snapshot.consumed_samples)
            self._recompute_speech_state()
            event_type = "final"
        else:
            self._partial_text = text
            event_type = "partial"

        payload: dict[str, Any] = {
            "type": event_type,
            "text": self.full_text,
            "committed_text": self.committed_text,
            "partial_text": self._partial_text,
            "segment_text": text,
            "buffer_seconds": round(self.buffer_seconds, 3),
            "window_seconds": result.audio_seconds,
            "total_audio_seconds": round(self.total_audio_seconds, 3),
            "inference_ms": result.inference_ms,
            "rtf": result.rtf,
            "revision": self._revision,
            "language": self.config.language or "auto",
            "transcript_mode": self.config.transcript_mode,
        }
        if snapshot.commit_reason:
            payload["commit_reason"] = snapshot.commit_reason
        if finalized:
            payload["finalized"] = True
        if result.words is not None:
            payload["words"] = result.words
        return payload

    def reset(self) -> None:
        self._chunks.clear()
        self._buffer_samples = 0
        self._pending_new_samples = 0
        self._total_samples = 0
        self._committed_segments.clear()
        self._partial_text = ""
        self._has_speech = False
        self._trailing_silence_samples = 0
        self._generation += 1

    def _concat_buffer(self) -> np.ndarray:
        if not self._chunks:
            return np.empty(0, dtype=np.float32)
        if len(self._chunks) == 1:
            return self._chunks[0].copy()
        merged = np.concatenate(self._chunks)
        # Compact chunk list so repeated snapshots stay O(N) without tiny fragments
        self._chunks = [merged]
        return merged.copy()

    def _drop_prefix(self, num_samples: int) -> None:
        if num_samples <= 0 or self._buffer_samples == 0:
            return
        if num_samples >= self._buffer_samples:
            self._chunks.clear()
            self._buffer_samples = 0
            return

        remaining = num_samples
        new_chunks: list[np.ndarray] = []
        for chunk in self._chunks:
            if remaining >= chunk.size:
                remaining -= chunk.size
                continue
            if remaining > 0:
                new_chunks.append(chunk[remaining:].copy())
                remaining = 0
            else:
                new_chunks.append(chunk)
        self._chunks = new_chunks
        self._buffer_samples -= num_samples

    def _recompute_speech_state(self) -> None:
        if self._buffer_samples == 0:
            self._has_speech = False
            self._trailing_silence_samples = 0
            return
        tail = self._concat_buffer()
        rms = compute_rms(tail)
        is_speech = self.config.silence_rms_threshold <= 0.0 or rms >= self.config.silence_rms_threshold
        self._has_speech = is_speech
        self._trailing_silence_samples = 0 if is_speech else self._buffer_samples


class StreamingCoordinator:
    """Coordinates non-blocking latest-wins GPU inference for a single WebSocket session."""

    def __init__(
        self,
        session: StreamingSession,
        engine: BaseASREngine,
        gpu_lock: asyncio.Lock,
        send_json: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self.session = session
        self.engine = engine
        self.gpu_lock = gpu_lock
        self.send_json = send_json
        self._trigger = asyncio.Event()
        self._closed = False
        self._flush_requested = False
        self._finalize_requested = False
        self._flush_done: asyncio.Event | None = None
        self._worker_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._worker_task = asyncio.create_task(self._inference_loop(), name="asr-inference-worker")

    def feed_pcm_bytes(self, data: bytes) -> None:
        self.session.append_pcm_bytes(data)
        if self.session.should_infer():
            self._trigger.set()

    async def flush(self, finalize: bool = False) -> None:
        """Force transcription and commit of all currently buffered audio."""
        done_event = asyncio.Event()
        self._flush_requested = True
        self._finalize_requested = finalize
        self._flush_done = done_event
        self._trigger.set()
        await done_event.wait()

    async def close(self) -> None:
        self._closed = True
        self._trigger.set()
        if self._worker_task is not None:
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    async def _inference_loop(self) -> None:
        while True:
            await self._trigger.wait()
            self._trigger.clear()

            while True:
                flush = self._flush_requested
                finalize = self._finalize_requested
                done_event = self._flush_done

                if flush:
                    self._flush_requested = False
                    self._finalize_requested = False
                    self._flush_done = None

                if flush:
                    snapshot = (
                        self.session.snapshot_for_inference(force_commit=True)
                        if self.session.should_infer(force=True)
                        else None
                    )
                    if snapshot is not None:
                        await self._run_snapshot(snapshot, finalized=finalize)
                    else:
                        # No speech left in active buffer; still emit final state cleanly
                        await self.send_json(
                            {
                                "type": "final",
                                "text": self.session.full_text,
                                "committed_text": self.session.committed_text,
                                "partial_text": "",
                                "segment_text": "",
                                "buffer_seconds": round(self.session.buffer_seconds, 3),
                                "window_seconds": 0.0,
                                "total_audio_seconds": round(self.session.total_audio_seconds, 3),
                                "inference_ms": 0.0,
                                "rtf": 0.0,
                                "revision": self.session._revision,
                                "language": self.session.config.language or "auto",
                                "transcript_mode": self.session.config.transcript_mode,
                                "commit_reason": "finalize" if finalize else "flush",
                                "finalized": finalize,
                            }
                        )
                    if done_event is not None:
                        done_event.set()
                elif self.session.should_infer():
                    snapshot = self.session.snapshot_for_inference(force_commit=False)
                    if snapshot is not None:
                        await self._run_snapshot(snapshot, finalized=False)
                else:
                    break

                # Loop immediately if another flush or enough new audio arrived during inference
                if not self._flush_requested and not self.session.should_infer():
                    break

            if self._closed:
                break

    async def _run_snapshot(self, snapshot: BufferSnapshot, finalized: bool) -> None:
        try:
            async with self.gpu_lock:
                result = await asyncio.to_thread(
                    self.engine.transcribe,
                    snapshot.audio_16k,
                    self.session.config.language,
                    self.session.config.transcript_mode,
                    self.session.config.word_timestamps,
                )
            payload = self.session.apply_result(snapshot, result, finalized=finalized)
            if payload is not None:
                await self.send_json(payload)
        except Exception as exc:
            logger.exception("ASR inference failed during streaming")
            await self.send_json({"type": "error", "message": f"Inference error: {exc}"})
