from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.audio import TARGET_SAMPLE_RATE
from app.config import Settings, normalize_language, normalize_transcript_mode

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    inference_ms: float
    audio_seconds: float
    rtf: float
    words: list[dict[str, Any]] | None = None


class BaseASREngine(ABC):
    """Abstract interface for ASR inference engines."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        return_timestamps: bool = False,
    ) -> TranscriptionResult: ...

    @abstractmethod
    def device_info(self) -> dict[str, Any]: ...


def resolve_device(
    requested_device: str,
    require_gpu: bool,
    cuda_available: bool,
    mps_available: bool,
) -> str:
    """Resolve target PyTorch device supporting NVIDIA CUDA and Apple Silicon MPS."""
    req = requested_device.strip().lower()

    if req == "auto":
        if cuda_available:
            return "cuda"
        if mps_available:
            return "mps"
        if require_gpu:
            raise RuntimeError(
                "GPU mode is required (ASR_REQUIRE_GPU=true), but neither CUDA nor Apple MPS is available."
            )
        return "cpu"

    if req.startswith("cuda"):
        if cuda_available:
            return req
        if require_gpu:
            raise RuntimeError(
                f"Requested ASR_DEVICE='{requested_device}' with ASR_REQUIRE_GPU=true, "
                "but torch.cuda.is_available() is False."
            )
        return "mps" if mps_available else "cpu"

    if req == "mps":
        if mps_available:
            return "mps"
        if require_gpu:
            raise RuntimeError(
                "Requested ASR_DEVICE='mps' with ASR_REQUIRE_GPU=true, "
                "but Apple Silicon MPS is not available."
            )
        return "cpu"

    if req == "cpu":
        if require_gpu:
            raise RuntimeError(
                "GPU mode is enabled (ASR_REQUIRE_GPU=true), but ASR_DEVICE='cpu' was requested. "
                "Use ASR_DEVICE=auto|cuda|mps or set ASR_REQUIRE_GPU=false."
            )
        return "cpu"

    raise ValueError(f"Unsupported ASR_DEVICE='{requested_device}'. Use 'auto', 'cuda', 'mps', or 'cpu'.")


def resolve_torch_dtype(dtype_setting: str, device_type: str, bf16_supported: bool) -> str:
    """Resolve dtype setting name ('float16' | 'bfloat16' | 'float32').

    - On CUDA Ampere+ (bf16_supported=True), 'auto' selects 'bfloat16' (matching Cohere Transcribe 2 weights).
    - On CUDA Turing/Volta (e.g. RTX 2060, bf16_supported=False), 'auto' selects 'float16' for Tensor Core speed.
    - On Apple Silicon MPS (e.g. Mac M4), 'auto' selects 'float16'.
    - On CPU, 'auto' selects 'float32'.
    """
    if dtype_setting in ("float16", "bfloat16", "float32"):
        return dtype_setting
    if device_type == "cuda":
        return "bfloat16" if bf16_supported else "float16"
    if device_type == "mps":
        return "float16"
    return "float32"


class CohereTranscribe2Engine(BaseASREngine):
    """GPU inference engine for CohereLabs/cohere-transcribe-2.0 (and 2.0-nano).

    Uses Hugging Face `transformers>=5.27.0` native `CohereAsrV2ForConditionalGeneration`
    with `processor.apply_transcription_request(...)`.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._processor: Any = None
        self._model: Any = None
        self._device: Any = None
        self._dtype: Any = None
        self._dtype_name: str = ""
        self._compile_config: Any = None
        self._loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        cuda_available = torch.cuda.is_available()
        mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        resolved_device = resolve_device(
            requested_device=self.settings.device,
            require_gpu=self.settings.require_gpu,
            cuda_available=cuda_available,
            mps_available=mps_available,
        )

        self._device = torch.device(resolved_device)

        if self._device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                bf16_supported = bool(torch.cuda.is_bf16_supported(including_emulation=False))
            except TypeError:
                major, _ = torch.cuda.get_device_capability(self._device)
                bf16_supported = major >= 8 and bool(torch.cuda.is_bf16_supported())
        else:
            bf16_supported = False

        self._dtype_name = resolve_torch_dtype(
            self.settings.dtype,
            device_type=self._device.type,
            bf16_supported=bf16_supported,
        )
        self._dtype = getattr(torch, self._dtype_name)

        logger.info(
            "Loading Cohere Transcribe 2 model=%s on device=%s dtype=%s",
            self.settings.model_id,
            self._device,
            self._dtype_name,
        )
        t0 = time.perf_counter()

        self._processor = AutoProcessor.from_pretrained(self.settings.model_id)
        try:
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.settings.model_id,
                dtype=self._dtype,
            )
        except TypeError:
            # Compatibility fallback if a transformers build expects torch_dtype
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.settings.model_id,
                torch_dtype=self._dtype,
            )

        self._model = self._model.to(self._device).eval()

        if self.settings.compile_model and self._device.type == "cuda":
            try:
                from transformers import CompileConfig

                self._compile_config = CompileConfig()
                logger.info("Static-cache torch.compile enabled for decoder generation.")
            except Exception as exc:
                logger.warning("Could not initialize CompileConfig (%s); continuing uncompiled.", exc)
                self._compile_config = None

        self._loaded = True
        load_sec = time.perf_counter() - t0
        logger.info("Model loaded in %.2fs. GPU info: %s", load_sec, self.device_info())

        if self.settings.warmup_on_startup:
            self._warmup()

    def _warmup(self) -> None:
        logger.info("Running GPU warmup pass (0.5s dummy audio)...")
        dummy = np.zeros(int(TARGET_SAMPLE_RATE * 0.5), dtype=np.float32)
        try:
            res = self.transcribe(
                dummy,
                language=self.settings.default_language,
                transcript_mode=self.settings.default_transcript_mode,
                return_timestamps=False,
            )
            logger.info("GPU warmup completed in %.1f ms", res.inference_ms)
        except Exception as exc:
            logger.warning("GPU warmup failed (non-fatal): %s", exc)

    def unload(self) -> None:
        if not self._loaded:
            return
        self._model = None
        self._processor = None
        self._loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass

    def _sync_device(self, torch_module: Any) -> None:
        if self._device is None:
            return
        if self._device.type == "cuda":
            torch_module.cuda.synchronize(self._device)
        elif self._device.type == "mps" and hasattr(torch_module, "mps") and hasattr(torch_module.mps, "synchronize"):
            torch_module.mps.synchronize()

    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        return_timestamps: bool = False,
    ) -> TranscriptionResult:
        if not self._loaded or self._model is None or self._processor is None:
            raise RuntimeError("ASR model is not loaded.")

        audio_16k = np.ascontiguousarray(audio_16k, dtype=np.float32)
        audio_seconds = float(audio_16k.size) / float(TARGET_SAMPLE_RATE)
        if audio_16k.size == 0:
            return TranscriptionResult(text="", inference_ms=0.0, audio_seconds=0.0, rtf=0.0)

        import torch

        lang = normalize_language(language)
        mode = normalize_transcript_mode(transcript_mode)

        self._sync_device(torch)
        t0 = time.perf_counter()

        inputs = self._processor.apply_transcription_request(
            audio=audio_16k,
            language=lang,
            transcript_mode=mode,
        )
        audio_chunk_index = inputs.get("audio_chunk_index")
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.settings.max_new_tokens,
        }
        if return_timestamps:
            gen_kwargs["return_alignment_logits"] = True
        if self._compile_config is not None and not return_timestamps:
            gen_kwargs["cache_implementation"] = "static"
            gen_kwargs["compile_config"] = self._compile_config

        with torch.inference_mode():
            outputs = self._model.generate(**inputs, **gen_kwargs)

        words: list[dict[str, Any]] | None = None
        if return_timestamps:
            sequences = outputs.sequences
            chunk_texts = self._processor.decode(sequences, skip_special_tokens=True)
            joined = self._processor.decode(
                sequences,
                skip_special_tokens=True,
                audio_chunk_index=audio_chunk_index,
            )
            text = joined[0].strip() if joined else ""
            try:
                aligned = self._processor.align_word_timestamps(
                    chunk_texts,
                    outputs.alignment_logits,
                    inputs["attention_mask"],
                    language=lang,
                    audio_chunk_index=audio_chunk_index,
                )
                if aligned:
                    words = [
                        {
                            "text": item["text"],
                            "start": round(float(item["timestamp"][0]), 3),
                            "end": round(float(item["timestamp"][1]), 3),
                        }
                        for item in aligned[0].get("chunks", [])
                    ]
            except Exception as exc:
                logger.warning("Word timestamp alignment failed: %s", exc)
        else:
            decoded = self._processor.decode(
                outputs,
                skip_special_tokens=True,
                audio_chunk_index=audio_chunk_index,
            )
            text = decoded[0].strip() if decoded else ""

        self._sync_device(torch)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (elapsed_ms / 1000.0) / audio_seconds if audio_seconds > 0 else 0.0

        return TranscriptionResult(
            text=text,
            inference_ms=round(elapsed_ms, 2),
            audio_seconds=round(audio_seconds, 3),
            rtf=round(rtf, 4),
            words=words,
        )

    def device_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "engine": "cohere-transcribe-2",
            "model_id": self.settings.model_id,
            "loaded": self._loaded,
            "device": str(self._device) if self._device else self.settings.device,
            "dtype": self._dtype_name or self.settings.dtype,
            "require_gpu": self.settings.require_gpu,
        }
        try:
            import torch

            info["cuda_available"] = torch.cuda.is_available()
            info["mps_available"] = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
            if torch.cuda.is_available() and self._device is not None and self._device.type == "cuda":
                idx = self._device.index if self._device.index is not None else torch.cuda.current_device()
                props = torch.cuda.get_device_properties(idx)
                info["gpu_name"] = props.name
                info["cuda_version"] = torch.version.cuda
                info["vram_total_mb"] = round(props.total_memory / (1024 * 1024), 1)
                info["vram_allocated_mb"] = round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 1)
                info["vram_reserved_mb"] = round(torch.cuda.memory_reserved(idx) / (1024 * 1024), 1)
            elif info["mps_available"] and self._device is not None and self._device.type == "mps":
                info["gpu_name"] = "Apple Silicon (MPS)"
                if hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
                    info["vram_allocated_mb"] = round(
                        torch.mps.current_allocated_memory() / (1024 * 1024), 1
                    )
        except ImportError:
            info["cuda_available"] = False
            info["mps_available"] = False
        return info


@dataclass
class MockCallRecord:
    audio_samples: int
    audio_seconds: float
    language: str | None
    transcript_mode: str


class MockASREngine(BaseASREngine):
    """Lightweight deterministic mock ASR engine for tests and UI protocol demos."""

    def __init__(self, delay_seconds: float = 0.0) -> None:
        self.delay_seconds = delay_seconds
        self._loaded = False
        self.calls: list[MockCallRecord] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        return_timestamps: bool = False,
    ) -> TranscriptionResult:
        if not self._loaded:
            raise RuntimeError("MockASREngine is not loaded.")

        lang = normalize_language(language)
        mode = normalize_transcript_mode(transcript_mode)
        t0 = time.perf_counter()
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)

        audio_seconds = float(audio_16k.size) / float(TARGET_SAMPLE_RATE)
        self.calls.append(
            MockCallRecord(
                audio_samples=int(audio_16k.size),
                audio_seconds=round(audio_seconds, 3),
                language=lang,
                transcript_mode=mode,
            )
        )
        steps = max(1, int(round(audio_seconds / 0.5)))
        words_pool = [f"단어{i}" for i in range(1, steps + 1)]
        text = " ".join(words_pool)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (elapsed_ms / 1000.0) / audio_seconds if audio_seconds > 0 else 0.0
        words = (
            [
                {
                    "text": w,
                    "start": round((i) * 0.5, 3),
                    "end": round((i + 1) * 0.5, 3),
                }
                for i, w in enumerate(words_pool)
            ]
            if return_timestamps
            else None
        )
        return TranscriptionResult(
            text=text,
            inference_ms=round(elapsed_ms, 2),
            audio_seconds=round(audio_seconds, 3),
            rtf=round(rtf, 4),
            words=words,
        )

    def device_info(self) -> dict[str, Any]:
        return {
            "engine": "mock",
            "model_id": "mock-cohere-transcribe-2.0",
            "loaded": self._loaded,
            "device": "mock",
            "dtype": "float32",
            "require_gpu": False,
            "cuda_available": False,
        }


def create_engine(settings: Settings) -> BaseASREngine:
    if settings.mock_engine:
        return MockASREngine()
    return CohereTranscribe2Engine(settings)
