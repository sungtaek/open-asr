from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    {
        "ar",
        "de",
        "el",
        "en",
        "es",
        "fr",
        "it",
        "ja",
        "ko",
        "nl",
        "pl",
        "pt",
        "vi",
        "zh",
    }
)

SUPPORTED_TRANSCRIPT_MODES: frozenset[str] = frozenset({"verbatim", "clean"})


def normalize_language(language: str | None) -> str | None:
    """Normalize language code for Cohere Transcribe 2.

    Returns None for automatic language detection (when input is None, "", or "auto"),
    otherwise validates against the 14 supported language codes.
    """
    if language is None:
        return None
    cleaned = language.strip().lower()
    if cleaned in ("", "auto", "none"):
        return None
    if cleaned not in SUPPORTED_LANGUAGES:
        supported = ", ".join(sorted(SUPPORTED_LANGUAGES))
        raise ValueError(
            f"Unsupported language '{language}'. Supported codes: {supported}, or 'auto'."
        )
    return cleaned


def normalize_transcript_mode(mode: str | None) -> str:
    """Validate transcript_mode ('verbatim' or 'clean')."""
    if not mode:
        return "verbatim"
    cleaned = mode.strip().lower()
    if cleaned not in SUPPORTED_TRANSCRIPT_MODES:
        raise ValueError(
            f"Unsupported transcript_mode '{mode}'. Choose 'verbatim' or 'clean'."
        )
    return cleaned


class Settings(BaseSettings):
    """Application settings loaded from environment variables (prefix: ASR_)."""

    model_config = SettingsConfigDict(
        env_prefix="ASR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Model & GPU configuration
    model_id: str = Field(
        default="CohereLabs/cohere-transcribe-2.0",
        description="Hugging Face model ID (e.g., CohereLabs/cohere-transcribe-2.0 or CohereLabs/cohere-transcribe-2.0-nano)",
    )
    device: str = Field(
        default="auto",
        description="PyTorch device: 'auto' (cuda -> mps), 'cuda', 'cuda:0', 'mps', or 'cpu'",
    )
    require_gpu: bool = Field(
        default=True,
        description="Fail fast if neither CUDA nor Apple Silicon MPS GPU is available.",
    )
    dtype: Literal["auto", "float16", "bfloat16", "float32"] = Field(
        default="auto",
        description="Inference dtype. 'auto' picks bfloat16 on CUDA Ampere+, float16 on CUDA Turing (e.g. RTX 2060) & Apple MPS.",
    )
    compile_model: bool = Field(
        default=False,
        description="Enable transformers static-cache torch.compile acceleration on CUDA.",
    )
    warmup_on_startup: bool = Field(
        default=True,
        description="Run a 0.5s dummy inference on startup to warm up CUDA kernels.",
    )
    mock_engine: bool = Field(
        default=False,
        description="Use a lightweight mock engine for testing without GPU/weights.",
    )

    # Decoding defaults
    default_language: str | None = Field(
        default="ko",
        description="Default language code or 'auto'/None for auto-detection.",
    )
    default_transcript_mode: Literal["verbatim", "clean"] = Field(
        default="verbatim",
        description="Default transcript mode: 'verbatim' (keeps fillers) or 'clean'.",
    )
    max_new_tokens: int = Field(
        default=256,
        ge=16,
        le=2048,
        description="Maximum decoder tokens generated per inference call.",
    )
    word_timestamps: bool = Field(
        default=False,
        description="Default flag for returning 10ms word-level timestamps.",
    )

    # Streaming accumulation defaults (0.5s chunk re-transcription)
    sample_rate: int = Field(
        default=16000,
        description="Target model sample rate in Hz (Cohere Transcribe 2 expects 16kHz).",
    )
    step_seconds: float = Field(
        default=0.5,
        gt=0.05,
        le=10.0,
        description="Accumulated new audio duration (seconds) required to trigger re-transcription.",
    )
    min_audio_seconds: float = Field(
        default=0.5,
        gt=0.05,
        le=10.0,
        description="Minimum buffered audio duration before running the first inference.",
    )
    max_window_seconds: float = Field(
        default=25.0,
        ge=2.0,
        le=35.0,
        description="Max active audio window (seconds) before committing text and rolling the buffer.",
    )
    silence_rms_threshold: float = Field(
        default=0.005,
        ge=0.0,
        le=1.0,
        description="RMS energy threshold to distinguish speech from silence.",
    )
    silence_commit_seconds: float = Field(
        default=1.0,
        ge=0.0,
        le=15.0,
        description="Auto-commit utterance after this many seconds of trailing silence (0 disables).",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    @field_validator("default_language", mode="before")
    @classmethod
    def _validate_default_language(cls, value: str | None) -> str | None:
        return normalize_language(value)


def get_settings() -> Settings:
    return Settings()
