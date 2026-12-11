from __future__ import annotations

import io
from typing import Literal

import numpy as np
import soundfile as sf

TARGET_SAMPLE_RATE = 16000


def pcm_bytes_to_float32(
    data: bytes,
    pcm_format: Literal["int16", "float32"] = "int16",
) -> np.ndarray:
    """Convert raw little-endian mono PCM bytes to a float32 array in [-1.0, 1.0]."""
    if not data:
        return np.empty(0, dtype=np.float32)

    if pcm_format == "int16":
        usable = len(data) - (len(data) % 2)
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        samples = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32)
        return np.clip(samples / 32768.0, -1.0, 1.0)

    if pcm_format == "float32":
        usable = len(data) - (len(data) % 4)
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        samples = np.frombuffer(data[:usable], dtype="<f4").copy()
        return np.clip(samples, -1.0, 1.0)

    raise ValueError(f"Unsupported pcm_format '{pcm_format}'. Use 'int16' or 'float32'.")


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert multi-channel audio array to 1D mono float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        # soundfile returns (frames, channels); transpose if (channels, frames)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            mono = arr.mean(axis=0)
        else:
            mono = arr.mean(axis=1)
        return np.ascontiguousarray(mono, dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Resample 1D float32 audio from orig_sr to target_sr using linear interpolation."""
    mono = to_mono(audio)
    if orig_sr == target_sr or mono.size == 0:
        return mono
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive: orig_sr={orig_sr}, target_sr={target_sr}")

    target_len = max(1, int(round(mono.size * target_sr / orig_sr)))
    orig_positions = np.linspace(0.0, mono.size - 1, num=mono.size, dtype=np.float64)
    target_positions = np.linspace(0.0, mono.size - 1, num=target_len, dtype=np.float64)
    resampled = np.interp(target_positions, orig_positions, mono).astype(np.float32)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def decode_audio_file_bytes(
    raw_bytes: bytes,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Decode WAV/FLAC/OGG audio bytes into 16kHz mono float32 waveform."""
    with io.BytesIO(raw_bytes) as buf:
        audio, orig_sr = sf.read(buf, dtype="float32", always_2d=False)
    return resample_audio(to_mono(audio), orig_sr=orig_sr, target_sr=target_sr)


def compute_rms(audio: np.ndarray) -> float:
    """Compute root-mean-square amplitude of a float32 waveform."""
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float32))))
