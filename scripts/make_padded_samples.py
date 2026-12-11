#!/usr/bin/env python3
"""Create Korean WAV samples with leading/trailing (and mid-turn) silence padding.

Uses only the Python standard library (`wave`), so it works without activating a venv.
"""

from __future__ import annotations

import wave
from pathlib import Path

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def read_wav_pcm(path: Path) -> tuple[wave._wave_params, bytes]:
    with wave.open(str(path), "rb") as wf:
        params = wf.getparams()
        frames = wf.readframes(wf.getnframes())
    return params, frames


def make_silence_bytes(params: wave._wave_params, seconds: float) -> bytes:
    num_frames = int(round(params.framerate * seconds))
    return b"\x00" * (num_frames * params.nchannels * params.sampwidth)


def write_wav_pcm(path: Path, params: wave._wave_params, frames: bytes) -> float:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(params.nchannels)
        wf.setsampwidth(params.sampwidth)
        wf.setframerate(params.framerate)
        wf.writeframes(frames)
    return len(frames) / (params.framerate * params.nchannels * params.sampwidth)


def main() -> None:
    p1, f1 = read_wav_pcm(SAMPLES_DIR / "ko_zeroth_01.wav")
    _, f3 = read_wav_pcm(SAMPLES_DIR / "ko_zeroth_03.wav")
    _, f5 = read_wav_pcm(SAMPLES_DIR / "ko_zeroth_05.wav")

    sil_2s = make_silence_bytes(p1, 2.0)
    sil_1_5s = make_silence_bytes(p1, 1.5)

    # 1) 앞 2.0초 무음 + 발화 + 뒤 2.0초 무음
    out1 = SAMPLES_DIR / "ko_zeroth_01_padded.wav"
    dur1 = write_wav_pcm(out1, p1, sil_2s + f1 + sil_2s)
    print(f"Created {out1.name}: {dur1:.2f}s (2.0s silence + speech + 2.0s silence)")

    # 2) 앞 2.0초 무음 + 발화1 + 중간 1.5초 무음 + 발화2 + 뒤 2.0초 무음 (연속 발화 자동 확정 테스트용)
    out2 = SAMPLES_DIR / "ko_multi_turn_padded.wav"
    dur2 = write_wav_pcm(out2, p1, sil_2s + f3 + sil_1_5s + f5 + sil_2s)
    print(f"Created {out2.name}: {dur2:.2f}s (2.0s silence + speech1 + 1.5s silence + speech2 + 2.0s silence)")


if __name__ == "__main__":
    main()
