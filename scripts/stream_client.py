#!/usr/bin/env python3
"""CLI client that streams an audio file in 0.5s PCM chunks to the FastAPI WebSocket server."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import soundfile as sf
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio import TARGET_SAMPLE_RATE, resample_audio, to_mono


def load_pcm16_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    mono = resample_audio(to_mono(audio), orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
    clipped = np.clip(mono, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2")


async def stream_file(args: argparse.Namespace) -> None:
    pcm16 = load_pcm16_16k(Path(args.audio))
    total_sec = pcm16.size / TARGET_SAMPLE_RATE
    chunk_samples = max(1, int(round(TARGET_SAMPLE_RATE * args.chunk_sec)))

    params = urlencode(
        {
            "language": args.language,
            "transcript_mode": args.mode,
            "step_sec": args.chunk_sec,
            "silence_commit_sec": args.silence_commit_sec,
            "max_window_sec": args.max_window_sec,
            "sample_rate": TARGET_SAMPLE_RATE,
            "pcm_format": "int16",
            "word_timestamps": str(args.word_timestamps).lower(),
        }
    )
    ws_url = f"{args.url.rstrip('/')}?{params}"
    print(f"Connecting to {ws_url}")
    print(f"Audio: {args.audio} ({total_sec:.2f}s) | chunk={args.chunk_sec}s | realtime={args.realtime}")

    async with websockets.connect(ws_url, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        print(f"[ready] gpu={ready.get('gpu', {}).get('gpu_name', ready.get('gpu', {}).get('device'))}")

        done_receiving = asyncio.Event()

        async def receiver() -> None:
            try:
                async for raw in ws:
                    msg = json.loads(raw)
                    mtype = msg.get("type")
                    if mtype in ("partial", "final"):
                        tag = "FINAL  " if mtype == "final" else "PARTIAL"
                        print(
                            f"[{tag} rev={msg.get('revision')} "
                            f"win={msg.get('window_seconds')}s "
                            f"infer={msg.get('inference_ms')}ms "
                            f"rtf={msg.get('rtf')}] {msg.get('text')}"
                        )
                        if msg.get("finalized"):
                            done_receiving.set()
                            return
                    elif mtype == "error":
                        print(f"[ERROR] {msg.get('message')}")
            except websockets.ConnectionClosed:
                done_receiving.set()

        recv_task = asyncio.create_task(receiver())

        for offset in range(0, pcm16.size, chunk_samples):
            chunk = pcm16[offset : offset + chunk_samples]
            await ws.send(chunk.tobytes())
            if args.realtime:
                await asyncio.sleep(chunk.size / TARGET_SAMPLE_RATE)
            else:
                await asyncio.sleep(0.01)

        await ws.send(json.dumps({"type": "finalize"}))
        try:
            await asyncio.wait_for(done_receiving.wait(), timeout=60.0)
        finally:
            recv_task.cancel()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream an audio file in 0.5s chunks to Cohere Transcribe 2 FastAPI WebSocket."
    )
    parser.add_argument("audio", help="Path to WAV/FLAC/OGG audio file")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws/transcribe", help="WebSocket endpoint URL")
    parser.add_argument("--language", default="ko", help="Language code (ko, en, auto, ...)")
    parser.add_argument("--mode", default="verbatim", choices=["verbatim", "clean"], help="Transcript mode")
    parser.add_argument("--chunk-sec", type=float, default=0.5, help="Chunk interval in seconds (default: 0.5)")
    parser.add_argument("--silence-commit-sec", type=float, default=1.0, help="Silence auto-commit seconds")
    parser.add_argument("--max-window-sec", type=float, default=25.0, help="Max rolling window seconds")
    parser.add_argument("--word-timestamps", action="store_true", help="Request 10ms word-level timestamps")
    parser.add_argument(
        "--realtime",
        action="store_true",
        default=True,
        help="Pace chunk sending in real time (default: True)",
    )
    parser.add_argument(
        "--no-realtime",
        dest="realtime",
        action="store_false",
        help="Send chunks as fast as possible without sleeping",
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(stream_file(parse_args()))
