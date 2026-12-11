from __future__ import annotations

import asyncio
import io
import json
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.asr_engine import CohereTranscribe2Engine, MockASREngine, resolve_device, resolve_torch_dtype
from app.audio import TARGET_SAMPLE_RATE, decode_audio_file_bytes, pcm_bytes_to_float32, resample_audio
from app.config import Settings, normalize_language, normalize_transcript_mode
from app.main import create_app
from app.streaming import StreamingConfig, StreamingCoordinator, StreamingSession


def make_sine_pcm16(seconds: float, freq: float = 440.0, amp: float = 0.4, sr: int = TARGET_SAMPLE_RATE) -> bytes:
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    wave = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    pcm16 = (np.clip(wave, -1.0, 1.0) * 32767.0).astype("<i2")
    return pcm16.tobytes()


def make_silence_pcm16(seconds: float, sr: int = TARGET_SAMPLE_RATE) -> bytes:
    n = int(round(seconds * sr))
    return np.zeros(n, dtype="<i2").tobytes()


def test_language_and_mode_normalization() -> None:
    assert normalize_language("ko") == "ko"
    assert normalize_language(" EN ") == "en"
    assert normalize_language("auto") is None
    assert normalize_language("") is None
    assert normalize_language(None) is None

    with pytest.raises(ValueError):
        normalize_language("xx")

    assert normalize_transcript_mode("verbatim") == "verbatim"
    assert normalize_transcript_mode("CLEAN") == "clean"
    with pytest.raises(ValueError):
        normalize_transcript_mode("raw")


def test_resolve_device_cuda_and_mac_mps() -> None:
    # Auto selects CUDA first, then Apple Silicon MPS
    assert resolve_device("auto", require_gpu=True, cuda_available=True, mps_available=False) == "cuda"
    assert resolve_device("auto", require_gpu=True, cuda_available=False, mps_available=True) == "mps"
    assert resolve_device("mps", require_gpu=True, cuda_available=False, mps_available=True) == "mps"

    # Neither GPU available with require_gpu=True -> error
    with pytest.raises(RuntimeError, match="neither CUDA nor Apple MPS"):
        resolve_device("auto", require_gpu=True, cuda_available=False, mps_available=False)

    # require_gpu=False falls back to CPU
    assert resolve_device("auto", require_gpu=False, cuda_available=False, mps_available=False) == "cpu"

    # Default silence commit is 1.0s
    assert Settings().silence_commit_seconds == 1.0


def test_resolve_torch_dtype_for_gpus() -> None:
    # RTX 2060 (Turing): bf16_supported=False -> float16
    assert resolve_torch_dtype("auto", "cuda", bf16_supported=False) == "float16"
    # RTX 3090 / A100 / H100 (Ampere+): bf16_supported=True -> bfloat16
    assert resolve_torch_dtype("auto", "cuda", bf16_supported=True) == "bfloat16"
    # Mac M4 (Apple Silicon MPS): float16
    assert resolve_torch_dtype("auto", "mps", bf16_supported=False) == "float16"
    assert resolve_torch_dtype("float32", "cuda", bf16_supported=True) == "float32"
    assert resolve_torch_dtype("auto", "cpu", bf16_supported=False) == "float32"


def test_audio_pcm_and_resampling() -> None:
    pcm16 = make_sine_pcm16(0.5, sr=16000)
    arr = pcm_bytes_to_float32(pcm16, "int16")
    assert arr.dtype == np.float32
    assert arr.size == 8000
    assert np.max(np.abs(arr)) <= 1.0

    # Resample 48kHz -> 16kHz
    wave_48k = np.sin(np.linspace(0, 10, 24000, dtype=np.float32))
    wave_16k = resample_audio(wave_48k, orig_sr=48000, target_sr=16000)
    assert wave_16k.size == 8000

    # WAV bytes decoding
    buf = io.BytesIO()
    sf.write(buf, wave_48k, 48000, format="WAV")
    decoded = decode_audio_file_bytes(buf.getvalue(), target_sr=16000)
    assert decoded.size == 8000


def test_streaming_session_concatenates_0_5s_chunks() -> None:
    engine = MockASREngine()
    engine.load()
    session = StreamingSession(
        StreamingConfig(
            language="ko",
            step_seconds=0.5,
            min_audio_seconds=0.5,
            max_window_seconds=10.0,
            silence_commit_seconds=1.5,
        )
    )

    # First 0.25s -> not enough for 0.5s trigger
    session.append_pcm_bytes(make_sine_pcm16(0.25))
    assert not session.should_infer()

    # Next 0.25s -> reaches 0.5s total
    session.append_pcm_bytes(make_sine_pcm16(0.25))
    assert session.should_infer()
    snap1 = session.snapshot_for_inference()
    assert snap1 is not None
    assert snap1.audio_16k.size == 8000
    assert not snap1.should_commit
    res1 = engine.transcribe(snap1.audio_16k, language="ko")
    payload1 = session.apply_result(snap1, res1)
    assert payload1 is not None
    assert payload1["type"] == "partial"
    assert payload1["window_seconds"] == 0.5

    # Next 0.5s -> concatenated buffer is 1.0s (16,000 samples)
    session.append_pcm_bytes(make_sine_pcm16(0.5))
    assert session.should_infer()
    snap2 = session.snapshot_for_inference()
    assert snap2 is not None
    assert snap2.audio_16k.size == 16000
    res2 = engine.transcribe(snap2.audio_16k, language="ko")
    payload2 = session.apply_result(snap2, res2)
    assert payload2 is not None
    assert payload2["window_seconds"] == 1.0

    # Next 0.5s -> concatenated buffer is 1.5s (24,000 samples)
    session.append_pcm_bytes(make_sine_pcm16(0.5))
    snap3 = session.snapshot_for_inference()
    assert snap3 is not None
    assert snap3.audio_16k.size == 24000


def test_streaming_session_silence_commit_preserves_concurrent_audio() -> None:
    engine = MockASREngine()
    engine.load()
    session = StreamingSession(
        StreamingConfig(
            language="ko",
            step_seconds=0.5,
            min_audio_seconds=0.5,
            silence_commit_seconds=1.0,
        )
    )

    session.append_pcm_bytes(make_sine_pcm16(0.5))
    session.append_pcm_bytes(make_silence_pcm16(1.0))

    snap = session.snapshot_for_inference()
    assert snap is not None
    assert snap.should_commit is True
    assert snap.commit_reason == "silence"
    assert snap.consumed_samples == 24000

    # Simulate 0.5s of new speech arriving WHILE GPU inference is running
    session.append_pcm_bytes(make_sine_pcm16(0.5))

    res = engine.transcribe(snap.audio_16k, language="ko")
    payload = session.apply_result(snap, res)
    assert payload is not None
    assert payload["type"] == "final"
    assert payload["committed_text"] == res.text
    # The newly arrived 0.5s must still be preserved in the buffer!
    assert session.buffer_seconds == pytest.approx(0.5, abs=1e-3)


def test_streaming_session_max_window_commit_and_reset_generation() -> None:
    engine = MockASREngine()
    engine.load()
    session = StreamingSession(
        StreamingConfig(
            language="ko",
            step_seconds=0.5,
            min_audio_seconds=0.5,
            max_window_seconds=2.0,
            silence_commit_seconds=0.0,
        )
    )

    session.append_pcm_bytes(make_sine_pcm16(2.0))
    snap = session.snapshot_for_inference()
    assert snap is not None
    assert snap.should_commit is True
    assert snap.commit_reason == "max_window"

    # Reset while snapshot is in flight -> stale result must be dropped
    session.reset()
    res = engine.transcribe(snap.audio_16k, language="ko")
    assert session.apply_result(snap, res) is None
    assert session.full_text == ""


def test_coordinator_latest_wins_under_slow_inference() -> None:
    async def run() -> None:
        engine = MockASREngine(delay_seconds=0.08)
        engine.load()
        session = StreamingSession(
            StreamingConfig(step_seconds=0.5, min_audio_seconds=0.5, silence_commit_seconds=0.0)
        )
        received: list[dict] = []

        async def send_json(msg: dict) -> None:
            received.append(msg)

        coord = StreamingCoordinator(session, engine, asyncio.Lock(), send_json)
        coord.start()
        try:
            # Rapidly feed four 0.5s chunks (total 2.0s) faster than inference time
            for _ in range(4):
                coord.feed_pcm_bytes(make_sine_pcm16(0.5))
                await asyncio.sleep(0.01)

            await coord.flush(finalize=True)
        finally:
            await coord.close()

        # Latest-wins: fewer calls than 4 chunks + flush, and final window reaches full 2.0s
        assert len(received) >= 1
        assert received[-1]["type"] == "final"
        assert received[-1]["finalized"] is True
        assert received[-1]["total_audio_seconds"] == pytest.approx(2.0, abs=0.01)

    asyncio.run(run())


def test_fastapi_endpoints_and_websocket_streaming() -> None:
    mock_engine = MockASREngine()
    settings = Settings(require_gpu=False, mock_engine=True, default_language="ko")
    app = create_app(settings=settings, engine=mock_engine)

    with TestClient(app) as client:
        # 1. Health check
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["defaults"]["step_seconds"] == 0.5
        assert body["defaults"]["silence_commit_seconds"] == 1.0

        # 1b. Built-in samples list
        samples_resp = client.get("/samples")
        assert samples_resp.status_code == 200
        assert "samples" in samples_resp.json()

        # 2. Web UI
        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "Cohere Transcribe 2" in ui_resp.text

        # 3. One-shot /transcribe WAV endpoint
        buf = io.BytesIO()
        t = np.linspace(0, 1.0, 16000, dtype=np.float32)
        sf.write(buf, 0.3 * np.sin(2 * np.pi * 440 * t), 16000, format="WAV")
        files = {"file": ("test.wav", buf.getvalue(), "audio/wav")}
        tr_resp = client.post("/transcribe", files=files, data={"language": "auto", "transcript_mode": "clean"})
        assert tr_resp.status_code == 200
        tr_json = tr_resp.json()
        assert tr_json["language"] == "auto"
        assert tr_json["transcript_mode"] == "clean"
        assert tr_json["audio_seconds"] == pytest.approx(1.0, abs=0.01)

        # 4. WebSocket 0.5s chunk streaming
        mock_engine.calls.clear()
        with client.websocket_connect("/ws/transcribe?language=ko&step_sec=0.5&silence_commit_sec=0") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["config"]["step_seconds"] == 0.5

            # Send 1st 0.5s chunk -> expect partial for 0.5s
            ws.send_bytes(make_sine_pcm16(0.5))
            msg1 = ws.receive_json()
            assert msg1["type"] == "partial"
            assert msg1["window_seconds"] == pytest.approx(0.5, abs=0.01)

            # Send 2nd 0.5s chunk -> expect partial for concatenated 1.0s
            ws.send_bytes(make_sine_pcm16(0.5))
            msg2 = ws.receive_json()
            assert msg2["type"] == "partial"
            assert msg2["window_seconds"] == pytest.approx(1.0, abs=0.01)

            # Update config dynamically
            ws.send_text(json.dumps({"type": "config", "language": "auto", "transcript_mode": "clean"}))
            cfg_msg = ws.receive_json()
            assert cfg_msg["type"] == "config_updated"
            assert cfg_msg["config"]["language"] == "auto"
            assert cfg_msg["config"]["transcript_mode"] == "clean"

            # Finalize
            ws.send_text(json.dumps({"type": "finalize"}))
            fin_msg = ws.receive_json()
            assert fin_msg["type"] == "final"
            assert fin_msg["finalized"] is True
            assert fin_msg["committed_text"] != ""

            # Reset
            ws.send_text(json.dumps({"type": "reset"}))
            rst_msg = ws.receive_json()
            assert rst_msg["type"] == "reset"
            assert rst_msg["text"] == ""

        # Verify engine actually received concatenated 0.5s -> 1.0s audio
        assert [c.audio_seconds for c in mock_engine.calls[:2]] == [0.5, 1.0]


def test_require_gpu_rejects_cpu_device_config() -> None:
    settings = Settings(device="cpu", require_gpu=True)
    engine = CohereTranscribe2Engine(settings)
    # Only verify if torch is installed; otherwise ImportError is expected before GPU check
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch not installed in lightweight test environment")
    with pytest.raises(RuntimeError, match="GPU mode is enabled"):
        engine.load()
