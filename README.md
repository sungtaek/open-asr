# Cohere Transcribe 2 — FastAPI GPU 실시간 스트리밍 ASR

**Cohere Transcribe 2 (`CohereLabs/cohere-transcribe-2.0` / `2.0-nano`)** 전체 음원 기반 ASR 모델을 **GPU 모드**에서 구동하고, **0.5초 단위로 들어오는 스트리밍 음원을 누적·결합하여 재호출**하는 FastAPI 기반 실시간 음성 인식 서버입니다.

---

## 동작 원리

```text
[마이크 / CLI 클라이언트]
   │  0.5s PCM16 청크 전송 (16kHz mono, 16,000 bytes)
   ▼
[FastAPI WebSocket: /ws/transcribe]
   ├─ StreamingSession: 0.5s마다 누적 버퍼 결합 (0.5s → 1.0s → 1.5s → ...)
   ├─ Latest-Wins 스케줄러: 추론이 지연되어도 stale 요청을 쌓지 않고 항상 최신 결합 버퍼로 추론
   ├─ 자동 확정 (Commit):
   │    • 무음 구간(기본 1.0s) 감지 시 현재 발화 확정(final) 후 버퍼 초기화
   │    • 최대 윈도우(기본 25s, Cohere 내부 35s 청킹 미만) 도달 시 롤링 확정
   │    • 추론 중 도착한 신규 오디오는 버리지 않고 다음 윈도우로 유지
   ▼
[CohereTranscribe2Engine (NVIDIA CUDA / Mac Apple Silicon MPS)]
   • AutoModelForSpeechSeq2Seq + processor.apply_transcription_request(...)
   • ASR_DEVICE=auto: CUDA 우선 → Mac M4 등 Apple Silicon MPS 자동 선택
   • RTX 2060(Turing) & Mac MPS에서는 float16, CUDA Ampere+에서는 bfloat16 자동 선택
   • 단일 GPU asyncio.Lock + asyncio.to_thread로 이벤트 루프 블로킹 방지
```

---

## 요구 사항 & 설치

- **Python 3.11+** (Cohere Transcribe 2 공식 요구 사항)
- **NVIDIA GPU + CUDA 드라이버**
- **`transformers >= 5.27.0`** (`cohere_asr_v2` 네이티브 지원)
- **디스크 여유 공간**: PyTorch(CUDA) + 모델 가중치(`2.0` 약 4.3GB / `2.0-nano` 약 0.9GB) 설치를 위해 **최소 8~10GB 이상** 권장

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **RTX 2060 12GB 등 Turing GPU 참고**
> - `ASR_DTYPE=auto`(기본값)는 GPU의 `bfloat16` 하드웨어 지원 여부를 확인해 Turing에서는 `float16`, Ampere 이상에서는 `bfloat16`을 자동 선택합니다.
> - 더 짧은 0.5초 재호출 지연 시간(초저지연)이 필요하면 경량 모델인 `ASR_MODEL_ID=CohereLabs/cohere-transcribe-2.0-nano`(450M)을 권장합니다.

---

## 실행 방법

### 1) GPU 서버 실행 (기본)

```bash
./run_server.sh
```

또는 환경 변수를 지정해 실행:

```bash
# 기본 2B 모델 (GPU 필수, 0.5초 단위)
ASR_MODEL_ID=CohereLabs/cohere-transcribe-2.0 \
ASR_DEVICE=cuda \
ASR_REQUIRE_GPU=true \
ASR_DEFAULT_LANGUAGE=ko \
ASR_STEP_SECONDS=0.5 \
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

경량 Nano 모델(450M)로 더 빠르게 실행:

```bash
ASR_MODEL_ID=CohereLabs/cohere-transcribe-2.0-nano ./run_server.sh
```

UI/프로토콜만 모델 없이 가볍게 테스트(Mock 모드):

```bash
ASR_MOCK_ENGINE=true ASR_REQUIRE_GPU=false .venv/bin/uvicorn app.main:app --port 8000
```

### 2) 브라우저 실시간 테스트 UI

서버 실행 후 브라우저에서 `http://localhost:8000` 접속:
- **마이크 스트리밍 시작**: 브라우저 마이크를 16kHz PCM16 0.5초 청크로 전송하며 실시간 인식 확인
- **오디오 파일 0.5초 스트리밍 테스트**: 로컬 `.wav`/`.mp3` 파일을 실제 스트리밍처럼 0.5초씩 잘라 전송

### 3) Python CLI 스트리밍 테스트 클라이언트

```bash
.venv/bin/python scripts/stream_client.py sample.wav \
  --url ws://127.0.0.1:8000/ws/transcribe \
  --language ko \
  --chunk-sec 0.5 \
  --realtime
```

---

## API 명세

| 엔드포인트 | 설명 |
| --- | --- |
| `GET /` | 브라우저 실시간 마이크/파일 스트리밍 테스트 UI |
| `GET /health` | 모델 로드 상태, GPU 이름, VRAM 사용량, 기본 설정 확인 |
| `POST /transcribe` | 오디오 파일(`file`, `language`, `transcript_mode`, `word_timestamps`) 단건 전사 |
| `WS /ws/transcribe` | 실시간 PCM 스트리밍 WebSocket |

### WebSocket 쿼리 파라미터 (`/ws/transcribe`)

- `language`: `ko`, `en`, `ja`, `zh`, `ar`, `de`, `el`, `es`, `fr`, `it`, `nl`, `pl`, `pt`, `vi`, 또는 `auto` (초기 3~4초 미만 스트리밍에서는 명시적 언어 지정 권장)
- `transcript_mode`: `verbatim`(기본, 추임새 포함) | `clean`(정제)
- `step_sec`: 재호출 주기 (기본 `0.5`)
- `min_audio_sec`: 최소 누적 길이 (기본 `0.5`)
- `max_window_sec`: 최대 누적 윈도우 (기본 `25.0`, 최대 `35.0`)
- `silence_commit_sec`: 발화 후 무음 자동 확정 시간 (기본 `1.0`, `0`이면 비활성화)
- `sample_rate`: 입력 PCM 샘플레이트 (기본 `16000`, 다르면 자동 리샘플링)
- `pcm_format`: `int16`(기본, little-endian) | `float32`
- `word_timestamps`: `false`(기본) | `true` (10ms 단어 타임스탬프 반환)

### WebSocket 제어 메시지 (Client → Server JSON)

- `{"type": "flush"}` — 현재 버퍼 즉시 전사 및 확정(`final`)
- `{"type": "finalize"}` — 잔여 버퍼 전사·확정(`finalized: true`)
- `{"type": "reset"}` — 누적 텍스트 및 오디오 버퍼 초기화
- `{"type": "config", "language": "en", "transcript_mode": "clean", "step_sec": 0.5}` — 세션 중 동적 설정 변경

### WebSocket 응답 메시지 (Server → Client JSON)

```json
{
  "type": "partial",
  "text": "안녕하세요 실시간 음성 인식 테스트",
  "committed_text": "안녕하세요",
  "partial_text": "실시간 음성 인식 테스트",
  "segment_text": "실시간 음성 인식 테스트",
  "buffer_seconds": 2.5,
  "window_seconds": 2.5,
  "total_audio_seconds": 6.0,
  "inference_ms": 135.4,
  "rtf": 0.0542,
  "revision": 5,
  "language": "ko",
  "transcript_mode": "verbatim"
}
```

---

## 테스트 실행

```bash
.venv/bin/pytest -v
```
