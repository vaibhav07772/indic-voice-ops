import json
import time
import numpy as np
from fastapi import FastAPI, WebSocket
from starlette.websockets import WebSocketDisconnect

from voice_ops.db import init_db, log_voice_run
from voice_ops.stt_engine import STTEngine
from voice_ops.guardrails import check_injection, detect_pii, mask_pii

# Optional WebRTC VAD (agar installed na ho to energy VAD fallback chalega)
try:
    import webrtcvad
    VAD_AVAILABLE = True
except Exception:
    VAD_AVAILABLE = False

app = FastAPI(title="Indic VoiceOps Streaming STT")
init_db()

stt_engine = STTEngine()
vad = webrtcvad.Vad(2) if VAD_AVAILABLE else None

SAMPLE_RATE = 16000
FRAME_MS = 32
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)      # 512 samples
FRAME_BYTES = FRAME_SAMPLES * 2                         # 1024 bytes (int16)
SILENCE_FRAMES_TO_END = 15                              # ~480ms silence


def is_speech_frame(frame_bytes: bytes, frame_f32: np.ndarray) -> bool:
    if VAD_AVAILABLE and vad is not None:
        try:
            return vad.is_speech(frame_bytes, SAMPLE_RATE)
        except Exception:
            pass
    # Energy-based fallback
    energy = float(np.sqrt(np.mean(frame_f32 ** 2)))
    return energy > 0.015


@app.get("/health")
def health():
    return {
        "status": "ok",
        "vad": "webrtcvad" if VAD_AVAILABLE else "energy-fallback",
        "sample_rate": SAMPLE_RATE,
        "frame_ms": FRAME_MS,
    }


@app.websocket("/ws/stt")
async def ws_stt(ws: WebSocket):
    await ws.accept()
    language = ws.query_params.get("lang", "hi")

    speech_frames = []
    silence_count = 0
    in_speech = False
    speech_start_ts = None
    stream_start_ts = time.time()

    try:
        while True:
            msg = await ws.receive()

            # Graceful end signal from client
            if msg.get("type") == "websocket.disconnect":
                break
            text_msg = msg.get("text")
            if text_msg == "END":
                if speech_frames:
                    await _flush_and_send(ws, speech_frames, language, speech_start_ts, stream_start_ts)
                break

            data = msg.get("bytes")
            if not data:
                continue

            # Process 32ms chunks
            for i in range(0, len(data) - FRAME_BYTES + 1, FRAME_BYTES):
                frame = data[i:i + FRAME_BYTES]
                frame_f32 = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0

                speech = is_speech_frame(frame, frame_f32)

                if speech:
                    if not in_speech:
                        in_speech = True
                        speech_start_ts = time.time()
                    silence_count = 0
                    speech_frames.append(frame)
                elif in_speech:
                    silence_count += 1
                    speech_frames.append(frame)
                    if silence_count >= SILENCE_FRAMES_TO_END:
                        await _flush_and_send(ws, speech_frames, language, speech_start_ts, stream_start_ts)
                        speech_frames = []
                        silence_count = 0
                        in_speech = False
                        speech_start_ts = None

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
        except Exception:
            pass
    finally:
        await ws.close()


async def _flush_and_send(ws: WebSocket, frames, language, speech_start_ts, stream_start_ts):
    raw = b"".join(frames)
    audio_f32 = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    ttft_ms = int(((speech_start_ts or stream_start_ts) - stream_start_ts) * 1000)
    res = stt_engine.transcribe(audio_f32, language=language, sr=SAMPLE_RATE)

    text = res.get("text", "")
    inj_flag, inj_reason = check_injection(text)
    pii = detect_pii(text)
    safe_text = mask_pii(text) if pii else text

    payload = {
        "type": "final",
        "text": safe_text,
        "raw_text": text,
        "language": res.get("language", language),
        "confidence": res.get("confidence"),
        "avg_logprob": res.get("avg_logprob"),
        "no_speech_prob": res.get("no_speech_prob"),
        "stt_ms": res.get("stt_ms"),
        "rtf": res.get("rtf"),
        "ttft_ms": ttft_ms,
        "cache_hit": res.get("cache_hit"),
        "pii_masked": pii,
        "blocked": bool(inj_flag),
        "block_reason": inj_reason if inj_flag else None,
    }
    await ws.send_text(json.dumps(payload, ensure_ascii=False))