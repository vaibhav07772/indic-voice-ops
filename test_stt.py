import os
import numpy as np
from gtts import gTTS
from faster_whisper.audio import decode_audio

from voice_ops.db import init_db
from voice_ops.stt_engine import STTEngine

init_db()

AUDIO_FILE = "test_audio.mp3"
LANGUAGE = "hi"  # "mr" for Marathi

# 1. Agar audio file nahi hai to gTTS se Hindi speech bana lo
if not os.path.exists(AUDIO_FILE):
    print("Generating Hindi test audio using gTTS...")
    tts = gTTS(text="नमस्ते, यह इंडिक वॉइस ऑप्स प्रोजेक्ट का टेस्ट ऑडियो है।", lang="hi")
    tts.save(AUDIO_FILE)
    print(f"Saved: {AUDIO_FILE}")

print("Loading STT engine (first time model download ho sakta hai)...")
engine = STTEngine()  # default small, int8

print("Decoding audio...")
# faster-whisper ka apna decoder (PyAV based) — WAV/MP3/M4A sab handle karta hai aur 16k mono return karta hai
audio = decode_audio(AUDIO_FILE, sampling_rate=16000)

print("Transcribing...")
res = engine.transcribe(audio, language=LANGUAGE, sr=16000)

print("\n--- RESULT ---")
for k in ["text", "language", "confidence", "avg_logprob", "no_speech_prob",
          "compression_ratio", "duration", "stt_ms", "rtf", "cache_hit", "stt_model"]:
    print(f"{k}: {res[k]}")

print("\nRunning again to test cache...")
res2 = engine.transcribe(audio, language=LANGUAGE, sr=16000)
print("cache_hit:", res2["cache_hit"], "stt_ms:", res2["stt_ms"])