import hashlib
import os
import time
import numpy as np
from datetime import datetime
from faster_whisper import WhisperModel
import os
try:
    import streamlit as st
    for k, v in st.secrets.items():
        os.environ.setdefault(str(k), str(v))
except Exception:
    pass

from voice_ops.db import get_cached_audio, save_audio_cache

DEFAULT_MODEL = os.getenv("STT_MODEL_PATH", os.getenv("STT_MODEL_SIZE", "small"))


class STTEngine:
    """
    Wrapper around faster-whisper:
    - int8 / CPU-friendly
    - confidence metrics (avg_logprob, no_speech_prob, compression_ratio, RTF)
    - audio hash caching (same audio dobara aaye to STT skip)
    """

    def __init__(self, model_path=None, device="cpu", compute_type="int8"):
        self.model_path = model_path or DEFAULT_MODEL
        self.device = device
        self.compute_type = compute_type
        self.model = WhisperModel(
            self.model_path,
            device=self.device,
            compute_type=self.compute_type,
        )

    @staticmethod
    def audio_hash(audio: np.ndarray) -> str:
        audio = audio.astype(np.float32)
        return hashlib.sha256(audio.tobytes()).hexdigest()

    def transcribe(self, audio: np.ndarray, language: str = "hi", sr: int = 16000, use_cache: bool = True):
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        audio_hash = self.audio_hash(audio)

        # Cache check
        if use_cache:
            cached = get_cached_audio(audio_hash)
            if cached:
                return {
                    "text": cached["transcript"],
                    "language": cached["language"],
                    "avg_logprob": cached["avg_logprob"],
                    "no_speech_prob": 0.0,
                    "compression_ratio": 1.0,
                    "duration": len(audio) / sr if sr else 0.0,
                    "stt_ms": 5,
                    "rtf": 0.0,
                    "confidence": cached["confidence"],
                    "audio_hash": audio_hash,
                    "cache_hit": True,
                    "stt_model": cached["stt_model"],
                }

        start = time.time()
        segments, info = self.model.transcribe(
            audio,
            language=language,
            beam_size=1,
            vad_filter=True,
        )
        segs = list(segments)

        text = " ".join(s.text.strip() for s in segs).strip()
        avg_logprob = (
            sum(s.avg_logprob for s in segs) / len(segs) if segs else -999.0
        )
        no_speech_prob = max((s.no_speech_prob for s in segs), default=1.0)
        compression_ratio = max((s.compression_ratio for s in segs), default=0.0)

        elapsed = time.time() - start
        duration = len(audio) / sr if sr else 0.0
        rtf = (elapsed / duration) if duration else 0.0

        confidence = (
            "high"
            if (
                avg_logprob > -0.7
                and no_speech_prob < 0.45
                and compression_ratio < 2.4
            )
            else "low"
        )

        result = {
            "text": text,
            "language": getattr(info, "language", language),
            "avg_logprob": avg_logprob,
            "no_speech_prob": no_speech_prob,
            "compression_ratio": compression_ratio,
            "duration": duration,
            "stt_ms": int(elapsed * 1000),
            "rtf": rtf,
            "confidence": confidence,
            "audio_hash": audio_hash,
            "cache_hit": False,
            "stt_model": str(self.model_path),
        }

        if text:
            save_audio_cache(
                audio_hash,
                text,
                result["language"],
                result["stt_model"],
                confidence,
                avg_logprob,
            )

        return result