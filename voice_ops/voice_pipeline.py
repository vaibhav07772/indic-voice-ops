import json
import time
import uuid
from datetime import datetime

from voice_ops.db import log_voice_run
from voice_ops.guardrails import (
    check_injection,
    detect_pii,
    mask_pii,
    check_low_confidence,
    classify_intent_and_risk,
)

# Reference cloud STT price: $0.006 per audio minute (cost avoided calculation ke liye)
CLOUD_STT_PER_MINUTE_USD = 0.006


class VoicePipeline:
    """
    End-to-end voice pipeline:
    Audio -> STT -> Confidence Check -> Guardrails -> Intent/Risk -> HITL / LLM -> TTS -> Log
    """

    def __init__(self, stt_engine, llm_fn=None, fallback_stt_fn=None, tts_fn=None):
        self.stt = stt_engine
        self.llm_fn = llm_fn
        self.fallback_stt_fn = fallback_stt_fn
        self.tts_fn = tts_fn

    def run(self, audio, language="hi", sr=16000, want_llm=False, want_tts=False):
        trace_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()
        total_start = time.time()

        # --- 1. STT ---
        stt_out = self.stt.transcribe(audio, language=language, sr=sr)
        used_fallback_stt = False

        # --- 2. Confidence-aware fallback ---
        if stt_out["confidence"] == "low" and self.fallback_stt_fn:
            fb = self.fallback_stt_fn(audio, language)
            if fb and fb.get("text"):
                stt_out = fb
                stt_out["confidence"] = "medium"
                used_fallback_stt = True

        transcript_raw = (stt_out.get("text") or "").strip()
        duration = stt_out.get("duration", 0.0)
        cost_avoided = (duration / 60.0) * CLOUD_STT_PER_MINUTE_USD

        # --- 3. Low-confidence / hallucination check ---
        guard_start = time.time()
        low_conf, low_reason = check_low_confidence(
            transcript_raw,
            stt_out.get("avg_logprob"),
            stt_out.get("no_speech_prob"),
            stt_out.get("compression_ratio"),
        )

        def _finish_blocked(reason, intent="blocked", risk="high", pii_found=None):
            g_ms = int((time.time() - guard_start) * 1000)
            tot_ms = int((time.time() - total_start) * 1000)
            log_voice_run(
                timestamp=timestamp,
                trace_id=trace_id,
                language=language,
                audio_seconds=duration,
                audio_hash=stt_out.get("audio_hash"),
                stt_model=stt_out.get("stt_model"),
                transcript=transcript_raw,
                confidence=stt_out.get("confidence"),
                avg_logprob=stt_out.get("avg_logprob"),
                no_speech_prob=stt_out.get("no_speech_prob"),
                compression_ratio=stt_out.get("compression_ratio"),
                rtf=stt_out.get("rtf"),
                stt_ms=stt_out.get("stt_ms", 0),
                guardrail_ms=g_ms,
                llm_ms=0,
                tts_ms=0,
                total_ms=tot_ms,
                status="blocked",
                verdict="pending_approval" if reason == "human_approval_required" else "blocked",
                block_reason=reason,
                pii_masked=json.dumps(pii_found or []),
                intent=intent,
                risk_level=risk,
                cache_hit=int(stt_out.get("cache_hit", False)),
                llm_response="",
                cost_avoided=cost_avoided,
            )
            return {
                "blocked": True,
                "reason": reason,
                "transcript": transcript_raw,
                "pii_masked": pii_found or [],
                "stt": stt_out,
                "stage_latencies": {
                    "stt_ms": stt_out.get("stt_ms", 0),
                    "guardrail_ms": g_ms,
                    "total_ms": tot_ms,
                },
                "trace_id": trace_id,
            }

        if low_conf:
            return _finish_blocked(f"low_confidence: {low_reason}", intent="unknown", risk="medium")

        # --- 4. Injection Guardrail ---
        is_inj, inj_reason = check_injection(transcript_raw)
        if is_inj:
            return _finish_blocked(f"voice_injection: {inj_reason}", intent="injection", risk="high")

        # --- 5. PII Masking ---
        pii_found = detect_pii(transcript_raw)
        transcript_safe = mask_pii(transcript_raw) if pii_found else transcript_raw

        # --- 6. Intent + Risk ---
        intent_info = classify_intent_and_risk(transcript_safe)
        guard_ms = int((time.time() - guard_start) * 1000)

        # --- 7. HITL for high-risk actions ---
        if intent_info["risk"] == "high":
            return _finish_blocked(
                "human_approval_required",
                intent=intent_info["intent"],
                risk=intent_info["risk"],
                pii_found=pii_found,
            )

        # --- 8. Optional LLM ---
        llm_response = ""
        llm_ms = 0
        if want_llm and self.llm_fn and intent_info["intent"] != "transcribe_only":
            llm_start = time.time()
            try:
                llm_response = self.llm_fn(transcript_safe) or ""
            except Exception as e:
                llm_response = f"[LLM error: {e}]"
            llm_ms = int((time.time() - llm_start) * 1000)

        # --- 9. Optional TTS ---
        audio_out = None
        tts_ms = 0
        if want_tts and self.tts_fn and llm_response:
            tts_start = time.time()
            try:
                audio_out = self.tts_fn(llm_response, language=language)
            except Exception:
                audio_out = None
            tts_ms = int((time.time() - tts_start) * 1000)

        total_ms = int((time.time() - total_start) * 1000)

        # --- 10. Log success ---
        log_voice_run(
            timestamp=timestamp,
            trace_id=trace_id,
            language=language,
            audio_seconds=duration,
            audio_hash=stt_out.get("audio_hash"),
            stt_model=stt_out.get("stt_model"),
            transcript=transcript_safe,
            confidence=stt_out.get("confidence"),
            avg_logprob=stt_out.get("avg_logprob"),
            no_speech_prob=stt_out.get("no_speech_prob"),
            compression_ratio=stt_out.get("compression_ratio"),
            rtf=stt_out.get("rtf"),
            stt_ms=stt_out.get("stt_ms", 0),
            guardrail_ms=guard_ms,
            llm_ms=llm_ms,
            tts_ms=tts_ms,
            total_ms=total_ms,
            status="success",
            verdict="fallback" if used_fallback_stt else "ok",
            block_reason=None,
            pii_masked=json.dumps(pii_found),
            intent=intent_info["intent"],
            risk_level=intent_info["risk"],
            cache_hit=int(stt_out.get("cache_hit", False)),
            llm_response=llm_response,
            cost_avoided=cost_avoided,
        )

        return {
            "blocked": False,
            "transcript": transcript_safe,
            "transcript_raw": transcript_raw,
            "pii_masked": pii_found,
            "intent": intent_info,
            "llm_response": llm_response,
            "audio_out": audio_out,
            "stt": stt_out,
            "stage_latencies": {
                "stt_ms": stt_out.get("stt_ms", 0),
                "guardrail_ms": guard_ms,
                "llm_ms": llm_ms,
                "tts_ms": tts_ms,
                "total_ms": total_ms,
            },
            "trace_id": trace_id,
        }