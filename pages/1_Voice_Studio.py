import io
import os
import tempfile

import numpy as np
import streamlit as st
from gtts import gTTS
from faster_whisper.audio import decode_audio

from voice_ops.db import init_db
from voice_ops.model_registry import seed_registry, get_production_model
from voice_ops.stt_engine import STTEngine
from voice_ops.voice_pipeline import VoicePipeline

init_db()
seed_registry()

st.set_page_config(page_title="Voice Studio — Indic VoiceOps", page_icon="🎤", layout="wide")
st.markdown("""
<style>
  .main { background-color: #0B0F1A; }
  [data-testid="stSidebar"] { background-color: #0A0E18; }
  .badge-high { background:#052E1A; color:#22C55E; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; }
  .badge-low  { background:#2E0A0A; color:#EF4444; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; }
  .badge-warn { background:#2E1F0A; color:#F59E0B; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 🎤 Voice Studio — Hindi / Marathi Speech-to-Text")
prod = get_production_model()
st.caption(
    f"Production STT: `{prod['model_id'] if prod else 'unknown'}` · "
    "Confidence fallback · Voice guardrails · Audio cache · HITL"
)


@st.cache_resource
def load_engine():
    return STTEngine()


engine = load_engine()


def tts_callback(text, language="hi"):
    lang_code = language if language in ("hi", "mr", "en") else "hi"
    tts = gTTS(text=text, lang=lang_code)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    return buf.getvalue()


def llm_callback(text):
    """Optional LLM reply; uses Groq via LiteLLM if key present, else echo fallback."""
    try:
        import os
        if os.getenv("GROQ_API_KEY"):
            import litellm
            resp = litellm.completion(
                model="groq/openai/gpt-oss-120b",
                messages=[{"role": "user", "content": text}],
                timeout=30,
            )
            return resp.choices[0].message.content or ""
    except Exception:
        pass
    return f"Aapne kaha: {text}"


pipeline = VoicePipeline(engine, llm_fn=llm_callback, tts_fn=tts_callback)

c1, c2, c3 = st.columns(3)
with c1:
    language = st.selectbox(
        "Language",
        ["hi", "mr", "en"],
        format_func=lambda x: {"hi": "Hindi", "mr": "Marathi", "en": "English"}[x],
    )
with c2:
    want_llm = st.checkbox("Send transcript to LLM", value=False)
with c3:
    want_tts = st.checkbox("Speak reply (TTS)", value=False)

st.markdown("---")

tab_mic, tab_sample, tab_tts = st.tabs(
    ["🎙️ Mic / Upload Audio", "📁 Use Existing Sample", "⌨️ Generate Test Audio (gTTS)"]
)

audio_bytes_to_process = None

with tab_mic:
    audio_file = st.audio_input("Record Hindi / Marathi / English speech")
    if audio_file is not None:
        audio_bytes_to_process = audio_file.getvalue()

with tab_sample:
    samples = [
        f for f in os.listdir(".")
        if f.endswith((".mp3", ".wav", ".m4a"))
    ]
    if samples:
        sample_choice = st.selectbox("Select sample file", samples)
        if st.button("Use this sample", width="stretch"):
            with open(sample_choice, "rb") as f:
                audio_bytes_to_process = f.read()
    else:
        st.info("No sample audio files found. Generate one in the next tab.")

with tab_tts:
    test_text = st.text_area(
        "Text to synthesize (for testing STT pipeline)",
        value="भारत की राजधानी क्या है?",
        height=90,
    )
    if st.button("Generate & Process", width="stretch"):
        tts = gTTS(text=test_text, lang=language)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        audio_bytes_to_process = buf.getvalue()

if audio_bytes_to_process:
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes_to_process)
            tmp_path = tmp.name

        audio_np = decode_audio(tmp_path, sampling_rate=16000)

        with st.spinner("Running Voice Pipeline..."):
            res = pipeline.run(
                audio_np,
                language=language,
                sr=16000,
                want_llm=want_llm or want_tts,
                want_tts=want_tts,
            )

        st.markdown("### 📝 Transcript")
        st.write(res.get("transcript") or "_(empty)_")

        conf = res["stt"].get("confidence", "low")
        badge = f'<span class="badge-{conf}">{conf.upper()} CONFIDENCE</span>'
        if res.get("blocked"):
            badge += ' <span class="badge-low">BLOCKED</span>'
        if res.get("stt", {}).get("cache_hit"):
            badge += ' <span class="badge-warn">CACHE HIT</span>'
        st.markdown(badge, unsafe_allow_html=True)

        if res.get("blocked"):
            st.error(f"Blocked reason: {res.get('reason')}")
        if res.get("pii_masked"):
            st.warning(f"PII detected & masked: {', '.join(res['pii_masked'])}")

        if res.get("llm_response"):
            st.markdown("### 💬 LLM Response")
            st.write(res["llm_response"])

        if res.get("audio_out"):
            st.audio(res["audio_out"], format="audio/mp3")

        st.markdown("---")
        st.markdown("### ⏱️ Stage Latencies")
        lat = res.get("stage_latencies", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("STT", f"{lat.get('stt_ms', 0)} ms")
        m2.metric("Guardrail", f"{lat.get('guardrail_ms', 0)} ms")
        m3.metric("LLM", f"{lat.get('llm_ms', 0)} ms")
        m4.metric("Total", f"{lat.get('total_ms', 0)} ms")

        st.caption(
            f"RTF: {res['stt'].get('rtf', 0):.2f} · "
            f"avg_logprob: {res['stt'].get('avg_logprob', 0):.2f} · "
            f"Intent: {res.get('intent', {}).get('intent', '—') if res.get('intent') else '—'} · "
            f"Trace ID: `{res.get('trace_id')}`"
        )
    except Exception as e:
        st.error(f"Processing failed: {e}")