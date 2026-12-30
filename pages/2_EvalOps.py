import pandas as pd
import plotly.express as px
import streamlit as st

from voice_ops.db import get_conn, init_db
from voice_ops.model_registry import seed_registry, get_registry

init_db()
seed_registry()

st.set_page_config(page_title="EvalOps — Indic VoiceOps", page_icon="📊", layout="wide")
st.markdown("""
<style>
  .main { background-color: #0B0F1A; }
  [data-testid="stSidebar"] { background-color: #0A0E18; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 📊 EvalOps — Speech Quality & Reliability")
st.caption("WER · CER · RTF · P95 Latency · Hallucination Rate · Per-Language Breakdown")

conn = get_conn()
df = pd.read_sql_query("SELECT * FROM voice_runs ORDER BY timestamp DESC LIMIT 2000", conn)
conn.close()

# 1. Model evaluation table (registry)
st.markdown("### 🧪 Model Benchmark Table (Registry)")
reg = get_registry()
if reg:
    reg_df = pd.DataFrame(reg)[["model_id", "language", "model_type", "wer", "cer", "rtf", "p95_ms", "status"]]
    st.dataframe(reg_df, width="stretch")
else:
    st.info("Registry empty.")

st.markdown("---")

# 2. Runtime reliability from DB
total = len(df)
if total == 0:
    st.info("No runs yet. Run a few tests in Voice Studio first.")
    st.stop()

success = int((df["status"] == "success").sum())
blocked = int((df["status"] == "blocked").sum())
cache_hit_rate = float(df["cache_hit"].mean() * 100)
low_conf = int((df["confidence"] == "low").sum())
empty_rate = float((df["transcript"].fillna("").str.strip() == "").mean() * 100)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total Runs", total)
m2.metric("Success Rate", f"{success/total*100:.1f}%")
m3.metric("Blocked / HITL", blocked)
m4.metric("Cache Hit Rate", f"{cache_hit_rate:.1f}%")
m5.metric("Empty Transcript Rate", f"{empty_rate:.1f}%")

st.markdown("---")
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🌐 Per-Language Breakdown")
    lang_agg = df.groupby("language").agg(
        runs=("id", "count"),
        avg_stt_ms=("stt_ms", "mean"),
        avg_rtf=("rtf", "mean"),
        avg_logprob=("avg_logprob", "mean"),
        low_conf=("confidence", lambda s: (s == "low").sum()),
        blocked=("status", lambda s: (s == "blocked").sum()),
    ).reset_index()
    st.dataframe(lang_agg, width="stretch")

with col2:
    st.markdown("### ⏱️ Latency Percentiles (STT ms)")
    stt_vals = df["stt_ms"].dropna()
    if len(stt_vals) > 0:
        p50 = stt_vals.quantile(0.5)
        p95 = stt_vals.quantile(0.95)
        max_v = stt_vals.max()
        st.metric("P50", f"{p50:.0f} ms")
        st.metric("P95", f"{p95:.0f} ms")
        st.metric("Max", f"{max_v:.0f} ms")

st.markdown("---")
st.markdown("### 📈 Confidence & Verdict Distribution")
c1, c2 = st.columns(2)
with c1:
    fig_conf = px.pie(
        df, names="confidence", title="Confidence Distribution",
        color_discrete_sequence=["#22C55E", "#EF4444", "#F59E0B"],
    )
    fig_conf.update_layout(paper_bgcolor="#0B0F1A", plot_bgcolor="#0B0F1A", font=dict(color="#E5E7EB"))
    st.plotly_chart(fig_conf, width="stretch")

with c2:
    verdict_counts = df["verdict"].fillna("unknown").value_counts().reset_index()
    verdict_counts.columns = ["verdict", "count"]
    fig_v = px.bar(
        verdict_counts, x="verdict", y="count", title="Verdict Distribution",
        color="verdict", color_discrete_sequence=["#22C55E", "#EF4444", "#F59E0B", "#6366F1"],
    )
    fig_v.update_layout(paper_bgcolor="#0B0F1A", plot_bgcolor="#0B0F1A", font=dict(color="#E5E7EB"))
    st.plotly_chart(fig_v, width="stretch")

st.markdown("---")
st.markdown("### 📉 RTF vs STT Latency (scatter)")
plot_df = df.dropna(subset=["rtf", "stt_ms"])
if len(plot_df) > 0:
    fig_s = px.scatter(
        plot_df, x="rtf", y="stt_ms", color="confidence", hover_data=["language", "transcript"],
        title="RTF vs STT Latency",
    )
    fig_s.update_layout(paper_bgcolor="#0B0F1A", plot_bgcolor="#0B0F1A", font=dict(color="#E5E7EB"))
    st.plotly_chart(fig_s, width="stretch")