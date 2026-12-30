import json
import pandas as pd
import plotly.express as px
import streamlit as st

from voice_ops.db import get_conn, init_db

init_db()

st.set_page_config(page_title="Voice Traces — Indic VoiceOps", page_icon="🔍", layout="wide")
st.markdown("""
<style>
  .main { background-color: #0B0F1A; }
  [data-testid="stSidebar"] { background-color: #0A0E18; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 🔍 Voice Trace Explorer")
st.caption("Every voice request trace — stage latencies, confidence, cache, guardrails, HITL")

conn = get_conn()
df = pd.read_sql_query("SELECT * FROM voice_runs ORDER BY timestamp DESC LIMIT 1000", conn)
conn.close()

if df.empty:
    st.info("No traces yet. Go to Voice Studio and run a test.")
    st.stop()

c1, c2, c3 = st.columns(3)
with c1:
    lang_filter = st.selectbox("Language", ["All"] + sorted(df["language"].dropna().unique().tolist()))
with c2:
    status_filter = st.selectbox("Status", ["All"] + sorted(df["status"].dropna().unique().tolist()))
with c3:
    verdict_filter = st.selectbox("Verdict", ["All"] + sorted(df["verdict"].fillna("unknown").unique().tolist()))

if lang_filter != "All":
    df = df[df["language"] == lang_filter]
if status_filter != "All":
    df = df[df["status"] == status_filter]
if verdict_filter != "All":
    df = df[df["verdict"].fillna("unknown") == verdict_filter]

st.markdown(f"### Showing {len(df)} traces")
cols = [
    "timestamp", "language", "transcript", "confidence", "status", "verdict",
    "block_reason", "intent", "risk_level", "stt_ms", "guardrail_ms",
    "total_ms", "rtf", "cache_hit", "cost_avoided", "trace_id",
]
show_cols = [c for c in cols if c in df.columns]
st.dataframe(df[show_cols], width="stretch")

st.markdown("---")
st.markdown("### ⏱️ Stage-wise Latency Breakdown")
if "stt_ms" in df.columns:
    agg = df.groupby("language")[["stt_ms", "guardrail_ms", "total_ms"]].mean().reset_index()
    fig = px.bar(
        agg.melt(id_vars="language", var_name="stage", value_name="ms"),
        x="language", y="ms", color="stage", barmode="group",
        title="Average Stage Latencies by Language",
    )
    fig.update_layout(paper_bgcolor="#0B0F1A", plot_bgcolor="#0B0F1A", font=dict(color="#E5E7EB"))
    st.plotly_chart(fig, width="stretch")

st.markdown("---")
st.markdown("### 🔎 Inspect a Single Trace")
trace_ids = df["trace_id"].dropna().unique().tolist()
selected = st.selectbox("Select Trace ID", trace_ids)
if selected:
    row = df[df["trace_id"] == selected].iloc[0].to_dict()
    st.json(row)