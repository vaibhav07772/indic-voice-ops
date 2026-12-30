from datetime import datetime, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from voice_ops.db import get_conn, init_db
from voice_ops.model_registry import seed_registry, get_production_model

init_db()
seed_registry()

st.set_page_config(
    page_title="Indic VoiceOps — Command Center",
    page_icon="🎙️",
    layout="wide",
)

st.markdown("""
<style>
  .main { background-color: #0B0F1A; }
  [data-testid="stSidebar"] { background-color: #0A0E18; }
  .metric-card {
      background: #131A2A; border: 1px solid #1F2A44; border-radius: 14px;
      padding: 18px 20px; margin-bottom: 10px;
  }
  .metric-label { color: #94A3B8; font-size: 13px; font-weight: 500; }
  .metric-value { color: #FFFFFF; font-size: 26px; font-weight: 700; margin-top: 6px; }
  .metric-delta { color: #22C55E; font-size: 12px; margin-top: 4px; }
  .status-badge { display:inline-block; padding:2px 10px; border-radius:999px;
                  font-size:11px; font-weight:600; }
  .status-ok    { background:#052E1A; color:#22C55E; }
  .status-warn  { background:#2E1F0A; color:#F59E0B; }
  .status-block { background:#2E0A0A; color:#EF4444; }
</style>
""", unsafe_allow_html=True)


def metric_card(label, value):
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


c1, c2 = st.columns([3, 1])
with c1:
    st.markdown("# 🎙️ Indic VoiceOps — Command Center")
    st.caption(
        "Hindi / Marathi Speech-to-Text Control Plane · Confidence routing · "
        "Voice guardrails · EvalOps & MLOps registry"
    )
with c2:
    st.markdown("")
    st.markdown("")
    if st.button("🎤 Open Voice Studio", use_container_width=True, type="primary"):
        st.switch_page("pages/1_Voice_Studio.py")

conn = get_conn()
since = (datetime.utcnow() - timedelta(hours=24)).isoformat()
df = pd.read_sql_query(
    "SELECT * FROM voice_runs WHERE timestamp >= ? ORDER BY timestamp DESC",
    conn,
    params=(since,),
)
conn.close()

total = len(df)
success = int((df["status"] == "success").sum()) if total else 0
blocked = int((df["status"] == "blocked").sum()) if total else 0
cache_hits = int(df["cache_hit"].sum()) if total else 0
avg_stt = int(df["stt_ms"].mean()) if total else 0
avg_total = int(df["total_ms"].mean()) if total else 0
cost_avoided = float(df["cost_avoided"].sum()) if total else 0.0
prod = get_production_model()

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Total Voice Runs (24h)", f"{total}")
with c2:
    metric_card("Success Rate", f"{(success / total * 100) if total else 0:.1f}%")
with c3:
    metric_card("Blocked / HITL", f"{blocked}")
with c4:
    metric_card("Cost Avoided", f"${cost_avoided:.4f}")

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Avg STT Latency", f"{avg_stt} ms")
with c2:
    metric_card("Avg Total Latency", f"{avg_total} ms")
with c3:
    metric_card("Cache Hit Rate", f"{(cache_hits / total * 100) if total else 0:.0f}%")
with c4:
    metric_card(
        "Production STT",
        prod["model_id"] if prod else "—",
    )

st.markdown("---")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 📈 Voice Runs Over Time")
    if total == 0:
        st.info("No runs yet — open Voice Studio and run a test.")
    else:
        df2 = df.copy()
        df2["hour"] = pd.to_datetime(df2["timestamp"]).dt.floor("h")
        agg = df2.groupby(["hour", "status"]).size().reset_index(name="count")
        fig = px.bar(
            agg, x="hour", y="count", color="status",
            color_discrete_map={"success": "#22C55E", "blocked": "#EF4444"},
        )
        fig.update_layout(
            paper_bgcolor="#0B0F1A",
            plot_bgcolor="#0B0F1A",
            font=dict(color="#E5E7EB"),
            xaxis=dict(gridcolor="#1F2A44"),
            yaxis=dict(gridcolor="#1F2A44"),
            height=340,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig, width="stretch")

with col2:
    st.markdown("### 🧠 Confidence Breakdown")
    if total == 0:
        st.caption("No data yet.")
    else:
        conf_counts = df["confidence"].fillna("unknown").value_counts()
        for conf, cnt in conf_counts.items():
            badge = (
                '<span class="status-badge status-ok">HIGH</span>'
                if conf == "high"
                else '<span class="status-badge status-block">LOW</span>'
            )
            st.markdown(f"""
            <div class="metric-card" style="padding:12px;">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <div style="color:#fff;font-weight:600;">{conf.upper()}</div>
                {badge}
              </div>
              <div style="color:#94A3B8;font-size:12px;margin-top:4px;">{cnt} runs</div>
            </div>
            """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("### 🧾 Recent Voice Traces")
if total == 0:
    st.info("No traces yet.")
else:
    cols = [
        "timestamp", "language", "transcript", "confidence",
        "verdict", "block_reason", "intent", "risk_level",
        "stt_ms", "total_ms", "cache_hit", "trace_id",
    ]
    cols = [c for c in cols if c in df.columns]
    st.dataframe(df[cols].head(30), width="stretch")