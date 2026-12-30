import pandas as pd
import streamlit as st

from voice_ops.db import get_conn, init_db
from voice_ops.model_registry import seed_registry, get_registry, eval_gate, get_production_model

init_db()
seed_registry()

st.set_page_config(page_title="Model Registry — Indic VoiceOps", page_icon="📦", layout="wide")
st.markdown("""
<style>
  .main { background-color: #0B0F1A; }
  [data-testid="stSidebar"] { background-color: #0A0E18; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 📦 MLOps Model Registry")
st.caption("Track STT model versions · WER/CER · RTF · Eval Gate promotion")

reg = get_registry()
prod = get_production_model()

if prod:
    st.success(f"🟢 Current Production Model: **{prod['model_id']}** (WER {prod['wer']}%, RTF {prod['rtf']})")

st.markdown("### 🗂️ Registered Models")
if reg:
    df = pd.DataFrame(reg)
    st.dataframe(df, width="stretch")
else:
    st.info("No models registered.")

st.markdown("---")
st.markdown("### 🚦 Eval Gate — Promote Candidate")

candidates = [m["model_id"] for m in reg if m["status"] in ("candidate", "archived")]
if not candidates:
    st.info("No candidate models available.")
    st.stop()

cand = st.selectbox("Select Candidate Model", candidates)
if st.button("Run Eval Gate Check", type="primary"):
    ok, msg = eval_gate(cand)
    if ok:
        st.success(msg)
        if st.button("✅ Promote to Production"):
            conn = get_conn()
            conn.execute("UPDATE model_registry SET status='archived' WHERE status='production'")
            conn.execute("UPDATE model_registry SET status='production' WHERE model_id=?", (cand,))
            conn.commit()
            conn.close()
            st.balloons()
            st.info("Model promoted to production. Refresh page.")
    else:
        st.error(f"❌ Eval Gate failed: {msg}")

st.markdown("---")
st.markdown("### 📜 Promotion Rules")
st.markdown("""
- Candidate WER must be ≤ Production WER + **0.5% margin**
- Candidate RTF must be **< 1.0** (faster than real-time)
- On promotion, previous production model is marked `archived`
""")