from voice_ops.db import get_conn

DEFAULT_MODELS = [
    ("whisper-small-zero-shot", "hi,mr,en", "baseline", 45.0, 20.0, 0.80, 4000, "archived",
     "Zero-shot Whisper-small baseline"),
    ("whisper-small-hi-ft", "hi", "fine-tuned", 18.85, 9.50, 0.70, 1800, "candidate",
     "Fine-tuned on Common Voice Hindi"),
    ("whisper-small-mr-ft", "mr", "fine-tuned", 17.79, 8.90, 0.70, 1750, "candidate",
     "Fine-tuned on Common Voice Marathi"),
    ("faster-whisper-small-int8", "hi,mr,en", "quantized-int8", 19.20, 9.80, 0.30, 900,
     "production", "Current local int8 CT2 production model"),
]


def seed_registry():
    conn = get_conn()
    for row in DEFAULT_MODELS:
        conn.execute("""
            INSERT OR IGNORE INTO model_registry
            (model_id, language, model_type, wer, cer, rtf, p95_ms, status, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, row)
    conn.commit()
    conn.close()


def get_registry():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM model_registry ORDER BY status, wer").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_production_model():
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM model_registry WHERE status = 'production' LIMIT 1"
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def eval_gate(candidate_id, prod_id=None, wer_margin=0.5):
    conn = get_conn()
    cand = conn.execute(
        "SELECT * FROM model_registry WHERE model_id = ?", (candidate_id,)
    ).fetchone()

    if prod_id:
        prod = conn.execute(
            "SELECT * FROM model_registry WHERE model_id = ?", (prod_id,)
        ).fetchone()
    else:
        prod = conn.execute(
            "SELECT * FROM model_registry WHERE status = 'production' LIMIT 1"
        ).fetchone()
    conn.close()

    if not cand or not prod:
        return False, "Model not found in registry"

    cand = dict(cand)
    prod = dict(prod)

    if cand["wer"] > prod["wer"] + wer_margin:
        return False, f"WER too high: {cand['wer']}% > {prod['wer'] + wer_margin}%"

    if cand["rtf"] >= 1.0:
        return False, f"RTF too slow: {cand['rtf']} (must be < 1.0)"

    return True, (
        f"✅ Candidate `{cand['model_id']}` passed eval gate vs production `{prod['model_id']}` "
        f"(WER {cand['wer']}% vs {prod['wer']}%, RTF {cand['rtf']})"
    )