import os
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "indic_voice_ops.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS voice_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            trace_id TEXT,
            language TEXT,
            audio_seconds REAL DEFAULT 0,
            audio_hash TEXT,
            stt_model TEXT,
            transcript TEXT,
            confidence TEXT,
            avg_logprob REAL,
            no_speech_prob REAL,
            compression_ratio REAL,
            rtf REAL,
            stt_ms INTEGER DEFAULT 0,
            guardrail_ms INTEGER DEFAULT 0,
            llm_ms INTEGER DEFAULT 0,
            tts_ms INTEGER DEFAULT 0,
            total_ms INTEGER DEFAULT 0,
            status TEXT DEFAULT 'success',
            verdict TEXT DEFAULT 'ok',
            block_reason TEXT,
            pii_masked TEXT,
            intent TEXT,
            risk_level TEXT,
            cache_hit INTEGER DEFAULT 0,
            llm_response TEXT,
            cost_avoided REAL DEFAULT 0
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS audio_cache (
            audio_hash TEXT PRIMARY KEY,
            transcript TEXT,
            language TEXT,
            stt_model TEXT,
            confidence TEXT,
            avg_logprob REAL,
            created_at TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS model_registry (
            model_id TEXT PRIMARY KEY,
            language TEXT,
            model_type TEXT,
            wer REAL,
            cer REAL,
            rtf REAL,
            p95_ms INTEGER,
            status TEXT,
            notes TEXT
        )
    """)

    conn.commit()
    conn.close()


def log_voice_run(**kwargs):
    conn = get_conn()
    columns = ",".join(kwargs.keys())
    placeholders = ",".join(["?"] * len(kwargs))
    conn.execute(
        f"INSERT INTO voice_runs ({columns}) VALUES ({placeholders})",
        list(kwargs.values()),
    )
    conn.commit()
    conn.close()


def get_cached_audio(audio_hash):
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM audio_cache WHERE audio_hash = ?", (audio_hash,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def save_audio_cache(audio_hash, transcript, language, stt_model, confidence, avg_logprob):
    conn = get_conn()
    conn.execute("""
        INSERT OR REPLACE INTO audio_cache
        (audio_hash, transcript, language, stt_model, confidence, avg_logprob, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        audio_hash, transcript, language, stt_model,
        confidence, avg_logprob, datetime.utcnow().isoformat()
    ))
    conn.commit()
    conn.close()