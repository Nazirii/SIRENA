"""
Storage SQLite - cuma 1 tabel `events`, khusus event yang SUDAH di-accept
supervisor. Event yang masih pending (belum accept/ignore) TIDAK di sini,
itu ada di api/state.py (in-memory), karena belum tentu jadi data permanen.
"""

import sqlite3
import os
import time

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "sirena.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id TEXT PRIMARY KEY,
            cctv_id TEXT NOT NULL,
            type TEXT NOT NULL,
            timestamp REAL NOT NULL,
            clip_path TEXT NOT NULL,
            created_at REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def insert_event(event_id, cctv_id, event_type, timestamp, clip_path):
    conn = get_connection()
    conn.execute(
        "INSERT INTO events (id, cctv_id, type, timestamp, clip_path, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (event_id, cctv_id, event_type, timestamp, clip_path, time.time()),
    )
    conn.commit()
    conn.close()


def list_events():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM events ORDER BY timestamp DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_event(event_id):
    conn = get_connection()
    row = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
    conn.close()
    return dict(row) if row else None
