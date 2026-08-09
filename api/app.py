"""
FastAPI app - endpoint untuk komunikasi dengan mobile app supervisor.

Untuk tahap ini baru skeleton: endpoint health check + placeholder
untuk list event dan serve clip video. Logic penyimpanan event
sesungguhnya (database, dsb) menyusul setelah pipeline deteksi jalan.
"""

from fastapi import FastAPI
from fastapi.responses import FileResponse
import os

app = FastAPI(title="SIRENA API")

# Sementara pakai in-memory list dulu, ganti ke DB (SQLite/Postgres) nanti
events_store = []


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/events")
def list_events():
    """Daftar event anomali yang terdeteksi, untuk ditampilkan di mobile app."""
    return {"events": events_store}


@app.get("/events/{event_id}/clip")
def get_event_clip(event_id: str):
    """Serve file video klip (~5 detik) untuk event tertentu."""
    clip_path = os.path.join("clips", f"{event_id}.mp4")
    if not os.path.exists(clip_path):
        return {"error": "clip not found"}
    return FileResponse(clip_path, media_type="video/mp4")


def register_event(event_id: str, event_type: str, timestamp: float, metadata: dict):
    """
    Dipanggil dari pipeline deteksi (main.py) saat anomali terkonfirmasi,
    supaya event muncul di /events dan bisa di-notif ke mobile app.
    Push notification (FCM dsb) ditambahkan di sini belakangan.
    """
    events_store.append({
        "id": event_id,
        "type": event_type,
        "timestamp": timestamp,
        "metadata": metadata,
    })
