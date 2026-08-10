"""
FastAPI app - endpoint untuk komunikasi dengan mobile app supervisor.

Untuk tahap ini baru skeleton: endpoint health check + placeholder
untuk list event dan serve clip video. Logic penyimpanan event
sesungguhnya (database, dsb) menyusul setelah pipeline deteksi jalan.
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
import os
import asyncio
import time
import cv2

from api.connection_manager import manager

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
    Dipanggil dari pipeline deteksi saat anomali terkonfirmasi.
    Untuk sekarang cuma simpan ke list, belum ada push ke WS di sini
    (itu dilakukan terpisah lewat manager.send_event, lihat catatan di bawah).
    """
    events_store.append({
        "id": event_id,
        "type": event_type,
        "timestamp": timestamp,
        "metadata": metadata,
    })


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    print("[SIRENA] mobile app terkoneksi via WebSocket")
    try:
        while True:
            # nggak butuh terima apa-apa dari client untuk sekarang,
            # ini cuma buat detect kalau koneksi putus
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect()
        print("[SIRENA] mobile app disconnect")


# ============================================================
# DUMMY PRODUCER -- HAPUS/GANTI setelah integrasi pipeline asli.
# Tujuannya cuma buat validasi WS + ngrok tunnel jalan end-to-end
# tanpa nunggu pipeline deteksi selesai.
# ============================================================
@app.on_event("startup")
async def start_dummy_producer():
    asyncio.create_task(_dummy_producer_loop())


async def _dummy_producer_loop():
    cap = cv2.VideoCapture(1)  # ganti ke config.VIDEO_INPUT_PATH kalau mau pakai file
    last_event_time = 0

    while True:
        if manager.active_connection is not None:
            ret, frame = cap.read()
            if ret:
                _, buf = cv2.imencode(".jpg", frame)
                await manager.send_frame(buf.tobytes())

            # kirim event palsu tiap 10 detik, buat test notifikasi
            now = time.time()
            if now - last_event_time > 10:
                last_event_time = now
                await manager.send_event({
                    "id": f"evt_{int(now)}",
                    "type": "fall_detected_dummy",
                    "timestamp": now,
                })

        await asyncio.sleep(1 / 30)  # ~8 fps, sesuai TARGET_SAMPLE_FPS