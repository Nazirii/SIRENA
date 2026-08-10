"""
FastAPI app - endpoint untuk komunikasi dengan frontend (web/mobile).
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import os
import shutil
import uuid
import asyncio
import config
import storage.db as db
from api.connection_manager import manager
from api import state
from api.events_service import handle_clip_ready

app = FastAPI(title="SIRENA API")

# Prototipe 1 user, jadi longgar aja -- React (port beda) butuh ini
# supaya axios/fetch ke endpoint REST nggak diblokir browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup_db():
    db.init_db()


@app.on_event("startup")
async def on_startup_loop():
    # simpan referensi event loop, dipakai pipeline thread buat "loncat" ke async
    state.main_loop = asyncio.get_event_loop()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/events")
def list_events():
    """Event yang SUDAH di-accept, buat list di landing page."""
    return {"events": db.list_events()}


@app.get("/events/{event_id}")
def get_event(event_id: str):
    """Metadata detail 1 event, buat halaman detail kejadian."""
    event = db.get_event(event_id)
    if event is None:
        return JSONResponse(status_code=404, content={"error": "event tidak ditemukan"})
    return event


@app.get("/events/{event_id}/clip")
def get_event_clip(event_id: str):
    event = db.get_event(event_id)
    if event is None or not os.path.exists(event["clip_path"]):
        return JSONResponse(status_code=404, content={"error": "clip tidak ditemukan"})
    return FileResponse(event["clip_path"], media_type="video/mp4")


@app.post("/events/{event_id}/accept")
def accept_event(event_id: str):
    """Commit clip temp -> permanent + simpan metadata ke SQLite."""
    pending = state.pending_events.pop(event_id, None)
    if pending is None:
        return JSONResponse(status_code=404, content={"error": "pending event tidak ditemukan"})

    os.makedirs(config.CLIP_OUTPUT_DIR, exist_ok=True)
    final_path = os.path.join(config.CLIP_OUTPUT_DIR, f"{event_id}.mp4")
    shutil.move(pending["temp_clip_path"], final_path)

    db.insert_event(
        event_id=event_id,
        cctv_id=pending["cctv_id"],
        event_type=pending["type"],
        timestamp=pending["timestamp"],
        clip_path=final_path,
    )
    return {"status": "accepted"}


@app.post("/events/{event_id}/ignore")
def ignore_event(event_id: str):
    """Anggap noise: buang clip temp, nggak masuk DB sama sekali."""
    pending = state.pending_events.pop(event_id, None)
    if pending is None:
        return JSONResponse(status_code=404, content={"error": "pending event tidak ditemukan"})

    if os.path.exists(pending["temp_clip_path"]):
        os.remove(pending["temp_clip_path"])
    return {"status": "ignored"}


@app.post("/debug/trigger")
def debug_trigger():
    """
    Trigger event PALSU -- buat testing alur clip+notif+accept/ignore
    tanpa perlu nunggu model deteksi anomali (TCN/fusion) selesai dibuat.
    Hapus/nonaktifkan endpoint ini kalau model asli sudah jalan.
    """
    if state.clip_buffer is None:
        return JSONResponse(status_code=503, content={"error": "pipeline belum jalan"})

    event_id = f"evt_{uuid.uuid4().hex[:8]}"
    started = state.clip_buffer.trigger(event_id, "manual_test", on_ready=handle_clip_ready)
    if not started:
        return JSONResponse(status_code=409, content={"error": "masih ada event lain diproses"})
    return {"status": "triggered", "event_id": event_id}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    print("[SIRENA] frontend terkoneksi via WebSocket")
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect()
        print("[SIRENA] frontend disconnect")