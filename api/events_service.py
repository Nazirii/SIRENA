"""
Fungsi yang dipanggil dari pipeline (thread biasa) tapi perlu ngirim data
lewat WebSocket (async) -- makanya pakai run_coroutine_threadsafe untuk
"loncat" dari thread sync ke asyncio event loop FastAPI.
"""

import asyncio
import cv2

import config
from api.connection_manager import manager
from api import state


def send_live_frame(frame):
    """Kirim 1 frame live preview ke frontend (dipanggil dari pipeline thread)."""
    if state.main_loop is None:
        return
    _, buf = cv2.imencode(".jpg", frame)
    asyncio.run_coroutine_threadsafe(manager.send_frame(buf.tobytes()), state.main_loop)


def handle_clip_ready(event_id, temp_path, event_type, trigger_time):
    """
    Dipanggil ClipBuffer setelah clip selesai di-export. Simpan sebagai
    PENDING (belum masuk DB) + push notifikasi ke frontend supaya popup
    accept/ignore muncul.
    """
    state.pending_events[event_id] = {
        "cctv_id": config.CCTV_ID,
        "type": event_type,
        "timestamp": trigger_time,
        "temp_clip_path": temp_path,
    }

    if state.main_loop is not None:
        asyncio.run_coroutine_threadsafe(
            manager.send_event({
                "id": event_id,
                "type": event_type,
                "timestamp": trigger_time,
                "cctv_id": config.CCTV_ID,
            }),
            state.main_loop,
        )
