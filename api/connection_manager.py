"""
ConnectionManager - kelola koneksi WebSocket ke mobile app supervisor.
Diasumsikan cuma 1 koneksi aktif (1 user, sesuai kebutuhan kalian sekarang),
jadi nggak perlu list of connections / broadcast ke banyak client.
"""

import json
from fastapi import WebSocket


class ConnectionManager:
    def __init__(self):
        self.active_connection: WebSocket | None = None

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connection = websocket

    def disconnect(self):
        self.active_connection = None

    async def send_event(self, event: dict):
        """Kirim event/notifikasi sebagai JSON (text frame)."""
        if self.active_connection is None:
            return
        payload = json.dumps({"type": "event", "data": event})
        await self.active_connection.send_text(payload)

    async def send_frame(self, jpeg_bytes: bytes):
        """Kirim 1 frame video sebagai binary frame."""
        if self.active_connection is None:
            return
        await self.active_connection.send_bytes(jpeg_bytes)


manager = ConnectionManager()