"""
Test client sederhana untuk validasi WebSocket + tunnel ngrok, TANPA perlu
mobile app dibuat dulu. Jalankan ini dari laptop kalian (bukan dari remote
GPU), arahkan ke URL ngrok server.

Install dulu: pip install websockets

Cara pakai:
    python test_ws_client.py wss://xxxx.ngrok-free.app/ws
"""

import asyncio
import sys
import json
import websockets


async def run_client(url):
    async with websockets.connect(url) as ws:
        print(f"[client] terkoneksi ke {url}")
        frame_count = 0

        while True:
            message = await ws.recv()

            if isinstance(message, bytes):
                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"[client] sudah terima {frame_count} frame video (ukuran terakhir: {len(message)} bytes)")
            else:
                data = json.loads(message)
                print(f"[client] EVENT diterima: {data}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_ws_client.py <ws_url>")
        sys.exit(1)

    asyncio.run(run_client(sys.argv[1]))
