"""
StreamCapture - baca frame dari sumber video (HP / CCTV) di thread terpisah,
selalu simpan frame TERBARU saja supaya tidak ada backlog kalau processing
lebih lambat dari kecepatan datangnya frame.
"""

import cv2
import threading
import time
import queue


class StreamCapture:
    def __init__(self, source, queue_maxsize=1):
        self.source = source
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=queue_maxsize)
        self.stopped = False
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)

    def start(self):
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Gagal membuka stream: {self.source}")
        self.thread.start()
        return self

    def _capture_loop(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.5)  # reconnect delay sederhana
                continue

            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put(frame)

    def read_latest(self):
        try:
            return self.frame_queue.get(timeout=1.0)
        except queue.Empty:
            return None

    def stop(self):
        self.stopped = True
        self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
