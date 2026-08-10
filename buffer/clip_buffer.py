"""
ClipBuffer - berbeda dari StreamCapture (yang sengaja BUANG frame lama demi
latency rendah), ClipBuffer justru MENYIMPAN beberapa detik frame terakhir,
supaya begitu anomali terdeteksi, kita punya konteks "sebelum kejadian".

Tidak butuh thread sendiri -- cukup dipanggil `push()` dari loop pipeline
yang sudah berjalan.
"""

import os
import time
import cv2
from collections import deque


class ClipBuffer:
    def __init__(self, buffer_seconds, sample_fps, pre_event_seconds, post_event_seconds, output_dir):
        self.buffer = deque(maxlen=int(buffer_seconds * sample_fps))
        self.sample_fps = sample_fps
        self.pre_event_frame_count = int(pre_event_seconds * sample_fps)
        self.post_event_frame_count = int(post_event_seconds * sample_fps)
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.pending_export = None  # None = tidak sedang merekam post-event

    def push(self, frame):
        """Panggil ini tiap 1 'sample' frame dari pipeline (bukan tiap native frame)."""
        self.buffer.append(frame)

        if self.pending_export is not None:
            self.pending_export["post_frames"].append(frame)
            if len(self.pending_export["post_frames"]) >= self.post_event_frame_count:
                self._finalize_export()

    def trigger(self, event_id, event_type, on_ready=None):
        """
        Dipanggil saat anomali terkonfirmasi. Ambil beberapa detik terakhir
        dari buffer sebagai "sebelum kejadian", lalu mulai kumpulkan frame
        "sesudah kejadian" di push() berikutnya.
        Return False kalau ada event lain yang masih dalam proses export.
        """
        if self.pending_export is not None:
            return False

        pre_frames = list(self.buffer)[-self.pre_event_frame_count:]
        self.pending_export = {
            "event_id": event_id,
            "event_type": event_type,
            "trigger_time": time.time(),
            "pre_frames": pre_frames,
            "post_frames": [],
            "on_ready": on_ready,
        }
        return True

    def _finalize_export(self):
        export = self.pending_export
        self.pending_export = None

        all_frames = export["pre_frames"] + export["post_frames"]
        if not all_frames:
            return

        path = os.path.join(self.output_dir, f"{export['event_id']}_temp.mp4")
        h, w = all_frames[0].shape[:2]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.sample_fps, (w, h))
        for f in all_frames:
            writer.write(f)
        writer.release()

        if export["on_ready"]:
            export["on_ready"](export["event_id"], path, export["event_type"], export["trigger_time"])
