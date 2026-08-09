"""
PoseEstimator - wrapper MediaPipe PoseLandmarker (Tasks API).

Dipanggil PER CROP (hasil bbox YOLO), bukan per frame penuh -- ini
yang menyelesaikan masalah "HPE nggak jalan bagus di frame zoom-out
banyak orang" yang kalian temukan waktu eksperimen.

Koordinat landmark yang dikembalikan MediaPipe itu normalized (0-1)
relatif ke CROP, jadi perlu ditransform balik ke koordinat FRAME ASLI
supaya nanti bisa dipakai untuk hazard-zone point-in-polygon test dll.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options as base_options_module

# connections topology (33-titik BlazePose) -- dipakai untuk drawing saja,
# bukan bagian dari inference
# POSE_CONNECTIONS = mp.solutions.pose.POSE_CONNECTIONS
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), 
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), 
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20), (11, 23), 
    (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28), (27, 29), 
    (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)
]


class PoseEstimator:
    def __init__(self, model_path, num_poses=1, min_detection_confidence=0.5):
        base_options = base_options_module.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=num_poses,
            min_pose_detection_confidence=min_detection_confidence,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)

    def detect(self, crop_bgr):
        """
        Jalankan pose estimation pada satu crop (hasil bbox YOLO).
        Return: list of landmark (33 titik) untuk orang pertama di crop,
                atau None kalau tidak ada landmark terdeteksi.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return None

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)

        result = self.detector.detect(mp_image)
        if not result.pose_landmarks:
            return None

        return result.pose_landmarks[0]  # cuma 1 orang per crop (num_poses=1)

    @staticmethod
    def to_frame_coords(landmarks, crop_w, crop_h, offset_x, offset_y):
        """
        Transform landmark normalized (0-1, relatif crop) ke koordinat
        pixel absolut di frame asli.
        """
        points = []
        for lm in landmarks:
            points.append({
                "x": lm.x * crop_w + offset_x,
                "y": lm.y * crop_h + offset_y,
                "z": lm.z,
                "visibility": lm.visibility,
            })
        return points