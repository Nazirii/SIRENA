"""
SIRENA - Main Pipeline (tahap: object detection bounding box)
================================================================
Langkah saat ini: capture stream -> sampling -> YOLO detect person
-> gambar bounding box untuk preview.

Modul selanjutnya (crop -> MediaPipe pose -> buffer temporal -> TCN,
lalu clip_buffer + trigger ke API) akan disambung di titik yang ditandai.
"""

import time
import cv2
from api.app import app

import config
from capture.stream_capture import StreamCapture
from detection.object_detector import ObjectDetector
from detection.pose_estimator import PoseEstimator
from capture.drawer import draw_pose_on_frame
from capture.drawer import draw_detections

def run_pipeline():
    capture = StreamCapture(config.STREAM_URL, config.QUEUE_MAXSIZE).start()
    detector = ObjectDetector(
        model_path=config.YOLO_MODEL_PATH,
        conf_threshold=config.YOLO_CONF_THRESHOLD,
        target_classes=config.YOLO_TARGET_CLASSES,
    )
    pose_estimator = PoseEstimator(
        model_path=config.POSE_MODEL_PATH,
        num_poses=1,
        min_detection_confidence=config.POSE_MIN_DETECTION_CONFIDENCE,
    )

    sample_interval = 1.0 / config.TARGET_SAMPLE_FPS
    last_sample_time = 0.0

    # Variabel untuk menyimpan hasil terakhir agar bisa digambar terus-menerus
    current_detections = []
    current_poses = [] 

    cv2.namedWindow("SIRENA - object detection preview", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("SIRENA - object detection preview", 800, 600)
    print(f"[SIRENA] Pipeline dimulai. Target sampling: {config.TARGET_SAMPLE_FPS} fps")

    try:
        while True:
            frame = capture.read_latest()
            if frame is None:
                continue

            now = time.time()
            
            # --- 1. PROSES INFERENCE (Jalan pelan misal 15 FPS) ---
            if now - last_sample_time >= sample_interval:
                last_sample_time = now
                
                # Update hasil deteksi terbaru
                current_detections = detector.detect(frame)
                current_poses = [] # Kosongkan pose lama
                
                for det in current_detections:
                    crop, off_x, off_y = detector.crop_with_padding(frame, det.xyxy)
                    if crop.size == 0:
                        continue

                    crop_h, crop_w = crop.shape[:2]
                    landmarks = pose_estimator.detect(crop)
                    if landmarks is None:
                        continue

                    points = pose_estimator.to_frame_coords(
                        landmarks, crop_w, crop_h, off_x, off_y
                    )
                    current_poses.append(points) # Simpan pose terbaru

                    # ---- TITIK INTEGRASI MODUL SELANJUTNYA ----
                    # push `points` ke buffer temporal per track_id (untuk TCN)
                    # + hitung posture classification (Random Forest) dari `points`
                    # jika buffer penuh -> jalankan TCN + posture + fusion
                    # jika anomali terkonfirmasi -> clip_buffer.export_clip() + api.register_event()
                    # --------------------------------------------

            # --- 2. PROSES TAMPILAN/DRAWING (Jalan kencang setiap frame/Smooth) ---
            # Selalu copy frame asli yang real-time
            annotated = frame.copy()
            
            # Gambar bounding box dari memori terakhir
            annotated = draw_detections(annotated, current_detections)
            
            # Gambar skeleton/pose dari memori terakhir
            for points in current_poses:
                annotated = draw_pose_on_frame(annotated, points)

            # Tampilkan ke layar (sekarang framenya ga di-skip lagi!)
            cv2.imshow("SIRENA - object detection preview", annotated)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        capture.stop()
        cv2.destroyAllWindows()
        print("[SIRENA] Pipeline dihentikan.")


# if __name__ == "__main__":
#     run_pipeline()