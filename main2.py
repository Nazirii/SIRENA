"""
SIRENA - Main Pipeline (Direct HPE / Tanpa YOLO)
================================================================
Langkah saat ini: capture stream -> sampling -> Direct Pose Estimation 
-> gambar pose untuk preview.
"""

import time
import cv2

import config
from capture.stream_capture import StreamCapture
from detection.pose_estimator import PoseEstimator
from capture.drawer import draw_pose_on_frame

def run_pipeline():
    capture = StreamCapture(config.STREAM_URL, config.QUEUE_MAXSIZE).start()
    
    # Inisialisasi hanya Pose Estimator
    pose_estimator = PoseEstimator(
        model_path=config.POSE_MODEL_PATH,
        num_poses=1,
        min_detection_confidence=config.POSE_MIN_DETECTION_CONFIDENCE,
    )

    sample_interval = 1.0 / config.TARGET_SAMPLE_FPS
    last_sample_time = 0.0

    # Hanya menyimpan pose (deteksi bounding box dihapus)
    current_poses = [] 

    cv2.namedWindow("SIRENA - Direct Pose Preview", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("SIRENA - Direct Pose Preview", 800, 600)
    print(f"[SIRENA] Pipeline dimulai. Target sampling: {config.TARGET_SAMPLE_FPS} fps")

    try:
        while True:
            frame = capture.read_latest()
            if frame is None:
                continue

            now = time.time()
            
            # --- 1. PROSES INFERENCE (Sesuai Target FPS) ---
            if now - last_sample_time >= sample_interval:
                last_sample_time = now
                
                current_poses = [] # Kosongkan pose lama
                frame_h, frame_w = frame.shape[:2]
                
                # Masukkan frame utuh langsung ke HPE
                landmarks = pose_estimator.detect(frame)
                
                if landmarks is not None:
                    # Offset x dan y di-set ke 0 karena kita tidak melakukan crop
                    points = pose_estimator.to_frame_coords(
                        landmarks, frame_w, frame_h, 0, 0
                    )
                    current_poses.append(points) 

                    # ---- TITIK INTEGRASI MODUL SELANJUTNYA ----
                    # push `points` ke buffer temporal (untuk TCN)
                    # + hitung posture classification
                    # --------------------------------------------

            # --- 2. PROSES TAMPILAN/DRAWING (Real-time/Smooth) ---
            annotated = frame.copy()
            
            # Gambar skeleton/pose dari memori terakhir
            for points in current_poses:
                annotated = draw_pose_on_frame(annotated, points)

            # Tampilkan ke layar
            cv2.imshow("SIRENA - Direct Pose Preview", annotated)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        capture.stop()
        cv2.destroyAllWindows()
        print("[SIRENA] Pipeline dihentikan.")


if __name__ == "__main__":
    run_pipeline()