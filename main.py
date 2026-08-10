
"""
SIRENA - Main Pipeline (live cam)
===================================
Jalankan file ini langsung (python main.py) -- BUKAN via `uvicorn api.app:app`.
File ini yang menyalakan FastAPI + pipeline deteksi sekaligus dalam 1 proses:
pipeline jalan di background thread, FastAPI (async) jalan di main thread.
"""
 
import time
import threading
import cv2
import uvicorn
 
import config
from capture.stream_capture import StreamCapture
from capture.drawer import draw_detections, draw_pose_on_frame_yolo
from detection.object_detector import ObjectDetector
from detection.yolo_pose_estimator import YoloPoseEstimator
 
from api.app import app
from api import state as api_state
from api.events_service import send_live_frame, handle_clip_ready
from buffer.clip_buffer import ClipBuffer
 
 
def run_pipeline():
    capture = StreamCapture(config.STREAM_URL, config.QUEUE_MAXSIZE).start()
    detector = ObjectDetector(
        model_path=config.YOLO_MODEL_PATH,
        conf_threshold=config.YOLO_CONF_THRESHOLD,
        target_classes=config.YOLO_TARGET_CLASSES,
    )
    pose_estimator = YoloPoseEstimator(config.YOLO_POSE_MODEL_PATH, device=0)
 
    clip_buffer = ClipBuffer(
        buffer_seconds=config.CLIP_BUFFER_SECONDS,
        sample_fps=config.TARGET_SAMPLE_FPS,
        pre_event_seconds=config.CLIP_PRE_EVENT_SECONDS,
        post_event_seconds=config.CLIP_POST_EVENT_SECONDS,
        output_dir=config.CLIP_TEMP_DIR,
    )
    api_state.clip_buffer = clip_buffer  # supaya bisa dipicu dari /debug/trigger
 
    sample_interval = 1.0 / config.TARGET_SAMPLE_FPS
    last_sample_time = 0.0
 
    current_detections = []
    current_poses = []  # list of (points_frame, track_id)
 
    if config.SHOW_PREVIEW_WINDOW:
        cv2.namedWindow("SIRENA preview", cv2.WINDOW_NORMAL)
 
    print(f"[SIRENA] Pipeline dimulai. Target sampling: {config.TARGET_SAMPLE_FPS} fps")
 
    try:
        while True:
            frame = capture.read_latest()
            if frame is None:
                continue
 
            now = time.time()
 
            # --- 1. INFERENCE (jalan di sampling rate, bukan native fps) ---
            if now - last_sample_time >= sample_interval:
                last_sample_time = now
 
                current_detections = detector.detect_and_track(frame)
 
                crops, offsets, valid_dets = [], [], []
                for det in current_detections:
                    crop, off_x, off_y = detector.crop_with_padding(frame, det.xyxy)
                    if crop.size == 0:
                        continue
                    crops.append(crop)
                    offsets.append((off_x, off_y))
                    valid_dets.append(det)
 
                batch_points = pose_estimator.detect_batch(crops)  # 1 batch GPU untuk semua orang
 
                current_poses = []
                for points, (off_x, off_y), det in zip(batch_points, offsets, valid_dets):
                    if points is None:
                        continue
                    points_frame = pose_estimator.to_frame_coords(points, off_x, off_y)
                    current_poses.append((points_frame, det.track_id))
 
                    # ---- TITIK INTEGRASI: TCN + posture classifier + fusion ----
                    # push points_frame ke buffer temporal per det.track_id
                    # kalau anomali terkonfirmasi:
                    #   event_id = f"evt_{int(time.time())}_{det.track_id}"
                    #   clip_buffer.trigger(event_id, "fall_detected", on_ready=handle_clip_ready)
                    # --------------------------------------------------------------
 
                # frame ini 1 "sample" -> masuk rolling clip buffer + kirim live preview
                clip_buffer.push(frame)
                send_live_frame(frame)
 
            # --- 2. DRAWING (jalan tiap native frame, biar smooth) ---
            annotated = frame.copy()
            annotated = draw_detections(annotated, current_detections)
            for points_frame, track_id in current_poses:
                annotated = draw_pose_on_frame_yolo(annotated, points_frame, track_id=track_id)
 
            if config.SHOW_PREVIEW_WINDOW:
                cv2.imshow("SIRENA preview", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
 
    finally:
        capture.stop()
        if config.SHOW_PREVIEW_WINDOW:
            cv2.destroyAllWindows()
        print("[SIRENA] Pipeline dihentikan.")
 
 
if __name__ == "__main__":
    threading.Thread(target=run_pipeline, daemon=True).start()
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
 