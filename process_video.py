"""
Testing pipeline crop + YOLO-pose (batch) pada video FILE (bukan live stream).
Baca video input -> tiap frame: detect person -> crop semua -> batch ke GPU
sekaligus -> gambar skeleton -> tulis ke video output untuk diunduh.
"""

import cv2
import config
from detection.object_detector import ObjectDetector
from detection.yolo_pose_estimator import YoloPoseEstimator, COCO_CONNECTIONS
from capture.drawer import draw_detections
from capture.drawer import draw_pose_on_frame_yolo


def main():
    detector = ObjectDetector(config.YOLO_MODEL_PATH, config.YOLO_CONF_THRESHOLD, config.YOLO_TARGET_CLASSES)
    pose_estimator = YoloPoseEstimator(config.YOLO_POSE_MODEL_PATH, device=0)

    cap = cv2.VideoCapture(config.VIDEO_INPUT_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(config.VIDEO_OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # detections = detector.detect(frame)
        detections = detector.detect_and_track(frame)

        crops, offsets,valid_dets = [], [], []
        for det in detections:
            crop, off_x, off_y = detector.crop_with_padding(frame, det.xyxy)
            if crop.size == 0:
                continue
            crops.append(crop)
            offsets.append((off_x, off_y))
            valid_dets.append(det)

        batch_points = pose_estimator.detect_batch(crops)  # <-- semua crop sekaligus, 1 batch GPU

        annotated = frame.copy()
        annotated = draw_detections(annotated, detections)
        for points, (off_x, off_y), det in zip(batch_points, offsets, valid_dets):
            if points is None:
                continue

            points_frame = pose_estimator.to_frame_coords(
                points,
                off_x,
                off_y
            )

            annotated = draw_pose_on_frame_yolo(
                annotated,
                points_frame,
                track_id=det.track_id,
                stable=True
            )              

        writer.write(annotated)
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"[SIRENA] processed {frame_idx} frames...")

    cap.release()
    writer.release()
    print(f"[SIRENA] selesai. output: {config.VIDEO_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
