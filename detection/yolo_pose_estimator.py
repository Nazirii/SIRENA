"""
YoloPoseEstimator - wrapper YOLO-pose dengan BATCH inference.
Beda dari pose_estimator.py (MediaPipe) yang harus dipanggil satu-satu,
di sini semua crop dalam 1 frame dikirim SEKALIGUS ke GPU dalam 1 batch.
"""

from ultralytics import YOLO

# topology skeleton COCO-17 keypoint (beda dari BlazePose 33-titik MediaPipe)
COCO_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 6),
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


class YoloPoseEstimator:
    def __init__(self, model_path, device=0):
        self.model = YOLO(model_path)
        self.device = device  # 0 = GPU pertama (RTX 5080), pakai "cpu" kalau perlu

    def detect_batch(self, crops):
        """
        crops: list of numpy array (hasil crop_with_padding, boleh beda ukuran)
        Return: list keypoint per crop (urutan sama), None kalau tidak terdeteksi.
        Semua crop diproses dalam 1 forward-pass batch di GPU.
        """
        if not crops:
            return []

        results = self.model.predict(crops, device=self.device, verbose=False)

        batch_points = []
        for r in results:
            if r.keypoints is None or r.keypoints.xy.shape[0] == 0:
                batch_points.append(None)
                continue
            xy = r.keypoints.xy[0].tolist()
            conf = r.keypoints.conf[0].tolist() if r.keypoints.conf is not None else [1.0] * len(xy)
            batch_points.append([{"x": x, "y": y, "conf": c} for (x, y), c in zip(xy, conf)])

        return batverch_points

    @staticmethod
    def to_frame_coords(points, offset_x, offset_y):
        return [{"x": p["x"] + offset_x, "y": p["y"] + offset_y, "conf": p["conf"]} for p in points]
  