"""
ObjectDetector - wrapper YOLO untuk mendeteksi pekerja (dan nanti mesin)
dari frame video, menghasilkan bounding box.

Prototipe ini pakai model YOLO pretrained COCO (class "person") dulu.
Nanti kalau sudah ada custom-trained model (pekerja + mesin + APD),
tinggal ganti YOLO_MODEL_PATH di config.py.
"""

from ultralytics import YOLO


class Detection:
    """Struktur sederhana untuk satu hasil deteksi."""

    def __init__(self, xyxy, confidence, class_id, track_id=None):
        self.xyxy = xyxy              # (x1, y1, x2, y2) dalam koordinat frame asli
        self.confidence = confidence
        self.class_id = class_id
        self.track_id = track_id      # None dulu, diisi kalau pakai tracker


class ObjectDetector:
    def __init__(self, model_path, conf_threshold=0.4, target_classes=None):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.target_classes = target_classes  # None = semua class

    def detect(self, frame):
        """
        Jalankan deteksi pada satu frame.
        Return: list[Detection]
        """
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            verbose=False,
        )[0]

        detections = []
        for box in results.boxes:
            class_id = int(box.cls[0])
            if self.target_classes is not None and class_id not in self.target_classes:
                continue

            xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            confidence = float(box.conf[0])
            detections.append(Detection(xyxy, confidence, class_id))

        return detections

    def detect_and_track(self, frame):
        results = self.model.track(
            frame,
            persist=True,          # <- penting, biar ID konsisten antar frame
            conf=self.conf_threshold,
            classes=self.target_classes,
            verbose=False,
        )[0]

        detections = []
        for box in results.boxes:
            if box.id is None:      # kadang belum dapat ID di frame pertama
                continue
            class_id = int(box.cls[0])
            xyxy = box.xyxy[0].tolist()
            confidence = float(box.conf[0])
            track_id = int(box.id[0])
            detections.append(Detection(xyxy, confidence, class_id, track_id=track_id))

        return detections
    def crop_with_padding(self, frame, xyxy, padding_ratio=0.15):
        """
        Crop area bounding box dengan sedikit padding, supaya bagian tubuh
        yang mepet tepi bbox (misal tangan terangkat) tidak ikut kepotong.
        Return: (crop_image, offset_x, offset_y) -- offset dipakai untuk
        transform koordinat keypoint balik ke frame asli nanti.
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = xyxy
        box_w, box_h = x2 - x1, y2 - y1

        pad_x = box_w * padding_ratio
        pad_y = box_h * padding_ratio

        x1 = max(0, int(x1 - pad_x))
        y1 = max(0, int(y1 - pad_y))
        x2 = min(w, int(x2 + pad_x))
        y2 = min(h, int(y2 + pad_y))

        crop = frame[y1:y2, x1:x2]
        return crop, x1, y1
