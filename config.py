"""
SIRENA - Konfigurasi Terpusat
==============================
Semua constant project ada di sini supaya gampang di-tune tanpa
utak-atik logic di file lain.
"""

# --- Stream ---
STREAM_URL = 4  # ganti dengan url IP Webcam HP, misal "http://192.168.1.5:8080/video"
TARGET_SAMPLE_FPS = 30     # fps untuk inference (YOLO + pose), bukan native fps kamera
QUEUE_MAXSIZE = 1

# --- Object Detection ---
YOLO_MODEL_PATH = "/home/praktikan/projects/Naziri/SIRENA/model/yolo11n.pt"   # model kecil dulu untuk prototipe, nanti ganti custom
YOLO_CONF_THRESHOLD = 0.4
YOLO_TARGET_CLASSES = [0]        # class 0 = "person" di COCO, sesuaikan kalau custom model

# --- Pose Estimation (MediaPipe) ---
POSE_MODEL_PATH = "/home/naziri/Desktop/datathon_semifinal/model/pose_landmarker_lite.task"  # download manual, lihat README
POSE_MIN_DETECTION_CONFIDENCE = 0.4

# --- Pose Estimation (YOLO-pose) ---
YOLO_POSE_MODEL_PATH = "/home/praktikan/projects/Naziri/SIRENA/model/yolo26m-pose.pt"  # model custom YOLO-pose, sudah include keypoint head

# --- Clip Buffer (untuk notifikasi ke supervisor) ---
CLIP_BUFFER_SECONDS = 10   # simpan rolling buffer lebih lama dari clip yang mau dikirim
CLIP_PRE_EVENT_SECONDS = 2   # ambil 2 detik sebelum momen anomali
CLIP_POST_EVENT_SECONDS = 3  # + 3 detik sesudah -> total ~5 detik clip
CLIP_OUTPUT_DIR = "clips"

VIDEO_INPUT_PATH = "/home/praktikan/projects/Naziri/SIRENA/assets/tes.mp4"  # untuk testing pipeline crop + pose batch
VIDEO_OUTPUT_PATH = "/home/praktikan/projects/Naziri/SIRENA/output/output_2.mp4"  # untuk testing pipeline crop + pose batch

# --- API ---
API_HOST = "0.0.0.0"
API_PORT = 8000