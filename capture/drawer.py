"""
Fungsi untuk menggambar skeleton hasil pose estimation di frame asli.
Terpisah dari pose_estimator.py karena hanya keperluan visualisasi/debug,
bukan bagian dari inference pipeline.
"""

import cv2
from detection.pose_estimator import POSE_CONNECTIONS

def draw_detections(frame, detections):
    # OpenCV menggunakan format BGR
    box_color = (0, 0, 255)      # Merah untuk Bounding Box
    text_color = (255, 255, 255) # Putih untuk Teks
    thickness = 4                # Lebih tebal dari sebelumnya (2 -> 3)
    
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.xyxy]
        
        # Gambar Bounding Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)
        
        label = f"person {det.confidence:.2f}"
        
        # Kalkulasi ukuran teks untuk membuat background teks
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        
        # Gambar background label (kotak terisi penuh / -1) agar teks lebih terbaca
        cv2.rectangle(frame, (x1, max(y1 - h - 10, 0)), (x1 + w, max(y1, h)), box_color, -1)
        
        # Tulis teks di atas background
        cv2.putText(frame, label, (x1, max(y1 - 5, h)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
                    
    return frame

def draw_pose_on_frame(frame, points, color=(255, 150, 0)): 
    # Default menggunakan warna Biru Terang / Azure (B=255, G=150, R=0) 
    # agar tidak terlalu gelap saat di-overlay ke video
    """
    points: list of dict {"x", "y", "z", "visibility"} dalam koordinat
    frame asli (hasil PoseEstimator.to_frame_coords).
    """
    if not points:
        return frame

    # Pengaturan ketebalan visual
    point_radius = 5
    line_thickness = 5

    # 1. Gambar garis antar keypoint TERLEBIH DAHULU (agar titik berada di atas garis)
    for start_idx, end_idx in POSE_CONNECTIONS:
        p1, p2 = points[start_idx], points[end_idx]
        if p1["visibility"] < 0.5 or p2["visibility"] < 0.5:
            continue
        pt1 = (int(p1["x"]), int(p1["y"]))
        pt2 = (int(p2["x"]), int(p2["y"]))
        cv2.line(frame, pt1, pt2, color, line_thickness)

    # 2. Gambar titik keypoint
    for p in points:
        if p["visibility"] < 0.5:
            continue
        # Gambar lingkaran biru dasar
        cv2.circle(frame, (int(p["x"]), int(p["y"])), point_radius, color, -1)
        # Opsional: Tambahkan titik putih kecil di tengah agar terkesan "glowing"/estetik
        cv2.circle(frame, (int(p["x"]), int(p["y"])), point_radius - 3, (255, 255, 255), -1)

    return frame