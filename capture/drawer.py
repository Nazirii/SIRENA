"""
Fungsi untuk menggambar skeleton hasil pose estimation di frame asli.
Terpisah dari pose_estimator.py karena hanya keperluan visualisasi/debug,
bukan bagian dari inference pipeline.
"""

import cv2
from detection.yolo_pose_estimator import COCO_CONNECTIONS as POSE_CONNECTIONS

_visual_bbox_state = {}
_visual_pose_state = {}

def draw_detections(frame, detections, stable=False, alpha=0.25):
    global _visual_bbox_state

    # OpenCV menggunakan format BGR
    box_color = (0, 128, 0)
    text_color = (255, 255, 255)
    thickness = 2

    current_ids = set()

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.xyxy]

        track_id = det.track_id
        current_ids.add(track_id)

        # =====================================================
        # VISUAL SMOOTHING BERDASARKAN TRACK ID
        # =====================================================

        if stable and track_id is not None:

            current_box = (x1, y1, x2, y2)

            if track_id in _visual_bbox_state:
                prev_box = _visual_bbox_state[track_id]

                x1 = int(alpha * current_box[0] + (1 - alpha) * prev_box[0])
                y1 = int(alpha * current_box[1] + (1 - alpha) * prev_box[1])
                x2 = int(alpha * current_box[2] + (1 - alpha) * prev_box[2])
                y2 = int(alpha * current_box[3] + (1 - alpha) * prev_box[3])

            _visual_bbox_state[track_id] = (x1, y1, x2, y2)

        # =====================================================
        # DRAW BOUNDING BOX
        # =====================================================

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            box_color,
            thickness
        )

        label = f"id:{track_id}"

        (w, h), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            2
        )

        cv2.rectangle(
            frame,
            (x1, max(y1 - h - 10, 0)),
            (x1 + w, max(y1, h)),
            box_color,
            -1
        )

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 5, h)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            text_color,
            2
        )

    # Hapus state orang yang sudah tidak terdeteksi
    if stable:
        _visual_bbox_state = {
            track_id: box
            for track_id, box in _visual_bbox_state.items()
            if track_id in current_ids
        }
    else:
        _visual_bbox_state.clear()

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

def draw_pose_on_frame_yolo(
    frame,
    points,
    track_id=None,
    stable=False,
    alpha=0.4
):
    global _visual_pose_state

    """
    Menggambar skeleton pose pada frame asli.

    stable=False:
        Menggambar hasil YOLO secara langsung.

    stable=True:
        Menghaluskan perpindahan keypoint secara visual berdasarkan track_id.
        Tidak mempengaruhi data inference asli.

    alpha:
        0.1  -> sangat smooth
        0.25 -> smooth
        0.5  -> lebih responsif
        1.0  -> mengikuti hasil YOLO sepenuhnya
    """

    if not points:
        return frame

    # ============================================================
    # VISUAL SMOOTHING BERDASARKAN TRACK ID
    # ============================================================

    if stable and track_id is not None:

        if track_id in _visual_pose_state:

            prev_points = _visual_pose_state[track_id]
            smoothed_points = []

            for idx, p in enumerate(points):

                smoothed_p = p.copy()

                if idx < len(prev_points):

                    prev = prev_points[idx]

                    smoothed_p["x"] = (
                        alpha * p["x"]
                        + (1 - alpha) * prev["x"]
                    )

                    smoothed_p["y"] = (
                        alpha * p["y"]
                        + (1 - alpha) * prev["y"]
                    )

                smoothed_points.append(smoothed_p)

            points = smoothed_points

        _visual_pose_state[track_id] = points.copy()

    # Kalau mode raw, state smoothing dibersihkan
    elif not stable:
        _visual_pose_state.clear()

    # ============================================================
    # WARNA TIAP BAGIAN TUBUH
    # Format OpenCV = BGR
    # ============================================================

    COLORS = {
        "head": (0, 255, 0),          # Hijau
        "left_arm": (255, 100, 0),    # Biru
        "right_arm": (180, 0, 255),   # Ungu
        "torso": (0, 255, 255),       # Kuning
        "left_leg": (0, 165, 255),    # Orange
        "right_leg": (0, 0, 255),     # Merah
    }

    # ============================================================
    # MAPPING CONNECTION -> WARNA
    # ============================================================

    def get_connection_color(start_idx, end_idx):

        # -------------------------
        # HEAD
        # -------------------------
        head_connections = {
            (0, 1), (0, 2),
            (1, 3), (2, 4),
        }

        # -------------------------
        # LEFT ARM
        # -------------------------
        left_arm_connections = {
            (5, 7),
            (7, 9),
        }

        # -------------------------
        # RIGHT ARM
        # -------------------------
        right_arm_connections = {
            (6, 8),
            (8, 10),
        }

        # -------------------------
        # TORSO
        # -------------------------
        torso_connections = {
            (5, 6),
            (5, 11),
            (6, 12),
            (11, 12),
        }

        # -------------------------
        # LEFT LEG
        # -------------------------
        left_leg_connections = {
            (11, 13),
            (13, 15),
        }

        # -------------------------
        # RIGHT LEG
        # -------------------------
        right_leg_connections = {
            (12, 14),
            (14, 16),
        }

        connection = (start_idx, end_idx)
        reverse_connection = (end_idx, start_idx)

        if connection in head_connections or reverse_connection in head_connections:
            return COLORS["head"]

        if connection in left_arm_connections or reverse_connection in left_arm_connections:
            return COLORS["left_arm"]

        if connection in right_arm_connections or reverse_connection in right_arm_connections:
            return COLORS["right_arm"]

        if connection in torso_connections or reverse_connection in torso_connections:
            return COLORS["torso"]

        if connection in left_leg_connections or reverse_connection in left_leg_connections:
            return COLORS["left_leg"]

        if connection in right_leg_connections or reverse_connection in right_leg_connections:
            return COLORS["right_leg"]

        return (255, 255, 255)

    # ============================================================
    # DRAW SKELETON LINES
    # ============================================================

    line_thickness = 2

    for start_idx, end_idx in POSE_CONNECTIONS:

        if start_idx >= len(points) or end_idx >= len(points):
            continue

        p1 = points[start_idx]
        p2 = points[end_idx]

        if p1["conf"] < 0.5 or p2["conf"] < 0.5:
            continue

        pt1 = (
            int(p1["x"]),
            int(p1["y"])
        )

        pt2 = (
            int(p2["x"]),
            int(p2["y"])
        )

        color = get_connection_color(
            start_idx,
            end_idx
        )

        cv2.line(
            frame,
            pt1,
            pt2,
            color,
            line_thickness,
            cv2.LINE_AA
        )

    # ============================================================
    # DRAW KEYPOINT DOTS
    # ============================================================

    point_radius = 2

    for idx, p in enumerate(points):

        if p["conf"] < 0.5:
            continue

        x = int(p["x"])
        y = int(p["y"])

        # Tentukan warna titik berdasarkan bagian tubuh
        if idx in {0, 1, 2, 3, 4}:
            color = COLORS["head"]

        elif idx in {5, 7, 9}:
            color = COLORS["left_arm"]

        elif idx in {6, 8, 10}:
            color = COLORS["right_arm"]

        elif idx in {5, 6, 11, 12}:
            color = COLORS["torso"]

        elif idx in {11, 13, 15}:
            color = COLORS["left_leg"]

        elif idx in {12, 14, 16}:
            color = COLORS["right_leg"]

        else:
            color = (255, 255, 255)

        # Outer colored dot
        cv2.circle(
            frame,
            (x, y),
            point_radius,
            color,
            -1,
            cv2.LINE_AA
        )

        # Inner white dot
        cv2.circle(
            frame,
            (x, y),
            3,
            (255, 255, 255),
            -1,
            cv2.LINE_AA
        )

    return frame