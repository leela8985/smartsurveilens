import cv2
import os
from typing import List, Dict

def detect_anomalies(video_path: str, sensitivity: float = 0.5) -> List[Dict]:
    """
    Motion-based anomaly detector (placeholder).
    Returns list of dicts {'frame': int, 'motion_score': float}.
    On error returns empty list.
    """
    if not os.path.exists(video_path):
        # explicit, easy-to-see error
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {video_path} (codec/ffmpeg issue?)")

    anomalies = []
    ret, prev = cap.read()
    if not ret:
        cap.release()
        return []

    prev = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    frame_idx = 1
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(gray, prev)
            score = float(diff.mean()) / 255.0
            if score > sensitivity:
                anomalies.append({"frame": frame_idx, "motion_score": round(score, 3)})
            prev = gray
            frame_idx += 1
    finally:
        cap.release()
    return anomalies