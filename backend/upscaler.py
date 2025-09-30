import requests
from PIL import Image
import cv2
from typing import List
from pathlib import Path

HUGGINGFACE_API_URL = "https://api-inference.huggingface.co/models/your_model_name"
HUGGINGFACE_API_TOKEN = "your_huggingface_api_token"

def upscale_image(image):
    headers = {
        "Authorization": f"Bearer {HUGGINGFACE_API_TOKEN}"
    }
    
    response = requests.post(HUGGINGFACE_API_URL, headers=headers, files={"file": image})

    if response.status_code != 200:
        print(f"[ERROR] Hugging Face API failed: {response.status_code}")
        return None

    return response.content

def _extract_frames(video_path: str, n: int = 6) -> List[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        total = 1
    indices = [int(i * total / n) for i in range(n)]
    frames: List[Image.Image] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame))
    cap.release()
    return frames

def upscale_frames(video_path: str, factor: int = 2, return_samples: bool = True) -> List[Image.Image]:
    """
    Extract sample frames from the video and return upscaled PIL images.
    If return_samples is False return an empty list (placeholder for full-video processing).
    """
    frames = _extract_frames(video_path, n=6)
    upscaled: List[Image.Image] = []
    for f in frames:
        w, h = f.size
        try:
            up = f.resize((w * factor, h * factor), Image.LANCZOS)
        except Exception:
            # fallback: return original if resize fails
            up = f.copy()
        upscaled.append(up)
    return upscaled if return_samples else []