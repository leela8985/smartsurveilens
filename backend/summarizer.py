from typing import List
from PIL import Image
import cv2
import os

from .huggingface_client import caption_image_pillow
from .config import HF_SUMMARIZER_LOCAL_PATH

# try transformers locally
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False

_summarizer = None

def _get_summarizer():
    global _summarizer
    if not _HAS_TRANSFORMERS:
        return None
    if _summarizer is not None:
        return _summarizer

    local_path = HF_SUMMARIZER_LOCAL_PATH
    if local_path and os.path.exists(local_path):
        try:
            tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(local_path, local_files_only=True)
            _summarizer = pipeline("summarization", model=model, tokenizer=tokenizer)
            return _summarizer
        except Exception:
            _summarizer = None

    # fallback to hub (may download)
    try:
        _summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
        return _summarizer
    except Exception:
        _summarizer = None
        return None

def _extract_frames(video_path: str, max_frames: int = 6) -> List[Image.Image]:
    if not os.path.exists(video_path):
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or 1
    indices = [int(i * total / max_frames) for i in range(max_frames)]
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

def summarize_video(video_path: str) -> str:
    frames = _extract_frames(video_path, max_frames=6)
    if not frames:
        return "No frames could be extracted from the video."

    captions = []
    for f in frames:
        try:
            cap = caption_image_pillow(f)
            if isinstance(cap, dict):
                text = cap.get("generated_text") or cap.get("caption") or str(cap)
            else:
                text = str(cap)
        except Exception:
            text = "Generated caption (offline placeholder)."
        captions.append(text)

    combined = " ".join([c for c in captions if c and c.strip()]).strip()
    if not combined:
        return "No descriptive captions could be produced."

    summarizer = _get_summarizer()
    if summarizer:
        try:
            # pick safe max/min lengths relative to input
            tok_len = None
            try:
                tok_len = len(getattr(summarizer, "tokenizer").encode(combined, add_special_tokens=False))
            except Exception:
                tok_len = len(combined.split())
            max_len = min(130, max(25, tok_len // 2))
            min_len = max(10, max_len // 3)
            out = summarizer(combined, max_length=max_len, min_length=min_len, truncation=True)
            if isinstance(out, list) and out:
                return out[0].get("summary_text") or combined
        except Exception:
            pass

    return combined