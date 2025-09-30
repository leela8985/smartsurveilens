import os
import io
import base64
from typing import Any, Optional
from PIL import Image

# try local transformers first
try:
    from transformers import pipeline, AutoProcessor, AutoModelForVision2Seq
    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False

import requests
from .config import HF_TOKEN

HF_API = "https://api-inference.huggingface.co/models/"

def hf_inference(model: str, payload: Any, is_image: bool = False, timeout: int = 30):
    if not HF_TOKEN:
        return None
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    url = HF_API + model
    try:
        if is_image and "file" in payload:
            files = {"file": payload["file"]}
            r = requests.post(url, headers=headers, files=files, timeout=timeout)
        else:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        r.raise_for_status()
        # try return JSON if possible, otherwise raw bytes
        try:
            return r.json()
        except Exception:
            return r.content
    except Exception:
        return None

def caption_image_pillow(pil_image: Image.Image, model: str = "Salesforce/blip-image-captioning-base"):
    """
    Returns a caption string or a HF response dict.
    Preference:
     - local transformers pipeline (if available)
     - Hugging Face Inference API if HF_TOKEN present
     - offline placeholder string
    """
    # local transformers (image-to-text) if available
    if _HAS_TRANSFORMERS:
        try:
            # use generic image-to-text pipeline if available
            img2text = pipeline("image-to-text", model=model)
            out = img2text(pil_image)
            if isinstance(out, list) and out:
                # pipeline returns list of dicts with 'generated_text' or 'caption'
                return out[0].get("generated_text") or out[0].get("caption") or str(out)
            return str(out)
        except Exception:
            pass

    # try HF Inference API
    try:
        buf = io.BytesIO()
        pil_image.save(buf, format="JPEG")
        buf.seek(0)
        resp = hf_inference(model, {"file": buf}, is_image=True)
        if isinstance(resp, dict):
            # inference API shape varies; try common keys
            if "generated_text" in resp:
                return resp["generated_text"]
            if "caption" in resp:
                return resp["caption"]
        if isinstance(resp, list) and resp and isinstance(resp[0], dict):
            return resp[0].get("generated_text") or resp[0].get("caption") or str(resp)
    except Exception:
        pass

    return "Generated caption (offline placeholder)."

def tts_synthesize(text: str, model: str = None, timeout: int = 60) -> Optional[bytes]:
    """
    Synthesize speech for `text`. Returns raw audio bytes (e.g. WAV/MP3) on success,
    or None on failure.

    Preference order:
      1) local transformers TTS pipeline (if transformers installed)
      2) Hugging Face Inference API (requires HF_TOKEN)
    """
    # choose model from env if not provided
    if model is None:
        model = os.getenv("TTS_MODEL", "")

    # 1) local transformers pipeline
    if _HAS_TRANSFORMERS:
        try:
            tts_pipe = pipeline("text-to-speech", model=model) if model else pipeline("text-to-speech")
            out = tts_pipe(text)
            # pipeline may return list/dict with 'audio' as bytes or base64
            if isinstance(out, list) and out and isinstance(out[0], dict):
                audio = out[0].get("audio") or out[0].get("wav") or out[0].get("speech")
                if isinstance(audio, (bytes, bytearray)):
                    return bytes(audio)
                # sometimes audio is base64 string
                if isinstance(audio, str):
                    try:
                        return base64.b64decode(audio)
                    except Exception:
                        pass
            if isinstance(out, dict):
                audio = out.get("audio")
                if isinstance(audio, (bytes, bytearray)):
                    return bytes(audio)
                if isinstance(audio, str):
                    try:
                        return base64.b64decode(audio)
                    except Exception:
                        pass
        except Exception:
            pass

    # 2) Hugging Face Inference API (raw content)
    if HF_TOKEN and model:
        try:
            headers = {"Authorization": f"Bearer {HF_TOKEN}"}
            url = HF_API + model
            r = requests.post(url, headers=headers, json={"inputs": text}, timeout=timeout)
            r.raise_for_status()
            # return raw bytes (audio)
            return r.content
        except Exception:
            pass

    return None