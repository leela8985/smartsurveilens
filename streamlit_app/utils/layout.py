import streamlit as st
from pathlib import Path
from typing import List

UPLOAD_DIR = Path(__file__).resolve().parents[2] / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

def save_uploaded_video(key: str = "uploader") -> str | None:
    uploaded = st.file_uploader("Upload video file (mp4, mov, avi)", type=["mp4", "mov", "avi"], key=key)
    if uploaded is None:
        return None
    dest = UPLOAD_DIR / uploaded.name
    with open(dest, "wb") as f:
        f.write(uploaded.getbuffer())
    st.success(f"Saved to {dest.name}")
    return str(dest)

def list_uploaded_videos() -> List[Path]:
    return sorted([p for p in UPLOAD_DIR.iterdir() if p.suffix.lower() in [".mp4", ".mov", ".avi"]])

def main_layout():
    st.title("Smart SurveyLens")
    st.sidebar.title("Navigation")
    st.sidebar.markdown("Select a feature from the options below:")

def display_header(title_text: str):
    st.header(title_text)

def display_subheader(subtitle_text: str):
    st.subheader(subtitle_text)

def create_container():
    return st.container()