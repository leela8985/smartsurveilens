import streamlit as st
import os, sys

CUR_DIR = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(CUR_DIR, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.layout import save_uploaded_video, list_uploaded_videos
from backend import summarizer

@st.cache_data(ttl=300)
def _cached_summarize(path: str):
    return summarizer.summarize_video(path)

def show_summary():
    st.header("Video Summarization")
    st.write("Upload a video and receive a natural-language summary describing the contents.")

    info = summarizer._summarizer is not None or (hasattr(summarizer, "_get_summarizer") and callable(summarizer._get_summarizer))
    # show only if model is available
    # (summarizer module prints detailed info in UI on load)
    video_path = save_uploaded_video(key="summary_uploader")
    if not video_path:
        videos = list_uploaded_videos()
        if videos:
            choice = st.selectbox("Or pick an uploaded video", videos, format_func=lambda p: p.name)
            if choice:
                video_path = str(choice)

    if not video_path:
        st.info("Upload or select a video to summarize.")
        return

    with st.spinner("Generating natural-language summary..."):
        try:
            summary = _cached_summarize(video_path)
        except Exception as e:
            st.error(f"Error summarizing video: {e}")
            return

    st.subheader("Summary")
    st.markdown(summary or "No summary available.")

if __name__ == "__main__":
    show_summary()