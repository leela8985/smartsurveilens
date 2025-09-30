import streamlit as st
from utils.layout import save_uploaded_video, list_uploaded_videos
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from backend.upscaler import upscale_frames

def show_upscale():
    st.header("Video Upscaling (placeholder)")
    video_path = save_uploaded_video(key="upscale_uploader")
    if not video_path:
        videos = list_uploaded_videos()
        if videos:
            choice = st.selectbox("Or pick an uploaded video", videos, format_func=lambda p: p.name)
            if choice:
                video_path = str(choice)

    if not video_path:
        st.info("Upload or select a video to upscale.")
        return

    factor = st.selectbox("Upscale factor", [2, 4], index=0)
    with st.spinner("Upscaling frames (local simple resize)..."):
        up_frames = upscale_frames(video_path, factor=factor, return_samples=True)

    if up_frames:
        st.success("Sample upscaled frames")
        cols = st.columns(min(3, len(up_frames)))
        for i, f in enumerate(up_frames):
            cols[i % 3].image(f, use_column_width=True)
    else:
        st.info("No frames available.")

def upscale_video(video_file):
    # Placeholder function for video upscaling logic
    # This should call the backend/upscaler.py functionality
    st.write("Video upscaling functionality will be implemented here.")

def main():
    st.title("Video Upscaling")
    st.write("Upload a video to enhance its resolution.")

    video_file = st.file_uploader("Choose a video...", type=["mp4", "mov", "avi"])
    
    if video_file is not None:
        st.video(video_file)
        if st.button("Upscale Video"):
            upscale_video(video_file)
    show_upscale()

if __name__ == "__main__":
    main()