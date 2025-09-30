import streamlit as st
from utils.layout import save_uploaded_video, list_uploaded_videos
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from backend.anomaly_detector import detect_anomalies

def display_anomaly_detection():
    st.title("Anomaly Detection")
    st.write("Upload a video to analyze for anomalous activities.")

    uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "mov", "avi"])
    
    if uploaded_file is not None:
        st.video(uploaded_file)
        # Placeholder for anomaly detection logic
        st.write("Analyzing video for anomalies...")
        # Here you would call the backend anomaly detection function
        # results = detect_anomalies(uploaded_file)
        # st.write(results)

def show_anomaly():
    st.header("Anomaly Detection (placeholder)")
    video_path = save_uploaded_video(key="anomaly_uploader")
    if not video_path:
        videos = list_uploaded_videos()
        if videos:
            choice = st.selectbox("Or pick an uploaded video", videos, format_func=lambda p: p.name)
            if choice:
                video_path = str(choice)
    if not video_path:
        st.info("Upload or select a video to analyze.")
        return

    threshold = st.slider("Sensitivity (higher = more sensitive)", 0.1, 1.0, 0.5)
    with st.spinner("Running anomaly detection (simple motion heuristic)..."):
        findings = detect_anomalies(video_path, sensitivity=threshold)

    if not findings:
        st.success("No anomalies detected.")
    else:
        st.error(f"Detected {len(findings)} suspicious segments")
        for f in findings:
            st.write(f)

if __name__ == "__main__":
    display_anomaly_detection()