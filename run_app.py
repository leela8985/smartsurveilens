import streamlit as st
from streamlit_app.Home import home
from streamlit_app.SummaryTab import summary_tab
from streamlit_app.UpscaleTab import upscale_tab
from streamlit_app.AnomalyTab import anomaly_tab
from streamlit_app.AlertsTab import alerts_tab
import subprocess
import sys
import os

def main():
    st.set_page_config(page_title="Smart SurveyLens", layout="wide")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    options = ["Home", "Video Summarization", "Video Upscaling", "Anomaly Detection", "Alerts"]
    choice = st.sidebar.selectbox("Select a tab", options)

    if choice == "Home":
        home()
    elif choice == "Video Summarization":
        summary_tab()
    elif choice == "Video Upscaling":
        upscale_tab()
    elif choice == "Anomaly Detection":
        anomaly_tab()
    elif choice == "Alerts":
        alerts_tab()

    # run the Home.py in streamlit_app
    entry = os.path.join("streamlit_app", "Home.py")
    cmd = [sys.executable, "-m", "streamlit", "run", entry]
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()