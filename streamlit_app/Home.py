import streamlit as st
import os, sys
from backend import config as cfg

CUR_DIR = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(CUR_DIR, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from SummaryTab import show_summary
from UpscaleTab import show_upscale
from AnomalyTab import show_anomaly
from AlertsTab import show_alerts

st.set_page_config(page_title="Smart SurveyLens", layout="wide")
st.title("Smart SurveyLens")
st.sidebar.title("Navigation")

TAB_MAP = {
    "Summary": show_summary,
    "Upscale": show_upscale,
    "Anomaly": show_anomaly,
    "Alerts": show_alerts,
}

choice = st.sidebar.radio("Choose feature", list(TAB_MAP.keys()))
TAB_MAP[choice]()