import streamlit as st
from utils.layout import save_uploaded_video, list_uploaded_videos
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from backend.voice_alert import generate_voice_alert
from backend.email_alert import send_email_alert

def alerts_tab():
    st.title("Alerts Configuration")

    st.header("Email Alerts")
    email = st.text_input("Enter your email address:")
    if st.button("Set Up Email Alert"):
        if email:
            send_email_alert(email)
            st.success("Email alert set up successfully!")
        else:
            st.error("Please enter a valid email address.")

    st.header("Voice Alerts")
    voice_alert_message = st.text_input("Enter the message for voice alert:")
    if st.button("Generate Voice Alert"):
        if voice_alert_message:
            generate_voice_alert(voice_alert_message)
            st.success("Voice alert generated successfully!")
        else:
            st.error("Please enter a message for the voice alert.")

def show_alerts():
    st.header("Alerts")
    st.write("Use voice and email alerts (email is a test placeholder).")

    if st.button("Play sample voice alert"):
        audio_path = generate_voice_alert("Attention: suspicious activity detected. Please leave the area.")
        if audio_path:
            st.audio(audio_path)
        else:
            st.info("Voice alert not available (offline placeholder).")

    st.write("---")
    to = st.text_input("Send test email to", value="tester@example.com")
    subj = st.text_input("Subject", value="Smart SurveyLens test alert")
    body = st.text_area("Body", value="This is a test alert from Smart SurveyLens.")
    if st.button("Send test email"):
        ok = send_email_alert(to, subj, body)
        st.success("Email send attempted." if ok else "Email not sent — set ALLOW_EMAIL_TEST=1 to simulate send.")

if __name__ == "__main__":
    alerts_tab()