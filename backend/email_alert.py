import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import os
from dotenv import load_dotenv

load_dotenv()

EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD")
EMAILJS_SERVICE_ID = os.getenv("EMAILJS_SERVICE_ID")
EMAILJS_TEMPLATE_ID = os.getenv("EMAILJS_TEMPLATE_ID")
EMAILJS_USER_ID = os.getenv("EMAILJS_USER_ID")

def send_email_alert(to_email: str, subject: str, body: str) -> bool:
    """
    Placeholder: real EmailJS or SMTP integration should go here.
    For now return True only if ALLOW_EMAIL_TEST is set in env (simulate send).
    """
    return bool(os.getenv("ALLOW_EMAIL_TEST", ""))