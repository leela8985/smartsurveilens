import os
import cv2
import smtplib
from email.message import EmailMessage
from datetime import datetime

VIDEO_PATH = r"D:\smart\Smart Surveillance_Project\WhatsApp Video 2025-09-24 at 21.14.44_317a9008.mp4"
EMAIL_USER = os.environ.get("EMAIL_USER", "leelamohankurmapu2004@gmail.com")
EMAIL_TO   = os.environ.get("EMAIL_TO", "mounika24.adarsh@gmail.com")
EMAIL_PASS = os.environ.get("EMAIL_PASS", "nbmj nfgt etno ogci")  # prefer set via env

# simple motion detector: returns (detected_bool)
def detect_motion(prev_gray, gray, pixel_threshold=50000):
    diff = cv2.absdiff(prev_gray, gray)
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    count = cv2.countNonZero(thresh)
    return count > pixel_threshold

def save_frame(frame, path=None):
    os.makedirs("uploads", exist_ok=True)
    if path is None:
        path = os.path.join("uploads", f"alert_frame_{datetime.now():%Y%m%d_%H%M%S}.jpg")
    cv2.imwrite(path, frame)
    return path

def send_alert_email(image_path, description):
    if not EMAIL_USER or not EMAIL_PASS:
        print("EMAIL_USER or EMAIL_PASS not set. Cannot send email.")
        return False
    msg = EmailMessage()
    msg["Subject"] = "🚨 Crime Alert"
    msg["From"] = EMAIL_USER
    msg["To"] = EMAIL_TO
    msg.set_content(description)
    with open(image_path, "rb") as img:
        msg.add_attachment(img.read(), maintype="image", subtype="jpeg", filename=os.path.basename(image_path))
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(EMAIL_USER, EMAIL_PASS)
            smtp.send_message(msg)
        print("Alert email sent.")
        return True
    except Exception as e:
        print("Failed to send email:", e)
        return False

def process_video(video_path):
    """
    Process the video at video_path.
    Returns: (detection_detected: bool, email_sent: bool, alert_image_path or None)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Unable to open video file:", video_path)
        return False, False, None

    prev_gray = None
    detection_detected = False
    detection_sent = False
    alert_image = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if prev_gray is None:
            prev_gray = gray
            continue

        if detect_motion(prev_gray, gray):
            print("Suspicious activity detected.")
            detection_detected = True
            alert_image = save_frame(frame)
            detection_sent = send_alert_email(alert_image, "Suspicious activity detected in uploaded video.")
            break  # stop after first detection

        prev_gray = gray

    cap.release()
    return detection_detected, detection_sent, alert_image

if __name__ == "__main__":
    detected, sent, img = process_video(VIDEO_PATH)
    print("detected:", detected, "email_sent:", sent, "image:", img)