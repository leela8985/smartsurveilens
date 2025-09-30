import os, smtplib
from email.message import EmailMessage

EMAIL_USER = os.environ.get("EMAIL_USER")
EMAIL_PASS = os.environ.get("EMAIL_PASS")
EMAIL_TO   = os.environ.get("EMAIL_TO", EMAIL_USER)

msg = EmailMessage()
msg['Subject'] = 'SMTP test'
msg['From'] = EMAIL_USER
msg['To'] = EMAIL_TO
msg.set_content('SMTP test message')

try:
    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
        smtp.login(EMAIL_USER, EMAIL_PASS)
        smtp.send_message(msg)
    print("SMTP test: message sent")
except Exception as e:
    print("SMTP test failed:", e)