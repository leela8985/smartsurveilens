import smtplib
from email.message import EmailMessage

def send_alert_email(image_path, description):
    msg = EmailMessage()
    msg['Subject'] = '🚨 Crime Alert'
    msg['From'] = 'leelamohankurmapu2004@gmail.com'
    msg['To'] = 'mounika24.adarsh@gmail.com'
    msg.set_content(description)

    with open(image_path, 'rb') as img:
        msg.add_attachment(img.read(), maintype='image', subtype='jpeg', filename='alert.jpg')

    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
        smtp.login( 'leelamohankurmapu2004@gmail.com', 'nbmj nfgt etno ogci')
        smtp.send_message(msg)