import cv2
import os
from datetime import datetime

def save_frame(frame):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"static/alert_{timestamp}.jpg"
    cv2.imwrite(path, frame)
    return path