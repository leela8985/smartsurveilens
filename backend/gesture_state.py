import time
import threading
from flask import jsonify

_latest_gesture = {"label": None, "ts": 0.0}
_gesture_lock = threading.Lock()

def set_latest_gesture(label):
    with _gesture_lock:
        _latest_gesture["label"] = label
        _latest_gesture["ts"] = time.time()

def get_latest_gesture():
    with _gesture_lock:
        return dict(_latest_gesture)

def live_status():
    g = get_latest_gesture()
    return jsonify(gesture=g["label"], ts=g["ts"])