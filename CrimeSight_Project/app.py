import os
import sys
import time
import threading
from flask import Flask, jsonify
from flask import render_template, request, redirect, url_for, flash, send_from_directory, Response
from werkzeug.utils import secure_filename
import cv2
import requests
import json
import os

# Ensure project root is on sys.path so "backend" and other top-level packages import correctly
CUR_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CUR_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# --- Mediapipe hands & gesture state (replacement) ---
try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands_detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    print("Mediapipe Hands loaded.")
except Exception as e:
    hands_detector = None
    mp_drawing = None
    mp_hands = None
    print("Mediapipe not available:", e)

# thread-safe latest gesture state used by frontend poll
_latest_gesture = {"label": None, "ts": 0.0}
_gesture_lock = threading.Lock()

def _set_latest_gesture(label):
    with _gesture_lock:
        _latest_gesture["label"] = label
        _latest_gesture["ts"] = time.time()

def live_status():
    with _gesture_lock:
        return jsonify(gesture=_latest_gesture["label"], ts=_latest_gesture["ts"])

# simple rule-based classifier (uses Mediapipe hand landmarks)
def _classify_hand_gesture(hand_landmarks, handedness_label=None):
    lm = hand_landmarks.landmark
    # tip indices: thumb=4,index=8,middle=12,ring=16,pinky=20
    def is_finger_up(tip, pip):
        try:
            return lm[tip].y < lm[pip].y
        except Exception:
            return False

    fingers = [
        is_finger_up(8, 6),   # index
        is_finger_up(12, 10), # middle
        is_finger_up(16, 14), # ring
        is_finger_up(20, 18)  # pinky
    ]
    fingers_count = sum(1 for v in fingers if v)

    # thumb test (approx): compare x of tip vs ip depending on handedness
    try:
        if handedness_label and handedness_label.lower().startswith("right"):
            thumb_up = 1 if lm[4].x < lm[3].x else 0
        elif handedness_label:
            thumb_up = 1 if lm[4].x > lm[3].x else 0
        else:
            thumb_up = 1 if lm[4].x < lm[3].x else 0
    except Exception:
        thumb_up = 0

    total = fingers_count + thumb_up

    if total >= 4:
        return "Open palm"
    if total == 0:
        return "Fist"
    # victory (index + middle)
    if fingers_count == 2 and fingers[0] and fingers[1] and not fingers[2] and not fingers[3]:
        return "Victory"
    if thumb_up and fingers_count == 0:
        return "Thumbs up"
    return f"{total} fingers"

# ensure upload folder and app config exist
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
ALLOWED_EXT = {"mp4", "mov", "avi", "mkv"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# create or reuse Flask app object and set config
try:
    app
except NameError:
    app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.secret_key = os.environ.get("FLASK_SECRET", "change-me")

# register live_status route
app.add_url_rule("/live_status", endpoint="live_status", view_func=live_status)

# try to load ultralytics YOLO for object detection (optional)
try:
    from ultralytics import YOLO
    # Let ultralytics download the small model if you don't have a local file:
    yolo_model = YOLO("yolov8n.pt")
    print("YOLO model loaded for live detection.")
except Exception as e:
    yolo_model = None
    print("YOLO not available - object detection disabled:", e)

from main import process_video, detect_motion  # detect_motion from main.py
from video_summarizer import transcribe_and_summarize  # returns {"transcript":..., "summary":..."}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def scan_video_for_objects(video_path, max_frames=300, conf=0.35):
    """Scan video for objects using YOLO, return (detected:bool, alert_image_path or None)."""
    if yolo_model is None:
        return False, None
    cap = cv2.VideoCapture(video_path)
    alert_image = None
    detected = False
    frame_no = 0
    try:
        while frame_no < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            try:
                results = yolo_model(frame, imgsz=640, conf=conf, verbose=False)[0]
                boxes = getattr(results, "boxes", None)
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    cls_ids = boxes.cls.cpu().numpy().astype(int)
                    for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, cls_ids):
                        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                        name = yolo_model.names.get(int(cid), str(cid))
                        label = f"{name} {c:.2f}"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (14, 165, 233), 2)
                        cv2.putText(frame, label, (x1, max(20, y1-6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
                    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
                    fname = f"alert_obj_{int(time.time())}.jpg"
                    path = os.path.join(app.config["UPLOAD_FOLDER"], fname)
                    cv2.imwrite(path, frame)
                    alert_image = path
                    detected = True
                    break
            except Exception as e:
                print("Object scan error:", e)
            frame_no += 1
    finally:
        cap.release()
    return detected, alert_image

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/analyze", methods=["GET", "POST"])
def upload_file():
    if request.method == "GET":
        return render_template("upload.html")

    # POST
    if "video" not in request.files:
        flash("No file part")
        return redirect(request.url)
    file = request.files["video"]
    if file.filename == "":
        flash("No selected file")
        return redirect(request.url)
    if not allowed_file(file.filename):
        flash("Invalid file type")
        return redirect(request.url)

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    # Run motion-based detection (no object-detection scan here)
    try:
        detected, email_sent, alert_image = process_video(save_path)
    except Exception as e:
        detected = False
        email_sent = False
        alert_image = None
        flash(f"Detection failed: {e}")

    # Run transcription + summarization (may take time)
    try:
        summary_result = transcribe_and_summarize(save_path)
        transcript = summary_result.get("transcript", "")
        summary = summary_result.get("summary", "")
    except Exception as e:
        transcript = ""
        summary = f"Transcription/summarization failed: {e}"

    alert_url = None
    if alert_image:
        alert_url = url_for("uploaded_file", filename=os.path.basename(alert_image))

    return render_template(
        "upload.html",
        uploaded_filename=filename,
        detected=detected,
        email_sent=email_sent,
        alert_url=alert_url,
        transcript=transcript,
        summary=summary
    )

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

def gen_live(camera_index=0, pixel_threshold=50000, use_yolo=False, use_gest=False):
    cap = cv2.VideoCapture(camera_index)
    prev_gray = None
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            h, w = frame.shape[:2]

            # gesture detection: update shared state and overlay label + landmarks
            if use_gest and hands_detector is not None:
                try:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = hands_detector.process(rgb)
                    if results.multi_hand_landmarks:
                        handedness_labels = []
                        if results.multi_handedness:
                            for hh in results.multi_handedness:
                                handedness_labels.append(hh.classification[0].label)
                        # pick first detected hand for action (you can extend)
                        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                            # use the correct variable name and bounds-check properly
                            handedness_label = handedness_labels[idx] if idx < len(handedness_labels) else None
                            gesture_label = _classify_hand_gesture(hand_landmarks, handedness_label)
                            _set_latest_gesture(gesture_label)
                            # draw and label
                            if mp_drawing is not None:
                                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                            xs = [int(l.x * w) for l in hand_landmarks.landmark]
                            ys = [int(l.y * h) for l in hand_landmarks.landmark]
                            x_min, y_min = min(xs), min(ys)
                            cv2.rectangle(frame, (x_min - 8, y_min - 28), (x_min + 140, y_min), (0,0,0), -1)
                            cv2.putText(frame, gesture_label, (x_min - 4, y_min - 8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
                    else:
                        # no hands -> clear last gesture
                        _set_latest_gesture(None)
                except Exception as e:
                    print("Live gesture detection error:", e)
                    _set_latest_gesture(None)
            else:
                # gestures not enabled -> clear last gesture
                _set_latest_gesture(None)

            # motion detection overlay (existing)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)

            if prev_gray is None:
                prev_gray = gray
                _, buffer = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                continue

            detected = detect_motion(prev_gray, gray, pixel_threshold=pixel_threshold)
            prev_gray = gray

            label = "SUSPICIOUS" if detected else "No activity"
            color = (0, 0, 255) if detected else (0, 200, 0)
            cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

            _, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        cap.release()

@app.route("/live")
def live_page():
    return render_template("live.html")

from flask import Response, request
from backend.yolo_live import VideoStreamer

@app.route("/live_feed")
def live_feed():
    """
    Returns multipart/x-mixed-replace MJPEG stream from laptop camera.
    Query params:
      obj=1  -> enable YOLO person detection/counting (VideoStreamer or gen_live when combined)
      gest=1 -> enable gesture detection (uses gen_live which updates _set_latest_gesture)
    """
    obj_param = request.args.get("obj", default=None)
    gest_param = request.args.get("gest", default=None)

    enable_obj = False
    enable_gest = False
    if obj_param is not None and str(obj_param).lower() in ("1", "true", "yes", "on"):
        enable_obj = True
    if gest_param is not None and str(gest_param).lower() in ("1", "true", "yes", "on"):
        enable_gest = True

    # If gesture detection requested, use the existing gen_live() which calls _set_latest_gesture(...)
    if enable_gest:
        # keep use_yolo in gen_live if you want YOLO + gestures together
        return Response(gen_live(camera_index=0, pixel_threshold=50000, use_yolo=enable_obj, use_gest=True),
                        mimetype="multipart/x-mixed-replace; boundary=frame")

    # Fallback: use VideoStreamer (unchanged behavior for object-only streaming)
    streamer = VideoStreamer(enable_obj=enable_obj)
    return Response(streamer.gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

def call_openrouter_image_to_text(image_url, model="google/gemini-2.0-flash-exp:free", timeout=30):
    """
    Call OpenRouter to describe an image with retries on 429 and simple file cache.
    Raises RuntimeError on persistent failure.
    """
    import hashlib, time, os

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    # simple filesystem cache to reduce duplicate requests
    cache_dir = os.path.join(os.path.dirname(__file__), "api_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_key = hashlib.sha256((model + "|" + image_url).encode("utf-8")).hexdigest()
    cache_path = os.path.join(cache_dir, cache_key + ".json")
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f).get("result")
        except Exception:
            pass

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the contents of this image in plain text."},
                    {"type": "image_url", "image_url": {"url": image_url}}
                ]
            }
        ]
    }

    max_retries = 4
    backoff = 1.0
    last_resp_text = None

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except Exception as e:
            last_resp_text = str(e)
            # network error -> backoff and retry
            time.sleep(backoff)
            backoff *= 2
            continue

        if resp.status_code == 429:
            # rate limited: honor Retry-After if provided
            ra = resp.headers.get("Retry-After")
            try:
                wait = float(ra) if ra is not None else backoff
            except Exception:
                wait = backoff
            print(f"OpenRouter 429, attempt {attempt}, sleeping {wait}s")
            time.sleep(wait)
            backoff *= 2
            last_resp_text = resp.text
            continue

        if resp.status_code >= 400:
            # log body for debugging, then try a simpler fallback once
            print("OpenRouter error response:", resp.status_code, resp.text)
            last_resp_text = resp.text
            # try fallback only on first non-429 failure
            if attempt == 1:
                fallback_payload = {
                    "model": model,
                    "messages": [
                        {"role": "user", "content": f"Describe the contents of this image: {image_url}"}
                    ]
                }
                try:
                    resp2 = requests.post(url, headers=headers, json=fallback_payload, timeout=timeout)
                    resp2.raise_for_status()
                    j2 = resp2.json()
                    # extract text
                    choices = j2.get("choices") or j2.get("outputs") or []
                    if choices:
                        first = choices[0].get("message") or choices[0]
                        content = first.get("content")
                        if isinstance(content, list):
                            for item in content:
                                if item.get("type") == "text" and item.get("text"):
                                    result = item.get("text").strip()
                                    with open(cache_path, "w", encoding="utf-8") as f:
                                        json.dump({"result": result}, f, ensure_ascii=False)
                                    return result
                        if isinstance(content, str):
                            result = content.strip()
                            with open(cache_path, "w", encoding="utf-8") as f:
                                json.dump({"result": result}, f, ensure_ascii=False)
                            return result
                    # fallback failed, wait and retry loop
                except Exception as e:
                    last_resp_text = str(e)
            time.sleep(backoff)
            backoff *= 2
            continue

        # success
        try:
            resp.raise_for_status()
            j = resp.json()
            choices = j.get("choices") or j.get("outputs") or []
            if choices:
                first = choices[0].get("message") or choices[0]
                content = first.get("content")
                if isinstance(content, list):
                    for item in content:
                        if item.get("type") == "text" and item.get("text"):
                            result = item.get("text").strip()
                            with open(cache_path, "w", encoding="utf-8") as f:
                                json.dump({"result": result}, f, ensure_ascii=False)
                            return result
                if isinstance(content, str):
                    result = content.strip()
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump({"result": result}, f, ensure_ascii=False)
                    return result
            if "result" in j:
                result = str(j["result"])
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({"result": result}, f, ensure_ascii=False)
                return result
            # last fallback: return full json
            result = json.dumps(j, ensure_ascii=False)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({"result": result}, f, ensure_ascii=False)
            return result
        except Exception as e:
            last_resp_text = str(e)
            time.sleep(backoff)
            backoff *= 2

    # all retries failed
    raise RuntimeError(f"OpenRouter fallback failed after {max_retries} attempts: {last_resp_text}")

@app.route("/image2text", methods=["GET", "POST"])
def image2text():
    result = None
    image_url = None
    error = None
    if request.method == "POST":
        image_url = request.form.get("image_url", "").strip()
        if not image_url:
            error = "Please provide an image URL."
        else:
            try:
                result = call_openrouter_image_to_text(image_url)
            except Exception as e:
                error = f"API request failed: {e}"
    return render_template("image2text.html", image_url=image_url, result=result, error=error)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)