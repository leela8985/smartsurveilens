import cv2
import time
import os
import threading
from datetime import datetime
from backend.email_alert import send_email_alert  # existing helper

class VideoStreamer:
    """
    Simple MJPEG streamer from laptop camera.
    If enable_obj=True, attempts to lazy-load ultralytics.YOLO('yolov8n.pt')
    If enable_gest=True, attempts to lazy-load mediapipe Hands and runs a small finger-count classifier.
    Gesture actions:
      - One  : open WhatsApp Web
      - Two  : take a photo (saved to captures/)
      - Three: open VSCode (tries `code`)
      - Fist : stop/close the camera stream
    """
    def __init__(self, source=0, enable_obj=False, enable_gest=False):
        self.source = source
        self.enable_obj = enable_obj
        self.enable_gest = enable_gest
        self.cap = None
        self.model = None  # YOLO model
        self.mp_hands = None
        self.hands = None

        # gesture action state
        self._last_trigger = {}            # label -> last trigger timestamp
        self._trigger_cooldown = 3.0       # seconds between same action triggers
        self._stop_requested = False       # set True to end streaming loop
        self._captures_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "captures"))
        os.makedirs(self._captures_dir, exist_ok=True)
        self._last_alert = {}                # reason -> timestamp
        self._alert_cooldown = 20.0          # seconds between same alerts

    def _ensure_cap(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.source)
            if not self.cap.isOpened():
                # try index 0 fallback
                self.cap = cv2.VideoCapture(0)

    def _load_yolo(self):
        if not self.enable_obj or self.model is not None:
            return
        try:
            from ultralytics import YOLO
            self.model = YOLO("yolov8n.pt")  # will download if missing
            print("YOLO model loaded for live detection.")
        except Exception as e:
            print("YOLO not available - object detection disabled:", e)
            self.model = None

    def _load_hands(self):
        if not self.enable_gest or self.hands is not None:
            return
        try:
            import mediapipe as mp
            self.mp_hands = mp
            # runtime-friendly settings
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=2,
                min_detection_confidence=0.5, min_tracking_confidence=0.5
            )
            print("Mediapipe Hands loaded.")
        except Exception as e:
            print("Mediapipe not available - gesture detection disabled:", e)
            self.hands = None
            self.mp_hands = None

    def _classify_by_finger_count(self, landmarks, image_w, image_h):
        """
        Simple finger-count-based gesture classifier.
        landmarks: list of normalized landmark (x,y) tuples for one hand (21 points)
        Returns a label string (Fist, One, Two, Three, Four, Five, Unknown)
        """
        try:
            # landmark indices for finger tips and pip
            tips = [4, 8, 12, 16, 20]
            pips = [2, 6, 10, 14, 18]
            coords = [(int(lm.x * image_w), int(lm.y * image_h)) for lm in landmarks]
            fingers_up = 0
            # For fingers except thumb, compare y of tip < y of pip (image origin top-left)
            for tip_idx, pip_idx in zip(tips[1:], pips[1:]):
                tip_y = landmarks[tip_idx].y
                pip_y = landmarks[pip_idx].y
                if tip_y < pip_y:
                    fingers_up += 1
            # Thumb: use x difference (assumes roughly upright hand)
            # if tip x is to the right of ip x for right hand -> extended (heuristic)
            try:
                thumb_tip_x = landmarks[4].x
                thumb_ip_x = landmarks[2].x
                if thumb_tip_x - thumb_ip_x > 0.03:
                    fingers_up += 1
            except Exception:
                pass

            label_map = {0: "Fist", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Open"}
            return label_map.get(fingers_up, f"{fingers_up}")
        except Exception:
            return "Unknown"

    def _trigger_action(self, label, frame=None):
        """Run action for a detected gesture label (non-blocking)."""
        now = time.time()
        last = self._last_trigger.get(label, 0)
        if now - last < self._trigger_cooldown:
            return
        self._last_trigger[label] = now

        def do_open_whatsapp():
            try:
                webbrowser.open("https://web.whatsapp.com/", new=2)
                print("Opened WhatsApp Web.")
            except Exception as e:
                print("Failed to open WhatsApp:", e)

        def do_take_photo(frame_img):
            try:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = os.path.join(self._captures_dir, f"capture_{ts}.jpg")
                # ensure BGR frame saved as JPEG
                cv2.imwrite(fname, frame_img)
                print("Saved photo to", fname)
            except Exception as e:
                print("Failed to save photo:", e)

        def do_open_vscode():
            try:
                # try 'code' cli
                subprocess.Popen(["code"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print("Launched VSCode (via 'code').")
            except Exception as e:
                try:
                    # fallback: try to open vscode executable by file association on Windows
                    if os.name == "nt":
                        # common default install path (may vary)
                        possible = [
                            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"),
                            os.path.expandvars(r"%ProgramFiles%\Microsoft VS Code\Code.exe")
                        ]
                        for p in possible:
                            if p and os.path.exists(p):
                                os.startfile(p)
                                print("Launched VSCode via startfile:", p)
                                return
                    print("Failed to launch VSCode with 'code' CLI:", e)
                except Exception as ee:
                    print("Fallback failed to launch VSCode:", ee)

        def do_stop_camera():
            try:
                print("Stop requested via gesture.")
                self._stop_requested = True
            except Exception as e:
                print("Failed to request stop:", e)

        # dispatch
        if label == "One":
            threading.Thread(target=do_open_whatsapp, daemon=True).start()
        elif label == "Two":
            if frame is not None:
                # copy frame to avoid race with encoder
                frame_copy = frame.copy()
                threading.Thread(target=do_take_photo, args=(frame_copy,), daemon=True).start()
        elif label == "Three":
            threading.Thread(target=do_open_vscode, daemon=True).start()
        elif label == "Fist":
            threading.Thread(target=do_stop_camera, daemon=True).start()
        else:
            # no-op for other gestures
            pass

    def _raise_alert(self, reason, frame):
        now = time.time()
        last = self._last_alert.get(reason, 0)
        if now - last < self._alert_cooldown:
            return
        self._last_alert[reason] = now

        # save evidence
        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "alerts"))
            os.makedirs(out_dir, exist_ok=True)
            fname = os.path.join(out_dir, f"alert_{reason.replace(' ','_')}_{ts}.jpg")
            cv2.imwrite(fname, frame)
        except Exception as e:
            fname = None
            print("Alert save failed:", e)

        # send email (non-blocking) using existing backend.email_alert.send_email_alert
        def send_email():
            try:
                from backend.email_alert import send_email_alert
                subject = f"Surveillance alert: {reason}"
                body = f"Alert detected: {reason} at {ts}"
                send_email_alert(subject, body, attachment_path=fname)
                print("Alert email sent:", reason)
            except Exception as e:
                print("Alert email failed:", e)

        threading.Thread(target=send_email, daemon=True).start()

    def gen(self, read_delay=0.0):
        self._ensure_cap()
        self._load_yolo()
        self._load_hands()

        if self.cap is None or not self.cap.isOpened():
            import numpy as np
            blank = 255 * np.ones((240, 320, 3), dtype=np.uint8)
            cv2.putText(blank, "Camera unavailable", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            ret, jpeg = cv2.imencode('.jpg', blank)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            return

        try:
            import numpy as np
        except Exception:
            print("numpy not available - streaming disabled")
            return

        knife_seen_confirmed = False  # new state variable
        knife_alert_frames = 0        # counter for consecutive frames with knife detected

        while True:
            if self._stop_requested:
                # break loop and release camera
                break

            ret, frame = self.cap.read()
            if not ret:
                break

            # object detection (persons) if model loaded
            if self.model is not None:
                try:
                    results = self.model(frame, imgsz=640, verbose=False)
                    person_count = 0
                    for r in results:
                        for box in getattr(r, "boxes", []):
                            try:
                                cls = int(box.cls.cpu().numpy()) if hasattr(box, "cls") else int(box.cls)
                            except Exception:
                                cls = int(getattr(box, "cls", -1))
                            name = self.model.names[cls] if hasattr(self.model, "names") else str(cls)
                            if name == "person" or str(cls) == "0":
                                person_count += 1
                                try:
                                    xyxy = box.xyxy.cpu().numpy().astype(int)[0]
                                    x1, y1, x2, y2 = map(int, xyxy)
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                except Exception:
                                    continue
                    cv2.putText(frame, f"Persons: {person_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
                except Exception as e:
                    print("YOLO inference error (continuing without boxes):", e)

            # gesture detection using Mediapipe Hands
            gesture_label = None
            if self.hands is not None:
                try:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = self.hands.process(rgb)
                    if results.multi_hand_landmarks:
                        for hand_landmarks in results.multi_hand_landmarks:
                            # draw landmarks
                            if self.mp_hands:
                                mp_draw = self.mp_hands.solutions.drawing_utils
                                mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.solutions.hands.HAND_CONNECTIONS)
                            # classify gesture using finger count
                            label = self._classify_by_finger_count(hand_landmarks.landmark, frame.shape[1], frame.shape[0])
                            gesture_label = label
                            # overlay label near wrist landmark
                            try:
                                wrist = hand_landmarks.landmark[0]
                                x = int(wrist.x * frame.shape[1])
                                y = int(wrist.y * frame.shape[0]) - 10
                                cv2.putText(frame, f"Gesture: {label}", (max(5, x), max(15, y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
                            except Exception:
                                pass

                            # if fist detected -> request stop and break out to stop stream cleanly
                            if label == "Fist":
                                # trigger the action (debounced) and request a graceful stop
                                try:
                                    self._trigger_action(label, frame=frame)
                                except Exception:
                                    pass
                                # set stop flag — generator loop will exit cleanly after this iteration
                                self._stop_requested = True
                                print("Fist detected — requesting stream stop.")
                                break
                            # trigger action for this detected label (debounced for others)
                            if label:
                                self._trigger_action(label, frame=frame)
                except Exception as e:
                    print("Mediapipe processing error:", e)
            
            try:
                # import here to avoid circular import at module load time
                from backend.gesture_state import set_latest_gesture
                set_latest_gesture(label)
            except Exception:
                # non-fatal: continue if shared state cannot be set
                pass

            # Knife detection logic (simplified example)
            knife_seen = False  # reset each frame
            if self.model is not None:
                try:
                    results = self.model(frame, imgsz=640, verbose=False)
                    for r in results:
                        for box in getattr(r, "boxes", []):
                            try:
                                cls = int(box.cls.cpu().numpy()) if hasattr(box, "cls") else int(box.cls)
                            except Exception:
                                cls = int(getattr(box, "cls", -1))
                            name = self.model.names[cls] if hasattr(self.model, "names") else str(cls)
                            # check for knife class (assuming class ID 39 for knives)
                            if name == "knife" or str(cls) == "39":
                                knife_seen = True
                                try:
                                    xyxy = box.xyxy.cpu().numpy().astype(int)[0]
                                    x1, y1, x2, y2 = map(int, xyxy)
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                                except Exception:
                                    continue
                except Exception as e:
                    print("YOLO inference error (knife detection):", e)

            # new knife detection confirmation logic
            if knife_seen:
                knife_alert_frames += 1
            else:
                knife_alert_frames = 0

            # if knife is seen and confirmed for 5 frames, trigger alert
            if knife_alert_frames >= 5:
                knife_seen_confirmed = True
                # draw alert message
                cv2.putText(frame, "ALERT: Knife detected!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
            else:
                knife_seen_confirmed = False

            # encode as JPEG
            ret2, jpeg = cv2.imencode('.jpg', frame)
            if not ret2:
                continue
            frame_bytes = jpeg.tobytes()
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            if read_delay:
                time.sleep(read_delay)

        try:
            self.cap.release()
        except Exception:
            pass