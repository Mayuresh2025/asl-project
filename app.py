from flask import Flask, render_template, Response, jsonify, request, session, redirect, url_for
import cv2
import mediapipe as mp
import os
import csv
import subprocess
import time
from dotenv import load_dotenv
from authlib.integrations.flask_client import OAuth

from gesture_recognition import load_and_train_model, predict_gesture

# =====================
# APP CONFIG
# =====================
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev_secret_key")

# =====================
# CAMERA (LAZY INIT)
# =====================
camera = None

# =====================
# OAUTH (OPTIONAL – NOT BLOCKING CAMERA)
# =====================
oauth = OAuth(app)
google = oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)

# =====================
# LOAD MODEL
# =====================
model, current_accuracy = load_and_train_model()

# =====================
# MEDIAPIPE SETUP
# =====================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
mp_draw = mp.solutions.drawing_utils

# =====================
# GLOBAL STATE
# =====================
latest_prediction = "No gesture detected"
latest_landmarks = []
last_prediction = None
speak_enabled = True
last_spoken = 0

word_mode = False
word_buffer = []

# =====================
# VIDEO STREAM (CORRECT)
# =====================
def gen_frames():
    global camera, latest_prediction, latest_landmarks
    global last_prediction, last_spoken, word_mode, word_buffer

    # Open webcam ONLY when needed
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        time.sleep(0.5)

    try:
        while True:
            success, frame = camera.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                    base_x = hand_landmarks.landmark[0].x
                    base_y = hand_landmarks.landmark[0].y

                    x_vals = [lm.x - base_x for lm in hand_landmarks.landmark]
                    y_vals = [lm.y - base_y for lm in hand_landmarks.landmark]
                    landmarks = x_vals + y_vals

                    latest_landmarks = landmarks
                    prediction = predict_gesture(model, landmarks)

                    if prediction:
                        if prediction == last_prediction:
                            if time.time() - last_spoken > 1.5:
                                latest_prediction = prediction
                                if word_mode:
                                    word_buffer.append(prediction)

                                if speak_enabled:
                                    subprocess.Popen([
                                        "python", "-c",
                                        f"import pyttsx3; e=pyttsx3.init(); e.say('{prediction}'); e.runAndWait()"
                                    ])
                                last_spoken = time.time()
                        else:
                            last_prediction = prediction

                    cv2.putText(
                        frame,
                        f"Gesture: {latest_prediction}",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
            else:
                latest_prediction = "No gesture detected"
                latest_landmarks = []
                last_prediction = None

            _, buffer = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            )

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

    finally:
        if camera is not None:
            camera.release()
            camera = None
            print("📷 Webcam released")

# =====================
# ROUTES
# =====================
@app.route("/")
def index():
    return render_template("index.html", user=session.get("user"))

@app.route("/video")
def video():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/get_prediction")
def get_prediction():
    return jsonify({"prediction": latest_prediction})

@app.route("/get_accuracy")
def get_accuracy():
    return jsonify({"accuracy": round(current_accuracy * 100, 2)})

@app.route("/toggle_speak", methods=["POST"])
def toggle_speak():
    global speak_enabled
    data = request.get_json() or {}
    speak_enabled = data.get("enabled", True)
    return jsonify({"speak_enabled": speak_enabled})

# =====================
# TRAINING
# =====================
@app.route("/train_model", methods=["POST"])
def train_model():
    global model, current_accuracy
    model, current_accuracy = load_and_train_model()
    return jsonify({
        "message": "Training complete",
        "accuracy": round(current_accuracy * 100, 2),
    })

@app.route("/start_collection", methods=["POST"])
def start_collection():
    global camera

    label = request.json.get("label", "").strip()
    if not label:
        return jsonify({"status": "error", "message": "Label required"})

    filename = "gesture_data.csv"
    file_exists = os.path.isfile(filename)

    samples = 0
    max_samples = 100

    while samples < max_samples:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        ret, frame = camera.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                x_vals = [lm.x for lm in hand_landmarks.landmark]
                y_vals = [lm.y for lm in hand_landmarks.landmark]

                base_x, base_y = x_vals[0], y_vals[0]
                landmarks = [(x - base_x) for x in x_vals] + [(y - base_y) for y in y_vals]

                if len(landmarks) == 42:
                    with open(filename, "a", newline="") as f:
                        writer = csv.writer(f)
                        if not file_exists:
                            writer.writerow(["label"] + [f"f{i}" for i in range(42)])
                            file_exists = True
                        writer.writerow([label] + landmarks)
                        samples += 1

        cv2.waitKey(10)

    return jsonify({"status": "success", "samples": samples})

# =====================
# WORD MODE
# =====================
@app.route("/start_word_mode", methods=["POST"])
def start_word_mode():
    global word_mode, word_buffer
    word_mode = True
    word_buffer = []
    return jsonify({"message": "Word mode started"})

@app.route("/finish_word", methods=["POST"])
def finish_word():
    global word_mode, word_buffer
    word_mode = False
    return jsonify({"word": "".join(word_buffer)})

# =====================
# RUN
# =====================
if __name__ == "__main__":
    print("🚀 Flask server running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
