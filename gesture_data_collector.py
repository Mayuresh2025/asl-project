import cv2
import csv
import os
import mediapipe as mp

# =========================
# CONFIG
# =========================
CSV_FILE = "gesture_data.csv"
SAMPLES_PER_LABEL = 100

LABEL = input("Enter gesture label (e.g. A, HELLO): ").strip().upper()
if not LABEL:
    raise ValueError("Gesture label cannot be empty")

# =========================
# MEDIAPIPE
# =========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# =========================
# CSV SETUP
# =========================
file_exists = os.path.isfile(CSV_FILE)

with open(CSV_FILE, "a", newline="") as f:
    writer = csv.writer(f)

    if not file_exists:
        header = ["label"]
        header += [f"x{i}" for i in range(21)]
        header += [f"y{i}" for i in range(21)]
        writer.writerow(header)

    # =========================
    # CAMERA
    # =========================
    cap = cv2.VideoCapture(0)
    sample_count = 0

    print(f"📸 Collecting {SAMPLES_PER_LABEL} samples for label: {LABEL}")

    while cap.isOpened() and sample_count < SAMPLES_PER_LABEL:
        success, frame = cap.read()
        if not success:
            break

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

                # Normalize landmarks
                base_x = hand_landmarks.landmark[0].x
                base_y = hand_landmarks.landmark[0].y

                x_vals = [lm.x - base_x for lm in hand_landmarks.landmark]
                y_vals = [lm.y - base_y for lm in hand_landmarks.landmark]

                writer.writerow([LABEL] + x_vals + y_vals)
                sample_count += 1

        # UI feedback
        cv2.putText(
            frame,
            f"Samples: {sample_count}/{SAMPLES_PER_LABEL}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Gesture Data Collector", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to abort
            break

    cap.release()
    cv2.destroyAllWindows()

print(f"✅ Collected {sample_count} samples for label '{LABEL}'")
print("📁 Data saved to gesture_data.csv")
