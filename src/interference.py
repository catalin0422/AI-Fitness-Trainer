import cv2
import mediapipe as mp
import numpy as np
import os
import pickle
from tensorflow.keras.models import load_model

# --- 1. SETUP ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
MODEL_PATH = os.path.join(ROOT_DIR, 'models', 'fitness_lstm.keras')
LABEL_PATH = os.path.join(ROOT_DIR, 'models', 'labels.pkl')

model = load_model(MODEL_PATH)
with open(LABEL_PATH, 'rb') as f:
    labels = list(pickle.load(f))

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
capture = cv2.VideoCapture(2)


# --- 2. MATH UTILITY ---
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0: angle = 360 - angle
    return angle


# --- 3. STATE VARIABLES ---
sequence = []
counter = 0
current_stage = None
form_is_good_this_rep = True
current_exercise = "Detecting..."

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while capture.isOpened():
        ret, frame = capture.read()
        if not ret: break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            # --- 4. PREGĂTIRE DATE & AI ---
            coords = list(np.array([[lan.x, lan.y, lan.z, lan.visibility] for lan in landmarks]).flatten())
            sequence.append(coords)
            sequence = sequence[-30:]

            is_incorrect = False
            prob = 0
            angle = 0
            up_thresh, down_thresh = 0, 0

            if len(sequence) == 30:
                X = np.expand_dims(sequence, axis=0)
                X_centered = X - X[:, :, :1]  # Normalizare

                prediction = model.predict(X_centered, verbose=0)[0]
                current_class = labels[np.argmax(prediction)]
                prob = np.max(prediction)

                # Verifică dacă forma este proastă
                if "Incorrect" in current_class and prob > 0.45:
                    is_incorrect = True
                    form_is_good_this_rep = False

                # --- 5. SMART EXERCISE SWITCHING ---
                if "Curl" in current_class:
                    current_exercise = "BICEP CURLS"
                    # Calculăm unghiul cotului
                    s = [landmarks[11].x, landmarks[11].y]  # Umăr
                    e = [landmarks[13].x, landmarks[13].y]  # Cot
                    w = [landmarks[15].x, landmarks[15].y]  # Încheietură
                    angle = calculate_angle(s, e, w)
                    up_thresh, down_thresh = 30, 160

                elif "Squat" in current_class:
                    current_exercise = "SQUATS"
                    # Calculăm unghiul genunchiului
                    h = [landmarks[23].x, landmarks[23].y]  # Șold
                    k = [landmarks[25].x, landmarks[25].y]  # Genunchi
                    a = [landmarks[27].x, landmarks[27].y]  # Gleznă
                    angle = calculate_angle(h, k, a)
                    up_thresh, down_thresh = 95, 160  # La squat, "sus" e 160+ (drept), "jos" e 95 (îndoit)

                # --- 6. UNIFIED REP COUNTER ---
                # Atenție: La genuflexiuni, mecanica este inversă față de flexii
                if current_exercise == "BICEP CURLS":
                    if angle > down_thresh:
                        if current_stage != "down": form_is_good_this_rep = True
                        current_stage = "down"
                    if angle < up_thresh and current_stage == 'down':
                        if form_is_good_this_rep: counter += 1
                        current_stage = "up"

                elif current_exercise == "SQUATS":
                    if angle < down_thresh:  # Când te lași în jos
                        if current_stage != "down": form_is_good_this_rep = True
                        current_stage = "down"
                    if angle > up_thresh and current_stage == 'down':  # Când te ridici
                        if form_is_good_this_rep: counter += 1
                        current_stage = "up"

            # --- 7. UI PROFESIONAL ---
            ui_color = (0, 0, 255) if is_incorrect else (0, 255, 0)
            status_msg = "WARNING: BAD FORM" if is_incorrect else "FORM: EXCELLENT"

            cv2.rectangle(frame, (0, 0), (640, 80), ui_color, -1)
            cv2.putText(frame, f"REPS: {counter} | {current_exercise}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 255, 255), 3)
            cv2.putText(frame, status_msg, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Rep Integrity Indicator
            integrity_color = (0, 255, 0) if form_is_good_this_rep else (0, 0, 255)
            cv2.circle(frame, (600, 40), 15, integrity_color, -1)

        cv2.imshow('AI Multi-Trainer', frame)
        if cv2.waitKey(10) & 0xFF == ord('q'): break

capture.release()
cv2.destroyAllWindows()