import cv2
import mediapipe as mp
import numpy as np
import os
import pickle
import subprocess
from tensorflow.keras.models import load_model

# --- 1. SETĂRI RUTĂ ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
MODEL_PATH = os.path.join(ROOT_DIR, 'models', 'fitness_lstm.keras')
LABEL_PATH = os.path.join(ROOT_DIR, 'models', 'labels.pkl')

# --- 2. ÎNCĂRCARE MODEL AI ---
model = load_model(MODEL_PATH)
with open(LABEL_PATH, 'rb') as f:
    labels = list(pickle.load(f))

print(f"✅ Model loaded. Label order: {labels}")

# --- 3. VOICE ---
_current_speech_proc = None

def speak(text):
    global _current_speech_proc
    if _current_speech_proc and _current_speech_proc.poll() is None:
        _current_speech_proc.terminate()
    _current_speech_proc = subprocess.Popen(['say', '-r', '180', text])

# --- 4. INIȚIALIZARE MEDIAPIPE ---
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
capture = cv2.VideoCapture(0)

if not capture.isOpened():
    print("❌ EROARE CRITICĂ: Nu pot accesa camera web (index 0)!")
    exit()

W = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

# --- 5. UNGHI ---
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

# --- 6. NORMALIZARE ---
HIP_IDX = 23

def normalize_sequence(sequence):
    X = np.array(sequence)
    X_reshaped = X.reshape(30, 33, 4)
    hip_x = X_reshaped[:, HIP_IDX, 0:1]
    hip_y = X_reshaped[:, HIP_IDX, 1:2]
    X_reshaped[:, :, 0] -= hip_x
    X_reshaped[:, :, 1] -= hip_y
    return X_reshaped.reshape(30, 132)

# --- 7. HISTORY PANEL UI ---
def draw_history_panel(frame, W, H, history, current_exercise, counter):
    """Draw a semi-transparent panel on the right side showing exercise history."""
    panel_w = 220
    panel_x = W - panel_w
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, 0), (W, H), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title
    cv2.putText(frame, "SESSION LOG", (panel_x + 12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    cv2.line(frame, (panel_x + 8, 40), (W - 8, 40), (60, 60, 60), 1)

    # History entries (past completed sets)
    y = 65
    for entry in history[-10:]:  # show last 10 entries max
        ex_short = "CURL" if "CURL" in entry['exercise'].upper() else "SQUAT"
        color = (34, 197, 94) if ex_short == "CURL" else (234, 179, 8)
        reps = entry['reps']
        text = f"{ex_short}  x{reps}"
        cv2.putText(frame, text, (panel_x + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        y += 28

    # Divider before current set
    if history:
        cv2.line(frame, (panel_x + 8, y), (W - 8, y), (60, 60, 60), 1)
        y += 16

    # Current live set
    if current_exercise != "Detecting...":
        ex_short = "CURL" if "CURL" in current_exercise.upper() else "SQUAT"
        color = (34, 197, 94) if ex_short == "CURL" else (234, 179, 8)
        cv2.putText(frame, "NOW:", (panel_x + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 140), 1)
        y += 22
        cv2.putText(frame, f"{ex_short}  x{counter}", (panel_x + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

# --- 8. VARIABILE DE STARE ---
sequence = []
counter = 0
current_stage = None
form_is_good_this_rep = True
current_exercise = "Detecting..."
last_exercise = None
current_class = "..."
prob = 0.0
angle = 0
bad_form_spoken = False

# FIX 1: Stability buffer — only switch exercise after SWITCH_THRESHOLD
# consecutive frames agree on the new exercise. Prevents a brief stand-still
# from triggering a switch.
SWITCH_THRESHOLD = 20
candidate_exercise = None
candidate_count = 0

# History: list of dicts {"exercise": "BICEP CURLS", "reps": 12}
history = []

print("SISTEM PORNIT. Astept sa detectez miscarea...")
speak("System ready. Start your exercise.")

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while capture.isOpened():
        ret, frame = capture.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)

        is_incorrect = False

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            landmarks = results.pose_landmarks.landmark

            coords = list(np.array([[lan.x, lan.y, lan.z, lan.visibility] for lan in landmarks]).flatten())
            sequence.append(coords)
            sequence = sequence[-30:]

            if len(sequence) == 30:
                X_norm = normalize_sequence(sequence)
                X_input = np.expand_dims(X_norm, axis=0)

                prediction = model.predict(X_input, verbose=0)[0]
                res_index = np.argmax(prediction)
                current_class = labels[res_index]
                prob = prediction[res_index]

                # --- BAD FORM CHECK ---
                if "Incorrect" in current_class and prob > 0.45:
                    is_incorrect = True
                    form_is_good_this_rep = False
                    if not bad_form_spoken:
                        speak("Watch your form!")
                        bad_form_spoken = True
                else:
                    bad_form_spoken = False

                # --- DETECT WHAT EXERCISE THE MODEL SEES THIS FRAME ---
                if "Curl" in current_class:
                    detected_exercise = "BICEP CURLS"
                elif "Squat" in current_class:
                    detected_exercise = "SQUATS"
                else:
                    detected_exercise = current_exercise  # unknown — keep current

                # FIX 1: STABLE EXERCISE SWITCHING
                # Only commit to a new exercise after SWITCH_THRESHOLD frames in a row
                if detected_exercise != current_exercise:
                    if detected_exercise == candidate_exercise:
                        candidate_count += 1
                    else:
                        candidate_exercise = detected_exercise
                        candidate_count = 1

                    if candidate_count >= SWITCH_THRESHOLD:
                        # Save current set to history before switching
                        if current_exercise != "Detecting..." and counter > 0:
                            history.append({"exercise": current_exercise, "reps": counter})
                            speak(f"Set saved. {counter} reps.")

                        # Commit the switch
                        current_exercise = detected_exercise
                        candidate_exercise = None
                        candidate_count = 0
                        counter = 0
                        current_stage = None
                        form_is_good_this_rep = True

                        if current_exercise == "BICEP CURLS":
                            speak("Starting bicep curls.")
                        elif current_exercise == "SQUATS":
                            speak("Starting squats.")
                else:
                    # Reset candidate if we're back on the current exercise
                    candidate_exercise = None
                    candidate_count = 0

                # --- REP COUNTING ---
                if current_exercise == "BICEP CURLS":
                    s = [landmarks[11].x, landmarks[11].y]
                    e = [landmarks[13].x, landmarks[13].y]
                    w = [landmarks[15].x, landmarks[15].y]
                    angle = calculate_angle(s, e, w)

                    if angle > 155:
                        if current_stage != "down":
                            form_is_good_this_rep = True
                        current_stage = "down"
                    if angle < 35 and current_stage == "down":
                        if form_is_good_this_rep:
                            counter += 1
                            if counter == 5:
                                speak("5 reps. Keep it up!")
                            elif counter == 10:
                                speak("10 reps. Great work!")
                            elif counter % 10 == 0:
                                speak(f"{counter} reps. Amazing!")
                            else:
                                speak(str(counter))
                        else:
                            # FIX 2: Bad form on this rep — reset the counter
                            speak("Bad rep. Counter reset.")
                            counter = 0
                        current_stage = "up"

                elif current_exercise == "SQUATS":
                    h = [landmarks[23].x, landmarks[23].y]
                    k = [landmarks[25].x, landmarks[25].y]
                    a = [landmarks[27].x, landmarks[27].y]
                    angle = calculate_angle(h, k, a)

                    if angle < 85:
                        if current_stage != "down":
                            form_is_good_this_rep = True
                        current_stage = "down"
                    if angle > 165 and current_stage == "down":
                        if form_is_good_this_rep:
                            counter += 1
                            if counter == 5:
                                speak("5 reps. Keep it up!")
                            elif counter == 10:
                                speak("10 reps. Great work!")
                            elif counter % 10 == 0:
                                speak(f"{counter} reps. Amazing!")
                            else:
                                speak(str(counter))
                        else:
                            speak("Bad rep. Counter reset.")
                            counter = 0
                        current_stage = "up"

            # --- UI ---
            panel_w = 220
            ui_color = (0, 0, 255) if is_incorrect else (0, 255, 0)
            status_msg = "WARNING: BAD FORM" if is_incorrect else "FORM: EXCELLENT"

            # Top bar (leave space for history panel on the right)
            cv2.rectangle(frame, (0, 0), (W - panel_w, 80), ui_color, -1)
            cv2.putText(frame, f"REPS: {counter} | {current_exercise}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
            cv2.putText(frame, status_msg, (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            integrity_color = (0, 255, 0) if form_is_good_this_rep else (0, 0, 255)
            cv2.circle(frame, (W - panel_w - 30, 40), 15, integrity_color, -1)

            if len(sequence) == 30:
                cv2.putText(frame, f"AI: {current_class} ({round(prob, 2)}) | Ang: {int(angle)}",
                            (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # History panel (drawn last so it sits on top)
            draw_history_panel(frame, W, H, history, current_exercise, counter)

        cv2.imshow('AI Pro-Trainer: Multi-Exercise', frame)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

# Save final set if anything was done
if current_exercise != "Detecting..." and counter > 0:
    history.append({"exercise": current_exercise, "reps": counter})

speak("Workout complete. Great job!")
capture.release()
cv2.destroyAllWindows()

# Print session summary to terminal
if history:
    print("\n===== SESSION SUMMARY =====")
    total = 0
    for i, entry in enumerate(history, 1):
        print(f"  Set {i}: {entry['exercise']} — {entry['reps']} reps")
        total += entry['reps']
    print(f"  TOTAL REPS: {total}")
    print("===========================")