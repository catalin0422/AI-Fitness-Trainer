import cv2
import mediapipe as mp
import csv
import numpy as np
import time
import os

# --- 1. DYNAMIC PATH SETUP ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, 'data')
CSV_PATH = os.path.join(DATA_DIR, 'old_sequences.csv')

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# --- 2. CONFIGURATION ---
no_of_frames = 30  # The "time window" for one sequence
sequences_per_set = 15  # How many 30-frame clips to grab per button press
num_coords = 33
prep_duration = 10  # 10s to get in position

# Initialize CSV Headers
if not os.path.exists(CSV_PATH):
    header = ['class']
    for i in range(no_of_frames):
        for j in range(1, num_coords + 1):
            header += [f'f{i}_x{j}', f'f{i}_y{j}', f'f{i}_z{j}', f'f{i}_v{j}']
    with open(CSV_PATH, mode='w', newline='') as f:
        csv.writer(f).writerow(header)

# --- 3. INITIALIZE ---
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
capture = cv2.VideoCapture(2)

# --- 4. STATE MANAGEMENT ---
recording = False
prep_active = False
prep_start = 0
current_class = ""
sequence_buffer = []
sequences_saved_in_current_set = 0

print(f"SYSTEM READY. Saving to: {CSV_PATH}")

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while capture.isOpened():
        ret, frame = capture.read()
        if not ret: break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image_rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

        # --- PHASE A: PREP ---
        if prep_active:
            elapsed_prep = time.time() - prep_start
            remaining_prep = int(prep_duration - elapsed_prep)

            if remaining_prep > 0:
                cv2.rectangle(frame, (0, 180), (640, 300), (0, 0, 0), -1)
                cv2.putText(frame, f"GET READY ({current_class}): {remaining_prep}s",
                            (50, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            else:
                prep_active = False
                recording = True
                sequences_saved_in_current_set = 0
                sequence_buffer = []

        # --- PHASE B: CONTINUOUS RECORDING ---
        if recording:
            if results.pose_landmarks:
                pose = results.pose_landmarks.landmark
                coords = list(np.array([[lan.x, lan.y, lan.z, lan.visibility] for lan in pose]).flatten())
                sequence_buffer.append(coords)

            # UI Header for progress
            cv2.rectangle(frame, (0, 0), (640, 60), (0, 0, 255), -1)
            status_text = f"REC {current_class}: {sequences_saved_in_current_set}/{sequences_per_set} Sets"
            cv2.putText(frame, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Save when window is full
            if len(sequence_buffer) == no_of_frames:
                with open(CSV_PATH, mode='a', newline='') as f:
                    csv.writer(f).writerow([current_class] + list(np.array(sequence_buffer).flatten()))

                sequence_buffer = []  # Reset window
                sequences_saved_in_current_set += 1

                if sequences_saved_in_current_set >= sequences_per_set:
                    recording = False
                    print(f"Set Complete: 15 sequences of {current_class} saved.")

        cv2.imshow('Pro LSTM Data Collector', frame)

        key = cv2.waitKey(1) & 0xFF
        if not recording and not prep_active:
            if key == ord('1'):
                current_class = "Correct_Curl"
                prep_start = time.time()
                prep_active = True
            elif key == ord('2'):
                current_class = "Incorrect_Form"
                prep_start = time.time()
                prep_active = True

        if key == ord('q'):
            break

capture.release()
cv2.destroyAllWindows()