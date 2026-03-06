import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import pickle

# 1. Load the smart model
with open('../models/body_language.pkl', 'rb') as f:
    model = pickle.load(f)

# 2. Initialize MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
capture = cv2.VideoCapture(0)  # Try 0, 1, or 2

# --- 3. SMART COUNTER VARIABLES ---
counter = 0
current_stage = None  # 'Up' or 'Down'
last_prediction = ""

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while capture.isOpened():
        ret, frame = capture.read()
        if not ret: break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)

        try:
            # Extract landmarks and predict class
            pose = results.pose_landmarks.landmark
            pose_row = list(np.array([[lan.x, lan.y, lan.z, lan.visibility] for lan in pose]).flatten())

            X = pd.DataFrame([pose_row])
            body_language_class = model.predict(X)[0]
            body_language_prob = model.predict_proba(X)[0]
            prob = round(body_language_prob[np.argmax(body_language_prob)], 2)

            # --- SMART LOGIC: COUNTER + VALIDATION ---
            # We only change stages if the form is "Correct"
            if body_language_class == 'Correct_Down':
                current_stage = "down"

            elif body_language_class == 'Correct_Up' and current_stage == 'down':
                current_stage = "up"
                counter += 1
                print(f"Rep Counted: {counter}")

            # --- UI FEEDBACK ---
            # If "Incorrect" is detected anywhere, turn the UI red
            if "Incorrect" in body_language_class:
                color = (0, 0, 255)
                msg = "WARNING: FIX FORM"
            else:
                color = (0, 255, 0)
                msg = "FORM: GOOD"

            # Render UI Dashboard
            cv2.rectangle(frame, (0, 0), (640, 70), color, -1)

            # Show Reps
            cv2.putText(frame, f"REPS: {counter}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)

            # Show Form Status
            cv2.putText(frame, msg, (300, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            # Show raw prediction for debugging
            cv2.putText(frame, f"CLASS: {body_language_class} ({prob})", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        except Exception as e:
            pass

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

        cv2.imshow('AI Pro-Trainer', frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

capture.release()
cv2.destroyAllWindows()