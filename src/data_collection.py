import cv2
import mediapipe as mp
import csv
import numpy as np
import time

# --- 1. SETUP CSV FILE ---
num_coords = 33
landmarks = ['class']
for val in range(1, num_coords + 1):
    landmarks += [f'x{val}', f'y{val}', f'z{val}', f'v{val}']

# Creates the header
with open('../data/coords.csv', mode='w', newline='') as f:
    csv_writer = csv.writer(f)
    csv_writer.writerow(landmarks)


# --- 2. RECORDING FUNCTION ---
def export_to_csv(results, action_class):
    try:
        pose = results.pose_landmarks.landmark
        pose_row = list(np.array([[lan.x, lan.y, lan.z, lan.visibility] for lan in pose]).flatten())
        row = [action_class] + pose_row
        with open('../data/coords.csv', mode='a', newline='') as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(row)
    except:
        pass


# --- 3. INITIALIZE ---
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
capture = cv2.VideoCapture(1)

recording = False
countdown_active = False
start_time = 0
countdown_start = 0
record_duration = 20
countdown_duration = 10
current_class = ""

print("CONTROLS:")
print("1: Correct Up | 2: Correct Down")
print("3: Incorrect Up | 4: Incorrect Down | q: Quit")

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while capture.isOpened():
        ret, frame = capture.read()
        if not ret: break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image_rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

        if countdown_active:
            timer_elapsed = time.time() - countdown_start
            remaining = int(countdown_duration - timer_elapsed)
            if remaining > 0:
                cv2.putText(frame, f"GET READY ({current_class}): {remaining}", (50, 250),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 5, cv2.LINE_AA)
            else:
                countdown_active = False
                recording = True
                start_time = time.time()

        if recording:
            elapsed = time.time() - start_time
            if elapsed < record_duration:
                export_to_csv(results, current_class)
                cv2.rectangle(frame, (0, 0), (640, 40), (0, 0, 255), -1)
                cv2.putText(frame, f"RECORDING {current_class.upper()}: {int(record_duration - elapsed)}s",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            else:
                recording = False
                print(f"DONE! Saved {current_class}")

        cv2.imshow('Injury Prevention Data Collector', frame)

        key = cv2.waitKey(1) & 0xFF
        # Map keys to classes
        classes = {ord('1'): 'Correct_Up', ord('2'): 'Correct_Down',
                   ord('3'): 'Incorrect_Up', ord('4'): 'Incorrect_Down'}

        if key in classes and not recording and not countdown_active:
            current_class = classes[key]
            countdown_start = time.time()
            countdown_active = True
        elif key == ord('q'):
            break

capture.release()
cv2.destroyAllWindows()