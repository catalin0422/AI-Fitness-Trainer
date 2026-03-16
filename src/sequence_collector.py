import cv2
import mediapipe as mp
import csv
import numpy as np
import time
import os

# --- 1. SETĂRI RUTĂ ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, 'data')
CSV_PATH = os.path.join(DATA_DIR, 'sequences.csv')

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# --- 2. CONFIGURAȚIE ---
no_of_frames = 30
sequences_per_set = 100
num_coords = 33
prep_duration = 10   # secunde de countdown înainte de înregistrare

# Culori per clasă (BGR)
CLASS_COLORS = {
    "Curl_Correct":    (34, 197, 94),
    "Curl_Incorrect":  (59, 130, 246),
    "Squat_Correct":   (234, 179, 8),
    "Squat_Incorrect": (239, 68, 68),
}

# Inițializare Headere CSV
if not os.path.exists(CSV_PATH):
    header = ['class']
    for i in range(no_of_frames):
        for j in range(1, num_coords + 1):
            header += [f'f{i}_x{j}', f'f{i}_y{j}', f'f{i}_z{j}', f'f{i}_v{j}']
    with open(CSV_PATH, mode='w', newline='') as f:
        csv.writer(f).writerow(header)

# --- 3. INIȚIALIZARE MEDIAPIPE & CAMERA ---
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

capture = cv2.VideoCapture(0)

if not capture.isOpened():
    print("EROARE: Nu pot accesa camera web (index 0)!")
    exit()

W = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

# --- 4. FUNCȚII UI HELPER ---

def draw_rounded_rect(img, x, y, w, h, r, color, alpha=1.0):
    overlay = img.copy()
    cv2.rectangle(overlay, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(overlay, (x, y + r), (x + w, y + h - r), color, -1)
    cv2.circle(overlay, (x + r,     y + r),     r, color, -1)
    cv2.circle(overlay, (x + w - r, y + r),     r, color, -1)
    cv2.circle(overlay, (x + r,     y + h - r), r, color, -1)
    cv2.circle(overlay, (x + w - r, y + h - r), r, color, -1)
    if alpha < 1.0:
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    else:
        img[:] = overlay

def draw_progress_bar(img, x, y, w, h, progress, bg_color, fill_color):
    cv2.rectangle(img, (x, y), (x + w, y + h), bg_color, -1)
    fill_w = int(w * max(0.0, min(1.0, progress)))
    if fill_w > 0:
        cv2.rectangle(img, (x, y), (x + fill_w, y + h), fill_color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (80, 80, 80), 1)

def draw_idle_ui(img, W, H):
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (W, 70), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    cv2.putText(img, "AI FITNESS TRAINER - DATA COLLECTOR", (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
    cv2.putText(img, "Apasa o tasta pentru a incepe inregistrarea",
                (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)

    labels_info = [
        ("1", "Curl Correct",    CLASS_COLORS["Curl_Correct"]),
        ("2", "Curl Incorrect",  CLASS_COLORS["Curl_Incorrect"]),
        ("3", "Squat Correct",   CLASS_COLORS["Squat_Correct"]),
        ("4", "Squat Incorrect", CLASS_COLORS["Squat_Incorrect"]),
    ]
    card_w, card_h, gap = 140, 60, 12
    total_w = 4 * card_w + 3 * gap
    start_x = (W - total_w) // 2
    card_y = H - card_h - 20

    for i, (key, label, color) in enumerate(labels_info):
        cx = start_x + i * (card_w + gap)
        draw_rounded_rect(img, cx, card_y, card_w, card_h, 8, (30, 30, 30), alpha=0.8)
        cv2.rectangle(img, (cx, card_y), (cx + 4, card_y + card_h), color, -1)
        cv2.putText(img, f"[{key}]", (cx + 12, card_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img, label, (cx + 12, card_y + 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1)

def draw_countdown_ui(img, W, H, current_class, remaining, prep_duration):
    color = CLASS_COLORS.get(current_class, (200, 200, 200))
    progress = 1.0 - (remaining / prep_duration)

    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    cv2.rectangle(img, (0, 0), (W, 6), color, -1)

    label_text = current_class.replace("_", " ").upper()
    (tw, _), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
    cv2.putText(img, label_text, ((W - tw) // 2, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)

    instr = "Asaza-te in pozitie si pregateste-te!"
    (iw, _), _ = cv2.getTextSize(instr, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.putText(img, instr, ((W - iw) // 2, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    count_str = str(remaining)
    font_scale = 4.0
    (cw, ch), _ = cv2.getTextSize(count_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 6)
    cv2.putText(img, count_str, ((W - cw) // 2, H // 2 + ch // 2),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 6)

    bar_x, bar_y, bar_h = 40, H - 60, 18
    bar_w = W - 80
    draw_progress_bar(img, bar_x, bar_y, bar_w, bar_h,
                      progress, (40, 40, 40), color)
    cv2.putText(img, f"Incepe in {remaining}s ...", (bar_x, bar_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)

def draw_recording_ui(img, W, H, current_class, saved, total, elapsed_rec, frames_in_buf):
    color = CLASS_COLORS.get(current_class, (200, 200, 200))
    seq_progress = saved / total

    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (W, 75), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

    # Puls REC (clipește la fiecare 0.5s)
    if int(elapsed_rec * 2) % 2 == 0:
        cv2.circle(img, (22, 22), 10, (0, 0, 220), -1)
        cv2.putText(img, "REC", (36, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)
    else:
        cv2.circle(img, (22, 22), 10, (60, 60, 60), -1)
        cv2.putText(img, "REC", (36, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)

    label_text = current_class.replace("_", " ").upper()
    cv2.putText(img, label_text, (90, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    # Timer MM:SS
    mins = int(elapsed_rec) // 60
    secs = int(elapsed_rec) % 60
    time_str = f"{mins:02d}:{secs:02d}"
    (tw, _), _ = cv2.getTextSize(time_str, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.putText(img, time_str, (W - tw - 15, 29),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    seq_text = f"Secvente salvate: {saved} / {total}"
    cv2.putText(img, seq_text, (90, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    # Bară progres secvențe (sub header)
    draw_progress_bar(img, 0, 75, W, 8, seq_progress, (40, 40, 40), color)

    # Mini bară buffer cadre curent (jos)
    buf_progress = frames_in_buf / no_of_frames
    buf_label = f"Cadre in buffer: {frames_in_buf} / {no_of_frames}"
    cv2.putText(img, buf_label, (40, H - 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130, 130, 130), 1)
    draw_progress_bar(img, 40, H - 26, W - 80, 10,
                      buf_progress, (30, 30, 30), (80, 160, 80))

    # Mesaj la jumătate
    if saved == total // 2:
        msg = "Jumatate! Mai ai " + str(total // 2) + " secvente!"
        (mw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        cv2.putText(img, msg, ((W - mw) // 2, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)

def draw_done_ui(img, W, H, current_class, total):
    color = CLASS_COLORS.get(current_class, (200, 200, 200))
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

    done_text = "SET COMPLET!"
    (dw, dh), _ = cv2.getTextSize(done_text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)
    cv2.putText(img, done_text, ((W - dw) // 2, H // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 4)

    sub = f"{total} secvente de '{current_class.replace('_', ' ')}' salvate"
    (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.putText(img, sub, ((W - sw) // 2, H // 2 + 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    hint = "Apasa alta tasta pentru a continua sau Q pentru a iesi"
    (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(img, hint, ((W - hw) // 2, H - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)


# --- 5. STARE PRINCIPALĂ ---
STATE_IDLE      = "idle"
STATE_PREP      = "prep"
STATE_RECORDING = "recording"
STATE_DONE      = "done"

state = STATE_IDLE
current_class = ""
prep_start = 0.0
rec_start = 0.0
sequence_buffer = []
sequences_saved_in_current_set = 0
done_display_start = 0.0
DONE_DISPLAY_DURATION = 2.5

print(f"SISTEM PREGATIT. Datele se salveaza in: {CSV_PATH}")
print("Taste: 1=Curl_Correct  2=Curl_Incorrect  3=Squat_Correct  4=Squat_Incorrect  Q=Iesire")

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while capture.isOpened():
        ret, frame = capture.read()
        if not ret:
            print("Eroare la citirea cadrului.")
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image_rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

        now = time.time()

        # ---- LOGICA DE STARE ----

        if state == STATE_IDLE:
            draw_idle_ui(frame, W, H)

        elif state == STATE_PREP:
            elapsed = now - prep_start
            remaining = int(prep_duration - elapsed)

            if remaining > 0:
                draw_countdown_ui(frame, W, H, current_class, remaining, prep_duration)
            else:
                state = STATE_RECORDING
                rec_start = now
                sequences_saved_in_current_set = 0
                sequence_buffer = []

        elif state == STATE_RECORDING:
            elapsed_rec = now - rec_start

            if results.pose_landmarks:
                pose = results.pose_landmarks.landmark
                coords = list(np.array([[lan.x, lan.y, lan.z, lan.visibility]
                                        for lan in pose]).flatten())
                sequence_buffer.append(coords)

            draw_recording_ui(frame, W, H, current_class,
                               sequences_saved_in_current_set, sequences_per_set,
                               elapsed_rec, len(sequence_buffer))

            if len(sequence_buffer) == no_of_frames:
                with open(CSV_PATH, mode='a', newline='') as f:
                    csv.writer(f).writerow(
                        [current_class] + list(np.array(sequence_buffer).flatten())
                    )
                sequence_buffer = []
                sequences_saved_in_current_set += 1

                if sequences_saved_in_current_set >= sequences_per_set:
                    state = STATE_DONE
                    done_display_start = now
                    print(f"Set complet: {sequences_per_set} secvente de '{current_class}' salvate.")

        elif state == STATE_DONE:
            draw_done_ui(frame, W, H, current_class, sequences_per_set)
            if now - done_display_start > DONE_DISPLAY_DURATION:
                state = STATE_IDLE

        cv2.imshow('AI Fitness Trainer - Data Collector', frame)

        # ---- TASTE ----
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        if state in (STATE_IDLE, STATE_DONE):
            if key == ord('1'):
                current_class = "Curl_Correct"
                prep_start = time.time()
                state = STATE_PREP
            elif key == ord('2'):
                current_class = "Curl_Incorrect"
                prep_start = time.time()
                state = STATE_PREP
            elif key == ord('3'):
                current_class = "Squat_Correct"
                prep_start = time.time()
                state = STATE_PREP
            elif key == ord('4'):
                current_class = "Squat_Incorrect"
                prep_start = time.time()
                state = STATE_PREP

capture.release()
cv2.destroyAllWindows()
