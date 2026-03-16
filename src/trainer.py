import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

# --- 1. PATH MANAGEMENT ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(ROOT_DIR, 'data', 'sequences.csv')
MODEL_SAVE_PATH = os.path.join(ROOT_DIR, 'models', 'fitness_lstm.keras')
LABELS_SAVE_PATH = os.path.join(ROOT_DIR, 'models', 'labels.pkl')

os.makedirs(os.path.join(ROOT_DIR, 'models'), exist_ok=True)

# --- 2. LOAD DATA ---
df = pd.read_csv(DATA_PATH)

# FIX: sorted() guarantees the same label order every time you train,
# regardless of which class appears first in the CSV.
# Old code used df['class'].unique() which is random — causing label index
# mismatches between trainer and inference.
labels = sorted(df['class'].unique())
print(f"Classes (in fixed order): {labels}")

X = df.drop('class', axis=1).values
X = X.reshape(-1, 30, 132)  # [Sequences, 30 Frames, 33 landmarks × 4 features]

# One-hot encode using the SAME sorted order
label_to_idx = {label: i for i, label in enumerate(labels)}
y_indices = np.array([label_to_idx[c] for c in df['class']])
y = np.eye(len(labels))[y_indices]

# --- 3. HIP-CENTERED NORMALIZATION ---
# FIX: Old code did X[:, :, :1] which subtracts only a single scalar (first feature).
# Correct approach: subtract the left hip (landmark 23) x,y from every landmark's x,y.
# This makes the model position-independent — it doesn't matter where you stand in the frame.
# MediaPipe landmark layout per frame: [x0,y0,z0,v0, x1,y1,z1,v1, ... x32,y32,z32,v32]
# So landmark 23 starts at index 23*4 = 92.
HIP_IDX = 23
X_reshaped = X.reshape(-1, 30, 33, 4)  # (N, frames, landmarks, features)
hip_x = X_reshaped[:, :, HIP_IDX, 0:1]  # shape (N, 30, 1)
hip_y = X_reshaped[:, :, HIP_IDX, 1:2]  # shape (N, 30, 1)
X_reshaped[:, :, :, 0] -= hip_x  # center all landmark x coords on hip
X_reshaped[:, :, :, 1] -= hip_y  # center all landmark y coords on hip
X_centered = X_reshaped.reshape(-1, 30, 132)

# --- 4. DATA AUGMENTATION (mirror left-right) ---
# FIX: Without augmentation the model only knows one side of the body.
# Mirroring simulates the other arm doing curls and broadens generalisation.
X_mirrored = X_reshaped.copy()
X_mirrored[:, :, :, 0] *= -1  # flip x axis
X_mirrored_flat = X_mirrored.reshape(-1, 30, 132)

X_augmented = np.concatenate([X_centered, X_mirrored_flat], axis=0)
y_augmented = np.concatenate([y, y], axis=0)

print(f"Total training samples after augmentation: {len(X_augmented)}")

X_train, X_test, y_train, y_test = train_test_split(
    X_augmented, y_augmented, test_size=0.2, random_state=42, stratify=y_augmented
)

# --- 5. LSTM ARCHITECTURE ---
model = Sequential([
    LSTM(64, return_sequences=True, activation='tanh', input_shape=(30, 132)),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(128, return_sequences=False, activation='tanh'),
    BatchNormalization(),

    Dense(64, activation='relu'),
    Dense(len(labels), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# --- 6. EARLY STOPPING ---
early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

# --- 7. TRAIN ---
print("\nStarting training...")
model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# --- 8. SAVE MODEL AND LABELS ---
model.save(MODEL_SAVE_PATH)
with open(LABELS_SAVE_PATH, 'wb') as f:
    pickle.dump(labels, f)

print(f"\n✅ Model saved to: {MODEL_SAVE_PATH}")
print(f"✅ Labels saved to: {LABELS_SAVE_PATH}")
print(f"   Label order: {labels}")