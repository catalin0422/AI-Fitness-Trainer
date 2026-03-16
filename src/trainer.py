import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

# 1. Path Management
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(ROOT_DIR, 'data', 'old_sequences.csv')
MODEL_SAVE_PATH = os.path.join(ROOT_DIR, 'models', 'fitness_lstm.keras')

# 2. Load Data
df = pd.read_csv(DATA_PATH)
labels = df['class'].unique()
label_map = {label: i for i, label in enumerate(labels)}

X = df.drop('class', axis=1).values
X = X.reshape(-1, 30, 132)  # [Sequences, 30 Frames, 132 Landmarks]
y = pd.get_dummies(df['class']).values

# --- PROFESSIONAL STEP: CENTER-POINT NORMALIZATION ---
# We subtract the first 'x' and 'y' (usually nose or hip) to center the data
X_centered = X - X[:, :, :1]

X_train, X_test, y_train, y_test = train_test_split(X_centered, y, test_size=0.2)

# 3. Professional LSTM Architecture
model = Sequential([
    LSTM(64, return_sequences=True, activation='tanh', input_shape=(30, 132)),
    BatchNormalization(),  # Normalizes the "activations" inside the brain
    Dropout(0.3),  # Prevents the model from being too "stiff"

    LSTM(128, return_sequences=False, activation='tanh'),
    BatchNormalization(),

    Dense(64, activation='relu'),
    Dense(len(labels), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. Early Stopping (The "Pro" Safety Net)
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# 5. Train
print("Starting professional LSTM training...")
model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# 6. Save
model.save(MODEL_SAVE_PATH)
with open(os.path.join(ROOT_DIR, 'models', 'labels.pkl'), 'wb') as f:
    pickle.dump(labels, f)

print(f"✅ Model trained with Normalization and saved to {MODEL_SAVE_PATH}")