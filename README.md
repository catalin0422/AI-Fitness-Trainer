# AI-Driven Kinematic Form Correction & Rep Counter

### 🚀 Overview
This project is a real-time computer vision application designed to mitigate gym-related injuries by providing instant biomechanical feedback [cite: 5.1]. Using **MediaPipe Holistic** and a custom-trained **Random Forest Classifier**, the system distinguishes between correct exercise form and "trauma-prone" movements (e.g., shrugging, swinging, or improper extension) while tracking repetitions [cite: 5.1].

### 🛠️ Technical Stack
* **Engine:** Python 3.12 [cite: 5.1]
* **Computer Vision:** MediaPipe (Holistic Model) for 3D landmark extraction [cite: 5.1]
* **Machine Learning:** Scikit-Learn (Random Forest) for multi-class pose classification [cite: 5.1]
* **Data Processing:** Pandas & NumPy for feature engineering and coordinate normalization [cite: 5.1]
* **Interface:** OpenCV with non-blocking temporal logic for real-time UI/UX [cite: 5.1]

### 💡 Key Features
* **Automated Data Acquisition:** Built a custom ETL (Extract, Transform, Load) tool that records landmark coordinates directly from a live feed with a visual countdown, ensuring high-quality custom datasets [cite: 5.1].
* **Injury Prevention Logic:** The system classifies movement into four distinct states: `Correct_Up`, `Correct_Down`, `Incorrect_Up`, and `Incorrect_Down` [cite: 5.1].
* **Smart Rep Counting:** Implemented a state-machine that only increments the repetition counter if the movement is validated as "Correct" by the ML model [cite: 5.1].
* **Real-time Probability Mapping:** Displays the model's confidence level for every frame, allowing for transparency in AI decision-making [cite: 5.1].

### 📊 Model Performance
The current model achieved **100% accuracy** on the test split for bicep curls, demonstrating a high degree of separability between proper form and common mistakes [cite: 5.1].

| Class | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- |
| Correct_Up | 1.00 | 1.00 | 1.00 |
| Incorrect_Up | 1.00 | 1.00 | 1.00 |

### 📂 Project Structure
```text
├── src/
│   ├── data_collection.py  # Automated recording tool with countdown [cite: 5.1]
│   ├── train_model.py      # Random Forest training pipeline [cite: 5.1]
│   └── inference.py        # Real-time smart counter & form guard [cite: 5.1]
├── models/
│   └── body_language.pkl   # Serialized trained model [cite: 5.1]
├── data/
│   └── coords.csv          # Custom landmark dataset [cite: 5.1]
└── README.md
```

### ⏭️ Future Roadmap
1.  **Normalization:** Implement Hip-relative coordinate scaling to make the model invariant to camera distance [cite: 5.1].
2.  **Temporal Analysis:** Transition from Random Forest to **LSTM (Long Short-Term Memory)** networks to analyze the "momentum" and "velocity" of movements rather than just static frames [cite: 5.1].
