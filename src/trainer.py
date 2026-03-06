import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# 1. Load the data
# Ensure 'coords.csv' has all 4 classes recorded
df = pd.read_csv('../data/coords.csv')

# 2. Separate Features (X) and Target (y)
X = df.drop('class', axis=1)
y = df['class']

# 3. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

# 4. Initialize and Train the Model
# Random Forest is ideal for identifying subtle coordinate differences
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 5. Evaluate
y_predict = model.predict(X_test)
accuracy = accuracy_score(y_test, y_predict)
print(f"Training Complete! Accuracy: {accuracy * 100:.2f}%")

# 6. Save the model
with open('../models/body_language.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Smart Model saved as 'body_language.pkl'")