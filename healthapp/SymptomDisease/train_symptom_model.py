# train_symptom_model.py
import pandas as pd
import numpy as np
from pathlib import Path
import pickle, json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "Final_Augmented_dataset_Diseases_and_Symptoms.csv"
# If you put the CSV directly inside SymptomDisease (data folder), ensure the path above is correct.
MODEL_DIR = BASE / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset from:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

# Make sure the target is named exactly 'Disease'
if 'Disease' not in df.columns:
    raise ValueError("Expected a 'Disease' column. Columns found: " + ", ".join(df.columns))

# Features are all columns except 'Disease'
X = df.drop(columns=['Disease']).copy()
y = df['Disease'].copy()

# Convert non-numeric features to one-hot (so symptoms encoded as columns will work)
non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
if non_numeric:
    print("Non-numeric feature columns detected. One-hot encoding:", non_numeric)
    X = pd.get_dummies(X)
else:
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

# Encode target labels
le = LabelEncoder()
y_enc = le.fit_transform(y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42)

# Train classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)
acc = clf.score(X_test, y_test)
print(f"Trained RandomForest — test accuracy: {acc:.4f}")

# Save model and metadata: NOTE we save tuple (clf, label_encoder)
with open(MODEL_DIR / "disease_model.pkl", "wb") as f:
    pickle.dump((clf, le), f)

# Save features order and class names
json.dump(X.columns.tolist(), open(MODEL_DIR / "features_list.json", "w"))
json.dump(list(le.classes_), open(MODEL_DIR / "label_classes.json", "w"))

print("Saved model and metadata to", MODEL_DIR)
