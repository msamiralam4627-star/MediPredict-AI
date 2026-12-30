# ============================================================
# INTELLIGENT DISEASE PREDICTION
# Machine Learning Model Training
# ============================================================

import os
import time
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 1. PATHS
# ============================================================

DATA_PATH = "data/Diseases_and_Symptoms_dataset.csv"
MODEL_PATH = "disease_model.pkl"
FEATURE_PATH = "symptom_features.pkl"


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n" + "=" * 60)
print("      INTELLIGENT DISEASE PREDICTION")
print("            MODEL TRAINING")
print("=" * 60)

print("\n[1/7] Loading dataset...")

if not os.path.exists(DATA_PATH):
    print("\nERROR: Dataset not found!")
    print(f"Expected location: {DATA_PATH}")
    print("\nMake sure your folder structure is:")
    print("Intelligent_Disease_Prediction/")
    print("    data/")
    print("        Diseases_and_Symptoms_dataset.csv")
    exit()

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# ============================================================
# 3. BASIC CLEANING
# ============================================================

print("\n[2/7] Cleaning dataset...")

# Remove completely empty rows
df = df.dropna(how="all")

# Remove duplicate rows
before = len(df)
df = df.drop_duplicates()
after = len(df)

print(f"Duplicate rows removed: {before - after}")

# Remove rows where disease is missing
df = df.dropna(subset=["diseases"])

print(f"Rows after cleaning: {len(df)}")


# ============================================================
# 4. PREPARE FEATURES AND TARGET
# ============================================================

print("\n[3/7] Preparing symptoms and diseases...")

# Disease column
target_column = "diseases"

# Every column except diseases is treated as a symptom
symptom_features = [
    column for column in df.columns
    if column != target_column
]

print(f"Number of symptoms : {len(symptom_features)}")
print(f"Number of diseases : {df[target_column].nunique()}")

# Input features
X = df[symptom_features].copy()

# Target
y = df[target_column].astype(str).str.strip()


# ============================================================
# 5. CLEAN SYMPTOM VALUES
# ============================================================

print("\n[4/7] Preparing symptom values...")

# Convert all symptom values to numeric
for column in symptom_features:
    X[column] = pd.to_numeric(X[column], errors="coerce")

# Missing symptom values become 0
X = X.fillna(0)

# Convert values to 0 or 1
X = (X > 0).astype(int)

print("Symptom values converted to binary format.")


# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================

print("\n[5/7] Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")


# ============================================================
# 7. TRAIN MACHINE LEARNING MODELS
# ============================================================

print("\n[6/7] Training machine learning models...")
print("-" * 60)


models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        n_jobs=-1
    )
}


results = {}

best_model = None
best_model_name = None
best_f1 = 0


for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    # Prediction
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    results[model_name] = {
        "model": model,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "training_time": training_time
    }

    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1 Score  : {f1 * 100:.2f}%")
    print(f"Time      : {training_time:.2f} seconds")

    # Select best model based on F1 score
    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = model_name


# ============================================================
# 8. DISPLAY MODEL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("              MODEL COMPARISON")
print("=" * 60)

print(
    f"{'Model':<25}"
    f"{'Accuracy':<15}"
    f"{'Precision':<15}"
    f"{'Recall':<15}"
    f"{'F1 Score':<15}"
)

print("-" * 85)

for model_name, result in results.items():

    print(
        f"{model_name:<25}"
        f"{result['accuracy'] * 100:<15.2f}"
        f"{result['precision'] * 100:<15.2f}"
        f"{result['recall'] * 100:<15.2f}"
        f"{result['f1'] * 100:<15.2f}"
    )


# ============================================================
# 9. SAVE BEST MODEL
# ============================================================

print("\n[7/7] Saving best model...")

joblib.dump(best_model, MODEL_PATH)

# Save symptom names separately
joblib.dump(symptom_features, FEATURE_PATH)

print("\nBest Model:")
print(f"  {best_model_name}")

print(f"\nModel saved as:")
print(f"  {MODEL_PATH}")

print(f"\nSymptom list saved as:")
print(f"  {FEATURE_PATH}")


# ============================================================
# 10. FINAL INFORMATION
# ============================================================

print("\n" + "=" * 60)
print("              TRAINING COMPLETE")
print("=" * 60)

print(f"""
Dataset:
    {len(df):,} records

Symptoms:
    {len(symptom_features)}

Diseases:
    {y.nunique()}

Best Model:
    {best_model_name}

Best F1 Score:
    {best_f1 * 100:.2f}%

Files created:
    disease_model.pkl
    symptom_features.pkl

Next step:
    Connect this trained model with Flask app.py
""")

print("=" * 60)