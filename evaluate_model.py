import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "Diseases_and_Symptoms_dataset.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "disease_model.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "symptom_features.pkl"
)

RESULTS_FOLDER = os.path.join(
    BASE_DIR,
    "model_results"
)

os.makedirs(RESULTS_FOLDER, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset loaded successfully!")
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# ============================================================
# CLEAN DATA
# ============================================================

df.columns = df.columns.str.strip()

# Remove duplicate rows
before = len(df)
df = df.drop_duplicates()
after = len(df)

print(f"\nDuplicate rows removed: {before - after}")

# Remove rows with missing disease
df = df.dropna(subset=["diseases"])

# Load exact symptom order used during training
symptom_features = joblib.load(FEATURE_PATH)

print(f"Number of symptoms : {len(symptom_features)}")
print(f"Number of diseases : {df['diseases'].nunique()}")


# ============================================================
# PREPARE FEATURES
# ============================================================

X = df[symptom_features].copy()
y = df["diseases"].astype(str).str.strip()

# Convert symptom columns to numeric
for column in symptom_features:
    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    ).fillna(0)

# Convert values to binary
X = (X > 0).astype(int)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")


# ============================================================
# MODEL 1 — RANDOM FOREST
# ============================================================

print("\n" + "=" * 60)
print("Evaluating Random Forest...")
print("=" * 60)

start_time = time.time()

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_time = time.time() - start_time


rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

rf_precision = precision_score(
    y_test,
    rf_predictions,
    average="weighted",
    zero_division=0
)

rf_recall = recall_score(
    y_test,
    rf_predictions,
    average="weighted",
    zero_division=0
)

rf_f1 = f1_score(
    y_test,
    rf_predictions,
    average="weighted",
    zero_division=0
)

print(f"Accuracy  : {rf_accuracy * 100:.2f}%")
print(f"Precision : {rf_precision * 100:.2f}%")
print(f"Recall    : {rf_recall * 100:.2f}%")
print(f"F1 Score  : {rf_f1 * 100:.2f}%")
print(f"Time      : {rf_time:.2f} seconds")


# ============================================================
# MODEL 2 — LOGISTIC REGRESSION
# ============================================================

print("\n" + "=" * 60)
print("Evaluating Logistic Regression...")
print("=" * 60)

start_time = time.time()

lr_model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs"
)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

lr_time = time.time() - start_time


lr_accuracy = accuracy_score(
    y_test,
    lr_predictions
)

lr_precision = precision_score(
    y_test,
    lr_predictions,
    average="weighted",
    zero_division=0
)

lr_recall = recall_score(
    y_test,
    lr_predictions,
    average="weighted",
    zero_division=0
)

lr_f1 = f1_score(
    y_test,
    lr_predictions,
    average="weighted",
    zero_division=0
)

print(f"Accuracy  : {lr_accuracy * 100:.2f}%")
print(f"Precision : {lr_precision * 100:.2f}%")
print(f"Recall    : {lr_recall * 100:.2f}%")
print(f"F1 Score  : {lr_f1 * 100:.2f}%")
print(f"Time      : {lr_time:.2f} seconds")


# ============================================================
# MODEL COMPARISON
# ============================================================

results = pd.DataFrame({
    "Model": [
        "Random Forest",
        "Logistic Regression"
    ],
    "Accuracy": [
        rf_accuracy * 100,
        lr_accuracy * 100
    ],
    "Precision": [
        rf_precision * 100,
        lr_precision * 100
    ],
    "Recall": [
        rf_recall * 100,
        lr_recall * 100
    ],
    "F1 Score": [
        rf_f1 * 100,
        lr_f1 * 100
    ]
})

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results.to_string(index=False))


# ============================================================
# SAVE MODEL COMPARISON GRAPH
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    results.iloc[0][metrics],
    width,
    label="Random Forest"
)

plt.bar(
    x + width / 2,
    results.iloc[1][metrics],
    width,
    label="Logistic Regression"
)

plt.xticks(x, metrics)
plt.ylabel("Score (%)")
plt.title("Machine Learning Model Comparison")
plt.ylim(0, 100)
plt.legend()

plt.tight_layout()

comparison_path = os.path.join(
    RESULTS_FOLDER,
    "model_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"\nModel comparison graph saved:")
print(comparison_path)


# ============================================================
# CONFUSION MATRIX — LOGISTIC REGRESSION
# ============================================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_test,
    lr_predictions,
    labels=lr_model.classes_
)

fig, ax = plt.subplots(
    figsize=(18, 16)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=lr_model.classes_
)

disp.plot(
    ax=ax,
    xticks_rotation=90,
    colorbar=False
)

plt.title(
    "Confusion Matrix - Logistic Regression"
)

plt.tight_layout()

cm_path = os.path.join(
    RESULTS_FOLDER,
    "confusion_matrix.png"
)

plt.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Confusion matrix saved:")
print(cm_path)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nGenerating classification report...")

report = classification_report(
    y_test,
    lr_predictions,
    zero_division=0
)

report_path = os.path.join(
    RESULTS_FOLDER,
    "classification_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "INTELLIGENT DISEASE PREDICTION\n"
    )

    file.write(
        "CLASSIFICATION REPORT\n"
    )

    file.write("=" * 70 + "\n\n")

    file.write(
        "Model: Logistic Regression\n\n"
    )

    file.write(report)

    file.write("\n\n")
    file.write("=" * 70 + "\n")

    file.write(
        "\nOverall Metrics:\n\n"
    )

    file.write(
        f"Accuracy  : {lr_accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Precision : {lr_precision * 100:.2f}%\n"
    )

    file.write(
        f"Recall    : {lr_recall * 100:.2f}%\n"
    )

    file.write(
        f"F1 Score  : {lr_f1 * 100:.2f}%\n"
    )


print(f"Classification report saved:")
print(report_path)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nGenerated files:")

print(
    "1. model_results/confusion_matrix.png"
)

print(
    "2. model_results/model_comparison.png"
)

print(
    "3. model_results/classification_report.txt"
)

print("\nBest model:")
print("Logistic Regression")

print(
    f"Accuracy: {lr_accuracy * 100:.2f}%"
)

print(
    f"F1 Score: {lr_f1 * 100:.2f}%"
)

print("\n" + "=" * 60)