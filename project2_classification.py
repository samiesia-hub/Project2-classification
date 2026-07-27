"""
DecodeLabs - Project 2: Data Classification Using AI
------------------------------------------------------
Goal: Build a basic classification model using a small dataset (Iris).

Pipeline (IPO Framework):
  INPUT   -> Load Iris dataset, inspect it, scale features
  PROCESS -> Train/test split, tune K, train KNN classifier
  OUTPUT  -> Predictions, confusion matrix, precision/recall/F1
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
)

RANDOM_STATE = 42

# ---------------------------------------------------------------
# STEP 1 (INPUT) - Load and understand the dataset
# ---------------------------------------------------------------
iris = load_iris()
X = iris.data                      # 150 samples x 4 features
y = iris.target                    # 3 classes: setosa, versicolor, virginica
feature_names = iris.feature_names
target_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df["species"] = pd.Categorical.from_codes(y, target_names)

print("=" * 60)
print("STEP 1: DATASET OVERVIEW")
print("=" * 60)
print(f"Samples: {df.shape[0]} | Features: {X.shape[1]} | Classes: {len(target_names)}")
print("\nFirst 5 rows:")
print(df.head())
print("\nClass balance:")
print(df["species"].value_counts())
print("\nSummary statistics:")
print(df.describe())

# ---------------------------------------------------------------
# STEP 2 (PROCESS) - Train/test split (shuffle to remove order bias)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 80/20 split, matches the "Full Architecture" slide
    random_state=RANDOM_STATE,
    stratify=y,           # keep class balance in both sets
    shuffle=True,
)

print("\n" + "=" * 60)
print("STEP 2: TRAIN/TEST SPLIT")
print("=" * 60)
print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}")

# ---------------------------------------------------------------
# STEP 3 (PROCESS) - Feature scaling ("The Gatekeeper Rule")
# Fit the scaler ONLY on training data, then apply to both sets
# to avoid data leakage.
# ---------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n" + "=" * 60)
print("STEP 3: FEATURE SCALING")
print("=" * 60)
print("Mean (train, scaled) ~ 0:", np.round(X_train_scaled.mean(axis=0), 3))
print("Std  (train, scaled) ~ 1:", np.round(X_train_scaled.std(axis=0), 3))

# ---------------------------------------------------------------
# STEP 4 (PROCESS) - Tune K ("Tuning the Engine: Choosing K")
# Try a range of K values and track the error rate to find the elbow.
# ---------------------------------------------------------------
k_range = range(1, 21)
error_rates = []

for k in k_range:
    knn_k = KNeighborsClassifier(n_neighbors=k)
    knn_k.fit(X_train_scaled, y_train)
    pred_k = knn_k.predict(X_test_scaled)
    error_rates.append(np.mean(pred_k != y_test))

best_k = k_range[int(np.argmin(error_rates))]

print("\n" + "=" * 60)
print("STEP 4: CHOOSING K")
print("=" * 60)
print(f"Best K found: {best_k} (lowest error rate = {min(error_rates):.4f})")

plt.figure(figsize=(8, 5))
plt.plot(list(k_range), error_rates, marker="o", linestyle="--", color="steelblue")
plt.axvline(best_k, color="orangered", linestyle=":", label=f"Optimal K = {best_k}")
plt.title("Error Rate vs. K Value")
plt.xlabel("K Value")
plt.ylabel("Error Rate")
plt.legend()
plt.tight_layout()
plt.savefig("/home/claude/k_tuning.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# STEP 5 (PROCESS) - Instantiate, Fit, Predict with the best K
# ---------------------------------------------------------------
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_scaled, y_train)
predictions = model.predict(X_test_scaled)

# ---------------------------------------------------------------
# STEP 6 (OUTPUT) - Validation: confusion matrix, F1, classification report
# ---------------------------------------------------------------
acc = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="macro")
cm = confusion_matrix(y_test, predictions)

print("\n" + "=" * 60)
print("STEP 5: MODEL TRAINING & PREDICTION")
print("=" * 60)
print(f"Model: KNeighborsClassifier(n_neighbors={best_k})")

print("\n" + "=" * 60)
print("STEP 6: OUTPUT VALIDATION")
print("=" * 60)
print(f"Accuracy:      {acc:.4f}")
print(f"Macro F1 Score: {f1:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=target_names))

# Save a labeled confusion matrix heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=target_names, yticklabels=target_names,
)
plt.title(f"Confusion Matrix (K={best_k})")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("/home/claude/confusion_matrix.png", dpi=150)
plt.close()

print("\nSaved plots: k_tuning.png, confusion_matrix.png")
print("\nDone. Model trained, tested, and validated end-to-end.")
