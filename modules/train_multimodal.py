import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report


# ============================================================
# 1. LOAD DATASET
# ============================================================

DATA_PATH = "data/interviews/features.csv"
MODEL_PATH = "models/multimodal_random_forest.pkl"

df = pd.read_csv(DATA_PATH)
if "overall" in df.columns:
    df = df.dropna(subset=["overall"])
    df = df.fillna(0.0)

print("=" * 60)
print("MULTIMODAL MODEL TRAINING")
print("=" * 60)

print("Total valid records:", len(df))


# ============================================================
# 2. CHECK DATA
# ============================================================

if len(df) < 10:
    print("\nNot enough data for model training.")
    print("At least 10 interview records are recommended.")
    print("Current records:", len(df))
    print("\nCollect more real interview samples with ratings.")
    exit()


if "overall" not in df.columns:
    raise ValueError("Column 'overall' not found in dataset.")


# ============================================================
# 3. REMOVE TARGET AND ID COLUMNS
# ============================================================

target = "overall"

drop_columns = [
    "candidate_id",
    "question_id",
    "content_quality",
    "communication_quality",
    "confidence_engagement",
    "overall"
]

drop_columns = [
    column for column in drop_columns
    if column in df.columns
]

X = df.drop(columns=drop_columns)
y = df[target]


# ============================================================
# 4. CHECK TARGET
# ============================================================

print("\nTarget distribution:")
print(y.value_counts().sort_index())

if y.nunique() < 2:
    print("\nNot enough different rating classes.")
    print("Collect interviews with different overall ratings.")
    exit()


# ============================================================
# 5. TRAIN / TEST SPLIT
# ============================================================

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
except ValueError:
    print("\nStratified split could not be performed.")
    print("Some rating classes have too few samples.")
    print("Collect more labeled interview samples.")
    exit()


# ============================================================
# 6. TRAIN RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# ============================================================
# 7. PREDICTION
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# 8. EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("\n" + "=" * 60)
print("MODEL RESULTS")
print("=" * 60)

print(f"Accuracy: {accuracy:.4f}")
print(f"F1 Score: {f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ============================================================
# 9. SAVE MODEL
# ============================================================

os.makedirs("models", exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully:")
print(MODEL_PATH)

print("\nTraining completed.")