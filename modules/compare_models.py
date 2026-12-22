import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# SETTINGS
# ============================================================

DATA_PATH = "data/interviews/features.csv"
RESULT_PATH = "results/model_comparison.csv"

TARGET = "overall"


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)
if TARGET in df.columns:
    df = df.dropna(subset=[TARGET])
    df = df.fillna(0.0)

print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print("Total valid records:", len(df))


if len(df) < 10:
    print("\nNot enough data for comparison.")
    print("Current records:", len(df))
    print("Collect more real labeled interview samples.")
    exit()


# ============================================================
# FEATURE GROUPS
# ============================================================

facial_features = [
    "emotion_angry",
    "emotion_disgust",
    "emotion_fear",
    "emotion_happy",
    "emotion_neutral",
    "emotion_sad",
    "emotion_surprise"
]

speech_features = [
    "speech_word_count",
    "speaking_rate_wpm",
    "filler_word_count",
    "filler_word_ratio",
    "audio_duration_seconds",
    "speech_duration_seconds",
    "pause_duration_seconds"
]

content_features = [
    "content_word_count",
    "tfidf_similarity",
    "keyword_coverage",
    "semantic_similarity"
]


experiments = {
    "Facial Only": facial_features,

    "Speech Only": speech_features,

    "Content Only": content_features,

    "Speech + Content":
        speech_features + content_features,

    "Full Multimodal":
        facial_features + speech_features + content_features
}


# ============================================================
# CHECK FEATURES
# ============================================================

available_features = set(df.columns)

for name, features in experiments.items():

    missing = [
        feature
        for feature in features
        if feature not in available_features
    ]

    if missing:
        print(f"\n{name} - Missing features:")
        print(missing)


# ============================================================
# TARGET CHECK
# ============================================================

if df[TARGET].nunique() < 2:
    print("\nNot enough rating classes.")
    print("Need different overall ratings.")
    exit()


# ============================================================
# RUN EXPERIMENTS
# ============================================================

results = []

for experiment_name, features in experiments.items():

    print("\n" + "-" * 60)
    print(experiment_name)
    print("-" * 60)

    missing = [
        feature
        for feature in features
        if feature not in df.columns
    ]

    if missing:
        print("Skipped because features are missing.")
        continue

    X = df[features]
    y = df[TARGET]

    try:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

    except ValueError:

        print("Skipped because there are too few samples per class.")
        continue


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted"
    )


    print(f"Accuracy : {accuracy:.4f}")
    print(f"F1 Score : {f1:.4f}")


    results.append({
        "experiment": experiment_name,
        "accuracy": round(accuracy, 4),
        "f1_score": round(f1, 4),
        "feature_count": len(features)
    })


# ============================================================
# SAVE RESULTS
# ============================================================

if results:

    os.makedirs("results", exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULT_PATH,
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print(RESULT_PATH)

else:

    print("\nNo experiments could be completed.")