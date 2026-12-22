import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data/facial/processed"
MODEL_PATH = "models/emotion_cnn_best.keras"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

EMOTION_NAMES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]


# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 60)
print("Loading test dataset...")
print("=" * 60)

X_test = np.load(
    os.path.join(DATA_DIR, "X_test.npy")
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_test.npy")
)

print(f"Test images : {X_test.shape}")
print(f"Test labels : {y_test.shape}")


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("\nLoading trained CNN...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# EVALUATE MODEL
# ============================================================

print("\n" + "=" * 60)
print("EVALUATING CNN")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    batch_size=64,
    verbose=1
)

print("\nTest Loss:")
print(f"{test_loss:.4f}")

print("\nTest Accuracy:")
print(f"{test_accuracy:.4f}")

print(f"\nTest Accuracy (%): {test_accuracy * 100:.2f}%")


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(
    X_test,
    batch_size=64,
    verbose=1
)

y_pred = np.argmax(
    predictions,
    axis=1
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_test,
    y_pred,
    target_names=EMOTION_NAMES,
    digits=4,
    zero_division=0
)

print(report)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_path = os.path.join(
    RESULTS_DIR,
    "emotion_classification_report.txt"
)

with open(report_path, "w") as file:
    file.write("FER-2013 CNN Classification Report\n")
    file.write("=" * 60 + "\n\n")
    file.write(f"Test Accuracy: {test_accuracy:.4f}\n\n")
    file.write(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("Creating confusion matrix...")

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)


# ============================================================
# PLOT CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(9, 7))

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "FER-2013 CNN Confusion Matrix"
)

plt.colorbar()

tick_marks = np.arange(
    len(EMOTION_NAMES)
)

plt.xticks(
    tick_marks,
    EMOTION_NAMES,
    rotation=45
)

plt.yticks(
    tick_marks,
    EMOTION_NAMES
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")


# Add numbers inside cells
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            horizontalalignment="center",
            verticalalignment="center"
        )

plt.tight_layout()

cm_path = os.path.join(
    RESULTS_DIR,
    "emotion_confusion_matrix.png"
)

plt.savefig(
    cm_path,
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# SIMPLE ACCURACY CHECK
# ============================================================

manual_accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nManual Accuracy:")
print(f"{manual_accuracy:.4f}")


# ============================================================
# SAVE PREDICTIONS
# ============================================================

np.save(
    os.path.join(
        RESULTS_DIR,
        "emotion_test_predictions.npy"
    ),
    y_pred
)

print("\n" + "=" * 60)
print("EVALUATION COMPLETED")
print("=" * 60)

print(f"Classification report:")
print(report_path)

print(f"\nConfusion matrix:")
print(cm_path)

print(
    "\nThe CNN evaluation is complete."
)