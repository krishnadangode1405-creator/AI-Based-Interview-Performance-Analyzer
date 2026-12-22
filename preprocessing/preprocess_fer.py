import os
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/facial/fer2013.csv"
OUTPUT_DIR = "data/facial/processed"

IMAGE_SIZE = 48


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("Loading FER-2013 dataset...")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print(f"Total samples: {len(df)}")


# ============================================================
# CONVERT PIXELS TO NUMPY ARRAYS
# ============================================================

print("\nConverting pixel data...")

pixels = df["pixels"].apply(
    lambda x: np.array(x.split(), dtype=np.uint8)
)

X = np.stack(pixels.values)

# Reshape to 48x48 grayscale images
X = X.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)

# Normalize pixel values from 0-255 to 0-1
X = X.astype("float32") / 255.0

# Labels
y = df["emotion"].values.astype("int64")

print(f"Image shape: {X.shape}")
print(f"Label shape: {y.shape}")


# ============================================================
# CREATE DATA SPLITS
# ============================================================

print("\nCreating dataset splits...")

train_mask = df["Usage"] == "Training"
public_test_mask = df["Usage"] == "PublicTest"
private_test_mask = df["Usage"] == "PrivateTest"

X_train = X[train_mask.values]
y_train = y[train_mask.values]

X_val = X[public_test_mask.values]
y_val = y[public_test_mask.values]

X_test = X[private_test_mask.values]
y_test = y[private_test_mask.values]


# ============================================================
# DISPLAY SPLIT INFORMATION
# ============================================================

print("\nDataset Split:")
print(f"Training   : {len(X_train)}")
print(f"Validation : {len(X_val)}")
print(f"Testing    : {len(X_test)}")


# ============================================================
# CALCULATE CLASS WEIGHTS
# ============================================================

print("\nCalculating class weights...")

classes = np.unique(y_train)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, class_weights_array)
}

print("\nClass Weights:")

emotion_names = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

for cls, weight in class_weights.items():
    print(
        f"{cls} - {emotion_names[cls]:9s}: "
        f"{weight:.4f}"
    )


# ============================================================
# SAVE PROCESSED DATA
# ============================================================

print("\nSaving processed data...")

np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train)
np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)

np.save(os.path.join(OUTPUT_DIR, "X_val.npy"), X_val)
np.save(os.path.join(OUTPUT_DIR, "y_val.npy"), y_val)

np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test)
np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)

np.save(
    os.path.join(OUTPUT_DIR, "class_weights.npy"),
    class_weights
)

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nSaved files:")

for file in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  ✓ {file}")