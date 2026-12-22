import os
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data/facial/processed"

EMOTION_NAMES = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("Loading processed FER-2013 data...")
print("=" * 60)

X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))

print(f"Images shape : {X_train.shape}")
print(f"Labels shape : {y_train.shape}")


# ============================================================
# DISPLAY SAMPLE IMAGES
# ============================================================

print("\nDisplaying sample images...")

fig, axes = plt.subplots(3, 3, figsize=(9, 9))

indices = np.random.choice(
    len(X_train),
    9,
    replace=False
)

for ax, index in zip(axes.flat, indices):

    ax.imshow(
        X_train[index].squeeze(),
        cmap="gray"
    )

    emotion = EMOTION_NAMES[int(y_train[index])]

    ax.set_title(
        f"Label: {emotion}"
    )

    ax.axis("off")

plt.tight_layout()

plt.savefig(
    "results/fer_sample_images.png",
    dpi=150
)

plt.show()


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nCalculating class distribution...")

unique, counts = np.unique(
    y_train,
    return_counts=True
)

print("\nTraining Class Distribution:")

for label, count in zip(unique, counts):
    print(
        f"{label} - "
        f"{EMOTION_NAMES[int(label)]}: "
        f"{count}"
    )


# ============================================================
# PLOT CLASS DISTRIBUTION
# ============================================================

labels = [
    EMOTION_NAMES[int(label)]
    for label in unique
]

plt.figure(figsize=(10, 6))

plt.bar(
    labels,
    counts
)

plt.xlabel("Emotion")
plt.ylabel("Number of Images")
plt.title("FER-2013 Training Class Distribution")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    "results/fer_class_distribution.png",
    dpi=150
)

plt.show()


print("\n" + "=" * 60)
print("VISUALIZATION COMPLETED")
print("=" * 60)