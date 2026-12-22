import os
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data/facial/processed"
MODEL_DIR = "models"

IMG_HEIGHT = 48
IMG_WIDTH = 48
CHANNELS = 1
NUM_CLASSES = 7

BATCH_SIZE = 64
EPOCHS = 30

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("Loading processed FER-2013 data...")
print("=" * 60)

X_train = np.load(
    os.path.join(DATA_DIR, "X_train.npy")
)

y_train = np.load(
    os.path.join(DATA_DIR, "y_train.npy")
)

X_val = np.load(
    os.path.join(DATA_DIR, "X_val.npy")
)

y_val = np.load(
    os.path.join(DATA_DIR, "y_val.npy")
)

print(f"Training images   : {X_train.shape}")
print(f"Training labels   : {y_train.shape}")
print(f"Validation images : {X_val.shape}")
print(f"Validation labels : {y_val.shape}")


# ============================================================
# LOAD CLASS WEIGHTS
# ============================================================

class_weights_array = np.load(
    os.path.join(DATA_DIR, "class_weights.npy"),
    allow_pickle=True
)

class_weights = class_weights_array.item()

print("\nClass weights:")
print(class_weights)


# ============================================================
# DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.10),
], name="data_augmentation")


# ============================================================
# BUILD CNN MODEL
# ============================================================

model = models.Sequential([

    layers.Input(
        shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS)
    ),

    # Data augmentation
    data_augmentation,

    # --------------------------------------------------------
    # Block 1
    # --------------------------------------------------------

    layers.Conv2D(
        32,
        (3, 3),
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.Activation("relu"),

    layers.MaxPooling2D(
        pool_size=(2, 2)
    ),

    layers.Dropout(0.25),


    # --------------------------------------------------------
    # Block 2
    # --------------------------------------------------------

    layers.Conv2D(
        64,
        (3, 3),
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.Activation("relu"),

    layers.MaxPooling2D(
        pool_size=(2, 2)
    ),

    layers.Dropout(0.25),


    # --------------------------------------------------------
    # Block 3
    # --------------------------------------------------------

    layers.Conv2D(
        128,
        (3, 3),
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.Activation("relu"),

    layers.MaxPooling2D(
        pool_size=(2, 2)
    ),

    layers.Dropout(0.30),


    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    layers.GlobalAveragePooling2D(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.40),

    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


# ============================================================
# DISPLAY MODEL
# ============================================================

print("\n" + "=" * 60)
print("CNN MODEL")
print("=" * 60)

model.summary()


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    os.path.join(
        MODEL_DIR,
        "emotion_cnn_best.keras"
    ),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=6,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n" + "=" * 60)
print("STARTING CNN TRAINING")
print("=" * 60)

history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ],

    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

final_model_path = os.path.join(
    MODEL_DIR,
    "emotion_cnn_final.keras"
)

model.save(final_model_path)


# ============================================================
# TRAINING SUMMARY
# ============================================================

best_val_accuracy = max(
    history.history["val_accuracy"]
)

best_epoch = (
    np.argmax(
        history.history["val_accuracy"]
    ) + 1
)

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy:.4f}"
)

print(
    f"Best Epoch: {best_epoch}"
)

print(
    f"\nFinal model saved to:\n"
    f"{final_model_path}"
)

print(
    f"Best model saved to:\n"
    f"{os.path.join(MODEL_DIR, 'emotion_cnn_best.keras')}"
)