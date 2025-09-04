import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# -----------------------------
# Paths
# -----------------------------
DATA_DIR = r"C:\Users\allak\Documents\guvi\mini5\data\Fish_Dataset\Fish_Dataset"
MODEL_DIR = r"C:\Users\allak\Documents\guvi\mini5\models"
LABEL_PATH = os.path.join(MODEL_DIR, "labels.json")
MODEL_PATH = os.path.join(MODEL_DIR, "cnn_best.h5")

os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------
# Parameters
# -----------------------------
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 20

# -----------------------------
# Data Generators
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.1,
    horizontal_flip=True
)

train = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

print("Classes found:", train.class_indices)

# -----------------------------
# Model (Simple CNN)
# -----------------------------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(224,224,3)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(128, (3,3), activation="relu"),
    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(train.num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# Callbacks
# -----------------------------
checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

earlystop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    verbose=1
)

callbacks = [checkpoint, earlystop, reduce_lr]

# -----------------------------
# Training
# -----------------------------
history = model.fit(
    train,
    validation_data=val,
    epochs=EPOCHS,
    callbacks=callbacks
)

# -----------------------------
# Save labels
# -----------------------------
with open(LABEL_PATH, "w") as f:
    json.dump(train.class_indices, f)

print(f"✅ Training complete. Best model saved at {MODEL_PATH}")
print(f"✅ Labels saved at {LABEL_PATH}")
