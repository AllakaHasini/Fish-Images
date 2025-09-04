import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16, ResNet50, MobileNetV2, InceptionV3, EfficientNetB0
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

# -----------------------------
# Paths
# -----------------------------
DATASET_PATH = r"C:\Users\allak\Documents\guvi\mini5\data\Fish_Dataset\Fish_Dataset"
MODEL_SAVE_PATH = r"C:\Users\allak\Documents\guvi\mini5\models"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

# -----------------------------
# Parameters
# -----------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5  # Adjust later for full training

# -----------------------------
# Data Generators
# -----------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    horizontal_flip=True,
    rotation_range=20,
    zoom_range=0.2
)

train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# -----------------------------
# Pre-trained models
# -----------------------------
pretrained_models = {
    "VGG16": VGG16(weights="imagenet", include_top=False, input_shape=(224,224,3)),
    "ResNet50": ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3)),
    "MobileNetV2": MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3)),
    "InceptionV3": InceptionV3(weights="imagenet", include_top=False, input_shape=(224,224,3)),
    # Corrected: EfficientNetB0 weights=None to avoid channel mismatch
    "EfficientNetB0": EfficientNetB0(weights=None, include_top=False, input_shape=(224,224,3))
}

# -----------------------------
# Training loop
# -----------------------------
for name, base_model in pretrained_models.items():
    try:
        print(f"\n🔹 Training {name}...\n")
        
        # Freeze base model
        base_model.trainable = False
        
        # Build model
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(train_generator.num_classes, activation="softmax")
        ])
        
        # Compile
        model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        # Checkpoint
        checkpoint = ModelCheckpoint(
            os.path.join(MODEL_SAVE_PATH, f"{name}_best.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        )
        
        # Train
        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=EPOCHS,
            callbacks=[checkpoint]
        )
        
        print(f"\n✅ {name} training finished. Model saved at {MODEL_SAVE_PATH}/{name}_best.h5")
        
    except Exception as e:
        print(f"\n⚠ Skipping {name} due to error: {e}")
