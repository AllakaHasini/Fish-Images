import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
DATASET_PATH = r"C:\Users\allak\Documents\guvi\mini5\data\Fish_Dataset\Fish_Dataset"
MODEL_SAVE_PATH = r"C:\Users\allak\Documents\guvi\mini5\models"

# Parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Data generator (only validation set for evaluation)
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Class labels
class_labels = list(val_generator.class_indices.keys())

# Evaluate all models
for model_file in os.listdir(MODEL_SAVE_PATH):
    if model_file.endswith(".h5"):
        model_path = os.path.join(MODEL_SAVE_PATH, model_file)
        print(f"\n🔹 Evaluating {model_file}...\n")

        model = tf.keras.models.load_model(model_path)

        # Predictions
        Y_pred = model.predict(val_generator)
        y_pred = np.argmax(Y_pred, axis=1)

        # Report
        print(classification_report(val_generator.classes, y_pred, target_names=class_labels))

        # Confusion Matrix
        cm = confusion_matrix(val_generator.classes, y_pred)
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_labels, yticklabels=class_labels, cmap="Blues")
        plt.title(f"Confusion Matrix - {model_file}")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.show()
