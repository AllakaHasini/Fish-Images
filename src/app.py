import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import matplotlib.pyplot as plt
import json
import warnings

# -----------------------------
# Suppress warnings
# -----------------------------
warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR')

# -----------------------------
# Paths
# -----------------------------
MODEL_SAVE_PATH = "models"

# Create folder if it doesn't exist
if not os.path.exists(MODEL_SAVE_PATH):
    os.makedirs(MODEL_SAVE_PATH)
    st.warning("Models folder not found. A new folder 'models' has been created. Please add your .h5 models there.")

# -----------------------------
# Streamlit title
# -----------------------------
st.title("🐟 Fish Classification App")
st.write("Upload a fish image and predict its class using trained models.")

# -----------------------------
# Upload image with unique key
# -----------------------------
uploaded_file = st.file_uploader(
    "Choose a fish image...", 
    type=["jpg","jpeg","png"], 
    key="fish_image_uploader"
)

if uploaded_file:
    # Display uploaded image
    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)
    
    # Load and preprocess image
    img = image.load_img(uploaded_file, target_size=(224,224))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # -----------------------------
    # Select model
    # -----------------------------
    model_files = [f for f in os.listdir(MODEL_SAVE_PATH) if f.endswith(".h5")]
    if not model_files:
        st.error("No models found in the 'models' folder.")
    else:
        model_choice = st.selectbox("Select a model", model_files)
        
        if st.button("Predict"):
            model_path = os.path.join(MODEL_SAVE_PATH, model_choice)
            model = tf.keras.models.load_model(model_path)
            
            # Attempt to load class labels from a JSON file
            class_labels_file = os.path.splitext(model_path)[0] + "_classes.json"
            if os.path.exists(class_labels_file):
                with open(class_labels_file, "r") as f:
                    class_labels = json.load(f)
            else:
                st.warning("Class labels file not found. Using default placeholder labels.")
                # Placeholder labels — must match your training classes
                class_labels = [f"Class {i}" for i in range(model.output_shape[-1])]
            
            # Predict
            preds = model.predict(img_array)
            class_idx = np.argmax(preds)
            st.success(f"Predicted Class: {class_labels[class_idx]}")
            
            # Show probability chart
            fig, ax = plt.subplots()
            ax.barh(class_labels, preds[0])
            ax.set_xlabel("Probability")
            ax.set_title("Prediction Probabilities")
            st.pyplot(fig)
