import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ---------------------------
# Load Model
# ---------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("potato_model.h5")

model = load_model()

# ---------------------------
# Class Names (MUST match your training dataset)
# Replace with the exact dataset.class_names output from training
# Example: ['Early_Blight', 'Late_Blight', 'Healthy']
# ---------------------------
class_names = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy'] 

# ---------------------------
# Prediction Function
# ---------------------------
def predict(model, img, class_names):
    img = img.convert("RGB")
    img = img.resize((256, 256))   # same as training

    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)   # (1, 256, 256, 3)
                

    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]
    confidence = float(np.max(predictions[0]) * 100)

    return predicted_class, confidence, predictions[0]

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Potato Disease Classifier", layout="centered")
st.title("🌱 Potato Leaf Disease Classification")
st.write("Upload a potato leaf image to classify it as **Early Blight, Late Blight, or Healthy**.")

uploaded_file = st.file_uploader("📂 Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="🖼️ Uploaded Image", use_column_width=True)

    st.write("🔎 Making prediction...")
    predicted_class, confidence, probs = predict(model, image, class_names)

    # Show results
    st.success(f"✅ Predicted Class: **{predicted_class}**")
    st.info(f"📊 Confidence: {confidence:.2f}%")

    # Show probability chart
    st.subheader("Class Probabilities")
    fig, ax = plt.subplots()
    ax.bar(class_names, probs, color="skyblue")
    ax.set_ylabel("Probability")
    ax.set_ylim([0, 1])
    ax.set_title("Prediction Distribution")
    st.pyplot(fig)
