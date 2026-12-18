
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "traffic_sign_model.keras"

class_names = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50",
    "Speed limit 60", "Speed limit 70", "Speed limit 80",
    "End of speed limit 80", "Speed limit 100", "Speed limit 120",
    "No passing", "No passing for vehicles over 3.5 tons",
    "Right-of-way at intersection", "Priority road", "Yield",
    "Stop", "No vehicles", "Vehicles over 3.5 tons prohibited",
    "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road",
    "Slippery road", "Road narrows on the right", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5 tons"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

st.title("🚦 Traffic Sign Recognition")
st.write("Upload a traffic sign image to identify it using a CNN model.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Check your GitHub repository.")
    st.stop()

model = load_model()

uploaded_file = st.file_uploader(
    "Upload Traffic Sign Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Traffic Sign", width=300)

    resized = image.resize((32, 32))
    img_array = np.array(resized, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)[0]
    predicted_class = int(np.argmax(predictions))

    st.success("Prediction: " + class_names[predicted_class])
    st.metric("Confidence", f"{predictions[predicted_class] * 100:.2f}%")

    st.subheader("Top 5 Predictions")
    top_indices = np.argsort(predictions)[-5:][::-1]

    for index in top_indices:
        st.write(
            f"{class_names[index]} — {predictions[index] * 100:.2f}%"
        )
