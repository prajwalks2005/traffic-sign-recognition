import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image
from pathlib import Path

# Keep traffic_sign_model.keras in the same folder as this app.py.
MODEL_PATH = Path(__file__).parent / "traffic_sign_model.keras"

CLASS_NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50",
    "Speed limit 60", "Speed limit 70", "Speed limit 80",
    "End speed limit 80", "Speed limit 100", "Speed limit 120",
    "No passing", "No passing for vehicles over 3.5 tons",
    "Right-of-way at intersection", "Priority road", "Yield",
    "Stop", "No vehicles", "Vehicles over 3.5 tons prohibited",
    "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road",
    "Slippery road", "Road narrows on right", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End speed and passing limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5 tons"
]

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}. "
        "Put traffic_sign_model.keras beside app.py."
    )

model = tf.keras.models.load_model(MODEL_PATH)

def predict_traffic_sign(image):
    if image is None:
        return {}, "Please upload a traffic sign image."

    # The model was trained with RGB images resized to 32x32 and values scaled to 0-1.
    image = image.convert("RGB").resize((32, 32))
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]
    top_indices = np.argsort(probabilities)[-5:][::-1]

    results = {
        CLASS_NAMES[int(index)]: float(probabilities[index])
        for index in top_indices
    }

    best_index = int(np.argmax(probabilities))
    confidence = float(probabilities[best_index]) * 100
    summary = (
        f"**Prediction:** {CLASS_NAMES[best_index]}  \n"
        f"**Confidence:** {confidence:.2f}%"
    )
    return results, summary

with gr.Blocks(theme=gr.themes.Soft(), title="Traffic Sign Recognition") as demo:
    gr.Markdown(
        """
        # 🚦 Traffic Sign Recognition
        Upload a road-sign image. The trained CNN model predicts one of 43 GTSRB classes.
        """
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload traffic sign", height=320)
            predict_button = gr.Button("Recognize Traffic Sign", variant="primary")
            clear_button = gr.ClearButton(
                [image_input],
                value="Clear"
            )

        with gr.Column():
            prediction_output = gr.Label(
                num_top_classes=5,
                label="Top 5 predictions"
            )
            summary_output = gr.Markdown(
                "Your prediction and confidence will appear here."
            )

    predict_button.click(
        fn=predict_traffic_sign,
        inputs=image_input,
        outputs=[prediction_output, summary_output]
    )

    gr.Markdown(
        """
        ---
        **Project:** Traffic Sign Recognition using CNN / LeNet-style image classification  
        **Input size:** 32 × 32 RGB | **Classes:** 43  
        *For educational demonstration only; do not use this prototype for real vehicle control.*
        """
    )

if __name__ == "__main__":
    demo.launch()
