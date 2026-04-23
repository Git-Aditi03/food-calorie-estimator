import gradio as gr
import numpy as np
from PIL import Image
import tensorflow as tf

# -----------------------------
# Load model
# -----------------------------
MODEL_PATH = "food_calorie_model.keras"

# Change these class names to match your model output order exactly
class_names = [
    "burger",
    "pizza",
    "samosa",
    "biryani",
    "ice_cream",
    "pasta",
    "fries",
    "sandwich",
    "cake",
    "idli"
]

# Simple calorie mapping
calorie_map = {
    "burger": 295,
    "pizza": 266,
    "samosa": 262,
    "biryani": 290,
    "ice_cream": 207,
    "pasta": 131,
    "fries": 312,
    "sandwich": 250,
    "cake": 350,
    "idli": 58
}

model = tf.keras.models.load_model(MODEL_PATH)


# -----------------------------
# Preprocess image
# -----------------------------
def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((224, 224))   # change if your model uses another input size
    image = np.array(image, dtype=np.float32) / 255.0
    image = np.expand_dims(image, axis=0)
    return image


# -----------------------------
# Prediction function
# -----------------------------
def predict_food(image):
    if image is None:
        return "Please upload an image.", "No prediction", "No calorie estimate"

    try:
        processed = preprocess_image(image)
        preds = model.predict(processed, verbose=0)[0]

        class_idx = int(np.argmax(preds))
        confidence = float(np.max(preds)) * 100

        food_name = class_names[class_idx]
        calories = calorie_map.get(food_name, "Unknown")

        if confidence < 60:
            status = "Low confidence prediction. Please upload a clearer food image."
        else:
            status = "Prediction successful."

        prediction_text = f"{food_name} ({confidence:.2f}% confidence)"
        calorie_text = f"{calories} kcal"

        return status, prediction_text, calorie_text

    except Exception as e:
        return f"Error: {str(e)}", "Prediction failed", "Prediction failed"


# -----------------------------
# Gradio UI
# -----------------------------
with gr.Blocks(title="Food Calorie Estimator") as demo:
    gr.Markdown("# 🍔 Food Calorie Estimator")
    gr.Markdown("Upload a food image to predict the food item and estimate calories.")

    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload Food Image")

    with gr.Row():
        predict_btn = gr.Button("Predict")

    with gr.Row():
        status_output = gr.Textbox(label="Status")
        prediction_output = gr.Textbox(label="Predicted Food")
        calorie_output = gr.Textbox(label="Estimated Calories")

    predict_btn.click(
        fn=predict_food,
        inputs=image_input,
        outputs=[status_output, prediction_output, calorie_output]
    )

demo.launch()
