import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# 1. THE SPECIFIC DISH NUTRITIONAL DICTIONARY (Values per 100g)
nutrition_data = {
    0: {"name": "Apple Pie", "calories": 237, "protein": "2g", "carbs": "34g", "fat": "11g"},
    1: {"name": "Cheesecake", "calories": 321, "protein": "6g", "carbs": "26g", "fat": "23g"},
    2: {"name": "Chicken Curry", "calories": 110, "protein": "14g", "carbs": "4g", "fat": "4g"},
    3: {"name": "French Fries", "calories": 312, "protein": "3.4g", "carbs": "41g", "fat": "15g"},
    4: {"name": "Fried Rice", "calories": 163, "protein": "3.5g", "carbs": "33g", "fat": "1.7g"},
    5: {"name": "Hamburger", "calories": 254, "protein": "12g", "carbs": "30g", "fat": "10g"},
    6: {"name": "Hot Dog", "calories": 290, "protein": "10g", "carbs": "18g", "fat": "20g"},
    7: {"name": "Ice Cream", "calories": 207, "protein": "3.5g", "carbs": "24g", "fat": "11g"},
    8: {"name": "Omelette", "calories": 154, "protein": "11g", "carbs": "0.6g", "fat": "12g"},
    9: {"name": "Pizza", "calories": 266, "protein": "11g", "carbs": "33g", "fat": "10g"},
    10: {"name": "Sushi", "calories": 143, "protein": "4.5g", "carbs": "32g", "fat": "0.2g"}
}

# 2. LOAD THE TRAINED MODEL
@st.cache_resource 
def load_model():
    return tf.keras.models.load_model('food_calorie_model.keras')

model = load_model()

# 3. BUILD THE USER INTERFACE
st.set_page_config(page_title="AI Food Analyzer", page_icon="🍽️")
st.title("🍽️ AI Food Calorie & Nutrition Estimator")
st.write("Upload an image of your meal to get an instant nutritional breakdown.")

uploaded_file = st.file_uploader("Choose a food image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_column_width=True)
    
    st.write("Analyzing...")
    
    # Preprocess the image to match our MobileNetV2 training
    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0 
    
    # 4. MAKE THE PREDICTION
    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100
    
    # 5. DISPLAY RESULTS & NON-FOOD FILTER
    if confidence >= 75:
        # High confidence: It's definitely one of our foods
        food_info = nutrition_data[class_idx]
        st.success(f"Prediction: **{food_info['name']}** ({confidence:.2f}% confidence)")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Calories (per 100g)", f"{food_info['calories']} kcal")
        col2.metric("Protein", food_info['protein'])
        col3.metric("Carbs", food_info['carbs'])
        col4.metric("Fat", food_info['fat'])
        
    elif confidence >= 50:
        # Medium confidence: It's a weak guess, so we warn the user
        st.warning(f"I think this might be {nutrition_data[class_idx]['name']} ({confidence:.2f}%), but I'm not very confident. Please upload a clearer image of the food.")
        
    else:
        # Low confidence: Reject it as non-food or unsupported food
        st.error("⚠️ Image Not Recognized!")
        st.write("This either isn't food, or it is a specific dish I haven't been trained on. I currently only recognize:")
        
        # Dynamically list out the 11 supported foods
        supported_foods = ", ".join([info['name'] for info in nutrition_data.values()])
        st.info(supported_foods)