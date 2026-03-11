import streamlit as st
import pickle
import numpy as np
from PIL import Image

# Load your saved KNN model
with open('my_new_knn_model.pkl', 'rb') as file:
    knn_model = pickle.load(file)

st.title("Diabetic Retinopathy Detection 🧠👁️")

st.write("Upload a retina image and the model will predict the DR level.")

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Display the image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    st.write("Predicting...")
    
    # Preprocess image (example: flatten image)
    img_array = np.array(image.resize((64,64)))  # resize to 64x64 for example
    img_flat = img_array.flatten().reshape(1, -1)
    
    # Make prediction
    prediction = knn_model.predict(img_flat)
    
    st.success(f"Predicted DR level: {prediction[0]}")