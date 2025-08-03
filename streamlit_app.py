import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

model = load_model('potato_disease_model.h5')

st.title("🥔 Potato Disease Classifier")
st.write("Upload an image of a potato leaf and detect if it's healthy or diseased.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    img = img.resize((128, 128))
    img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

    pred = model.predict(img_array)
    classes = ['Early Blight', 'Late Blight', 'Healthy']

    st.write(f"### ✅ Prediction: **{classes[np.argmax(pred)]}**")