import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cifar10_cnn.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"

st.set_page_config(
    page_title="CIFAR-10 Image Classifier",
    page_icon="🖼️",
    layout="centered"
)

st.title("🖼️ CIFAR-10 Image Classification")
st.write(
    "Upload an image and the trained CNN will predict one of the "
    "10 CIFAR-10 classes."
)

if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
    st.warning("Model is not available yet. Run `python train.py` first.")
    st.stop()

@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = json.loads(
        CLASS_NAMES_PATH.read_text(encoding="utf-8")
    )
    return model, class_names

model, class_names = load_resources()

uploaded = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    resized = image.resize((32, 32))
    array = np.asarray(resized, dtype=np.float32)
    array = np.expand_dims(array, axis=0)

    probabilities = model.predict(array, verbose=0)[0]
    top_indices = np.argsort(probabilities)[::-1][:3]

    st.subheader("Prediction")
    best = int(top_indices[0])
    st.success(
        f"{class_names[best].title()} — "
        f"{probabilities[best] * 100:.2f}% confidence"
    )

    st.subheader("Top 3")
    for index in top_indices:
        st.write(
            f"**{class_names[int(index)].title()}**: "
            f"{probabilities[int(index)] * 100:.2f}%"
        )
