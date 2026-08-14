import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cifar10_cnn.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"

def predict_image(image_path: str):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run 'python train.py' first."
        )

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            "Class names file not found. Run 'python train.py' first."
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))

    image = Image.open(image_path).convert("RGB").resize((32, 32))
    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]
    best_index = int(np.argmax(probabilities))

    print(f"Predicted class : {class_names[best_index]}")
    print(f"Confidence      : {probabilities[best_index] * 100:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path/to/image.jpg")
        raise SystemExit(1)

    predict_image(sys.argv[1])
