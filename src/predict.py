
import sys
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

from class_names import CLASS_NAMES

MODEL_PATH = "models/traffic_sign_cnn.keras"
IMAGE_SIZE = 32

def predict_image(image_path):
    if not Path(image_path).exists():
        print("Error: Image file not found.")
        return

    model = tf.keras.models.load_model(MODEL_PATH)

    image = Image.open(image_path).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)

    predicted_class = int(np.argmax(predictions[0]))
    confidence = float(np.max(predictions[0])) * 100

    print("\nTRAFFIC SIGN PREDICTION")
    print("----------------------")
    print("Class ID:", predicted_class)
    print("Traffic Sign:", CLASS_NAMES[predicted_class])
    print(f"Confidence: {confidence:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.predict path/to/image.jpg")
    else:
        predict_image(sys.argv[1])
