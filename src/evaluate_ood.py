
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image

from class_names import CLASS_NAMES

MODEL_PATH = "models/traffic_sign_cnn.keras"
OOD_PATH = "models/ood_thresholds.npz"
UNKNOWN_DIR = Path("data/ood/unknown")

IMAGE_SIZE = 32

def main():

    print("Loading CNN and OOD detector...")

    model = tf.keras.models.load_model(MODEL_PATH)
    model(tf.zeros((1, 32, 32, 3)))

    feature_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=model.layers[-3].output
    )

    ood_data = np.load(OOD_PATH)
    centroids = ood_data["centroids"]
    thresholds = ood_data["thresholds"]

    image_extensions = {".jpg", ".jpeg", ".png", ".ppm", ".tif", ".tiff"}

    image_paths = [
        path for path in UNKNOWN_DIR.iterdir()
        if path.suffix.lower() in image_extensions
    ]

    if not image_paths:
        print("No images found in unknown folder.")
        return

    print(f"\nFound {len(image_paths)} unknown images.\n")

    detected_unknown = 0

    for image_path in sorted(image_paths):

        image = Image.open(image_path).convert("RGB")
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

        image_array = np.array(
            image, dtype=np.float32
        ) / 255.0

        image_array = np.expand_dims(image_array, axis=0)

        probabilities = model.predict(
            image_array, verbose=0
        )[0]

        predicted_class = int(np.argmax(probabilities))
        confidence = float(np.max(probabilities)) * 100

        features = feature_model.predict(
            image_array, verbose=0
        )[0]

        distance = float(
            np.linalg.norm(
                features - centroids[predicted_class]
            )
        )

        threshold = float(thresholds[predicted_class])

        confidence_threshold = 70.0

        is_unknown = (
            distance > threshold
            or confidence < confidence_threshold
        )

        if is_unknown:
            detected_unknown += 1
            status = "UNKNOWN"
        else:
            status = "ACCEPTED AS KNOWN"

        print(f"Image: {image_path.name}")
        print(f"Prediction: {CLASS_NAMES[predicted_class]}")
        print(f"Confidence: {confidence:.2f}%")
        print(f"Distance: {distance:.4f}")
        print(f"Threshold: {threshold:.4f}")
        print(f"Result: {status}")
        print("-" * 45)

    total = len(image_paths)

    print("\nOOD EVALUATION SUMMARY")
    print("=" * 35)
    print(f"Total unknown images: {total}")
    print(f"Detected as unknown: {detected_unknown}")
    print(f"Accepted as known: {total - detected_unknown}")
    print(
        f"Unknown detection rate: "
        f"{detected_unknown / total * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
