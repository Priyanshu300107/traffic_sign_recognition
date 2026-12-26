
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split

from src.preprocessing import load_training_data

SEED = 42
NUM_CLASSES = 43

MODEL_PATH = "models/traffic_sign_cnn.keras"
OUTPUT_PATH = "models/ood_thresholds.npz"


def main():

    print("Loading training dataset...")

    X, y = load_training_data()
    X = X.astype("float32") / 255.0

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    print("Loading trained CNN...")

    model = tf.keras.models.load_model(MODEL_PATH)

    # Initialize the model with a dummy image
    dummy_input = tf.zeros((1, 32, 32, 3))
    model(dummy_input)

    # Extract the 128-dimensional feature representation
    feature_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=model.layers[-3].output
    )

    print("Extracting training features...")

    train_features = feature_model.predict(
        X_train,
        batch_size=128,
        verbose=1
    )

    print("Extracting validation features...")

    val_features = feature_model.predict(
        X_val,
        batch_size=128,
        verbose=1
    )

    # Calculate class centroids
    centroids = np.zeros(
        (NUM_CLASSES, train_features.shape[1])
    )

    for class_id in range(NUM_CLASSES):

        class_features = train_features[y_train == class_id]

        centroids[class_id] = np.mean(
            class_features,
            axis=0
        )

    # Calculate validation distances
    val_distances = np.linalg.norm(
        val_features - centroids[y_val],
        axis=1
    )

    # Calculate a separate threshold for each class
    thresholds = np.zeros(NUM_CLASSES)

    for class_id in range(NUM_CLASSES):

        class_distances = val_distances[
            y_val == class_id
        ]

        thresholds[class_id] = np.percentile(
            class_distances,
            95
        )

    Path("models").mkdir(exist_ok=True)

    np.savez(
        OUTPUT_PATH,
        centroids=centroids,
        thresholds=thresholds
    )

    print("\nOOD calibration completed!")
    print("Number of classes:", NUM_CLASSES)
    print("Feature dimensions:", train_features.shape[1])
    print("Saved:", OUTPUT_PATH)

    print("\nFirst five class thresholds:")

    for i in range(5):
        print(
            f"Class {i}: {thresholds[i]:.4f}"
        )


if __name__ == "__main__":
    main()
