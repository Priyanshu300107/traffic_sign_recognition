
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from src.preprocessing import load_test_data


MODEL_PATH = "models/traffic_sign_cnn.keras"


def main():
    print("Loading test dataset...")

    X_test, y_test = load_test_data()
    X_test = X_test.astype("float32") / 255.0

    print("Loading trained model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("\nEvaluating model...")

    loss, accuracy = model.evaluate(
        X_test, y_test, verbose=1
    )

    predictions = model.predict(X_test, verbose=1)
    y_pred = np.argmax(predictions, axis=1)

    wrong_indices = np.where(y_pred != y_test)[0]

    print("\nMISCLASSIFICATION ANALYSIS")
    print("--------------------------")
    print("Total incorrect predictions:", len(wrong_indices))

    confused_pairs = Counter(
        (int(y_test[i]), int(y_pred[i]))
        for i in wrong_indices
    )

    print("\nTop 10 confused class pairs:")
    for (actual, predicted), count in confused_pairs.most_common(10):
        print(
            f"Actual class {actual} -> Predicted class {predicted}: "
            f"{count} images"
        )

    print("\nTEST RESULTS")
    print("-------------------------")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Test Loss: {loss:.4f}")

    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)


# Display misclassified images
    if len(wrong_indices) > 0:
        sample_indices = wrong_indices[:12]

        plt.figure(figsize=(14, 10))

        for i, idx in enumerate(sample_indices):
            plt.subplot(3, 4, i + 1)

            image = X_test[idx]
            actual = y_test[idx]
            predicted = y_pred[idx]

            plt.imshow(image)
            plt.title(
                f"Actual: {actual}\nPredicted: {predicted}"
            )
            plt.axis("off")

    plt.tight_layout()
    plt.savefig(
        "outputs/plots/misclassified_images.png",
        dpi=200
    )
    plt.show()


    plt.figure(figsize=(18, 15))
    sns.heatmap(
        cm,
        cmap="Blues",
        annot=False,
        fmt="d"
    )

    plt.title("Traffic Sign Recognition - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    plt.savefig(
        "outputs/plots/confusion_matrix.png",
        dpi=300
    )

    plt.show()

    print("\nConfusion matrix saved successfully!")


if __name__ == "__main__":
    main()
