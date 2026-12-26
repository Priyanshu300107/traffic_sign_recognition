
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


IMAGE_SIZE = 32

BASE_DIR = Path("data/raw/GTSRB")
TRAIN_DIR = BASE_DIR / "Final_Training" / "Images"
TEST_DIR = BASE_DIR / "Final_Test" / "Images"
TEST_CSV = BASE_DIR / "GT-final_test.csv"


def preprocess_image(image_path, roi=None):
    image = Image.open(image_path).convert("RGB")

    if roi is not None:
        x1, y1, x2, y2 = roi
        width, height = image.size

        x1 = max(0, min(int(x1), width - 1))
        y1 = max(0, min(int(y1), height - 1))
        x2 = max(x1 + 1, min(int(x2), width))
        y2 = max(y1 + 1, min(int(y2), height))

        image = image.crop((x1, y1, x2, y2))

    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    return np.array(image, dtype=np.uint8)


def load_training_data():
    images = []
    labels = []

    class_folders = sorted(
        [folder for folder in TRAIN_DIR.iterdir() if folder.is_dir()]
    )

    for folder in class_folders:
        csv_path = folder / f"GT-{folder.name}.csv"
        df = pd.read_csv(csv_path, sep=";")

        for _, row in df.iterrows():
            image_path = folder / row["Filename"]

            roi = (
                row["Roi.X1"],
                row["Roi.Y1"],
                row["Roi.X2"],
                row["Roi.Y2"]
            )

            image = preprocess_image(image_path, roi)

            images.append(image)
            labels.append(int(row["ClassId"]))

    return np.array(images), np.array(labels, dtype=np.int64)


def load_test_data():
    df = pd.read_csv(TEST_CSV, sep=";")

    images = []
    labels = []

    for _, row in df.iterrows():
        image_path = TEST_DIR / row["Filename"]

        roi = (
            row["Roi.X1"],
            row["Roi.Y1"],
            row["Roi.X2"],
            row["Roi.Y2"]
        )

        image = preprocess_image(image_path, roi)

        images.append(image)
        labels.append(int(row["ClassId"]))

    return np.array(images), np.array(labels, dtype=np.int64)


if __name__ == "__main__":
    print("Loading training dataset...")
    X_train, y_train = load_training_data()

    print("Loading test dataset...")
    X_test, y_test = load_test_data()

    print("\nDataset loaded successfully!")
    print("Training images:", X_train.shape)
    print("Training labels:", y_train.shape)
    print("Test images:", X_test.shape)
    print("Test labels:", y_test.shape)
    print("Number of classes:", len(np.unique(y_train)))

    print("\nPixel range:", X_train.min(), "to", X_train.max())
