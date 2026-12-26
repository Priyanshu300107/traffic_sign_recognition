
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from src.preprocessing import load_training_data


SEED = 42
BATCH_SIZE = 64
EPOCHS = 20
NUM_CLASSES = 43

np.random.seed(SEED)
tf.random.set_seed(SEED)


def prepare_data():
    print("Loading training images...")

    X, y = load_training_data()
    X = X.astype("float32") / 255.0

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    return X_train, X_val, y_train, y_val


def build_model():
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1)
    ])

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(32, 32, 3)),
        augmentation,

        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.4),

        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():
    X_train, X_val, y_train, y_val = prepare_data()

    model = build_model()
    model.summary()

    Path("models").mkdir(exist_ok=True)
    Path("outputs/plots").mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            "models/traffic_sign_cnn.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.00001,
            verbose=1
        )
    ]

    print("\nStarting CNN training...\n")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks
    )

    model.save("models/traffic_sign_cnn_final.keras")

    np.savez(
        "outputs/training_history.npz",
        **history.history
    )

    print("\nTraining completed!")
    print("Best validation accuracy:",
          max(history.history["val_accuracy"]))
    print("Model saved successfully!")


if __name__ == "__main__":
    main()
