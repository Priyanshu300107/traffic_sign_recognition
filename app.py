
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from class_names import CLASS_NAMES

MODEL_PATH = "models/traffic_sign_cnn.keras"
OOD_PATH = "models/ood_thresholds.npz"
CONFIDENCE_THRESHOLD = 70.0

st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main-title {
    font-size: 38px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 5px;
}
.subtitle {
    text-align: center;
    color: #999;
    margin-bottom: 30px;
}
.result-card {
    padding: 20px;
    border-radius: 12px;
    background-color: rgba(128,128,128,0.08);
    margin-bottom: 15px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_detector():
    model = tf.keras.models.load_model(MODEL_PATH)
    model(tf.zeros((1, 32, 32, 3)))

    feature_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=model.layers[-3].output
    )

    ood_data = np.load(OOD_PATH)

    return (
        model,
        feature_model,
        ood_data["centroids"],
        ood_data["thresholds"]
    )


def predict_sign(image):
    model, feature_model, centroids, thresholds = (
        load_model_and_detector()
    )

    processed = image.resize((32, 32))
    array = np.array(processed, dtype=np.float32) / 255.0
    array = np.expand_dims(array, axis=0)

    probabilities = model.predict(array, verbose=0)[0]

    predicted_class = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities)) * 100

    features = feature_model.predict(array, verbose=0)[0]

    distance = float(
        np.linalg.norm(features - centroids[predicted_class])
    )

    threshold = float(thresholds[predicted_class])

    is_unknown = (
        distance > threshold
        or confidence < CONFIDENCE_THRESHOLD
    )

    return (
        predicted_class,
        confidence,
        distance,
        threshold,
        is_unknown,
        probabilities
    )


# Header
st.markdown(
    '<div class="main-title">🚦 Traffic Sign Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'CNN-based Traffic Sign Classification with Unknown Sign Detection'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# Sidebar
with st.sidebar:
    st.header("About the Project")

    st.write(
        "This application uses a Convolutional Neural Network "
        "trained on the GTSRB dataset."
    )

    st.markdown("**Model details**")
    st.write("- Dataset: GTSRB")
    st.write("- Classes: 43")
    st.write("- Input size: 32 × 32")
    st.write("- Architecture: CNN")
    st.write("- Framework: TensorFlow / Keras")

    st.divider()

    st.caption(
        "Unknown detection combines feature distance "
        "and prediction confidence."
    )

# Main interface
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Upload Traffic Sign")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "ppm", "tif", "tiff"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        predict_button = st.button(
            "🔍 Predict Traffic Sign",
            type="primary",
            use_container_width=True
        )
    else:
        st.info("Upload an image to begin prediction.")
        predict_button = False

with right:
    st.subheader("Prediction Results")

    if uploaded_file is not None and predict_button:
        with st.spinner("Analyzing image..."):
            try:
                (
                    predicted_class,
                    confidence,
                    distance,
                    threshold,
                    is_unknown,
                    probabilities
                ) = predict_sign(image)

                st.markdown("### CNN Prediction")
                st.write(CLASS_NAMES[predicted_class])

                st.metric(
                    "CNN Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    min(max(confidence / 100, 0.0), 1.0)
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Feature Distance",
                    f"{distance:.4f}"
                )

                col2.metric(
                    "Class Threshold",
                    f"{threshold:.4f}"
                )

                st.divider()

                if is_unknown:
                    st.warning(
                        "⚠️ Potentially Unknown Sign\n\n"
                        "This image may not belong to the "
                        "known GTSRB classes."
                    )
                else:
                    st.success(
                        "✅ Recognized Sign\n\n"
                        "This image passed the current "
                        "known-class detection checks."
                    )

                # Top 5 predictions
                st.divider()
                st.markdown("### Top 5 CNN Predictions")

                top_indices = np.argsort(probabilities)[-5:][::-1]

                for index in top_indices:
                    score = float(probabilities[index])

                    st.write(
                        f"**{CLASS_NAMES[index]}** — "
                        f"{score * 100:.2f}%"
                    )

                    st.progress(float(score))

            except Exception as error:
                st.error(f"Prediction failed: {error}")

    else:
        st.info(
            "Your prediction results will appear here "
            "after uploading an image and clicking Predict."
        )

st.divider()

st.caption(
    "Developed using Python, TensorFlow, Keras, OpenCV "
    "and Streamlit | GTSRB Dataset"
)
