
# Traffic Sign Recognition with Unknown Sign Detection

A deep learning-based traffic sign classification system built using Convolutional Neural Networks (CNNs), TensorFlow, Keras, and Streamlit.

The application classifies traffic signs into 43 categories from the German Traffic Sign Recognition Benchmark (GTSRB) dataset and includes an experimental mechanism for identifying potentially unfamiliar signs.

## Application Preview

![Traffic Sign Recognition App](outputs/screenshots/app_screenshot.png)

## Features

- Traffic sign classification across 43 categories.
- CNN-based image classification.
- Image preprocessing and data augmentation.
- Unknown-sign detection using feature-space distance and prediction confidence.
- Interactive Streamlit web application.
- Top-5 prediction probabilities.
- Confusion matrix and misclassification analysis.

## Tech Stack

- Python
- TensorFlow and Keras
- NumPy
- OpenCV
- Scikit-learn
- Matplotlib
- Streamlit
- Pillow

## Dataset

**German Traffic Sign Recognition Benchmark (GTSRB)**

- Training images: 39,209
- Testing images: 12,630
- Classes: 43

Input images are resized to 32 × 32 pixels and converted to RGB format.

## Model Architecture

The project uses a Convolutional Neural Network consisting of:

1. Convolutional layers with ReLU activation.
2. Batch Normalization.
3. Max Pooling.
4. Fully connected Dense layer.
5. Dropout regularization.
6. Softmax output layer with 43 classes.

Data augmentation is applied during training using rotation, translation, zoom, and contrast adjustments.

## Model Performance

The CNN achieved the following results on the GTSRB test dataset:

| Metric | Result |
|---|---:|
| Test Accuracy | 98.10% |
| Test Loss | 0.0845 |
| Macro F1-score | 0.97 |
| Weighted F1-score | 0.98 |

Evaluation visualizations include:

- Confusion matrix
- Misclassified image samples

## Unknown Sign Detection

An experimental Out-of-Distribution (OOD) detection mechanism is implemented using:

1. Class-wise feature centroids extracted from the CNN.
2. Distance thresholds calibrated using validation data.
3. CNN prediction confidence.

An uploaded image is flagged as potentially unknown if its feature distance exceeds the predicted class threshold or its prediction confidence is below the configured confidence threshold.

The current confidence threshold is 70%.

The OOD detector is experimental and may produce false acceptances or false rejections. Its performance requires further validation using a larger and independently verified dataset of unfamiliar traffic signs.

## Project Structure

```text
Traffic-sign-recognition/
│
├── data/
│   ├── raw/
│   │   └── GTSRB/
│   └── ood/
│       └── unknown/
│
├── models/
│   ├── traffic_sign_cnn.keras
│   └── ood_thresholds.npz
│
├── notebooks/
│
├── outputs/
│   ├── plots/
│   │   ├── confusion_matrix.png
│   │   └── misclassified_images.png
│   └── predictions/
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluation.py
│   ├── ood.py
│   └── evaluate_ood.py
│
├── app.py
├── class_names.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Traffic-sign-recognition
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Upload a traffic sign image and click **Predict Traffic Sign** to view the classification and unknown-sign detection results.

## Training the Model

```bash
python -m src.train
```

## Evaluating the Model

```bash
python -m src.evaluation
```

## OOD Calibration and Evaluation

```bash
python -m src.ood
python -m src.evaluate_ood
```

## Future Improvements

- Improve unknown-sign detection using larger external datasets.
- Introduce real-time webcam-based traffic sign recognition.
- Explore more advanced CNN architectures.
- Improve robustness under varying lighting and image conditions.
- Deploy the application as a public web service.

## Acknowledgements

Dataset: German Traffic Sign Recognition Benchmark (GTSRB).

This project was developed as part of an internship project in the Automotive domain.
