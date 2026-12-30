"""
Tumour Type Detection - Demo UI (Gradio, works in Google Colab)

In Colab, run in a new cell:
    !pip install -q gradio
Then paste this whole file into a cell and run it.
A public link will appear - open it for the demo.
"""

import numpy as np
import gradio as gr
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Train the same SVM model
data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)),
])
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test)) * 100

# Default values for the 20 features we don't ask in the UI
feature_means = X.mean(axis=0)


def predict(radius, texture, perimeter, area, smoothness,
            compactness, concavity, concave_points, symmetry, fractal):
    # Start from average values, replace the 10 "mean" features with user input
    patient = feature_means.copy()
    patient[0:10] = [radius, texture, perimeter, area, smoothness,
                     compactness, concavity, concave_points, symmetry, fractal]
    patient = patient.reshape(1, -1)
    pred = model.predict(patient)[0]
    proba = model.predict_proba(patient)[0]
    label = data.target_names[pred]
    return (
        f"Prediction: {label.upper()}\n"
        f"Malignant probability: {proba[0] * 100:.1f}%\n"
        f"Benign probability: {proba[1] * 100:.1f}%\n"
        f"(Model accuracy: {accuracy:.2f}%)"
    )


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Slider(5, 30, value=14.1, label="Mean Radius"),
        gr.Slider(5, 40, value=19.3, label="Mean Texture"),
        gr.Slider(40, 200, value=91.9, label="Mean Perimeter"),
        gr.Slider(100, 2500, value=654.9, label="Mean Area"),
        gr.Slider(0.05, 0.17, value=0.096, label="Mean Smoothness"),
        gr.Slider(0.01, 0.35, value=0.104, label="Mean Compactness"),
        gr.Slider(0.0, 0.45, value=0.089, label="Mean Concavity"),
        gr.Slider(0.0, 0.20, value=0.049, label="Mean Concave Points"),
        gr.Slider(0.10, 0.31, value=0.181, label="Mean Symmetry"),
        gr.Slider(0.04, 0.10, value=0.063, label="Mean Fractal Dimension"),
    ],
    outputs=gr.Textbox(label="Result", lines=4),
    title="Tumour Type Detection (SVM)",
    description="Enter tumour cell measurements to predict malignant or benign. "
                "For demo/education only, not medical advice.",
)

demo.launch(share=True)
