# Tumour Type Detection using SVM

A machine learning project that predicts whether a breast tumour is **malignant** (cancerous) or **benign** (non-cancerous) from measurements of its cells.

> **Disclaimer:** This is an educational project. It must not be used for medical diagnosis.

## Table of Contents

- [Problem Statement](#problem-statement)
- [Technology Stack](#technology-stack)
- [Dataset](#dataset)
- [Why SVM](#why-svm)
- [Workflow](#workflow)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Results](#results)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)

## Problem Statement

Doctors have measurements of tumour cells, such as radius, texture and area, and know whether each tumour was malignant or benign. The goal is to build a model that predicts the tumour type for a new patient.

**Problem type:** Supervised learning, binary classification

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3 | Programming language |
| scikit-learn | Dataset, data splitting, feature scaling, SVM model and evaluation |
| NumPy | Numerical arrays (installed with scikit-learn) |

## Dataset

The Breast Cancer Wisconsin (Diagnostic) dataset, loaded with `sklearn.datasets.load_breast_cancer`.

| Property | Value |
|---|---|
| Samples | 569 |
| Features | 30 numeric measurements |
| Classes | `0` = malignant, `1` = benign |

## Why SVM

The assignment offers two algorithms: SVM and Linear Regression.

- **SVM** is a classifier. It finds the boundary with the widest margin between the two classes.
- **Linear Regression** predicts continuous numbers, so it is not suited to predicting a category.

## Workflow

1. Load the dataset
2. Split it into 80% training and 20% testing (stratified, `random_state=42`)
3. Standardise the features with `StandardScaler`
4. Train an SVM (`kernel="rbf"`, `C=1.0`, `gamma="scale"`)
5. Evaluate with accuracy, confusion matrix and classification report
6. Predict the tumour type for a sample patient

Scaling and the SVM are combined in one pipeline, so the scaler learns only from the training data.

## Project Structure

```
.
├── README.md             # Project documentation
└── tumour_detection.py   # Training, evaluation and prediction
```

## Getting Started

### Prerequisites

- Python 3
- pip

### Installation

```bash
pip install scikit-learn
```

### Usage

```bash
python tumour_detection.py
```

The script prints the evaluation metrics and a prediction for one test sample, used to demonstrate a new patient.

## Results

Measured on 114 test samples:

| Metric | Malignant | Benign |
|---|---|---|
| Precision | 0.98 | 0.99 |
| Recall | 0.98 | 0.99 |
| F1-score | 0.98 | 0.99 |

**Overall accuracy:** 98.25%

| | Predicted malignant | Predicted benign |
|---|---|---|
| **Actual malignant** | 41 | 1 |
| **Actual benign** | 1 | 71 |

## Limitations

- Results come from a single train/test split.
- The dataset is small and has not been validated on other patient groups.
- Hyperparameters have not been tuned.

## Future Enhancements

- Cross-validation and hyperparameter tuning with `GridSearchCV`
- Saving the trained model with `joblib`
- A web interface for entering measurements
