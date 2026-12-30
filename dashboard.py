"""
Tumour Type Detection - Dashboard with navigation (Streamlit)

Run locally:
    pip install streamlit scikit-learn matplotlib
    streamlit run dashboard.py

Pages (sidebar navigation):
    Home | Predict | Model Performance | Data Insights | About
"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="Tumour Type Detection", page_icon="🩺", layout="wide")


@st.cache_resource
def train_model():
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    # Better approach: tune SVM hyperparameters with GridSearchCV + cross-validation
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", probability=True)),
    ])
    grid = GridSearchCV(
        pipeline,
        {"svm__C": [0.1, 1, 10, 100], "svm__gamma": ["scale", "auto", 0.01, 0.001]},
        cv=5,
        scoring="accuracy",
    )
    grid.fit(X_train, y_train)
    model = grid.best_estimator_
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cv_scores = cross_val_score(model, X, y, cv=5)
    return {
        "data": data, "model": model, "X": X, "y": y,
        "X_test": X_test, "y_test": y_test, "y_pred": y_pred,
        "y_proba": y_proba, "best_params": grid.best_params_,
        "accuracy": accuracy_score(y_test, y_pred),
        "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


R = train_model()
data, model = R["data"], R["model"]

st.sidebar.title("🩺 Tumour Detection")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Predict", "Model Performance", "Data Insights", "About"],
)
st.sidebar.metric("Model Accuracy", f"{R['accuracy'] * 100:.2f}%")
st.sidebar.caption("SVM • Breast Cancer dataset • 569 samples")

if page == "Home":
    st.title("Tumour Type Detection using SVM")
    st.write(
        "Doctors have measurements of tumour cells such as radius, texture and "
        "area. Our model predicts whether a tumour is **malignant** or "
        "**benign** for a new patient."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{R['accuracy'] * 100:.2f}%")
    c2.metric("ROC-AUC", f"{R['roc_auc']:.3f}")
    c3.metric("Cross-val accuracy", f"{R['cv_mean'] * 100:.2f}% ± {R['cv_std'] * 100:.2f}%")
    st.info("Use the sidebar navigation: Predict → enter measurements, "
            "Model Performance → graphs and metrics, Data Insights → dataset charts.")

elif page == "Predict":
    st.title("Predict Tumour Type")
    st.write("Adjust the tumour cell measurements and click Predict.")
    defaults = R["X"].mean(axis=0)
    labels = ["Mean Radius", "Mean Texture", "Mean Perimeter", "Mean Area",
              "Mean Smoothness", "Mean Compactness", "Mean Concavity",
              "Mean Concave Points", "Mean Symmetry", "Mean Fractal Dimension"]
    ranges = [(5, 30), (5, 40), (40, 200), (100, 2500), (0.05, 0.17),
              (0.01, 0.35), (0.0, 0.45), (0.0, 0.20), (0.10, 0.31), (0.04, 0.10)]
    values = []
    cols = st.columns(2)
    for i, (label, (lo, hi)) in enumerate(zip(labels, ranges)):
        with cols[i % 2]:
            values.append(st.slider(label, float(lo), float(hi), float(defaults[i])))
    if st.button("Predict", type="primary"):
        patient = defaults.copy()
        patient[0:10] = values
        patient = patient.reshape(1, -1)
        pred = model.predict(patient)[0]
        proba = model.predict_proba(patient)[0]
        label = data.target_names[pred]
        if label == "malignant":
            st.error(f"Prediction: MALIGNANT ({proba[0] * 100:.1f}% probability)")
        else:
            st.success(f"Prediction: BENIGN ({proba[1] * 100:.1f}% probability)")
        st.progress(float(proba[0]), text=f"Malignant risk: {proba[0] * 100:.1f}%")
    st.caption("For demo/education only — not medical advice.")

elif page == "Model Performance":
    st.title("Model Performance")
    st.write(f"Best hyperparameters (GridSearchCV): `{R['best_params']}`")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(R["y_test"], R["y_pred"])
        fig, ax = plt.subplots()
        ax.imshow(cm, cmap="Purples")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16)
        ax.set_xticks([0, 1], ["Pred malignant", "Pred benign"])
        ax.set_yticks([0, 1], ["Actual malignant", "Actual benign"])
        st.pyplot(fig)
    with c2:
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(R["y_test"], R["y_proba"])
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, color="purple", label=f"AUC = {R['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend()
        st.pyplot(fig)
    st.subheader("Classification Report")
    st.text(classification_report(R["y_test"], R["y_pred"], target_names=data.target_names))

elif page == "Data Insights":
    st.title("Data Insights")
    st.write("How tumour measurements differ between malignant and benign cases.")
    feature = st.selectbox("Choose a feature", list(data.feature_names[:10]))
    idx = list(data.feature_names).index(feature)
    fig, ax = plt.subplots()
    ax.hist(R["X"][R["y"] == 0, idx], bins=25, alpha=0.7, label="Malignant", color="crimson")
    ax.hist(R["X"][R["y"] == 1, idx], bins=25, alpha=0.7, label="Benign", color="seagreen")
    ax.set_xlabel(feature)
    ax.set_ylabel("Number of patients")
    ax.legend()
    st.pyplot(fig)
    malignant = int((R["y"] == 0).sum())
    benign = int((R["y"] == 1).sum())
    st.write(f"Dataset: **569 patients** — {malignant} malignant, {benign} benign, 30 features.")

else:  # About
    st.title("About This Project")
    st.markdown(
        """
        **Problem:** Predict tumour type (malignant / benign) for a new patient
        from tumour cell measurements.

        **Why SVM?** This is binary classification. SVM finds the boundary with
        the widest margin between classes. Linear Regression predicts continuous
        numbers, so it does not suit this problem.

        **Our better approach:**
        - Feature scaling with `StandardScaler`
        - Hyperparameter tuning with `GridSearchCV` (C and gamma)
        - 5-fold cross-validation, not just one train/test split
        - ROC-AUC + confusion matrix, not accuracy alone
        - Interactive dashboard with navigation for doctors/users

        **Disclaimer:** Educational project only. Not for medical diagnosis.
        """
    )
