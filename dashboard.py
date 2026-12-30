"""
Tumour Type Detection - Dashboard with navigation (Streamlit)

Run locally:
    pip install streamlit scikit-learn matplotlib
    streamlit run dashboard.py

Pages (sidebar button navigation):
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

# ---------- Theme toggle + custom UI styling ----------
if "theme" not in st.session_state:
    st.session_state.theme = "Light"
st.session_state.theme = st.sidebar.radio("Theme", ["Light", "Dark Blue"],
    index=0 if st.session_state.theme == "Light" else 1)
light = st.session_state.theme == "Light"
bg = "linear-gradient(135deg,#ffffff,#e3f2fd 60%,#bbdefb)" if light else "linear-gradient(135deg,#0a192f,#102a43 60%,#0d47a1)"
text = "#0d2b45" if light else "#ffffff"
card_bg = "rgba(255,255,255,0.92)" if light else "rgba(255,255,255,0.07)"
st.markdown(f"""
    <style>
    .stApp {{ background: {bg}; color: {text}; }}
    section[data-testid="stSidebar"] {{ background: {'#e3f2fd' if light else '#0a2342'}; }}
    .hero {{
        background: linear-gradient(90deg,#0d47a1,#1976d2,#42a5f5);
        padding: 28px; border-radius: 18px; color: white; margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(13,71,161,0.35);
    }}
    .hero h1 {{ margin: 0; font-size: 34px; }}
    .hero p {{ margin: 8px 0 0; opacity: 0.94; }}
    .card {{
        background: {card_bg}; border: 1px solid rgba(25,118,210,0.35);
        border-radius: 16px; padding: 18px; text-align: center; color: {text};
        box-shadow: 0 4px 16px rgba(13,71,161,0.12);
    }}
    .card .label {{ font-size: 13px; opacity: 0.75; }}
    .card .value {{ font-size: 30px; font-weight: 800; color: #1565c0; }}
    div[data-testid="stButton"], div[data-testid="stButton"] > button {{
        width: 100% !important; min-width: 100% !important; max-width: 100% !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stButton"] > button {{
        width: 100% !important; justify-content: flex-start !important; text-align: left !important;
    }}
    .stButton > button {{
        border-radius: 12px; border: 1px solid rgba(25,118,210,0.5);
        background: {'#ffffff' if light else 'rgba(255,255,255,0.07)'};
        color: {text}; width: 100%; height: 52px; min-height: 52px;
        padding: 10px; font-weight: 600; font-size: 15px; transition: all .2s;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }}
    .stButton > button:hover {{ background: linear-gradient(90deg,#0d47a1,#1976d2); color: white; }}
    .meter {{ background: rgba(25,118,210,0.18); border-radius: 999px; height: 26px; overflow: hidden; }}
    .meter-fill {{ height: 100%; border-radius: 999px;
        background: linear-gradient(90deg,#42a5f5,#0d47a1); color: white;
        text-align: center; font-weight: 800; line-height: 26px; }}
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def train_model():
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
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

# ---------- Sidebar button navigation ----------
if "page" not in st.session_state:
    st.session_state.page = "Home"

st.sidebar.markdown("## 🩺 Tumour Detection")
for name, icon in [("Home", "🏠"), ("Predict", "🔍"), ("Model Performance", "📊"),
                   ("Data Insights", "📈"), ("About", "ℹ️")]:
    if st.sidebar.button(f"{icon}  {name}", key=f"nav_{name}"):
        st.session_state.page = name
page = st.session_state.page
st.sidebar.markdown("---")
st.sidebar.metric("Model Accuracy", f"{R['accuracy'] * 100:.2f}%")
st.sidebar.caption("SVM • Breast Cancer dataset • 569 samples")

# ---------- Pages ----------
if page == "Home":
    st.markdown(
        '<div class="hero"><h1>Tumour Type Detection using SVM</h1>'
        "<p>🏥 🩺 🎗️ 🔬 &nbsp; Doctors have tumour cell measurements such as radius, texture and area. "
        "Our model predicts whether a tumour is <b>malignant</b> or <b>benign</b> "
        "for a new patient.</p></div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    for col, label, value in [
        (c1, "Accuracy", f"{R['accuracy'] * 100:.2f}%"),
        (c2, "ROC-AUC", f"{R['roc_auc']:.3f}"),
        (c3, "Cross-val accuracy", f"{R['cv_mean'] * 100:.2f}%"),
    ]:
        col.markdown(f'<div class="card"><div class="label">{label}</div>'
                     f'<div class="value">{value}</div></div>', unsafe_allow_html=True)
    acc = R['accuracy'] * 100
    st.markdown(f'<div class="card"><div class="label">Model Accuracy Meter</div>'
                f'<div class="meter"><div class="meter-fill" style="width:{acc:.2f}%">{acc:.2f}%</div></div></div>',
                unsafe_allow_html=True)
    st.write("")
    b1, b2, b3 = st.columns(3)
    if b1.button("🔍  Predict a Patient"):
        st.session_state.page = "Predict"; st.rerun()
    if b2.button("📊  View Performance"):
        st.session_state.page = "Model Performance"; st.rerun()
    if b3.button("📈  Explore Data"):
        st.session_state.page = "Data Insights"; st.rerun()

elif page == "Predict":
    st.markdown('<div class="hero"><h1>🔍 Predict Tumour Type</h1>'
                "<p>Adjust the measurements, or load a sample patient, then click Predict.</p></div>",
                unsafe_allow_html=True)
    defaults = R["X"].mean(axis=0)
    labels = ["Mean Radius", "Mean Texture", "Mean Perimeter", "Mean Area",
              "Mean Smoothness", "Mean Compactness", "Mean Concavity",
              "Mean Concave Points", "Mean Symmetry", "Mean Fractal Dimension"]
    ranges = [(5, 30), (5, 40), (40, 200), (100, 2500), (0.05, 0.17),
              (0.01, 0.35), (0.0, 0.45), (0.0, 0.20), (0.10, 0.31), (0.04, 0.10)]

    # Sample patient preset buttons
    s1, s2, s3 = st.columns(3)
    malignant_sample = R["X"][R["y"] == 0][0][:10]
    benign_sample = R["X"][R["y"] == 1][0][:10]
    if s1.button("Load Malignant Sample"):
        for i, v in enumerate(malignant_sample):
            st.session_state[f"slider_{i}"] = float(np.clip(v, ranges[i][0], ranges[i][1]))
    if s2.button("Load Benign Sample"):
        for i, v in enumerate(benign_sample):
            st.session_state[f"slider_{i}"] = float(np.clip(v, ranges[i][0], ranges[i][1]))
    if s3.button("Reset to Average"):
        for i in range(10):
            st.session_state[f"slider_{i}"] = float(defaults[i])

    values = []
    cols = st.columns(2)
    for i, (label, (lo, hi)) in enumerate(zip(labels, ranges)):
        with cols[i % 2]:
            values.append(st.slider(label, float(lo), float(hi),
                                    float(st.session_state.get(f"slider_{i}", defaults[i])),
                                    key=f"slider_{i}"))
    # Live dynamic prediction: updates automatically when sliders change
    patient = defaults.copy()
    patient[0:10] = values
    patient = patient.reshape(1, -1)
    pred = model.predict(patient)[0]
    proba = model.predict_proba(patient)[0]
    label = data.target_names[pred]
    st.subheader("Live Result (updates as you move the sliders)")
    if label == "malignant":
        st.error(f"Tumour Type: MALIGNANT ({proba[0] * 100:.1f}% probability)")
    else:
        st.success(f"Tumour Type: BENIGN ({proba[1] * 100:.1f}% probability)")
    st.progress(float(proba[0]), text=f"Malignant risk: {proba[0] * 100:.1f}%")
    st.progress(float(proba[1]), text=f"Benign probability: {proba[1] * 100:.1f}%")
    st.caption("For demo/education only — not medical advice.")

elif page == "Model Performance":
    st.markdown('<div class="hero"><h1>📊 Model Performance</h1>'
                f"<p>Best hyperparameters (GridSearchCV): {R['best_params']}</p></div>",
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(R["y_test"], R["y_pred"])
        fig, ax = plt.subplots()
        ax.imshow(cm, cmap="Blues")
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
        ax.plot(fpr, tpr, color="#1565c0", linewidth=2.5, label=f"AUC = {R['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend()
        st.pyplot(fig)
    st.subheader("Classification Report")
    st.text(classification_report(R["y_test"], R["y_pred"], target_names=data.target_names))

elif page == "Data Insights":
    st.markdown('<div class="hero"><h1>📈 Data Insights</h1>'
                "<p>How tumour measurements differ between malignant and benign cases.</p></div>",
                unsafe_allow_html=True)
    feature = st.selectbox("Choose a feature", list(data.feature_names[:10]))
    idx = list(data.feature_names).index(feature)
    fig, ax = plt.subplots()
    ax.hist(R["X"][R["y"] == 0, idx], bins=25, alpha=0.75, label="Malignant", color="#c62828")
    ax.hist(R["X"][R["y"] == 1, idx], bins=25, alpha=0.75, label="Benign", color="#2e7d32")
    ax.set_xlabel(feature)
    ax.set_ylabel("Number of patients")
    ax.legend()
    st.pyplot(fig)
    malignant = int((R["y"] == 0).sum())
    benign = int((R["y"] == 1).sum())
    st.write(f"Dataset: **569 patients** — {malignant} malignant, {benign} benign, 30 features.")

else:  # About
    st.markdown('<div class="hero"><h1>ℹ️ About This Project</h1></div>', unsafe_allow_html=True)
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
        - Interactive dashboard with button navigation for doctors/users

        **Disclaimer:** Educational project only. Not for medical diagnosis.
        """
    )
