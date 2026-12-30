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

# ---------- Custom UI styling (React-like look) ----------
st.markdown(
    """
    <style>
    .stApp { background:linear-gradient(180deg,#fdf7fb,#f3e8f5 55%,#ede3f2); color:#12263a; }
    header[data-testid="stHeader"], div[data-testid="stToolbar"], footer,
    div[data-testid="stDecoration"], div[data-testid="stStatusWidget"],
    section[data-testid="stSidebar"], div[data-testid="collapsedControl"] { display:none !important; }
    .block-container { padding:0 !important; max-width:100% !important; }
    h1,h2,h3,p,label,span { color:#12263a; }
    .hero { background:linear-gradient(120deg,#2d0a35,#451a4d 45%,#7b1e5e 80%,#c2185b); padding:28px 64px 26px; color:white; }
    @keyframes revealText { from { opacity:0; transform:translateY(24px); } to { opacity:1; transform:translateY(0); } }
    @keyframes revealPredict { from { opacity:0; transform:translateY(24px); } to { opacity:1; transform:translateY(0); } }
    @keyframes revealPerf { from { opacity:0; transform:translateY(24px); } to { opacity:1; transform:translateY(0); } }
    @keyframes revealData { from { opacity:0; transform:translateY(24px); } to { opacity:1; transform:translateY(0); } }
    @keyframes revealAbout { from { opacity:0; transform:translateY(24px); } to { opacity:1; transform:translateY(0); } }
    .hero h1, .hero-title { animation:revealText .9s ease both; font-size:42px;font-weight:800;color:#ffffff;line-height:1.15; }
    .hero p { animation:revealText .8s ease .25s both; }
    .hero h1, .hero h1 span { margin:0; font-size:42px; line-height:1.15; color:#ffffff !important; max-width:900px; }
    .hero p { margin:16px 0 0; font-size:18px; line-height:1.55; color:#ffffff !important; max-width:900px; }
    .metrics { display:grid; grid-template-columns:repeat(4,1fr); background:rgba(255,255,255,0.55); backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px); border-bottom:1px solid #d9c7dd; }
    .metric { padding:34px 48px 42px; border-right:1px solid #d9c7dd; }
    .metric:last-child{border-right:none}
    .metric .value{font-size:50px;font-weight:800;color:#451a4d}
    .metric .label{font-size:18px;margin-top:18px;color:#12263a}
    .disclaimer{padding:52px 64px;font-size:18px;background:#f7f2f8}
    .card{background:rgba(255,255,255,0.45);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border:1px solid rgba(255,255,255,0.65);box-shadow:0 8px 32px rgba(69,26,77,0.15);border-radius:4px;padding:22px;text-align:center}
    .card .label{font-size:14px}.card .value{font-size:32px;font-weight:800;color:#451a4d}
    .stButton>button{border-radius:12px;border:1px solid rgba(69,26,77,0.35);background:rgba(255,255,255,0.55);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);box-shadow:0 4px 18px rgba(69,26,77,0.12);color:#451a4d;width:100%!important;height:52px;font-weight:700}
    .stButton>button:hover{background:#c2185b;color:white;border-color:#c2185b}
    div[data-testid="stButton"],div[data-testid="stButton"]>button{width:100%!important}
    .st-key-nav_home button,.st-key-nav_predict button,.st-key-nav_perf button,.st-key-nav_data button,.st-key-nav_about button{
      border:none!important;background:white!important;color:#12263a!important;font-size:19px!important;font-weight:700!important;
      height:64px!important;border-radius:0!important;box-shadow:none!important}
    .st-key-nav_home button[kind="primary"],.st-key-nav_predict button[kind="primary"],.st-key-nav_perf button[kind="primary"],
    .st-key-nav_data button[kind="primary"],.st-key-nav_about button[kind="primary"]{
      color:#c2185b!important;background:white!important;box-shadow:inset 0 -5px 0 #c2185b!important}
    div[data-testid="stHorizontalBlock"]{gap:0!important;background:white}
    .page-pad{padding:36px 64px}
    div[data-testid="stSlider"]{max-width:520px;margin:0 auto;padding:0 12px}
    div[data-testid="stAlert"]{max-width:760px;margin:16px auto;text-align:center} div[data-testid="stAlert"] *{color:#ffffff!important;font-weight:700}
    div[data-testid="stProgress"]{max-width:760px;margin:8px auto}
    h2,h3{text-align:center}
    div[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background:#9e9e9e !important; }
    div[data-testid="stSlider"] [role="slider"] { background:#c2185b !important; border-color:#c2185b !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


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

# Top navigation bar (no sidebar, no button boxes - active tab highlighted)
if "page" not in st.session_state:
    st.session_state.page = "Home"
st.markdown('<div style="background:white;padding:22px 64px 6px;font-size:30px;font-weight:800;color:#451a4d;animation:revealText .8s ease both">🩺 Tumour Detection for Breast Cancer</div>', unsafe_allow_html=True)
nav_items = [("Home","nav_home"),("Predict","nav_predict"),
             ("Model Performance","nav_perf"),("Data Insights","nav_data"),("About","nav_about")]
nav_cols = st.columns(5)
for col,(name,key) in zip(nav_cols,nav_items):
    label = {"Model Performance":"Model performance","Data Insights":"Data insights"}.get(name,name)
    if col.button(label, key=key, use_container_width=True,
                  type="primary" if st.session_state.page==name else "secondary"):
        st.session_state.page = name
        st.rerun()
page = st.session_state.page

# ---------- Pages ----------
if page == "Home":
    st.markdown(
        '<div class="hero"><div class="hero-title">Is the tumour malignant or benign?</div>'
        "<p>Enter cell measurements such as radius, texture and area. An SVM model "
        "trained on the Breast Cancer dataset predicts the tumour type.</p></div>"
        '<div class="metrics">'
        f'<div class="metric"><div class="value">{R["accuracy"]*100:.2f}%</div><div class="label">Test accuracy</div></div>'
        f'<div class="metric"><div class="value">{R["roc_auc"]:.3f}</div><div class="label">ROC-AUC</div></div>'
        f'<div class="metric"><div class="value">{R["cv_mean"]*100:.2f}%</div><div class="label">Cross-validation accuracy</div></div>'
        '<div class="metric"><div class="value">569</div><div class="label">Samples in dataset</div></div>'
        '</div><div class="disclaimer">This is a learning project, not a medical diagnosis. '
        'A doctor must confirm any result.</div>',
        unsafe_allow_html=True,
    )

elif page == "Predict":
    st.markdown('<div class="hero"><div class="hero-title" style="animation:revealPredict .9s ease both">🔍 Predict Tumour Type</div>'
                "<p>Adjust the measurements, or load a sample patient, then click Predict.</p></div>",
                unsafe_allow_html=True)
    defaults = R["X"].mean(axis=0)
    labels = ["Mean Radius", "Mean Texture", "Mean Perimeter", "Mean Area",
              "Mean Smoothness", "Mean Compactness", "Mean Concavity",
              "Mean Concave Points", "Mean Symmetry", "Mean Fractal Dimension"]
    ranges = [(5, 30), (5, 40), (40, 200), (100, 2500), (0.05, 0.17),
              (0.01, 0.35), (0.0, 0.45), (0.0, 0.20), (0.10, 0.31), (0.04, 0.10)]

    # Sample patient preset buttons
    st.write("")
    _, s1, s2, s3 = st.columns([1.5,2,2,2], gap="medium")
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
    _, c_left, c_right, _ = st.columns([1,3,3,1], gap="large")
    cols = [c_left, c_right]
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
    st.markdown('<h3 style="text-align:center">Live Result</h3>', unsafe_allow_html=True)
    if label == "malignant":
        st.error(f"Tumour Type: MALIGNANT ({proba[0] * 100:.1f}% probability)")
    else:
        st.success(f"Tumour Type: BENIGN ({proba[1] * 100:.1f}% probability)")
    st.progress(float(proba[0]), text=f"Malignant risk: {proba[0] * 100:.1f}%")
    st.progress(float(proba[1]), text=f"Benign probability: {proba[1] * 100:.1f}%")
    st.caption("For demo/education only — not medical advice.")

elif page == "Model Performance":
    st.markdown('<div class="hero"><div class="hero-title" style="animation:revealPerf .9s ease both">📊 Model Performance</div>'
                f"<p>Best hyperparameters (GridSearchCV): {R['best_params']}</p></div>",
                unsafe_allow_html=True)
    _, c1, c2, _ = st.columns([1,3,3,1], gap="large")
    with c1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(R["y_test"], R["y_pred"])
        fig, ax = plt.subplots(figsize=(3.1,2.3))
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
        fig, ax = plt.subplots(figsize=(3.1,2.3))
        ax.plot(fpr, tpr, color="#42a5f5", linewidth=2.5, label=f"AUC = {R['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend()
        st.pyplot(fig)
    st.subheader("Classification Report")
    st.text(classification_report(R["y_test"], R["y_pred"], target_names=data.target_names))

elif page == "Data Insights":
    st.markdown('<div class="hero"><div class="hero-title" style="animation:revealData .9s ease both">📈 Data Insights</div>'
                "<p>How tumour measurements differ between malignant and benign cases.</p></div>",
                unsafe_allow_html=True)
    _, sel_col, _ = st.columns([1,2,1])
    feature = sel_col.selectbox("Choose a feature", list(data.feature_names[:10]))
    idx = list(data.feature_names).index(feature)
    fig, ax = plt.subplots(figsize=(3.1,2.3))
    ax.hist(R["X"][R["y"] == 0, idx], bins=25, alpha=0.75, label="Malignant", color="#ef5350")
    ax.hist(R["X"][R["y"] == 1, idx], bins=25, alpha=0.75, label="Benign", color="#00bfa5")
    ax.set_xlabel(feature)
    ax.set_ylabel("Number of patients")
    ax.legend()
    _, chart_col, _ = st.columns([1,2,1])
    chart_col.pyplot(fig)
    malignant = int((R["y"] == 0).sum())
    benign = int((R["y"] == 1).sum())
    st.markdown(f'<p style="text-align:center">Dataset: <b>569 patients</b> — {malignant} malignant, {benign} benign, 30 features.</p>', unsafe_allow_html=True)

else:  # About
    st.markdown('<div class="hero"><div class="hero-title" style="animation:revealAbout .9s ease both">ℹ️ About This Project</div></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div style="max-width:900px;margin:28px auto;padding:0 32px;font-size:20px;line-height:1.7;color:#12263a">
        <h3 style="font-size:26px;color:#451a4d;text-align:left">Problem</h3>
        <p>Predict tumour type (malignant / benign) for a new patient from tumour cell measurements.</p>
        <h3 style="font-size:26px;color:#451a4d;text-align:left">Why SVM?</h3>
        <p>This is binary classification. SVM finds the boundary with the widest margin between
        classes. Linear Regression predicts continuous numbers, so it does not suit this problem.</p>
        <h3 style="font-size:26px;color:#451a4d;text-align:left">Our Better Approach</h3>
        <ul style="line-height:1.9">
        <li>Feature scaling with <b>StandardScaler</b></li>
        <li>Hyperparameter tuning with <b>GridSearchCV</b> (C and gamma)</li>
        <li>5-fold cross-validation, not just one train/test split</li>
        <li>ROC-AUC + confusion matrix, not accuracy alone</li>
        <li>Interactive dashboard with top navigation for doctors/users</li>
        </ul>
        <h3 style="font-size:26px;color:#451a4d;text-align:left">Disclaimer</h3>
        <p>Educational project only. Not for medical diagnosis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
