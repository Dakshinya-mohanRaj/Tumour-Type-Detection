"""
Q19. Tumour Type Detection
Algorithm chosen: SVM (Support Vector Machine)

Why SVM and not Linear Regression?
- The output is a category: malignant (0) or benign (1). This is classification.
- Linear Regression predicts continuous numbers, so it is the wrong tool here.
- SVM works very well on the Breast Cancer dataset, especially after scaling.

Run:
    pip install scikit-learn
    python tumour_detection.py
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
data = load_breast_cancer()
X = data.data          # tumour measurements: radius, texture, area, etc.
y = data.target        # 0 = malignant, 1 = benign

print("Dataset shape:", X.shape)
print("Classes:", list(data.target_names))
print("Features:", list(data.feature_names))

# 2. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Build model: scaling + SVM
# Scaling is important because features like area are much larger than smoothness.
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)),
])

# 4. Train
model.fit(X_train, y_train)

# 5. Test
y_pred = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# 6. Predict for a new patient
# Here we use one test patient as a demo "new patient".
new_patient = X_test[0].reshape(1, -1)
prediction = model.predict(new_patient)[0]
probability = model.predict_proba(new_patient)[0]

print("New patient prediction:", data.target_names[prediction])
print("Malignant probability:", round(probability[0] * 100, 2), "%")
print("Benign probability:", round(probability[1] * 100, 2), "%")
