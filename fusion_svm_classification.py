# fusion_svm_classification_pca.py

import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# 1. Load fused, scaled features
X_train = np.load("train_fused_features_scaled.npy")        # (N_train, 2103)
y_train = np.load("train_labels_oversampled.npy")           # (N_train,)
X_val   = np.load("val_fused_features_scaled.npy")          # (N_val, 2103)
y_val   = np.load("val_labels.npy")                         # (N_val,)

print("Train:", X_train.shape, "Val:", X_val.shape)

# 2. PCA dimensionality reduction
# Example: keep 95% variance or fix n_components like 256
pca = PCA(n_components=0.95, random_state=42)  # or n_components=256
X_train_pca = pca.fit_transform(X_train)
X_val_pca   = pca.transform(X_val)

print("After PCA - Train:", X_train_pca.shape, "Val:", X_val_pca.shape)

joblib.dump(pca, "fusion_pca.joblib")

# 3. Class weights
classes = np.unique(y_train)
class_weights = compute_class_weight("balanced", classes=classes, y=y_train)
cw_dict = {int(c): float(w) for c, w in zip(classes, class_weights)}
print("Class weights:", cw_dict)

# 4. Linear SVM with dual=False
svm = LinearSVC(
    class_weight=cw_dict,
    random_state=42,
    max_iter=5000,
    dual=False  # good when n_samples > n_features
)

print("\nTraining LinearSVC (with PCA features)...")
svm.fit(X_train_pca, y_train)

joblib.dump(svm, "fusion_linear_svm_pca_model.joblib")
print("✅ Saved fusion_linear_svm_pca_model.joblib")

# 5. Evaluation
y_pred = svm.predict(X_val_pca)
print("\nValidation Accuracy:", accuracy_score(y_val, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_val, y_pred))
print("\nClassification Report:\n", classification_report(y_val, y_pred, zero_division=0))
