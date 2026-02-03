# fusion_classification.py

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# Optional: SMOTE for oversampling minority classes
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("imblearn not installed: SMOTE step will be skipped. To enable it, run: pip install imbalanced-learn")

# -------------------------------------------------------
# 1. Load Features and Labels
# -------------------------------------------------------

# Train set
deep_feats_train = np.load("train_deep_features.npy")           # (N_train, 2048)
hand_feats_train = np.load("train_handcrafted_features.npy")    # (N_train, ?)
labels_train     = np.load("train_labels.npy")                  # (N_train,)

# Validation set
deep_feats_val   = np.load("val_deep_features.npy")             # (N_val, 2048)
hand_feats_val   = np.load("val_handcrafted_features.npy")      # (N_val, ?)
labels_val       = np.load("val_labels.npy")                    # (N_val,)

# -------------------------------------------------------
# 2. Concatenate (Fuse) Features
# -------------------------------------------------------
fused_train = np.concatenate([deep_feats_train, hand_feats_train], axis=1)
fused_val   = np.concatenate([deep_feats_val, hand_feats_val], axis=1)

print("Train fused shape:", fused_train.shape)
print("Val fused shape:", fused_val.shape)

# -------------------------------------------------------
# 3. Normalize (Standardize) Features
# -------------------------------------------------------
scaler = StandardScaler()
fused_train_scaled = scaler.fit_transform(fused_train)
fused_val_scaled   = scaler.transform(fused_val)  # IMPORTANT: transform only

joblib.dump(scaler, "fusion_scaler.joblib")
print("Scaler saved as fusion_scaler.joblib")

# -------------------------------------------------------
# 3b. Optional SMOTE Oversampling on Train Only
# -------------------------------------------------------
if HAS_SMOTE:
    print("Applying SMOTE oversampling on training data...")
    smote = SMOTE(random_state=42)
    fused_train_scaled, labels_train = smote.fit_resample(fused_train_scaled, labels_train)
    print("After SMOTE - train shape:", fused_train_scaled.shape)
else:
    print("SMOTE not used. Training on original (imbalanced) data.")

# -------------------------------------------------------
# 4. Train Classifier with Class Weights
# -------------------------------------------------------
clf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",  # handle imbalance
    n_jobs=-1
)
clf.fit(fused_train_scaled, labels_train)
joblib.dump(clf, "fusion_rf_model_balanced.joblib")
print("RandomForest model saved as fusion_rf_model_balanced.joblib")

# -------------------------------------------------------
# 5. Validation / Evaluation
# -------------------------------------------------------
val_pred = clf.predict(fused_val_scaled)

val_acc = accuracy_score(labels_val, val_pred)
print(f"\nValidation Accuracy: {val_acc:.4f}\n")

print("Confusion Matrix:")
print(confusion_matrix(labels_val, val_pred))

print("\nClassification Report:")
print(classification_report(labels_val, val_pred, zero_division=0))

# -------------------------------------------------------
# 6. Save Fused Features and Labels for Reuse
# -------------------------------------------------------
np.save("train_fused_features_scaled.npy", fused_train_scaled)
np.save("train_labels_oversampled.npy", labels_train)
np.save("val_fused_features_scaled.npy", fused_val_scaled)
np.save("val_labels.npy", labels_val)

print("\n✅ Fused features (scaled) and labels saved.")
