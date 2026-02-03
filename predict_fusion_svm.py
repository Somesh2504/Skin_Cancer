# predict_fusion_svm_gradio.py

import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image
import joblib
import gradio as gr
from handcrafted_features import extract_handcrafted_features_from_np
from preprocessing import preprocess_img          # your preprocessing
# from your_handcrafted_module import extract_handcrafted_features  # TODO: import your function here

# ---------------------------
# 1. Load trained components
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained ResNet feature extractor (same as used for deep features)
try:
    base_model = models.resnet50(weights='IMAGENET1K_V2')
except Exception:
    base_model = models.resnet50(pretrained=True)

# Remove final FC, keep feature layer as deep feature extractor
base_model.fc = torch.nn.Identity()
base_model = base_model.to(device)
base_model.eval()

# Load scaler, PCA and SVM trained on fused features
scaler = joblib.load("fusion_scaler.joblib")
pca    = joblib.load("fusion_pca.joblib")
svm    = joblib.load("fusion_linear_svm_pca_model.joblib")

# Label mapping used during training (must match LabelEncoder.classes_)
label_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

# Transform for ResNet input (preprocess_img returns np array [0,1])
to_tensor_norm = transforms.Compose([
    transforms.ToTensor(),  # HWC [0,1] -> CHW tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

# ---------------------------
# 2. Deep feature extractor
# ---------------------------
def get_deep_features(preprocessed_np: np.ndarray) -> np.ndarray:
    """
    preprocessed_np: numpy array HxWx3 in [0,1] from preprocess_img
    returns: 1D numpy array of deep features (e.g., 2048,)
    """
    img_t = to_tensor_norm(preprocessed_np).unsqueeze(0).to(device)  # [1,3,224,224]
    with torch.no_grad():
        feats = base_model(img_t)  # [1, 2048]
    return feats.cpu().numpy().reshape(-1)

# ---------------------------
# 3. Prediction function for Gradio
# ---------------------------
def predict_from_image(image: Image.Image) -> str:
    """
    Gradio passes a PIL Image.
    This function:
    - saves it to temp or converts to array
    - runs your preprocess + feature fusion + SVM
    - returns diagnosis label string
    """
    # Convert PIL to numpy and save to a temporary file-like path if needed.
    # Simplest: save to a temp file because preprocess_img expects a path.
    import tempfile, os

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        temp_path = tmp.name
        image.save(temp_path)

    # 1) Preprocess (same as training)
    pre_np = preprocess_img(temp_path)  # HxWx3 float32 [0,1]

    # Optional: cleanup temp file
    try:
        os.remove(temp_path)
    except Exception:
        pass

    # 2) Deep features
    deep_feat = get_deep_features(pre_np)  # (2048,)

    # 3) Handcrafted features (same as training)
    hand_feat = extract_handcrafted_features_from_np(pre_np)
  # e.g. (53,)

    # 4) Fuse
    fused = np.concatenate([deep_feat, hand_feat], axis=0).reshape(1, -1)

    # 5) Scale
    fused_scaled = scaler.transform(fused)

    # 6) PCA
    fused_pca = pca.transform(fused_scaled)

    # 7) SVM prediction
    pred_class_idx = svm.predict(fused_pca)[0]
    pred_label = label_names[int(pred_class_idx)]

    return f"Predicted diagnosis: {pred_label} (class index {int(pred_class_idx)})"

# ---------------------------
# 4. Gradio Interface
# ---------------------------
demo = gr.Interface(
    fn=predict_from_image,
    inputs=gr.Image(type="pil", label="Upload lesion image"),
    outputs=gr.Textbox(label="Prediction"),
    title="Skin Lesion Diagnosis (Fusion SVM)",
    description="Upload a dermoscopy image. The model uses deep + handcrafted features with SVM to predict the lesion type."
)

if __name__ == "__main__":
    demo.launch()
