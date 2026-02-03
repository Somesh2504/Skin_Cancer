# extract_deep_features.py

import torch
import numpy as np
from torchvision import models
from tqdm import tqdm

from dataloader import train_loader, val_loader  # assumes same environment as training


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------------------------------------------------------
# 1. Rebuild ResNet50 and load best weights
# -------------------------------------------------------
num_classes = 7
try:
    base_model = models.resnet50(weights="IMAGENET1K_V2")
except Exception:
    base_model = models.resnet50(pretrained=True)

in_features = base_model.fc.in_features
base_model.fc = torch.nn.Linear(in_features, num_classes)

state_dict = torch.load("best_resnet50_ham10000.pth", map_location=device)
base_model.load_state_dict(state_dict)
base_model = base_model.to(device)
base_model.eval()


# -------------------------------------------------------
# 2. Feature extractor (remove final FC)
# -------------------------------------------------------
class ResNet50FeatureExtractor(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        # All layers except the final fully connected layer
        self.features = torch.nn.Sequential(*list(model.children())[:-1])

    def forward(self, x):
        x = self.features(x)          # [B, 2048, 1, 1]
        x = torch.flatten(x, 1)       # [B, 2048]
        return x

feature_extractor = ResNet50FeatureExtractor(base_model).to(device)
feature_extractor.eval()


# -------------------------------------------------------
# 3. Deep Feature Extraction Function
# -------------------------------------------------------
def extract_and_save_features(data_loader, split="train"):
    all_features = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc=f"Extracting {split} features"):
            images = images.to(device)
            features = feature_extractor(images)           # [B, 2048]
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    features_np = np.concatenate(all_features, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)

    # Save both .npy and .npz for flexibility
    np.save(f"{split}_deep_features.npy", features_np)
    np.save(f"{split}_labels.npy", labels_np)
    np.savez_compressed(
        f"{split}_deep_features_resnet50.npz",
        features=features_np,
        labels=labels_np,
    )

    print(f"✅ Saved: {split}_deep_features.npy {features_np.shape}, "
          f"{split}_labels.npy {labels_np.shape}")
    print(f"✅ Also saved: {split}_deep_features_resnet50.npz")

    return features_np, labels_np


if __name__ == "__main__":
    train_feats, train_labels = extract_and_save_features(train_loader, split="train")
    val_feats, val_labels     = extract_and_save_features(val_loader,   split="val")
