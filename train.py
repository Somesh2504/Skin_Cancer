# train.py

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from tqdm import tqdm

from dataloader import train_loader, val_loader
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report


# -------------------------------------------------------
# 1. Set Device
# -------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -------------------------------------------------------
# 2. Compute class weights (for imbalance)
# -------------------------------------------------------
# Load labels from train.csv for class weight computation
train_df = pd.read_csv("train.csv")
y_train = train_df["label"].values

classes = np.unique(y_train)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
print("Class weights:", class_weights_tensor.cpu().numpy())


# -------------------------------------------------------
# 3. Load Pretrained ResNet50 & Modify Classifier
# -------------------------------------------------------
try:
    model = models.resnet50(weights="IMAGENET1K_V2")  # torchvision >= 0.13
except Exception:
    model = models.resnet50(pretrained=True)          # fallback

num_classes = 7
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, num_classes)
model = model.to(device)


# -------------------------------------------------------
# 4. Fine-tuning strategy: freeze then unfreeze
# -------------------------------------------------------
# Phase 1: freeze early layers, train only the final fc (and optionally last block)
for name, param in model.named_parameters():
    param.requires_grad = False

for name, param in model.layer4.named_parameters():
    param.requires_grad = True  # unfreeze last ResNet block

for name, param in model.fc.named_parameters():
    param.requires_grad = True

# Create optimizer over trainable params only
params_to_update = [p for p in model.parameters() if p.requires_grad]


# -------------------------------------------------------
# 5. Define Loss, Optimizer, and Scheduler
# -------------------------------------------------------
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

optimizer = optim.Adam(
    params_to_update,
    lr=1e-4,
    weight_decay=1e-4
)

# Cosine schedule over total steps (epochs * steps_per_epoch)
num_epochs = 10  # increase from 3; adjust based on GPU/time
steps_per_epoch = len(train_loader)
total_steps = num_epochs * steps_per_epoch

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=total_steps
)


# -------------------------------------------------------
# 6. Training & Validation Loops
# -------------------------------------------------------
best_val_acc = 0.0

for epoch in range(num_epochs):
    # -------------------- TRAIN --------------------
    model.train()
    running_loss, total, correct = 0.0, 0, 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({
            "loss": f"{running_loss/total:.4f}",
            "acc": f"{correct/total:.4f}"
        })

    train_loss = running_loss / total
    train_acc = correct / total
    print(f"\nEpoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")

    # -------------------- VALIDATE --------------------
    model.eval()
    val_correct, val_total = 0, 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

    val_acc = val_correct / val_total
    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    # Classification report (macro/micro F1, per-class recall)
    report = classification_report(
        all_labels,
        all_preds,
        digits=4,
        output_dict=True
    )
    macro_f1 = report["macro avg"]["f1-score"]
    weighted_f1 = report["weighted avg"]["f1-score"]

    print(f"Validation Accuracy: {val_acc:.4f} | "
          f"Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")

    # -------------------- Save Best Model --------------------
    if val_acc > best_val_acc:
        torch.save(model.state_dict(), "best_resnet50_ham10000.pth")
        best_val_acc = val_acc
        print(f"\t✔️ Best model updated! Acc: {val_acc:.4f}")

# -------------------------------------------------------
# Final Save (last epoch)
# -------------------------------------------------------
torch.save(model.state_dict(), "resnet50_ham10000_final.pth")
print("✅ Training complete. Final model saved as resnet50_ham10000_final.pth")
