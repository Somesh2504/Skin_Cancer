# dataloader.py

import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import HAM10000Dataset
from preprocessing import preprocess_img


# -------------------------------------------------------
# Load DataFrames from saved CSVs
# -------------------------------------------------------
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")


# -------------------------------------------------------
# Define Torchvision Transforms
# -------------------------------------------------------
# Stronger augmentations for training
train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor(),  # scales uint8 [0,255] → float [0,1]
])

# Validation: only basic resize + tensor
val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# -------------------------------------------------------
# Create Dataset Instances
# -------------------------------------------------------
train_dataset = HAM10000Dataset(
    df=train_df,
    transform=train_transforms,
    preprocess_fn=preprocess_img,
)

val_dataset = HAM10000Dataset(
    df=val_df,
    transform=val_transforms,
    preprocess_fn=preprocess_img,
)


# -------------------------------------------------------
# Create DataLoaders
# -------------------------------------------------------
# Tune batch_size based on GPU memory (16/32 typical on Colab)
BATCH_SIZE = 32

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,      # >0 for background loading
    pin_memory=True,    # faster host→GPU transfer
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
)


# -------------------------------------------------------
# Quick Test (Optional)
# -------------------------------------------------------
if __name__ == "__main__":
    for images, labels in train_loader:
        print("✅ Batch image tensor shape:", images.shape)   # [B, 3, 224, 224]
        print("✅ Batch label tensor shape:", labels.shape)   # [B]
        break
