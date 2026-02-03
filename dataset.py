# dataset.py

import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image


class HAM10000Dataset(Dataset):
    def __init__(self, df, transform=None, preprocess_fn=None):
        """
        Args:
            df (pd.DataFrame): Must contain columns ['img_path', 'label']
            transform (callable, optional): Torchvision transforms
            preprocess_fn (callable, optional): custom preprocessing like
                                                hair removal / CLAHE / normalization
        """
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.preprocess_fn = preprocess_fn

    def __len__(self):
        """Total samples"""
        return len(self.df)

    def __getitem__(self, idx):
        """Returns one (image_tensor, label_tensor) pair"""

        row = self.df.iloc[idx]
        img_path = row["img_path"]
        label = torch.tensor(row["label"], dtype=torch.long)

        # 1. Load and preprocess
        if self.preprocess_fn is not None:
            try:
                img = self.preprocess_fn(img_path)  # expected uint8 HxWx3
            except Exception as e:
                print(f"❌ Error loading {img_path}: {e}")
                raise
        else:
            import cv2
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                raise FileNotFoundError(f"❌ Image not found or unreadable: {img_path}")
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # 2. Apply augmentation / transforms
        if self.transform is not None:
            # torchvision transforms expect a PIL image
            img_pil = Image.fromarray(img)
            img = self.transform(img_pil)  # Tensor CxHxW, float [0,1]
        else:
            # Manual tensor conversion
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        return img, label