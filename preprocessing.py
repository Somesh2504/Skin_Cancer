"""
----------------------------------------------------------
 Multi-Feature Fusion Skin Cancer Diagnosis – Preprocessing
----------------------------------------------------------

This script performs:
1. Basic imports
2. Metadata loading (HAM10000 CSV)
3. Image path generation
4. Stratified train/val split
5. Preprocessing (resizing, hair removal, CLAHE, normalization)
6. Label encoding
7. Saving train/val CSVs and label mapping

You can import this file inside your main project later.
"""

# -------------------------------------------------------
# STEP 1: Basic imports
# -------------------------------------------------------
import os
import json
from glob import glob

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# -------------------------------------------------------
# STEP 2: Load metadata CSV
# -------------------------------------------------------
"""
HAM10000_metadata.csv format:
lesion_id, image_id, dx, dx_type, age, sex, localization
"""

META_CSV = "HAM10000_metadata.csv"
IMG_DIR = "HAM10000_images"  # folder containing .jpg files

df = pd.read_csv(META_CSV)
print("Metadata sample:")
print(df.head())


# -------------------------------------------------------
# STEP 3: Add image path column & sanity checks
# -------------------------------------------------------
"""
Each image in the HAM10000 dataset is stored separately.
We construct a full path for each row using image_id.
"""

df["img_path"] = df["image_id"].apply(
    lambda x: os.path.normpath(os.path.join(IMG_DIR, f"{x}.jpg"))
)

print("\nAdded image paths. Example:", df["img_path"].iloc[0])

# Check for missing image files
missing = df[~df["img_path"].apply(os.path.exists)]
if not missing.empty:
    print("\n⚠️ Warning: Missing image files detected:")
    print(missing[["image_id", "img_path"]].head())
else:
    print("\nAll referenced image files are present.")


# -------------------------------------------------------
# STEP 4: Preprocessing function
# -------------------------------------------------------
"""
This function performs:
1. Read image
2. Convert BGR → RGB
3. Resize to standard input size (224x224)
4. Hair removal using Black-hat + Telea Inpainting
5. CLAHE on L-channel (LAB) for contrast enhancement
6. Final normalization to [0, 1]

Returns: processed image (float32, normalized 0–1)
"""


def preprocess_img(
    img_path,
    target_size=(224, 224),
    hair_kernel_size=17,
    hair_thresh=10,
    use_clahe=True,
):
    # --------------------- LOAD IMAGE ---------------------
    img_path = os.path.normpath(img_path)
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"❌ Image not found or unreadable: {img_path}")

    # BGR -> RGB and resize
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, target_size)

    # Work in uint8 for morphology and inpainting
    img_uint8 = img_rgb.copy()

    # --------------------- HAIR REMOVAL ---------------------
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)

    # Structuring element for detecting hair
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (hair_kernel_size, hair_kernel_size)
    )
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # Threshold hair pixels
    _, mask = cv2.threshold(blackhat, hair_thresh, 255, cv2.THRESH_BINARY)

    # Inpaint each channel to remove hair
    img_nohair = np.empty_like(img_uint8)
    for c in range(3):
        img_nohair[:, :, c] = cv2.inpaint(
            img_uint8[:, :, c],
            mask,
            1,
            cv2.INPAINT_TELEA,
        )

    # --------------------- CONTRAST ENHANCEMENT (CLAHE) ---------------------
    if use_clahe:
        # Convert to LAB color space
        lab = cv2.cvtColor(img_nohair, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        # Enhance only the L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)

        # Merge enhanced L back
        limg = cv2.merge((cl, a, b))
        img_proc = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    else:
        img_proc = img_nohair

    # --------------------- FINAL NORMALIZATION ---------------------
    img_proc = img_proc.astype(np.float32) / 255.0

    return img_proc


# -------------------------------------------------------
# STEP 5: LABEL ENCODING
# -------------------------------------------------------
"""
Convert diagnosis text labels (akiec, bcc, bkl, nv...) into numeric labels.
"""

lbl_enc = LabelEncoder()
df["label"] = lbl_enc.fit_transform(df["dx"])

print("\nEncoded classes:")
print(list(lbl_enc.classes_))

print("\nLabel-encoded dataframe sample:")
print(df[["dx", "label"]].head())

# Save label mapping for reproducibility
mapping = {cls: int(i) for i, cls in enumerate(lbl_enc.classes_)}
with open("label_mapping.json", "w") as f:
    json.dump(mapping, f)
print("\nSaved label_mapping.json:", mapping)


# -------------------------------------------------------
# STEP 6: Train/Validation Split (Stratified)
# -------------------------------------------------------
"""
We split dataset so that rare classes remain balanced.
Stratify ensures class proportion in train and validation remain same.
"""

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["dx"],
    random_state=42,
)

train_df = train_df.copy()
val_df = val_df.copy()

print("\nTrain size:", len(train_df))
print("Validation size:", len(val_df))

# Ensure labels exist in both splits (redundant but explicit)
train_df.loc[:, "label"] = lbl_enc.transform(train_df["dx"])
val_df.loc[:, "label"] = lbl_enc.transform(val_df["dx"])

print("\n✅ Label classes:", list(lbl_enc.classes_))

# -------------------------------------------------------
# STEP 7: Save splits as CSV for next steps
# -------------------------------------------------------
train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)
print("\nSaved train.csv and val.csv")

# -------------------- DONE --------------------
print("\nPreprocessing pipeline loaded successfully.")
