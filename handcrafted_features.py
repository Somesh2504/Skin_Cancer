# handcrafted_features.py

import numpy as np
import pandas as pd
import cv2
from skimage import measure
from skimage.feature import graycomatrix, graycoprops
from tqdm import tqdm


# -------------------------------------------------------
# Shape features
# -------------------------------------------------------
def compute_shape_features(mask):
    """
    Returns 12 shape features from binary mask.
    If no region is found, returns zeros.
    """
    mask_uint8 = mask.astype(np.uint8)
    regions = measure.regionprops(mask_uint8)
    if len(regions) == 0:
        return [0.0] * 12

    # Use largest connected component
    regions.sort(key=lambda r: r.area, reverse=True)
    props = regions[0]

    area = float(props.area)
    perimeter = float(props.perimeter)
    convex_area = float(props.convex_area)
    solidity = float(props.solidity)
    extent = float(props.extent)
    eccentricity = float(props.eccentricity)
    major_axis_length = float(props.major_axis_length)
    minor_axis_length = float(props.minor_axis_length)
    equivalent_diameter = float(props.equivalent_diameter)

    if major_axis_length <= 0:
        aspect_ratio = 0.0
    else:
        aspect_ratio = minor_axis_length / (major_axis_length + 1e-6)

    if area <= 0 or perimeter <= 0:
        circularity = 0.0
        compactness = 0.0
    else:
        circularity = perimeter**2 / (4.0 * np.pi * area + 1e-6)
        compactness = perimeter**2 / (area + 1e-6)

    features = [
        area,                     # 1
        perimeter,                # 2
        convex_area,              # 3
        solidity,                 # 4
        extent,                   # 5
        eccentricity,             # 6
        major_axis_length,        # 7
        minor_axis_length,        # 8
        aspect_ratio,             # 9
        circularity,              # 10
        compactness,              # 11
        equivalent_diameter,      # 12
    ]
    return features


# -------------------------------------------------------
# Color features
# -------------------------------------------------------
def _safe_skew(arr):
    s = pd.Series(arr).skew()
    return 0.0 if np.isnan(s) else float(s)


def compute_color_features(img, mask):
    """
    Returns 20+ color features from masked RGB + HSV pixels.
    img: RGB uint8 HxWx3
    mask: binary mask (0/1 or 0/255)
    """
    mask_bool = mask > 0
    if mask_bool.sum() == 0:
        return [0.0] * 20

    img_rgb = img[mask_bool]  # Nx3
    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[mask_bool]

    stats = []

    # RGB statistics: mean, std, skew for each channel
    for c in range(3):
        ch = img_rgb[:, c]
        stats.extend([
            float(ch.mean()),
            float(ch.std()),
            _safe_skew(ch),
        ])

    # HSV statistics
    for c in range(3):
        ch = img_hsv[:, c]
        stats.extend([
            float(ch.mean()),
            float(ch.std()),
            _safe_skew(ch),
        ])

    # Color indices
    num_colors = float(len(np.unique(img_rgb, axis=0)))
    var_colors = float(np.var(img_rgb))

    stats.extend([
        num_colors,   # dominant colors count
        var_colors,   # color variegation index
    ])

    return stats  # length = 3*3 + 3*3 + 2 = 20


# -------------------------------------------------------
# Texture features (GLCM)
# -------------------------------------------------------
def compute_texture_features(img_gray, mask):
    """
    Returns 5 texture features from GLCM:
    contrast, homogeneity, energy, correlation, dissimilarity.
    img_gray: uint8 HxW
    mask: binary HxW
    """
    mask_bool = mask > 0
    gray = img_gray[mask_bool].flatten()
    if len(gray) < 16:
        return [0.0] * 5

    # Quantize gray values to 8 levels
    gmax = gray.max()
    if gmax <= 0:
        return [0.0] * 5
    gray_q = np.round(gray / (gmax + 1e-3) * 7).astype(np.uint8)

    # Use 1D "image" for GLCM
    glcm = graycomatrix(gray_q.reshape(-1, 1), [1], [0], levels=8, symmetric=True, normed=True)

    feats = [
        float(graycoprops(glcm, "contrast")[0, 0]),
        float(graycoprops(glcm, "homogeneity")[0, 0]),
        float(graycoprops(glcm, "energy")[0, 0]),
        float(graycoprops(glcm, "correlation")[0, 0]),
        float(graycoprops(glcm, "dissimilarity")[0, 0]),
    ]
    return feats


# -------------------------------------------------------
# Border features (irregularity, convex hull, bbox shape)
# -------------------------------------------------------
def compute_border_features(mask):
    """
    Returns 12 border features based on contour, hull, and bounding box.
    If no contour is found, returns zeros.
    """
    mask_uint8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return [0.0] * 12

    cnt = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(cnt, True))
    area = float(cv2.contourArea(cnt))
    if area <= 0 or perimeter <= 0:
        return [0.0] * 12

    # Polygon approximation
    epsilon = 0.02 * perimeter
    approx = cv2.approxPolyDP(cnt, epsilon, True)
    num_vertices = float(len(approx))

    # Bounding box
    x, y, w, h = cv2.boundingRect(cnt)
    w = float(w)
    h = float(h)

    # Convex hull
    hull = cv2.convexHull(cnt)
    hull_perimeter = float(cv2.arcLength(hull, True))
    hull_area = float(cv2.contourArea(hull)) + 1e-6

    # Derived features
    normalized_perimeter = perimeter / (2.0 * np.sqrt(np.pi * area) + 1e-6)
    perimeter_to_hull = perimeter / (hull_perimeter + 1e-6)
    area_to_hull = area / hull_area
    bbox_aspect = w / (h + 1e-6)
    circularity = perimeter**2 / (4.0 * np.pi * area + 1e-6)

    features = [
        perimeter,           # 1
        area,                # 2
        hull_perimeter,      # 3
        hull_area,           # 4
        num_vertices,        # 5
        normalized_perimeter,# 6
        perimeter_to_hull,   # 7
        area_to_hull,        # 8
        w,                   # 9
        h,                   # 10
        bbox_aspect,         # 11
        circularity,         # 12 (border-level)
    ]
    return features


# -------------------------------------------------------
# Asymmetry features
# -------------------------------------------------------
def compute_asymmetry_features(mask):
    """
    Returns 6 asymmetry features based on overlap of mask with its
    horizontal and vertical flips and distance of centroid from center.
    """
    mask_bool = mask > 0
    area = mask_bool.sum()
    if area == 0:
        return [0.0] * 6

    h, w = mask.shape

    # Horizontal flip
    mask_h_flip = np.fliplr(mask_bool)
    overlap_h = np.logical_and(mask_bool, mask_h_flip).sum()
    union_h = np.logical_or(mask_bool, mask_h_flip).sum()
    asym_h = 1.0 - overlap_h / (union_h + 1e-6)

    # Vertical flip
    mask_v_flip = np.flipud(mask_bool)
    overlap_v = np.logical_and(mask_bool, mask_v_flip).sum()
    union_v = np.logical_or(mask_bool, mask_v_flip).sum()
    asym_v = 1.0 - overlap_v / (union_v + 1e-6)

    # Centroid distance from image center
    coords = np.column_stack(np.nonzero(mask_bool))
    cy, cx = coords.mean(axis=0)
    center_y, center_x = h / 2.0, w / 2.0
    dist_center = float(np.sqrt((cy - center_y) ** 2 + (cx - center_x) ** 2))

    features = [
        asym_h,                         # 1
        asym_v,                         # 2
        dist_center,                    # 3
        overlap_h / (union_h + 1e-6),   # 4 symmetry score H
        overlap_v / (union_v + 1e-6),   # 5 symmetry score V
        union_h / (union_v + 1e-6),     # 6 ratio of unions
    ]
    return features


# -------------------------------------------------------
# Main feature extraction for DataFrame
# -------------------------------------------------------
def extract_handcrafted_for_df(df, split_name="train"):
    """
    df: DataFrame with columns ['img_path', 'label'].
    Saves:
        {split_name}_handcrafted_features.npy
        {split_name}_labels.npy
    """
    features_all = []
    labels_all = []
    paths_all = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {split_name} handcrafted"):
        img_path = row["img_path"]

        # Load RGB image
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"Warning: cannot read image {img_path}, skipping.")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

        # Otsu threshold as rough lesion mask + morphological closing
        _, mask = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = (mask > 0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        shape_f    = compute_shape_features(mask)
        color_f    = compute_color_features(img_rgb, mask)
        texture_f  = compute_texture_features(img_gray, mask)
        border_f   = compute_border_features(mask)
        asym_f     = compute_asymmetry_features(mask)

        feat_vec = shape_f + border_f + asym_f + color_f + texture_f
        features_all.append(feat_vec)
        labels_all.append(row["label"])
        paths_all.append(img_path)

    features_np = np.array(features_all, dtype=np.float32)
    labels_np = np.array(labels_all, dtype=np.int64)

    np.save(f"{split_name}_handcrafted_features.npy", features_np)
    np.save(f"{split_name}_labels.npy", labels_np)
    print(f"✅ Saved: {split_name}_handcrafted_features.npy {features_np.shape}, "
          f"{split_name}_labels.npy {labels_np.shape}")

    return features_np, labels_np


# -------------------------------------------------------
# Per-image handcrafted features from numpy image
# -------------------------------------------------------
def extract_handcrafted_features_from_np(img_rgb_np):
    """
    img_rgb_np: HxWx3 RGB numpy array (float32 [0,1] or uint8).
    Returns: 1D numpy array of handcrafted features.
    """

    if img_rgb_np.dtype != np.uint8:
        img_u8 = (np.clip(img_rgb_np, 0.0, 1.0) * 255).astype(np.uint8)
    else:
        img_u8 = img_rgb_np

    img_gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)

    # Otsu mask + closing
    _, mask = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    shape_f    = compute_shape_features(mask)
    color_f    = compute_color_features(img_u8, mask)
    texture_f  = compute_texture_features(img_gray, mask)
    border_f   = compute_border_features(mask)
    asym_f     = compute_asymmetry_features(mask)

    feat_vec = shape_f + border_f + asym_f + color_f + texture_f
    return np.array(feat_vec, dtype=np.float32)


# -------------------------------------------------------
# CLI entry point
# -------------------------------------------------------
if __name__ == "__main__":
    train_df = pd.read_csv("train.csv")
    val_df   = pd.read_csv("val.csv")

    extract_handcrafted_for_df(train_df, "train")
    extract_handcrafted_for_df(val_df, "val")