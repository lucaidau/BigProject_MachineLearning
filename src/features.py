"""Tiền xử lý ảnh và trích xuất đặc trưng, dùng chung cho notebook và app.

Chép nguyên từ src/process/pre_processing.ipynb (preprocess_image) và
src/process/feature_extraction.ipynb (extract_features, 755 đặc trưng).
Sửa pipeline trong notebook thì phải sửa cả file này.
"""

import cv2 as cv
import numpy as np
from scipy.stats import entropy, kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

TARGET_SIZE = (128, 128)
N_FEATURES = 755
GRID = 4

CLASS_NAMES = {
    0: "Normal",
    1: "COVID",
    2: "Viral Pneumonia",
    3: "Lung_Opacity",
}


# Vị trí các nhóm đặc trưng trong vector 755 chiều: (tên, bắt đầu, kết thúc).
FEATURE_GROUPS = [
    ("Thống kê toàn phổi", 0, 11),
    ("Thống kê lưới 4×4", 11, 43),
    ("LBP lưới 4×4", 43, 203),
    ("GLCM", 203, 243),
    ("HOG", 243, 755),
]
GLCM_PROPS = ["contrast", "homogeneity", "energy", "correlation", "dissimilarity"]
GLCM_DISTANCES = [1, 3]
GLCM_ANGLES = [0, 45, 90, 135]


def preprocess_steps(img, mask, target_size=TARGET_SIZE):
    """Như preprocess_image nhưng trả về mọi ảnh trung gian, để hiển thị."""
    img_resized = cv.resize(img, target_size, interpolation=cv.INTER_AREA)
    mask_resized = cv.resize(mask, target_size, interpolation=cv.INTER_NEAREST)

    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_resized)

    _, mask_bin = cv.threshold(mask_resized, 127, 255, cv.THRESH_BINARY)
    masked = cv.bitwise_and(img_clahe, img_clahe, mask=mask_bin)
    return {
        "resized": img_resized,
        "clahe": img_clahe,
        "mask": mask_bin,
        "masked": masked,
    }


def preprocess_image(img, mask, target_size=TARGET_SIZE):
    """Ảnh xám + mask phổi (uint8) -> ảnh 128x128 đã CLAHE và chỉ giữ vùng phổi."""
    return preprocess_steps(img, mask, target_size)["masked"]


def feature_names():
    """Tên 755 đặc trưng, theo đúng thứ tự extract_features tạo ra."""
    names = ["mean", "std", "median", "skew", "kurtosis", "entropy",
             "p10", "p25", "p75", "p90", "lung_area"]
    names += [f"grid[{i},{j}]_{s}" for i in range(GRID) for j in range(GRID) for s in ("mean", "std")]
    names += [f"lbp[{i},{j}]_code{b}" for i in range(GRID) for j in range(GRID) for b in range(10)]
    names += [f"glcm_{p}_d{d}_{a}°" for p in GLCM_PROPS for d in GLCM_DISTANCES for a in GLCM_ANGLES]
    names += [f"hog_cell[{r},{c}]_bin{o}" for r in range(8) for c in range(8) for o in range(8)]
    assert len(names) == N_FEATURES
    return names


def feature_group(index):
    for name, start, end in FEATURE_GROUPS:
        if start <= index < end:
            return name
    raise IndexError(index)


def extract_features(img):
    """Ảnh đã qua preprocess_image -> vector 755 đặc trưng (float32)."""
    mask = img > 0
    inner = cv.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if inner.sum() < 50:
        inner = mask
    px = img[inner].astype(np.float32)
    h, w = img.shape
    f = []

    # 1. Thống kê toàn phổi
    hist = np.bincount(px.astype(int), minlength=256) / max(px.size, 1)
    f += [px.mean(), px.std(), np.median(px), skew(px), kurtosis(px),
          entropy(hist + 1e-12), *np.percentile(px, [10, 25, 75, 90]),
          mask.mean()]  # tỉ lệ diện tích phổi

    # 2. Thống kê theo ô lưới (vị trí tổn thương)
    for i in range(GRID):
        for j in range(GRID):
            sl = (slice(i * h // GRID, (i + 1) * h // GRID), slice(j * w // GRID, (j + 1) * w // GRID))
            v = img[sl][inner[sl]]
            f += [v.mean(), v.std()] if v.size > 10 else [0, 0]

    # 3. LBP chỉ trong phổi, chia lưới
    lbp = local_binary_pattern(img, 8, 1, "uniform")
    for i in range(GRID):
        for j in range(GRID):
            sl = (slice(i * h // GRID, (i + 1) * h // GRID), slice(j * w // GRID, (j + 1) * w // GRID))
            b = np.bincount(lbp[sl][inner[sl]].astype(int), minlength=10)[:10]
            f += list(b / max(b.sum(), 1))

    # 4. GLCM chỉ tính trên pixel trong phổi (mức 0 dành cho nền, bỏ sau khi tính)
    q = np.where(mask, img // 8 + 1, 0).astype(np.uint8)  # 0 = nền, 1..32
    g = graycomatrix(q, [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=33)
    g = g[1:, 1:].astype(np.float64)
    g /= g.sum(axis=(0, 1), keepdims=True) + 1e-12
    for p in ["contrast", "homogeneity", "energy", "correlation", "dissimilarity"]:
        f += list(graycoprops(g, p).ravel())

    # 5. HOG
    f += list(hog(img, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(1, 1)))
    return np.array(f, dtype=np.float32)
