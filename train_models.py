"""Train and export the project's ML models.

Run from the project root:
    python train_models.py
"""

from pathlib import Path
import json
import time

import cv2 as cv
import joblib
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "Data" / "Processed"
FEATURES = ROOT / "Data" / "Features"
MODELS = ROOT / "Data" / "Models"
MODELS.mkdir(parents=True, exist_ok=True)


def split_indices(y):
    indices = np.arange(len(y))
    train, val_test = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y
    )
    val, test = train_test_split(
        val_test, test_size=0.5, random_state=41, stratify=y[val_test]
    )
    return train, val, test


def train_baseline_models():
    print("[1/2] Loading masked images...")
    x = np.load(PROCESSED / "x_resized_masked.npy", mmap_mode="r")
    y = np.load(PROCESSED / "y_labels.npy")
    train_idx, val_idx, test_idx = split_indices(y)

    scaler_path = MODELS / "scaler_mask.pkl"
    scaler = joblib.load(scaler_path) if scaler_path.exists() else StandardScaler()
    if not scaler_path.exists():
        scaler.fit(x[train_idx].reshape(len(train_idx), -1).astype(np.float32))
        joblib.dump(scaler, scaler_path)

    def scaled(indices):
        flat = x[indices].reshape(len(indices), -1).astype(np.float32)
        return np.ascontiguousarray(scaler.transform(flat), dtype=np.float32)

    x_train = scaled(train_idx)
    x_val = scaled(val_idx)
    y_train, y_val = y[train_idx], y[val_idx]

    candidates = [
        ("baseline_Logistic_Regression.pkl", LogisticRegression(
            solver="lbfgs", max_iter=200, tol=1e-3, random_state=42
        )),
    ]
    for filename, model in candidates:
        target = MODELS / filename
        if target.exists():
            print(f"  Exists: {target.name}")
            continue
        started = time.time()
        print(f"  Training {filename}...")
        model.fit(x_train, y_train)
        score = accuracy_score(y_val, model.predict(x_val))
        joblib.dump(model, target)
        print(f"  Saved {target.name}; validation accuracy={score:.4f}; time={time.time()-started:.1f}s")


def extract_features():
    FEATURES.mkdir(parents=True, exist_ok=True)
    x_path, y_path = FEATURES / "x_features.npy", FEATURES / "y_labels.npy"
    if x_path.exists() and y_path.exists():
        return np.load(x_path), np.load(y_path)

    print("[2/2] Extracting HOG/LBP features...")
    images = np.load(PROCESSED / "x_resized_masked.npy", mmap_mode="r")
    y = np.load(PROCESSED / "y_labels.npy")
    rows = []
    for i, image in enumerate(images):
        lung = image[image > 0]
        stats = [
            float(np.mean(lung)) if len(lung) else 0.0,
            float(np.std(lung)) if len(lung) else 0.0,
            float(np.median(lung)) if len(lung) else 0.0,
        ]
        lbp = local_binary_pattern(image, P=8, R=1, method="nri_uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 60), density=True)
        hog_features = hog(image, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(1, 1))
        rows.append(np.asarray(stats + hist.tolist() + hog_features.tolist(), dtype=np.float32))
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(images)}")
    features = np.asarray(rows, dtype=np.float32)
    np.save(x_path, features)
    np.save(y_path, y)
    return features, y


def train_xgboost():
    x, y = extract_features()
    train_idx, val_idx, test_idx = split_indices(y)
    candidates = [
        {"max_depth": 4, "learning_rate": 0.08, "n_estimators": 180},
        {"max_depth": 6, "learning_rate": 0.08, "n_estimators": 180},
    ]

    def make_model(params):
        return XGBClassifier(
            objective="multi:softprob", num_class=4, eval_metric="mlogloss",
            tree_method="hist", n_jobs=-1, random_state=42,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, **params
        )

    best_params, best_score = None, -1.0
    for params in candidates:
        model = make_model(params)
        model.fit(x[train_idx], y[train_idx], verbose=False)
        score = f1_score(y[val_idx], model.predict(x[val_idx]), average="macro")
        print(f"  XGBoost {params}: validation macro-F1={score:.4f}")
        if score > best_score:
            best_params, best_score = params, float(score)

    model = make_model(best_params)
    model.fit(np.concatenate((x[train_idx], x[val_idx])), np.concatenate((y[train_idx], y[val_idx])), verbose=False)
    predictions = model.predict(x[test_idx]).astype(int)
    metrics = {
        "test_accuracy": float(accuracy_score(y[test_idx], predictions)),
        "test_macro_f1": float(f1_score(y[test_idx], predictions, average="macro")),
        "selected_parameters": best_params,
    }
    joblib.dump(model, MODELS / "xgboost_model.pkl")
    model.save_model(MODELS / "xgboost_model.json")
    (MODELS / "xgboost_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"  Saved xgboost_model.pkl; test accuracy={metrics['test_accuracy']:.4f}; macro-F1={metrics['test_macro_f1']:.4f}")


if __name__ == "__main__":
    train_baseline_models()
    train_xgboost()
    print("Done.")
