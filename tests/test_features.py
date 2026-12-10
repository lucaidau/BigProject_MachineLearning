"""Kiểm tra src/features.py: kích thước, tên đặc trưng, và khớp với model đã train."""

import json

import cv2 as cv
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from conftest import ROOT
from src.features import (
    FEATURE_GROUPS, N_FEATURES, extract_features, feature_names, preprocess_image, preprocess_steps,
)

DATASET = ROOT / "Data" / "raw" / "COVID-19_Radiography_Dataset"
CLASSES = ["Normal", "COVID", "Viral Pneumonia", "Lung_Opacity"]
needs_dataset = pytest.mark.skipif(not DATASET.is_dir(), reason="thiếu Data/raw (dataset không nằm trong git)")


def synthetic_pair(seed=0, size=(299, 299)):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size, dtype=np.uint8)
    mask = np.zeros((256, 256), np.uint8)
    cv.ellipse(mask, (80, 128), (45, 90), 0, 0, 360, 255, -1)
    cv.ellipse(mask, (176, 128), (45, 90), 0, 0, 360, 255, -1)
    return img, mask


def dataset_rows():
    rows = []
    for label, c in enumerate(CLASSES):
        for p in list((DATASET / c / "images").glob("*.png")):
            m = DATASET / c / "masks" / p.name
            if m.exists():
                rows.append((label, p, m))
    return rows


def test_feature_sizes_and_names():
    img, mask = synthetic_pair()
    f = extract_features(preprocess_image(img, mask))
    assert f.shape == (N_FEATURES,) and f.dtype == np.float32 and np.isfinite(f).all()
    assert len(feature_names()) == N_FEATURES and len(set(feature_names())) == N_FEATURES


def test_groups_cover_vector_and_match_names():
    groups = FEATURE_GROUPS
    assert groups[0][1] == 0 and groups[-1][2] == N_FEATURES
    assert all(a[2] == b[1] for a, b in zip(groups, groups[1:]))
    names = feature_names()
    starts = {s: names[s] for _, s, _ in FEATURE_GROUPS}
    assert starts[11].startswith("grid") and starts[43].startswith("lbp")
    assert starts[203].startswith("glcm") and starts[243].startswith("hog")


def test_preprocess_steps_match_preprocess_image():
    img, mask = synthetic_pair(1)
    steps = preprocess_steps(img, mask)
    assert np.array_equal(steps["masked"], preprocess_image(img, mask))
    assert steps["masked"].shape == (128, 128)
    assert set(np.unique(steps["mask"])) <= {0, 255}
    assert not steps["masked"][steps["mask"] == 0].any()


def test_small_lung_region_still_works():
    """Mask rất nhỏ vẫn ra vector hữu hạn (mask rỗng thì app chặn trước, xem test_app)."""
    img, _ = synthetic_pair(2)
    tiny = np.zeros((256, 256), np.uint8)
    tiny[120:128, 120:128] = 255
    f = extract_features(preprocess_image(img, tiny))
    assert f.shape == (N_FEATURES,) and np.isfinite(f).all()


def test_set_features():
    """Đặc trưng của toàn bộ tập test (dùng lại cache của app nếu có)."""
    cache = ROOT / ".cache" / "test_features.npz"
    if cache.is_file():
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["y"]
    rows = dataset_rows()
    assert len(rows) == 21165
    y = np.array([r[0] for r in rows])
    _, i_vt = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    _, i_test = train_test_split(i_vt, test_size=0.5, random_state=41, stratify=y[i_vt])
    x = np.array([extract_features(preprocess_image(cv.imread(str(rows[i][1]), 0),
                                                    cv.imread(str(rows[i][2]), 0))) for i in i_test])
    return x, y[i_test]


TREE_DIRS = {"DecisionTree": "decision_tree", "RandomForest": "random_forest"}


def load_reported(name):
    """(model, accuracy test notebook báo cáo) cho từng model trong Model/."""
    model_dir = ROOT / "Model"
    if name == "XGBoost":
        xgb = pytest.importorskip("xgboost")
        path = model_dir / "xgboost_model.json"
        if not path.is_file():
            pytest.skip("không có Model/xgboost_model.json")
        model = xgb.XGBClassifier()
        model.load_model(path)
        return model, json.loads((model_dir / "xgboost_metrics.json").read_text())["test_accuracy"]
    if name in TREE_DIRS:  # model trần, chỉ số trong metrics.csv (làm tròn 4 chữ số)
        path = model_dir / TREE_DIRS[name] / f"{TREE_DIRS[name]}.pkl"
        if not path.is_file():
            pytest.skip(f"không có {path.name}")
        return joblib.load(path), float(pd.read_csv(path.parent / "metrics.csv")["test_accuracy"][0])
    path = model_dir / f"baseline_{name}.pkl"
    if not path.is_file():
        pytest.skip(f"không có {path.name}")
    summary = pd.read_csv(model_dir / "baseline_features_summary.csv").set_index("model")
    return joblib.load(path), float(summary.loc[name, "test_acc"])


@needs_dataset
@pytest.mark.parametrize("name", ["LogReg", "KNN", "SVM", "DecisionTree", "RandomForest", "XGBoost"])
def test_model_reproduces_reported_test_accuracy(name):
    """Pipeline trong app + tái tạo split phải cho đúng accuracy test notebook báo cáo.

    Lệch dù chỉ 1 ảnh nghĩa là tiền xử lý / trích đặc trưng của app khác lúc train.
    """
    model, expected = load_reported(name)
    assert model.n_features_in_ == N_FEATURES
    x, y = test_set_features()
    assert len(y) == 2117
    acc = (model.predict(x) == y).mean()
    # 5e-5 vì metrics.csv làm tròn 4 chữ số; lệch 1 ảnh là 1/2117 ≈ 4.7e-4 nên vẫn bắt được.
    assert acc == pytest.approx(expected, abs=5e-5)
