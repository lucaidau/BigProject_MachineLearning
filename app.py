"""Demo phân loại X-quang phổi: LogReg, KNN, SVM, Decision Tree, Random Forest và XGBoost.

Chạy từ thư mục gốc của repo:
    streamlit run app.py

Thêm hoặc thay model: đặt file vào Model/ theo tên trong MODELS, rồi tải lại trang.
- sklearn Pipeline (StandardScaler + model) lưu bằng joblib, nhận 755 đặc trưng của src/features.py.
- Model trần cũng được nếu có kèm Model/scaler_mask.pkl.
- Decision Tree, Random Forest: model trần train trên đặc trưng gốc (không chuẩn hóa),
  chỉ số đọc từ metrics.csv cùng thư mục.
- XGBoost: .pkl hoặc file .json của XGBClassifier.save_model.
Mỗi model dùng file đầu tiên tìm thấy trong danh sách của nó.
"""

import html
import json
import os
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import cv2 as cv
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from skimage.feature import graycomatrix, local_binary_pattern
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import (
    CLASS_NAMES, FEATURE_GROUPS, GLCM_ANGLES, GLCM_DISTANCES, GLCM_PROPS, GRID,
    N_FEATURES, extract_features, feature_names, preprocess_steps,
)

try:
    import xgboost as xgb
except ImportError:
    xgb = None

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("XRAY_MODEL_DIR", ROOT / "Model"))
DATASET_DIR = ROOT / "Data" / "raw" / "COVID-19_Radiography_Dataset"
SCALER_FILE = MODEL_DIR / "scaler_mask.pkl"

MODELS = {
    "Logistic Regression": [
        {"file": "logreg.pkl"},
        {"file": "baseline_LogReg.pkl", "summary": "LogReg"},
        {"file": "baseline_Logistic_Regression.pkl"},
    ],
    "KNN": [
        {"file": "knn.pkl"},
        {"file": "baseline_KNN.pkl", "summary": "KNN"},
    ],
    "SVM": [
        {"file": "svm.pkl"},
        {"file": "baseline_SVM.pkl", "summary": "SVM"},
    ],
    "Decision Tree": [
        {"file": "decision_tree.pkl"},
        {"file": "decision_tree/decision_tree.pkl", "metrics": "decision_tree/metrics.csv"},
    ],
    "Random Forest": [
        {"file": "random_forest.pkl"},
        {"file": "random_forest/random_forest.pkl", "metrics": "random_forest/metrics.csv"},
    ],
    "XGBoost": [
        {"file": "xgboost.pkl"},
        {"file": "xgboost_model.json", "metrics": "xgboost_metrics.json"},
    ],
}

# Thứ tự lớp và cách chia dữ liệu giống pre_processing.ipynb và các notebook train.
LABEL_DIRS = {0: "Normal", 1: "COVID", 2: "Viral Pneumonia", 3: "Lung_Opacity"}
MIXED = -1  # lựa chọn "Hỗn hợp" trong danh sách lớp
N_IMAGES = 21165
SPLIT_SEED_TRAIN = 42
SPLIT_SEED_VAL_TEST = 41

FEATURE_NAMES = feature_names()
PIPELINE_DESC = f"Resize 128×128 → CLAHE → áp mask → {N_FEATURES} đặc trưng"

BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
SEQ_LOW, SEQ_HIGH = "#cce3fd", "#0e3d7e"
AXIS_GRAY = "#c2c2c2"


# --- model ---

# Model cây chia theo ngưỡng của từng đặc trưng, nên được train thẳng trên đặc trưng gốc.
TREE_MODELS = (DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier)


def is_tree(clf):
    return isinstance(clf, TREE_MODELS) or (xgb is not None and isinstance(clf, xgb.XGBModel))


@dataclass
class LoadedModel:
    name: str
    path: Path | None = None
    model: object = None
    scaler: object = None
    n_features: int | None = None
    metrics: dict | None = None
    error: str | None = None

    @property
    def ready(self):
        return self.model is not None and self.error is None

    @property
    def steps(self):
        if isinstance(self.model, Pipeline):
            return list(self.model.steps)
        steps = [("scaler", self.scaler)] if self.scaler is not None else []
        return steps + [("model", self.model)]

    @property
    def classifier(self):
        return self.steps[-1][1]


@st.cache_resource(show_spinner=False)
def _load_file(path_str, mtime):
    path = Path(path_str)
    if path.suffix == ".json":
        if xgb is None:
            raise ImportError("Chưa cài xgboost (pip install xgboost).")
        model = xgb.XGBClassifier()
        model.load_model(path)
        return model
    return joblib.load(path)


def _load(path):
    return _load_file(str(path), path.stat().st_mtime)


def _n_features(*objs):
    for obj in objs:
        n = getattr(obj, "n_features_in_", None)
        if n is not None:
            return int(n)
    return None


SUMMARY_FILE = "baseline_features_summary.csv"


def summary_metrics(key):
    """Chỉ số test/val của một baseline trong Model/baseline_features_summary.csv (nếu có)."""
    path = MODEL_DIR / SUMMARY_FILE
    if not path.is_file():
        return None
    try:
        rows = pd.read_csv(path)
        row = rows[rows["model"] == key]
    except Exception:
        return None
    if row.empty:
        return None
    metrics = {k: float(v) for k, v in row.iloc[0].drop("model").items()}
    if "test_acc" in metrics:
        metrics["test_accuracy"] = metrics["test_acc"]
    return metrics


def read_metrics(path):
    """Chỉ số notebook lưu: .json (dict) hoặc .csv một dòng (vd metrics.csv của cây)."""
    try:
        if path.suffix == ".csv":
            row = pd.read_csv(path).iloc[0]
            return {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in row.items()}
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_model(name, candidates):
    for cand in candidates:
        path = MODEL_DIR / cand["file"]
        if not path.is_file():
            continue
        lm = LoadedModel(name=name, path=path)
        try:
            lm.model = _load(path)
        except Exception as exc:
            lm.error = f"Không nạp được {path.name}: {exc}"
            return lm

        if not isinstance(lm.model, Pipeline) and not is_tree(lm.model):
            if not SCALER_FILE.is_file():
                lm.error = f"{path.name} không phải Pipeline và thiếu {SCALER_FILE.name}."
                return lm
            lm.scaler = _load(SCALER_FILE)

        lm.n_features = _n_features(lm.scaler, lm.model)
        if lm.n_features != N_FEATURES:
            lm.error = f"{path.name} nhận {lm.n_features} đặc trưng, app cần {N_FEATURES}."
            return lm

        metrics_path = MODEL_DIR / cand["metrics"] if "metrics" in cand else path.with_suffix(".json")
        if metrics_path.is_file() and metrics_path != path:
            lm.metrics = read_metrics(metrics_path)
        if lm.metrics is None and cand.get("summary"):
            lm.metrics = summary_metrics(cand["summary"])
        return lm
    return LoadedModel(name=name, error="Chưa có file model.")


def xgb_params(clf, metrics=None):
    """Model nạp từ .json mất tham số sklearn: số vòng lấy từ booster, còn lại từ file chỉ số."""
    p = {k: v for k, v in clf.get_params().items()
         if k in ("n_estimators", "max_depth", "learning_rate") and v is not None}
    p["n_estimators"] = clf.get_booster().num_boosted_rounds()
    if metrics and isinstance(metrics.get("selected_parameters"), dict):
        p.update({k: v for k, v in metrics["selected_parameters"].items() if k != "n_estimators"})
    return p


def short_repr(obj, metrics=None):
    if xgb is not None and isinstance(obj, xgb.XGBModel):
        return "XGBClassifier(" + ", ".join(f"{k}={v}" for k, v in xgb_params(obj, metrics).items()) + ")"
    text = " ".join(str(obj).split())
    return text if len(text) <= 90 else text[:87] + "..."


def run_model(lm, features):
    """Cho vector đặc trưng đi qua từng bước của model, giữ lại kết quả mỗi bước."""
    x = features.reshape(1, -1)
    idx = np.arange(x.shape[1])
    trace = []
    for name, step in lm.steps[:-1]:
        if hasattr(step, "get_support"):
            idx = idx[step.get_support()]
        x = step.transform(x)
        if idx is not None and x.shape[1] != len(idx):
            idx = None  # bước làm mất liên hệ với đặc trưng gốc (vd PCA)
        trace.append({"name": name, "step": step, "x": x, "idx": idx})

    clf = lm.classifier
    label = int(clf.predict(x)[0])
    proba = scores = None
    try:
        p = clf.predict_proba(x)[0]
        proba = {int(c): float(v) for c, v in zip(clf.classes_, p)}
    except (AttributeError, NotImplementedError):
        if hasattr(clf, "decision_function"):  # LinearSVC: chỉ có điểm quyết định
            scores = np.sort(np.asarray(clf.decision_function(x)).ravel())[::-1]
    return {"label": label, "proba": proba, "scores": scores, "trace": trace, "x": x, "idx": idx}


def contributions(lm, out):
    """Đóng góp của từng đặc trưng vào điểm của mỗi lớp, nếu model cho phép tách.

    Trả về (contrib[n_class, n_feat], bias[n_class], đơn vị) hoặc None.
    """
    clf, x = lm.classifier, out["x"]
    if xgb is not None and isinstance(clf, xgb.XGBModel):
        c = clf.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0]
        return c[:, :-1], c[:, -1], "SHAP (log-odds)"
    coef = getattr(clf, "coef_", None)
    if coef is not None and coef.shape[0] == len(clf.classes_):
        return coef * x[0], np.asarray(clf.intercept_), "hệ số × giá trị"
    return None


# --- dataset ---

@st.cache_data(show_spinner="Đang đọc danh sách ảnh...")
def list_dataset():
    """Ảnh theo đúng thứ tự notebook đã đọc và chia train/val/test.

    Trả về (DataFrame, chỉ số tập train theo thứ tự model thấy, cảnh báo).
    """
    rows = []
    for label, class_dir in LABEL_DIRS.items():
        img_dir = DATASET_DIR / class_dir / "images"
        mask_dir = DATASET_DIR / class_dir / "masks"
        for img_path in list(img_dir.glob("*.png")):
            mask_path = mask_dir / img_path.name
            if mask_path.exists():
                rows.append({"label": label, "file": img_path.name,
                             "image": str(img_path), "mask": str(mask_path)})
    df = pd.DataFrame(rows, columns=["label", "file", "image", "mask"])
    df["split"] = "?"
    if df.empty:
        return df, None, f"Không tìm thấy ảnh trong {DATASET_DIR}."
    if len(df) != N_IMAGES:
        return df, None, (f"Tìm thấy {len(df)} ảnh, khác {N_IMAGES} ảnh lúc train, "
                          "nên không xác định được ảnh thuộc tập nào.")

    y = df["label"].to_numpy()
    i_train, i_vt = train_test_split(np.arange(len(df)), test_size=0.2,
                                     random_state=SPLIT_SEED_TRAIN, stratify=y)
    i_val, i_test = train_test_split(i_vt, test_size=0.5,
                                     random_state=SPLIT_SEED_VAL_TEST, stratify=y[i_vt])
    split = np.empty(len(df), dtype=object)
    split[i_train], split[i_val], split[i_test] = "train", "validation", "test"
    df["split"] = split
    return df, i_train, None


def read_gray(source):
    if isinstance(source, (str, Path)):
        data = np.fromfile(str(source), dtype=np.uint8)  # cv.imread lỗi với đường dẫn có dấu
    else:
        data = np.frombuffer(source.getvalue(), dtype=np.uint8)
    return cv.imdecode(data, cv.IMREAD_GRAYSCALE)


@st.cache_data(show_spinner=False, max_entries=64)
def analyze(img, mask):
    steps = preprocess_steps(img, mask)
    return steps, extract_features(steps["masked"])


# --- đánh giá ---

CACHE_FILE = ROOT / ".cache" / "test_features.npz"


def test_files(df):
    return df.loc[df["split"] == "test", "file"].to_numpy().astype(str)


def test_features(df, progress=None):
    """Đặc trưng của toàn bộ tập test, lưu ra .cache/ để lần sau không phải tính lại."""
    test = df[df["split"] == "test"]
    files = test_files(df)
    if has_test_cache(df):
        d = np.load(CACHE_FILE)
        return d["X"], d["y"]
    rows = []
    for i, (_, r) in enumerate(test.iterrows()):
        rows.append(extract_features(preprocess_steps(read_gray(r["image"]), read_gray(r["mask"]))["masked"]))
        if progress and i % 50 == 0:
            progress(i / len(test))
    X, y = np.array(rows, dtype=np.float32), test["label"].to_numpy()
    CACHE_FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE_FILE, X=X, y=y, files=files)
    return X, y


def has_test_cache(df):
    return CACHE_FILE.is_file() and np.array_equal(np.load(CACHE_FILE)["files"], test_files(df))


@st.cache_data(show_spinner=False, max_entries=32)
def evaluate_cached(_lm, path_str, mtime):
    """Lưu kết quả theo file model + mtime: KNN mất vài giây để dự đoán cả tập test."""
    return evaluate(_lm, *test_features(df_all))


def evaluate(lm, X, y):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    x = X
    for _, step in lm.steps[:-1]:
        x = step.transform(x)
    pred = lm.classifier.predict(x).astype(int)
    labels = list(CLASS_NAMES)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "precision": p, "recall": r, "f1": f,
        "cm": confusion_matrix(y, pred, labels=labels),
    }


# --- hiển thị ---

CSS = """
<style>
.block-container{padding-top:2.4rem;max-width:1400px}
[data-testid="stSidebar"] h3{font-size:.8rem;text-transform:uppercase;letter-spacing:.06em;opacity:.7;margin-top:.4rem}
.app-title{font-size:1.85rem;font-weight:700;line-height:1.2;margin:0}
.app-sub{opacity:.7;margin:.25rem 0 1.1rem;font-size:.95rem}
.sec{font-size:1.08rem;font-weight:650;margin:1.3rem 0 .15rem}
.sec-desc{font-size:.88rem;opacity:.72;margin:0 0 .6rem}
.flow{display:flex;flex-wrap:wrap;gap:6px;align-items:stretch;margin:4px 0 8px}
.flow .step{flex:1 1 150px;border:1px solid rgba(128,128,128,.28);border-radius:8px;
  padding:10px 12px;background:rgba(37,125,224,.05)}
.flow .n{font-size:.7rem;opacity:.6;text-transform:uppercase;letter-spacing:.06em}
.flow .t{font-weight:600;margin-top:2px}
.flow .d{font-size:.8rem;opacity:.75;margin-top:3px;word-break:break-word}
.flow .arrow{align-self:center;opacity:.4}
.card{border:1px solid rgba(128,128,128,.28);border-radius:8px;padding:12px 14px;min-height:122px}
.card .m{font-size:.8rem;opacity:.72;display:flex;justify-content:space-between;align-items:flex-start;gap:6px}
.card .m .pill{flex-shrink:0}
.card .p{font-size:1.35rem;font-weight:650;margin:4px 0 2px}
.card .c{font-size:.85rem;opacity:.85}
.card .bar{height:5px;border-radius:3px;background:rgba(128,128,128,.18);margin-top:8px}
.card .bar>div{height:100%;border-radius:3px;background:#257de0}
.pill{display:inline-block;font-size:.7rem;font-weight:600;padding:1px 8px;border-radius:999px;white-space:nowrap}
.pill.ok{background:rgba(10,172,35,.13);color:#0a8a1f}
.pill.bad{background:rgba(220,60,61,.13);color:#c4302f}
.pill.off{background:rgba(128,128,128,.15)}
.pill.line{border:1px solid rgba(128,128,128,.45);font-weight:500}
.mrow{padding:7px 0;border-bottom:1px solid rgba(128,128,128,.15)}
.mrow .h{display:flex;justify-content:space-between;align-items:center;font-weight:600;font-size:.9rem}
.mrow .s{font-size:.76rem;opacity:.7;margin-top:2px}
.input-meta{font-size:.85rem;opacity:.85;margin-top:4px;line-height:1.5}
.figcap{font-size:.82rem;opacity:.72;margin:.1rem 0 .9rem;line-height:1.45}
[data-testid="stImageCaption"]{font-size:.8rem}
.katex{font-size:1.02em}
[data-testid="stMetricValue"]{font-size:1.45rem}
[data-testid="stMetricLabel"] p{font-size:.82rem;opacity:.8}
</style>
"""

PILL = {"ok": "ok", "bad": "bad", "off": "off", "line": "line"}


def pill(text, kind):
    return f'<span class="pill {PILL[kind]}">{html.escape(text)}</span>'


def section(title, desc=None):
    st.markdown(f'<div class="sec">{html.escape(title)}</div>'
                + (f'<div class="sec-desc">{html.escape(desc)}</div>' if desc else ""),
                unsafe_allow_html=True)


def flow(steps):
    """Sơ đồ các bước nối bằng mũi tên. steps: [(nhãn nhỏ, tiêu đề, mô tả)]."""
    parts = []
    for i, (n, t, d) in enumerate(steps):
        if i:
            parts.append('<div class="arrow">→</div>')
        parts.append(f'<div class="step"><div class="n">{html.escape(n)}</div>'
                     f'<div class="t">{html.escape(t)}</div><div class="d">{html.escape(d)}</div></div>')
    st.markdown(f'<div class="flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def upscale(im, size=448, interp=cv.INTER_CUBIC):
    """Phóng ảnh 128×128 để hiển thị. Bicubic cho ảnh mịn, không vỡ thành ô vuông."""
    return cv.resize(im, (size, size), interpolation=interp)


def smooth_mask(mask, size=448):
    """Phóng mask nhị phân mà viền vẫn mượt: nội suy tuyến tính rồi lấy ngưỡng."""
    m = cv.GaussianBlur(upscale(mask, size, cv.INTER_LINEAR), (5, 5), 0)
    return np.where(m > 127, 255, 0).astype(np.uint8)


def mask_overlay(gray, mask, size=448):
    rgb = cv.cvtColor(upscale(gray, size), cv.COLOR_GRAY2RGB)
    contours, _ = cv.findContours(smooth_mask(mask, size), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    cv.drawContours(rgb, contours, -1, (37, 125, 224), 2, lineType=cv.LINE_AA)
    return rgb


def masked_view(masked, mask, size=448):
    """Ảnh đã áp mask, phóng mịn: phóng ảnh trước rồi cắt bằng mask mượt, tránh viền răng cưa."""
    return np.where(smooth_mask(mask, size) > 0, upscale(masked, size), 0).astype(np.uint8)


def grid_overlay(gray, mask, size=448):
    rgb = cv.cvtColor(masked_view(gray, mask, size), cv.COLOR_GRAY2RGB)
    for k in range(1, GRID):
        p = k * size // GRID
        cv.line(rgb, (p, 0), (p, size), (37, 125, 224), 2, lineType=cv.LINE_AA)
        cv.line(rgb, (0, p), (size, p), (37, 125, 224), 2, lineType=cv.LINE_AA)
    return rgb


def draw_hog(hog_feats, background, mask, size=448, cells=8, orientations=8):
    """Vẽ HOG từ chính vector đặc trưng (8×8 ô × 8 hướng), nét khử răng cưa trên nền ảnh phổi làm tối.

    Mỗi hướng là một đoạn thẳng vuông góc với hướng gradient (giống skimage.feature.hog),
    độ dài và độ sáng tỉ lệ với giá trị histogram.
    """
    h = hog_feats.reshape(cells, cells, orientations)
    canvas = cv.cvtColor((masked_view(background, mask, size) * 0.35).astype(np.uint8), cv.COLOR_GRAY2RGB)
    step = size / cells
    radius = step / 2 - 2
    vmax = max(float(h.max()), 1e-9)
    for r in range(cells):
        for c in range(cells):
            cy, cx = (r + 0.5) * step, (c + 0.5) * step
            for o in range(orientations):
                v = h[r, c, o] / vmax
                if v < 0.05:
                    continue
                ang = np.pi * (o + 0.5) / orientations
                length = radius * np.sqrt(v)  # căn bậc hai để ô yếu vẫn nhìn thấy
                dr, dc = length * np.sin(ang), length * np.cos(ang)
                p1 = (int(round(cx + dr)), int(round(cy - dc)))
                p2 = (int(round(cx - dr)), int(round(cy + dc)))
                color = tuple(int(255 * (0.35 + 0.65 * v)) for _ in range(3))
                cv.line(canvas, p1, p2, color, 2, lineType=cv.LINE_AA)
    for k in range(1, cells):
        p = int(k * step)
        cv.line(canvas, (p, 0), (p, size), (37, 125, 224), 1, lineType=cv.LINE_AA)
        cv.line(canvas, (0, p), (size, p), (37, 125, 224), 1, lineType=cv.LINE_AA)
    return canvas


def figure(col, im, text):
    col.image(im, caption=text, width="stretch")


def caption(text):
    """Chú thích hình/bảng kiểu báo cáo."""
    st.markdown(f'<div class="figcap">{html.escape(text)}</div>', unsafe_allow_html=True)


BAND = 30  # px mỗi hàng của biểu đồ thanh ngang


def chart_hbar(df, fmt=".0%", sort="-x", domain=None, x_title=None):
    """Thanh ngang một màu, có nhãn giá trị. df: cột label, value."""
    scale = alt.Scale(domain=domain) if domain else alt.Scale()
    base = alt.Chart(df).encode(
        y=alt.Y("label:N", sort=sort, title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
        x=alt.X("value:Q", title=x_title, scale=scale, axis=alt.Axis(format=fmt, tickCount=5)),
        tooltip=[alt.Tooltip("label:N", title="Mục"), alt.Tooltip("value:Q", title="Giá trị", format=fmt)],
    )
    bars = base.mark_bar(color=BLUE, cornerRadiusEnd=4, size=16)
    text = base.mark_text(align="left", dx=4, fontSize=12).encode(text=alt.Text("value:Q", format=fmt))
    return (bars + text).properties(height=alt.Step(BAND))


def chart_diverging(df, fmt=".3f", x_title=None):
    """Thanh ngang phân kỳ quanh 0: xanh = dương, đỏ = âm. df: cột label, value."""
    base = alt.Chart(df).encode(
        y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        x=alt.X("value:Q", title=x_title),
        tooltip=[alt.Tooltip("label:N", title="Mục"), alt.Tooltip("value:Q", title="Giá trị", format=fmt)],
    )
    bars = base.mark_bar(cornerRadius=4, size=16).encode(
        color=alt.condition(alt.datum.value >= 0, alt.value(BLUE), alt.value(RED)))
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=AXIS_GRAY).encode(x="z:Q")
    return (bars + zero).properties(height=alt.Step(BAND))


def chart_heatmap(matrix, fmt=".0f", size=300, text=True, x_title=None, y_title=None,
                  row_labels=None, col_labels=None, scale_type="linear"):
    n_r, n_c = matrix.shape
    rl = row_labels or list(range(n_r))
    cl = col_labels or list(range(n_c))
    df = pd.DataFrame([{"row": str(rl[i]), "col": str(cl[j]), "value": float(matrix[i, j])}
                       for i in range(n_r) for j in range(n_c)])
    long_labels = max(len(str(c)) for c in cl) > 4
    base = alt.Chart(df).encode(
        x=alt.X("col:N", sort=[str(c) for c in cl], title=x_title,
                axis=alt.Axis(labelAngle=-30 if long_labels else 0, labelOverlap=not long_labels,
                              labelLimit=140)),
        y=alt.Y("row:N", sort=[str(r) for r in rl], title=y_title,
                axis=alt.Axis(labelOverlap=n_r > 16, labelLimit=140)),
    )
    rect = base.mark_rect(cornerRadius=2, stroke="white", strokeWidth=1).encode(
        color=alt.Color("value:Q", legend=None,
                        scale=alt.Scale(type=scale_type, range=[SEQ_LOW, SEQ_HIGH])),
        tooltip=[alt.Tooltip("row:N", title=y_title or "Hàng"), alt.Tooltip("col:N", title=x_title or "Cột"),
                 alt.Tooltip("value:Q", title="Giá trị", format=fmt)],
    )
    chart = rect
    if text:
        mid = (df["value"].min() + df["value"].max()) / 2
        chart = rect + base.mark_text(fontSize=11).encode(
            text=alt.Text("value:Q", format=fmt),
            color=alt.condition(alt.datum.value > mid, alt.value("white"), alt.value("#191919")))
    return chart.properties(width=size, height=size * n_r / n_c)


def chart_hist_compare(before, after):
    bins = np.arange(0, 257, 4)
    hb = np.histogram(before.ravel(), bins=bins)[0] / before.size
    ha = np.histogram(after.ravel(), bins=bins)[0] / after.size
    df = pd.DataFrame({"x": np.tile(bins[:-1], 2), "y": np.r_[hb, ha],
                       "s": ["Trước CLAHE"] * len(hb) + ["Sau CLAHE"] * len(ha)})
    return alt.Chart(df).mark_line(strokeWidth=2, interpolate="monotone").encode(
        x=alt.X("x:Q", title="Mức xám", scale=alt.Scale(domain=[0, 255])),
        y=alt.Y("y:Q", title="Tỉ lệ pixel", axis=alt.Axis(format=".0%")),
        color=alt.Color("s:N", title=None, scale=alt.Scale(domain=["Trước CLAHE", "Sau CLAHE"],
                                                           range=[BLUE, ORANGE]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("s:N", title="Ảnh"), alt.Tooltip("x:Q", title="Mức xám"),
                 alt.Tooltip("y:Q", title="Tỉ lệ", format=".2%")],
    ).properties(height=260)


def chart_lung_hist(px, percentiles):
    counts, edges = np.histogram(px, bins=32, range=(0, 256))
    df = pd.DataFrame({"x0": edges[:-1], "x1": edges[1:], "y": counts / max(px.size, 1)})
    df["x0"] += 1   # khe 2 px giữa các cột
    df["x1"] -= 1
    bars = alt.Chart(df).mark_rect(color=BLUE, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("x0:Q", title="Mức xám trong phổi", scale=alt.Scale(domain=[0, 256])), x2="x1:Q",
        y=alt.Y("y:Q", title="Tỉ lệ pixel", axis=alt.Axis(format=".0%")), y2=alt.datum(0),
        tooltip=[alt.Tooltip("x0:Q", title="Từ"), alt.Tooltip("x1:Q", title="Đến"),
                 alt.Tooltip("y:Q", title="Tỉ lệ", format=".1%")])
    pdf = pd.DataFrame({"x": list(percentiles.values()), "t": list(percentiles.keys())})
    rules = alt.Chart(pdf).mark_rule(color=ORANGE, strokeDash=[4, 3], strokeWidth=2).encode(
        x="x:Q", tooltip=[alt.Tooltip("t:N", title="Phân vị"), alt.Tooltip("x:Q", format=".1f")])
    labels = alt.Chart(pdf).mark_text(dy=-6, fontSize=11, baseline="bottom").encode(
        x="x:Q", y=alt.value(0), text="t:N")
    return (bars + rules + labels).properties(height=240)


def prob_chart(proba):
    df = pd.DataFrame({"label": [CLASS_NAMES[c] for c in proba], "value": list(proba.values())})
    return chart_hbar(df, fmt=".1%", domain=[0, 1.1])


def thumb(path, size=160):
    return cv.resize(read_gray(path), (size, size), interpolation=cv.INTER_AREA)


# --- UI ---

st.set_page_config(page_title="Phân loại X-quang phổi", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

loaded = {name: load_model(name, cands) for name, cands in MODELS.items()}
ready = {name: lm for name, lm in loaded.items() if lm.ready}
df_all, i_train_all, dataset_warn = list_dataset()

# --- sidebar ---
with st.sidebar:
    st.markdown("### Dữ liệu đầu vào")
    source = st.radio("Nguồn ảnh", ["Ảnh trong dataset", "Tải ảnh và mask lên"],
                      label_visibility="collapsed")
    img = mask = None
    true_label = split_name = fname = None

    if source == "Ảnh trong dataset":
        if dataset_warn:
            st.warning(dataset_warn)
        if not df_all.empty:
            has_split = (df_all["split"] != "?").all()
            split_opts = ["test", "validation", "train", "tất cả"] if has_split else ["tất cả"]
            split_choice = st.selectbox(
                "Tập dữ liệu", split_opts, key="split",
                help="Nên dùng tập test: model chưa thấy những ảnh này lúc huấn luyện. "
                     "Ảnh tập train cho kết quả tốt hơn thực tế, nhất là với KNN.")
            in_split = df_all if split_choice == "tất cả" else df_all[df_all["split"] == split_choice]
            counts = in_split["label"].value_counts()

            def pick_random(df=in_split, split=split_choice):
                # Callback chạy trước khi vẽ lại widget, nên đổi được cả lớp lẫn ảnh đang chọn.
                r = df.sample(1).iloc[0]
                cur = st.session_state.get("cls", MIXED)
                target = MIXED if cur == MIXED else int(r["label"])
                st.session_state["cls"] = target
                st.session_state[f"pick_{target}_{split}"] = r["file"]

            st.button("Chọn ảnh ngẫu nhiên", width="stretch", on_click=pick_random)
            cls = st.radio("Lớp", [MIXED, *LABEL_DIRS], key="cls",
                           format_func=lambda k: (f"Hỗn hợp, cả 4 lớp ({len(in_split):,} ảnh)" if k == MIXED
                                                  else f"{CLASS_NAMES[k]} ({counts.get(k, 0):,} ảnh)"))
            if cls == MIXED:  # trộn cố định để danh sách xen kẽ các lớp
                pool = in_split.sample(frac=1, random_state=0)
            else:
                pool = in_split[in_split["label"] == cls]
            files = pool["file"].tolist()

            key = f"pick_{cls}_{split_choice}"
            if st.session_state.get(key) not in files:
                st.session_state[key] = files[0]
            fname = st.selectbox("Ảnh (trộn cả 4 lớp)" if cls == MIXED else f"Ảnh lớp {CLASS_NAMES[cls]}",
                                 files, key=key)

            row = pool[pool["file"] == fname].iloc[0]
            img, mask = read_gray(row["image"]), read_gray(row["mask"])
            true_label, split_name = int(row["label"]), row["split"]
    else:
        st.caption("Model được huấn luyện trên ảnh đã che bằng mask phổi, nên cần cả ảnh X-quang "
                   "và mask phổi tương ứng (nền đen, phổi trắng).")
        up_img = st.file_uploader("Ảnh X-quang", type=["png", "jpg", "jpeg"])
        up_mask = st.file_uploader("Mask phổi", type=["png", "jpg", "jpeg"])
        if up_img and up_mask:
            img, mask = read_gray(up_img), read_gray(up_mask)
            if img is None or mask is None:
                st.error("Không đọc được ảnh.")
                img = mask = None

    st.markdown("### Mô hình")
    rows_html = []
    for name, lm in loaded.items():
        if lm.ready:
            status = pill("Sẵn sàng", "ok")
            sub = f"{lm.path.name} · {lm.n_features} đặc trưng"
        else:
            status = pill("Chưa có" if lm.path is None else "Lỗi", "off" if lm.path is None else "bad")
            sub = lm.error
        rows_html.append(f'<div class="mrow"><div class="h">{html.escape(name)}{status}</div>'
                         f'<div class="s">{html.escape(sub)}</div></div>')
    st.markdown("".join(rows_html), unsafe_allow_html=True)
    st.caption("Thêm model: đặt file vào thư mục Model/ rồi tải lại trang.")

# --- header ---
st.markdown('<div class="app-title">Phân loại ảnh X-quang phổi bằng học máy</div>'
            '<div class="app-sub">Bốn lớp Normal, COVID, Viral Pneumonia, Lung Opacity · '
            f"đặc trưng thủ công kết hợp {', '.join(list(MODELS)[:-1])} và {list(MODELS)[-1]}</div>",
            unsafe_allow_html=True)

if not ready:
    st.error("Chưa có model nào dùng được. Xem danh sách mô hình ở thanh bên trái.")
    st.stop()
if img is None:
    st.info("Chọn hoặc tải ảnh ở thanh bên trái để bắt đầu.")
    st.stop()

# extract_features lỗi khi mask không có pixel phổi nào.
if not preprocess_steps(img, mask)["masked"].any():
    st.error("Ảnh sau khi áp mask toàn màu đen: mask không có vùng phổi (pixel > 127).")
    st.stop()

prep, feats = analyze(img, mask)
outputs = {name: run_model(lm, feats) for name, lm in ready.items()}

# --- kết quả nhanh ---
left, right = st.columns([1, 5], gap="medium")
with left:
    st.image(masked_view(prep["masked"], prep["mask"], 320), width="stretch")
    meta = []
    if fname:
        meta.append(f"<b>{html.escape(fname)}</b>")
    if true_label is not None:
        meta.append(f"Nhãn thật: <b>{CLASS_NAMES[true_label]}</b>")
        meta.append(f"Tập: <b>{split_name}</b>")
    else:
        meta.append("Ảnh tải lên, không có nhãn thật")
    st.markdown(f'<div class="input-meta">{"<br>".join(meta)}</div>', unsafe_allow_html=True)
with right:
    st.markdown('<div class="sec" style="margin-top:0">Kết quả dự đoán</div>', unsafe_allow_html=True)
    if split_name == "train":
        st.caption("Ảnh thuộc tập train: model đã thấy ảnh này khi huấn luyện, kết quả sẽ tốt hơn thực tế.")
    cols = st.columns(len(ready))
    for col, (name, lm) in zip(cols, ready.items()):
        out = outputs[name]
        p = out["proba"][out["label"]] if out["proba"] else None
        if p is not None:
            conf = f"Xác suất {p:.1%}"
        elif out["scores"] is not None and len(out["scores"]) > 1:
            sc = out["scores"]
            conf = f"Điểm quyết định {sc[0]:+.2f} · hơn lớp kế {sc[0] - sc[1]:.2f}"
        else:
            conf = "Không có xác suất"
        bar = f'<div class="bar"><div style="width:{p * 100:.1f}%"></div></div>' if p is not None else ""
        verdict = ""
        if true_label is not None:
            verdict = pill("Đúng", "ok") if out["label"] == true_label else pill("Sai", "bad")
        col.markdown(
            f'<div class="card"><div class="m"><span>{html.escape(name)}</span>{verdict}</div>'
            f'<div class="p">{html.escape(CLASS_NAMES[out["label"]])}</div>'
            f'<div class="c">{conf}</div>{bar}</div>', unsafe_allow_html=True)

    # Đếm đúng/sai trên các ảnh đã xem trong phiên này (mỗi ảnh tính một lần).
    if true_label is not None and fname:
        tally = st.session_state.setdefault("tally", {})
        tally[fname] = {name: outputs[name]["label"] == true_label for name in ready}
        n = len(tally)
        parts = [f"{html.escape(name)} <b>{sum(t.get(name, False) for t in tally.values())}/{n}</b>"
                 for name in ready]
        c1, c2 = st.columns([6, 1])
        c1.markdown(f'<div class="input-meta">Đã xem {n} ảnh có nhãn, số ảnh đoán đúng: '
                    + " · ".join(parts) + "</div>", unsafe_allow_html=True)
        c2.button("Đếm lại", key="reset_tally", on_click=lambda: st.session_state.pop("tally", None))

st.write("")


# --- tổng quan ---
def render_overview():
    section("Quy trình xử lý", "Mỗi ảnh đi qua bốn giai đoạn, tương ứng với các mục 1–4.")
    flow([
        ("Giai đoạn 1", "Tiền xử lý", "Resize 128×128 · CLAHE · áp mask phổi"),
        ("Giai đoạn 2", "Trích xuất đặc trưng",
         f"{N_FEATURES} chiều: thống kê, lưới 4×4, LBP, GLCM, HOG"),
        ("Giai đoạn 3", "Mô hình", "LogReg, KNN, SVM: chuẩn hóa z-score → bộ phân loại · "
                                   "Decision Tree, Random Forest, XGBoost: dùng thẳng đặc trưng gốc"),
        ("Giai đoạn 4", "Đánh giá", "Accuracy · macro-F1 · confusion matrix"),
    ])

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        section("Dữ liệu", "COVID-19 Radiography Database: ảnh X-quang ngực 299×299 kèm mask phổi.")
        if not df_all.empty:
            counts = df_all["label"].value_counts().reindex(list(CLASS_NAMES), fill_value=0)
            cdf = pd.DataFrame({"label": [CLASS_NAMES[c] for c in counts.index], "value": counts.values})
            st.altair_chart(chart_hbar(cdf, fmt=",d", x_title="Số ảnh"), width="stretch")
            caption(f"Hình 0.1. Phân bố {len(df_all):,} ảnh theo lớp. Dữ liệu mất cân bằng: Normal gấp "
                    f"khoảng {counts.max() / max(counts.min(), 1):.1f} lần Viral Pneumonia, "
                    "vì vậy macro-F1 được dùng bên cạnh accuracy.")
    with c2:
        section("Chia dữ liệu", "Chia phân tầng (stratified) theo lớp, dùng chung cho mọi mô hình.")
        if not df_all.empty and (df_all["split"] != "?").all():
            sc = df_all["split"].value_counts()
            n = len(df_all)
            sdf = pd.DataFrame({
                "Tập": ["Train", "Validation", "Test"],
                "Số ảnh": [sc["train"], sc["validation"], sc["test"]],
                "Tỉ lệ": [sc["train"] / n, sc["validation"] / n, sc["test"] / n],
                "Vai trò": ["Huấn luyện", "Chọn siêu tham số", "Đánh giá cuối"],
            })
            st.dataframe(sdf, hide_index=True, width="stretch",
                         column_config={"Tỉ lệ": st.column_config.NumberColumn(format="percent"),
                                        "Số ảnh": st.column_config.NumberColumn(format="localized")})
            caption(f"Bảng 0.1. random_state = {SPLIT_SEED_TRAIN} khi tách train và "
                    f"{SPLIT_SEED_VAL_TEST} khi tách validation/test.")
        else:
            st.caption("Không xác định được cách chia trên máy này.")


# --- 1. tiền xử lý ---
def render_preprocessing():
    s = prep
    section("1.1 Các bước xử lý ảnh",
            "Ảnh được đưa về cùng kích thước, tăng tương phản cục bộ, rồi chỉ giữ lại vùng phổi.")
    c = st.columns(5)
    figure(c[0], img, f"(a) Ảnh gốc {img.shape[1]}×{img.shape[0]}")
    figure(c[1], upscale(s["resized"]), "(b) Resize 128×128")
    figure(c[2], upscale(s["clahe"]), "(c) Sau CLAHE")
    figure(c[3], mask_overlay(s["clahe"], s["mask"]), "(d) Mask phổi")
    figure(c[4], masked_view(s["masked"], s["mask"]), "(e) Ảnh đầu vào cho bước 2")
    caption("Hình 1.1. Ảnh qua từng bước tiền xử lý. Ảnh 128×128 được phóng to bằng nội suy bicubic để hiển thị.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        section("1.2 Tác dụng của CLAHE", "Phân bố mức xám của ảnh trước và sau khi cân bằng.")
        st.altair_chart(chart_hist_compare(s["resized"], s["clahe"]), width="stretch")
        caption("Hình 1.2. Histogram mức xám. Sau CLAHE, phân bố trải rộng hơn trên dải 0–255, "
                "chi tiết mô phổi rõ hơn.")
    with right:
        section("1.3 Mô tả toán học")
        st.markdown("**Resize**: nội suy `INTER_AREA` cho ảnh, `INTER_NEAREST` cho mask để giữ nhị phân.")
        st.markdown("**CLAHE** (clip limit β = 2.0, lưới 8×8): cân bằng histogram trên từng ô, "
                    "cắt histogram tại β trước khi tính hàm biến đổi:")
        st.latex(r"T(k) = (L-1)\sum_{j=0}^{k} \frac{\min\big(h(j),\, \beta\big) + r}{N}")
        st.caption("h: histogram của ô, N: số pixel trong ô, L = 256 mức xám, r: phần bị cắt được chia đều "
                   "cho mọi mức. Giá trị giữa các ô được nội suy song tuyến tính để không lộ đường biên ô.")
        st.markdown("**Áp mask**: nhân từng pixel với mask nhị phân (ngưỡng 127):")
        st.latex(r"I_{\text{out}}(x,y) = I_{\text{CLAHE}}(x,y)\cdot M(x,y),\quad M \in \{0, 1\}")


# --- 2. đặc trưng ---
FEATURE_VIEWS = ["Thống kê toàn phổi", "Lưới 4×4", "LBP", "GLCM", "HOG"]


def render_features():
    m, mbin = prep["masked"], prep["mask"]
    lung = m > 0
    inner = cv.erode(lung.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if inner.sum() < 50:
        inner = lung

    section("2.1 Vector đặc trưng", f"Mỗi ảnh được mô tả bằng {N_FEATURES} con số, ghép từ năm nhóm.")
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("- **Cường độ sáng**: thống kê toàn phổi, thống kê theo lưới 4×4\n"
                    "- **Kết cấu (texture)**: LBP, GLCM\n"
                    "- **Hình dạng**: HOG")
        st.latex(r"\mathbf{x} = [\,\mathbf{x}_{\text{stat}} \;\|\; \mathbf{x}_{\text{grid}} \;\|\; "
                 r"\mathbf{x}_{\text{LBP}} \;\|\; \mathbf{x}_{\text{GLCM}} \;\|\; \mathbf{x}_{\text{HOG}}\,]"
                 rf" \in \mathbb{{R}}^{{{N_FEATURES}}}")
    with right:
        gdf = pd.DataFrame({"label": [g[0] for g in FEATURE_GROUPS],
                            "value": [g[2] - g[1] for g in FEATURE_GROUPS]})
        st.altair_chart(chart_hbar(gdf, fmt="d", sort=None, x_title="Số đặc trưng"), width="stretch")
        caption("Hình 2.1. Số chiều của từng nhóm đặc trưng.")

    section("2.2 Chi tiết từng nhóm", "Chọn một nhóm để xem cách tính trên ảnh đang chọn.")
    view = st.segmented_control("Nhóm đặc trưng", FEATURE_VIEWS, default=FEATURE_VIEWS[0], required=True,
                                key="nhom", bind="query-params", label_visibility="collapsed")

    if view == "Thống kê toàn phổi":
        f = feats
        c = st.columns(4)
        c[0].metric("Trung bình μ", f"{f[0]:.1f}")
        c[1].metric("Độ lệch chuẩn σ", f"{f[1]:.1f}")
        c[2].metric("Trung vị", f"{f[2]:.1f}")
        c[3].metric("Diện tích phổi", f"{f[10]:.1%}")
        c = st.columns(4)
        c[0].metric("Skewness", f"{f[3]:.2f}")
        c[1].metric("Kurtosis", f"{f[4]:.2f}")
        c[2].metric("Entropy", f"{f[5]:.2f}")
        c[3].metric("P10 / P90", f"{f[6]:.0f} / {f[9]:.0f}")
        left, mid, right = st.columns([1, 2, 1.4], gap="large")
        figure(left, mask_overlay(m, (inner * 255).astype(np.uint8)), "Vùng tính: mask co 5×5, bỏ viền phổi")
        with mid:
            st.altair_chart(chart_lung_hist(m[inner], {"P10": f[6], "P25": f[7], "P75": f[8], "P90": f[9]}),
                            width="stretch")
            caption("Hình 2.2. Phân bố mức xám trong phổi và các phân vị. Tổn thương (đông đặc, mờ kính) "
                    "làm phổi sáng hơn, đẩy trung bình và phân vị lên.")
        with right:
            st.latex(r"\mu = \tfrac{1}{N}\textstyle\sum_i x_i,\quad \sigma^2 = \tfrac{1}{N}\sum_i (x_i-\mu)^2")
            st.latex(r"\text{skew} = \tfrac{\mathbb{E}[(x-\mu)^3]}{\sigma^3},\quad "
                     r"\text{kurt} = \tfrac{\mathbb{E}[(x-\mu)^4]}{\sigma^4} - 3")
            st.latex(r"H = -\textstyle\sum_{k=0}^{255} p_k \log p_k")
            st.caption("11 đặc trưng: μ, σ, trung vị, skewness, kurtosis, entropy, P10, P25, P75, P90, "
                       "tỉ lệ diện tích phổi.")

    elif view == "Lưới 4×4":
        means = feats[11:43:2].reshape(GRID, GRID)
        stds = feats[12:43:2].reshape(GRID, GRID)
        c = st.columns(3, gap="large")
        figure(c[0], grid_overlay(m, mbin), "(a) Chia ảnh thành lưới 4×4")
        with c[1]:
            st.markdown("**(b) Trung bình mức xám mỗi ô**")
            st.altair_chart(chart_heatmap(means, fmt=".0f", size=280), width="content")
        with c[2]:
            st.markdown("**(c) Độ lệch chuẩn mỗi ô**")
            st.altair_chart(chart_heatmap(stds, fmt=".0f", size=280), width="content")
        caption("Hình 2.3. 16 ô × 2 giá trị = 32 đặc trưng, giữ thông tin vị trí của tổn thương "
                "(vd COVID thường xuất hiện ở vùng ngoại vi và thùy dưới). Ô có dưới 10 pixel phổi nhận giá trị 0.")

    elif view == "LBP":
        lbp = local_binary_pattern(m, 8, 1, "uniform").astype(int)
        lbp_vis = cv.applyColorMap((lbp * 255 // 9).astype(np.uint8), cv.COLORMAP_VIRIDIS)[:, :, ::-1].copy()
        lbp_vis[~inner] = 0
        codes = np.bincount(lbp[inner], minlength=10)[:10] / max(inner.sum(), 1)
        code_names = [f"{k} bit 1" for k in range(9)] + ["không đều"]
        c = st.columns([1, 1.6, 1.2], gap="large")
        figure(c[0], upscale(lbp_vis, interp=cv.INTER_NEAREST), "(a) Mã LBP của từng pixel trong phổi")
        with c[1]:
            st.markdown("**(b) Tần suất 10 mã LBP trong toàn phổi**")
            st.altair_chart(chart_hbar(pd.DataFrame({"label": code_names, "value": codes}),
                                       fmt=".1%", sort=None), width="stretch")
        with c[2]:
            st.latex(r"\text{LBP}_{8,1}(x_c) = \sum_{p=0}^{7} s(g_p - g_c)\, 2^p")
            st.latex(r"s(u) = \begin{cases} 1 & u \ge 0 \\ 0 & u < 0 \end{cases}")
            st.caption("So sánh pixel tâm g_c với 8 điểm lân cận g_p (bán kính 1). Mẫu 'đều' (tối đa 2 lần "
                       "chuyển 0↔1) được gom theo số bit 1 (0–8), các mẫu còn lại gom thành 'không đều'.")
        caption("Hình 2.4. Histogram 10 mã cho mỗi ô của lưới 4×4: 16 × 10 = 160 đặc trưng kết cấu. "
                "Ảnh (a) giữ nguyên từng pixel (không nội suy) vì mỗi giá trị là một mã rời rạc.")

    elif view == "GLCM":
        q = np.where(lung, m // 8 + 1, 0).astype(np.uint8)
        g = graycomatrix(q, [1], [0], levels=33)[1:, 1:, 0, 0].astype(float)
        g /= g.sum() + 1e-12
        props = feats[203:243].reshape(len(GLCM_PROPS), len(GLCM_DISTANCES), len(GLCM_ANGLES))
        c = st.columns([2, 3], gap="large")
        with c[0]:
            st.markdown("**(a) Ma trận GLCM, d = 1, θ = 0°**")
            st.altair_chart(chart_heatmap(g, fmt=".4f", size=320, text=False, scale_type="sqrt",
                                          x_title="Mức xám j", y_title="Mức xám i",
                                          row_labels=list(range(1, 33)), col_labels=list(range(1, 33))),
                            width="content")
        with c[1]:
            st.markdown("**(b) 5 thuộc tính × 2 khoảng cách × 4 góc**")
            tbl = pd.DataFrame(props.reshape(len(GLCM_PROPS), -1), index=GLCM_PROPS,
                               columns=[f"d={d}, {a}°" for d in GLCM_DISTANCES for a in GLCM_ANGLES])
            st.dataframe(tbl.style.format("{:.3f}"), width="stretch")
            st.latex(r"\text{Contrast} = \sum_{i,j} P(i,j)\,(i-j)^2 \qquad "
                     r"\text{Homogeneity} = \sum_{i,j} \frac{P(i,j)}{1+(i-j)^2}")
            st.latex(r"\text{Energy} = \sqrt{\textstyle\sum_{i,j} P(i,j)^2} \qquad "
                     r"\text{Dissimilarity} = \sum_{i,j} P(i,j)\,|i-j|")
        caption("Hình 2.5. Ảnh phổi được lượng tử về 32 mức xám. P(i, j) là xác suất hai pixel cách nhau "
                "khoảng d theo góc θ có mức xám i và j (bỏ nền). 40 đặc trưng kết cấu.")

    else:  # HOG
        hog_feats = feats[243:755]
        gx = cv.Sobel(m.astype(np.float32), cv.CV_32F, 1, 0, ksize=1)
        gy = cv.Sobel(m.astype(np.float32), cv.CV_32F, 0, 1, ksize=1)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        mag = np.clip(mag / max(np.percentile(mag, 99), 1e-6) * 255, 0, 255).astype(np.uint8)
        c = st.columns([1, 1, 1, 1.5], gap="medium")
        figure(c[0], masked_view(m, mbin), "(a) Ảnh đầu vào")
        figure(c[1], upscale(mag), "(b) Độ lớn gradient m")
        figure(c[2], draw_hog(hog_feats, m, mbin), "(c) Histogram hướng của 8×8 ô")
        with c[3]:
            st.latex(r"G_x = I * [-1,0,1],\quad G_y = I * [-1,0,1]^{\top}")
            st.latex(r"m = \sqrt{G_x^2 + G_y^2},\qquad \theta = \arctan\frac{G_y}{G_x}")
            st.caption("Mỗi ô 16×16 tạo histogram 8 hướng của θ, có trọng số m, rồi chuẩn hóa L2-Hys "
                       "trong chính ô đó (block 1×1). Ảnh 128×128 có 8 × 8 ô: 8 × 8 × 8 = 512 đặc trưng.")
        caption("Hình 2.6. (c) được vẽ trực tiếp từ 512 giá trị HOG mà mô hình nhận: mỗi nét là một hướng, "
                "càng dài và sáng thì hướng đó càng mạnh trong ô. HOG mô tả hình dạng: đường viền phổi, "
                "vòm hoành, bóng tim và các vùng mất cấu trúc bình thường.")


# --- 3. mô hình ---
def classifier_formula(clf):
    """Công thức ra quyết định của bộ phân loại, để trình bày."""
    t = type(clf).__name__
    if xgb is not None and isinstance(clf, xgb.XGBModel):
        return (r"F_k(\mathbf{x}) = \sum_{t=1}^{T} f_{t,k}(\mathbf{x}),\qquad "
                r"P(y=k \mid \mathbf{x}) = \frac{e^{F_k(\mathbf{x})}}{\sum_j e^{F_j(\mathbf{x})}}",
                f"Tổng điểm của T = {clf.get_booster().num_boosted_rounds()} vòng boosting, "
                "mỗi vòng thêm một cây cho mỗi lớp.")
    if t == "LogisticRegression":
        return (r"P(y=k \mid \mathbf{z}) = \frac{\exp(\mathbf{w}_k^{\top}\mathbf{z} + b_k)}"
                r"{\sum_{j}\exp(\mathbf{w}_j^{\top}\mathbf{z} + b_j)}",
                "Hồi quy logistic đa lớp (softmax).")
    if t == "LinearSVC" or (t == "SVC" and getattr(clf, "kernel", "") == "linear"):
        return (r"f_k(\mathbf{z}) = \mathbf{w}_k^{\top}\mathbf{z} + b_k,\qquad \hat{y} = \arg\max_k f_k(\mathbf{z})",
                "SVM tuyến tính, một-chọi-phần-còn-lại (one-vs-rest).")
    if t == "SVC":
        return (r"f(\mathbf{z}) = \sum_{i \in SV} \alpha_i y_i K(\mathbf{z}_i, \mathbf{z}) + b,\qquad "
                r"K(\mathbf{z}, \mathbf{z}') = \exp(-\gamma \lVert \mathbf{z} - \mathbf{z}' \rVert^2)",
                "SVM kernel RBF: biên quyết định phi tuyến, chỉ phụ thuộc các support vector.")
    if isinstance(clf, DecisionTreeClassifier):
        return (r"\hat{y} = \arg\max_k \; p_k\big(\text{lá}(\mathbf{x})\big),\qquad "
                r"\text{mỗi nút hỏi: } x_j \le t\,?",
                f"Cây {clf.criterion}, độ sâu {clf.get_depth()}, {clf.get_n_leaves()} lá. Ảnh đi từ gốc xuống "
                "một lá; xác suất là tỉ lệ các lớp của ảnh train rơi vào lá đó.")
    if isinstance(clf, (RandomForestClassifier, ExtraTreesClassifier)):
        mf = clf.max_features
        mf = f"{mf:.0%}" if isinstance(mf, float) else str(mf)
        return (r"P(y=k \mid \mathbf{x}) = \frac{1}{T}\sum_{t=1}^{T} p_{t,k}(\mathbf{x})",
                f"Trung bình xác suất của T = {len(clf.estimators_)} cây. Mỗi cây học trên một mẫu "
                f"bootstrap và mỗi lần chia chỉ xét ngẫu nhiên {mf} số đặc trưng, nên các cây khác nhau "
                "và lỗi của chúng bù trừ cho nhau.")
    if isinstance(clf, KNeighborsClassifier):
        w = r"w_i = 1/d_i" if clf.weights == "distance" else r"w_i = 1"
        return (rf"\hat{{y}} = \arg\max_k \sum_{{i \in N_{{{clf.n_neighbors}}}(\mathbf{{z}})}} w_i\,[y_i = k],"
                rf"\qquad {w}",
                f"Bỏ phiếu của {clf.n_neighbors} láng giềng gần nhất trong tập train.")
    return None, None


def chart_group_importance(clf, groups):
    imp = clf.feature_importances_
    gdf = pd.DataFrame({"label": [g[0] for g in groups],
                        "value": [float(imp[g[1]:g[2]].sum()) for g in groups]})
    return chart_hbar(gdf, fmt=".1%", sort=None, x_title="Tổng độ quan trọng (giảm entropy/gini)")


def render_tree_path(clf, x, names):
    """Các câu hỏi cây đã hỏi ảnh này, từ gốc xuống lá."""
    t = clf.tree_
    nodes = clf.decision_path(x.reshape(1, -1)).indices
    rows = []
    for node in nodes[:-1]:
        j, thr = t.feature[node], t.threshold[node]
        left = x[j] <= thr
        rows.append({"Bước": len(rows) + 1, "Câu hỏi": f"{names[j]} ≤ {thr:.4g} ?",
                     "Giá trị ảnh": float(x[j]), "Trả lời": "Có" if left else "Không"})
    leaf = nodes[-1]
    st.markdown(f"**Đường đi trong cây: {len(rows)} câu hỏi từ gốc tới lá**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Giá trị ảnh": st.column_config.NumberColumn(format="%.4g")})
    caption(f"Lá #{leaf} chứa {int(t.n_node_samples[leaf]):,} ảnh train. Cả cây chỉ dùng "
            f"{len(np.unique(t.feature[t.feature >= 0]))}/{clf.n_features_in_} đặc trưng và mỗi ảnh chỉ được "
            f"hỏi tối đa {clf.get_depth()} câu, nên một cây khó gom đủ thông tin từ hàng trăm đặc trưng HOG/LBP yếu.")


def render_forest_votes(clf, x, groups):
    """Phiếu của từng cây con và độ quan trọng theo nhóm đặc trưng."""
    votes = np.array([int(e.predict(x)[0]) for e in clf.estimators_])
    labels = clf.classes_[votes]
    share = pd.Series(labels).value_counts(normalize=True).reindex(list(CLASS_NAMES), fill_value=0)
    vdf = pd.DataFrame({"label": [CLASS_NAMES[c] for c in share.index], "value": share.values})
    st.markdown(f"**(a) Phiếu của {len(votes)} cây con**")
    st.altair_chart(chart_hbar(vdf, fmt=".1%", sort=None, domain=[0, 1.15], x_title="Tỉ lệ cây chọn lớp"),
                    width="stretch")
    caption("Mỗi cây con riêng lẻ yếu và hay bất đồng; gộp nhiều cây làm phương sai giảm hẳn. "
            "Xác suất bên phải là trung bình xác suất của các cây, nên có thể hơi khác tỉ lệ phiếu.")
    st.markdown("**(b) Độ quan trọng theo nhóm đặc trưng** (toàn mô hình, không riêng ảnh này)")
    st.altair_chart(chart_group_importance(clf, groups), width="stretch")


def render_model():
    section("3.1 Kiến trúc mô hình",
            "Theo dõi vector đặc trưng của ảnh đang chọn đi qua từng bước của mô hình.")
    names_ready = list(ready)
    name = st.segmented_control("Mô hình", names_ready, default=names_ready[0], required=True,
                                key="model", bind="query-params", label_visibility="collapsed")
    lm, out = ready[name], outputs[name]
    names, groups = FEATURE_NAMES, FEATURE_GROUPS
    clf = lm.classifier

    fsteps = [("Đầu vào", "Vector đặc trưng", f"{lm.n_features} chiều")]
    for t in out["trace"]:
        detail = f"còn {t['x'].shape[1]} chiều"
        if hasattr(t["step"], "get_support"):
            detail = f"giữ {t['x'].shape[1]}/{lm.n_features} đặc trưng"
        elif isinstance(t["step"], StandardScaler):
            detail = "z = (x − μ) / σ"
        fsteps.append(("Biến đổi", type(t["step"]).__name__, detail))
    if not out["trace"] and is_tree(clf):
        fsteps.append(("Biến đổi", "Không chuẩn hóa", "cây chia theo ngưỡng, không phụ thuộc thang đo"))
    fsteps.append(("Bộ phân loại", type(clf).__name__,
                   short_repr(clf, lm.metrics).split("(", 1)[-1].rstrip(")") or "tham số mặc định"))
    fsteps.append(("Đầu ra", CLASS_NAMES[out["label"]],
                   f"xác suất {out['proba'][out['label']]:.1%}" if out["proba"] else "nhãn dự đoán"))
    flow(fsteps)
    formula, note = classifier_formula(clf)
    if formula:
        st.latex(formula)
        caption(note)
    caption(f"File Model/{lm.path.relative_to(MODEL_DIR).as_posix()}" + (" + scaler_mask.pkl" if lm.scaler is not None else "")
            + f" · {PIPELINE_DESC}")

    n_sec = 2
    for t in out["trace"]:
        if isinstance(t["step"], StandardScaler):
            z = t["x"][0]
            top = np.argsort(-np.abs(z))[:12]
            zdf = pd.DataFrame({"label": [names[i] for i in top], "value": z[top]})
            section(f"3.{n_sec} Chuẩn hóa (StandardScaler)",
                    "Đưa mọi đặc trưng về cùng thang đo, dùng trung bình và độ lệch chuẩn của tập train.")
            left, right = st.columns([3, 2], gap="large")
            with left:
                st.altair_chart(chart_diverging(zdf, fmt=".2f", x_title="z-score"), width="stretch")
                caption(f"Hình 3.{n_sec}. 12 đặc trưng của ảnh này lệch xa trung bình tập train nhất. "
                        "Xanh: cao hơn trung bình, đỏ: thấp hơn.")
            with right:
                st.latex(r"z_j = \frac{x_j - \mu_j}{\sigma_j}")
                st.markdown("Không chuẩn hóa thì thống kê mức xám (0–255) sẽ lấn át HOG (giá trị nhỏ). "
                            "Bước này bắt buộc với LogReg, KNN và SVM vì các mô hình này dựa trên "
                            "khoảng cách hoặc tích vô hướng.")
            n_sec += 1

    for t in out["trace"]:
        if hasattr(t["step"], "get_support") and t["idx"] is not None:
            kept = t["idx"]
            kdf = pd.DataFrame({
                "label": [g[0] for g in groups],
                "value": [np.sum((kept >= g[1]) & (kept < g[2])) / (g[2] - g[1]) for g in groups],
            })
            section(f"3.{n_sec} Chọn đặc trưng ({type(t['step']).__name__})",
                    f"Giữ {len(kept)}/{lm.n_features} đặc trưng có điểm ANOVA F cao nhất trên tập train.")
            left, right = st.columns([3, 2], gap="large")
            with left:
                st.altair_chart(chart_hbar(kdf, fmt=".0%", sort=None, domain=[0, 1.15]), width="stretch")
                caption(f"Hình 3.{n_sec}. Tỉ lệ đặc trưng được giữ lại trong từng nhóm.")
            with right:
                st.latex(r"F_j = \frac{\text{phương sai giữa các lớp}}{\text{phương sai trong lớp}}")
            n_sec += 1

    section(f"3.{n_sec} Giải thích dự đoán", "Vì sao mô hình chọn lớp này cho ảnh đang xem.")
    left, right = st.columns([3, 2], gap="large")
    contrib = contributions(lm, out)
    with left:
        if isinstance(clf, KNeighborsClassifier):
            k = clf.n_neighbors
            dist, ind = clf.kneighbors(out["x"], n_neighbors=k)
            nb_labels = clf.classes_[clf._y[ind[0]]]
            st.markdown(f"**Phiếu bầu của {k} láng giềng gần nhất** "
                        f"(khoảng cách {clf.effective_metric_}, trọng số {clf.weights})")
            # Cùng trọng số model dùng: 'distance' thì mỗi phiếu nặng 1/d, 'uniform' thì bằng nhau.
            w = 1.0 / np.maximum(dist[0], 1e-12) if clf.weights == "distance" else np.ones(k)
            votes = pd.Series(w).groupby(nb_labels).sum().reindex(list(CLASS_NAMES), fill_value=0)
            vdf = pd.DataFrame({"label": [CLASS_NAMES[c] for c in votes.index],
                                "value": votes.values / votes.sum()})
            st.altair_chart(chart_hbar(vdf, fmt=".1%", domain=[0, 1.15],
                                       x_title="Tỉ lệ phiếu (có trọng số)" if clf.weights == "distance"
                                       else "Tỉ lệ phiếu"),
                            width="stretch")
            can_map = (i_train_all is not None and len(clf._fit_X) == len(i_train_all)
                       and np.array_equal(clf.classes_[clf._y], df_all["label"].to_numpy()[i_train_all]))
            if can_map:
                show = min(k, 12)
                st.markdown(f"**{show} ảnh train gần nhất** (d: khoảng cách trong không gian z-score)")
                tcols = st.columns(4)
                for j in range(show):
                    r = df_all.iloc[i_train_all[ind[0][j]]]
                    tcols[j % 4].image(thumb(r["image"]), width="stretch",
                                       caption=f"{CLASS_NAMES[int(r['label'])]} · d = {dist[0][j]:.1f}")
            else:
                st.caption("Không ghép được láng giềng với ảnh gốc (model không được fit đúng trên "
                           "tập train theo cách chia của nhóm), nên chỉ hiện nhãn.")
        elif isinstance(clf, DecisionTreeClassifier):
            render_tree_path(clf, out["x"][0], names)
        elif isinstance(clf, (RandomForestClassifier, ExtraTreesClassifier)):
            render_forest_votes(clf, out["x"], groups)
        elif contrib is not None:
            cvals, bias, unit = contrib
            c_idx = list(clf.classes_).index(out["label"])
            idx = out["idx"] if out["idx"] is not None else np.arange(cvals.shape[1])
            rows = [{"label": g[0], "value": float(cvals[c_idx][(idx >= g[1]) & (idx < g[2])].sum())}
                    for g in groups]
            rows.append({"label": "Hệ số chặn (bias)", "value": float(bias[c_idx])})
            st.markdown(f"**(a) Vì sao chọn {CLASS_NAMES[out['label']]}: đóng góp theo nhóm đặc trưng**")
            st.altair_chart(chart_diverging(pd.DataFrame(rows), x_title=f"Đóng góp ({unit})"),
                            width="stretch")
            top = np.argsort(-np.abs(cvals[c_idx]))[:10]
            tdf = pd.DataFrame({"label": [names[idx[i]] for i in top], "value": cvals[c_idx][top]})
            st.markdown("**(b) 10 đặc trưng ảnh hưởng mạnh nhất**")
            st.altair_chart(chart_diverging(tdf, x_title=f"Đóng góp ({unit})"), width="stretch")
            if xgb is not None and isinstance(clf, xgb.XGBModel):
                st.latex(r"F_k(\mathbf{x}) = \phi_{k,0} + \sum_{j} \phi_{k,j}")
                caption("φ là giá trị SHAP: tổng đóng góp của mọi đặc trưng cộng giá trị gốc bằng điểm của lớp. "
                        "Xanh: đẩy về lớp dự đoán, đỏ: kéo ra xa.")
            else:
                st.latex(r"f_k(\mathbf{z}) = b_k + \sum_{j} w_{kj} z_j")
                caption("Mỗi số hạng w·z là đóng góp của một đặc trưng. Xanh: đẩy về lớp dự đoán, đỏ: kéo ra xa.")
        else:
            st.markdown(f"**{type(clf).__name__}** không tách được đóng góp theo từng đặc trưng "
                        "vì biên quyết định phi tuyến.")
            if hasattr(clf, "n_support_"):
                st.caption("Số support vector mỗi lớp: " + ", ".join(
                    f"{CLASS_NAMES[int(c)]} {n}" for c, n in zip(clf.classes_, clf.n_support_)))

    with right:
        if out["proba"]:
            st.markdown("**Xác suất mỗi lớp**")
            st.altair_chart(prob_chart(out["proba"]), width="stretch")
        if xgb is not None and isinstance(clf, xgb.XGBModel) and contrib is not None:
            margins = contrib[0].sum(axis=1) + contrib[1]
            sdf = pd.DataFrame({"label": [CLASS_NAMES[int(c)] for c in clf.classes_], "value": margins})
            st.markdown("**Điểm $F_k$ mỗi lớp** (softmax của các điểm này cho ra xác suất)")
            st.altair_chart(chart_diverging(sdf, fmt=".3f"), width="stretch")
        elif hasattr(clf, "decision_function") and not isinstance(clf, KNeighborsClassifier):
            try:
                scores = clf.decision_function(out["x"])[0]
            except AttributeError:
                scores = None
            if scores is not None and np.ndim(scores) == 1 and len(scores) == len(clf.classes_):
                sdf = pd.DataFrame({"label": [CLASS_NAMES[int(c)] for c in clf.classes_], "value": scores})
                st.markdown("**Điểm quyết định $f_k$ mỗi lớp** (lớp có điểm cao nhất được chọn)")
                st.altair_chart(chart_diverging(sdf, fmt=".3f"), width="stretch")


# --- 4. đánh giá ---
def render_evaluation():
    have_test = not df_all.empty and (df_all["split"] == "test").any()
    cached = have_test and has_test_cache(df_all)

    section("4.1 So sánh các mô hình trên tập test",
            "Mọi mô hình được đánh giá trên cùng 2,117 ảnh tập test, mô hình chưa thấy các ảnh này khi huấn luyện.")
    if not have_test:
        st.info("Không có dataset trên máy này nên không đánh giá trực tiếp được.")
        return
    if not cached and not st.session_state.get("run_eval"):
        st.button("Chạy đánh giá trên tập test", type="primary", key="run_eval_btn",
                  on_click=lambda: st.session_state.update(run_eval=True))
        st.caption("Lần đầu mất khoảng 1 phút để trích xuất đặc trưng cho 2,117 ảnh; kết quả được lưu lại "
                   "trong thư mục .cache nên những lần sau hiện ngay.")
        return

    if not cached:
        bar = st.progress(0.0, text="Đang trích xuất đặc trưng tập test...")
        test_features(df_all, progress=bar.progress)
        bar.empty()
    with st.spinner("Đang dự đoán toàn bộ tập test..."):
        results = {name: evaluate_cached(lm, str(lm.path), lm.path.stat().st_mtime)
                   for name, lm in ready.items()}

    table = pd.DataFrame([{
        "Mô hình": name,
        "Accuracy": r["accuracy"], "Macro-F1": r["macro_f1"], "Weighted-F1": r["weighted_f1"],
        "Recall COVID": r["recall"][1],
    } for name, r in results.items()]).sort_values("Macro-F1", ascending=False)
    metric_cols = ["Accuracy", "Macro-F1", "Weighted-F1", "Recall COVID"]
    table[metric_cols] = table[metric_cols] * 100
    left, right = st.columns([3, 2], gap="large")
    with left:
        pct = st.column_config.NumberColumn(format="%.2f%%")
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: pct for c in metric_cols})
        notes = []
        for name, r in results.items():
            reported = (ready[name].metrics or {}).get("test_accuracy")
            if reported is not None:
                same = abs(reported - r["accuracy"]) < 5e-5
                notes.append(f"{name}: accuracy {'khớp' if same else 'khác'} số báo cáo trong notebook "
                             f"({reported:.2%}).")
        caption("Bảng 4.1. Sắp theo macro-F1. " + " ".join(notes))
    with right:
        st.latex(r"\text{Accuracy} = \frac{1}{n}\sum_{i=1}^{n} [\hat{y}_i = y_i]")
        st.latex(r"P_k = \frac{TP_k}{TP_k + FP_k},\qquad R_k = \frac{TP_k}{TP_k + FN_k}")
        st.latex(r"F1_k = \frac{2 P_k R_k}{P_k + R_k}")
        st.latex(r"\text{Macro-F1} = \frac{1}{K}\sum_{k=1}^{K} F1_k")
        st.caption("Macro-F1 lấy trung bình đều 4 lớp nên phản ánh tốt hơn accuracy khi dữ liệu mất cân bằng. "
                   "Recall COVID cho biết tỉ lệ ca COVID không bị bỏ sót.")

    section("4.2 F1 theo từng lớp", "Lớp nào khó phân biệt nhất với từng mô hình.")
    per_class = pd.DataFrame({name: r["f1"] for name, r in results.items()},
                             index=[CLASS_NAMES[c] for c in CLASS_NAMES])
    st.dataframe(per_class.style.format("{:.1%}").background_gradient(cmap="Blues", axis=None, vmin=0.2, vmax=1),
                 width="stretch")
    caption("Bảng 4.2. F1 của từng lớp trên tập test.")

    section("4.3 Confusion matrix", "Mỗi hàng là nhãn thật, chuẩn hóa theo hàng: đường chéo chính là recall của lớp.")
    names = list(results)
    for i in range(0, len(names), 2):
        cols = st.columns(2, gap="large")
        for col, name in zip(cols, names[i:i + 2]):
            cm = results[name]["cm"]
            pct_cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            labels = [CLASS_NAMES[c] for c in CLASS_NAMES]
            with col:
                st.markdown(f"**{name}**")
                st.altair_chart(chart_heatmap(pct_cm, fmt=".0%", size=330, x_title="Dự đoán", y_title="Thực tế",
                                              row_labels=labels, col_labels=labels), width="content")
                caption(f"Hình 4.{i + names[i:i + 2].index(name) + 1}. {name}: accuracy "
                        f"{results[name]['accuracy']:.2%}, macro-F1 {results[name]['macro_f1']:.2%}.")


# --- tabs ---
TABS = {
    "Tổng quan": render_overview,
    "1. Tiền xử lý": render_preprocessing,
    "2. Trích xuất đặc trưng": render_features,
    "3. Mô hình": render_model,
    "4. Đánh giá": render_evaluation,
}
for tab, render in zip(st.tabs(list(TABS), key="tab", bind="query-params"), TABS.values()):
    with tab:
        if tab.open:
            render()
