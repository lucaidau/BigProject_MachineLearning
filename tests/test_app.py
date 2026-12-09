"""Chạy app.py không cần trình duyệt (streamlit AppTest) qua nhiều tình huống.

- Model thật trong Model/ (LogReg, KNN, SVM, Decision Tree, Random Forest, XGBoost).
- Model mẫu dạng Pipeline khác (SelectKBest, SVM RBF, SVM đã hiệu chỉnh xác suất...).
- File lỗi: pickle hỏng, sai số đặc trưng, thư mục model trống.
- Tải ảnh + mask lên.
"""

import cv2 as cv
import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from streamlit.testing.v1 import AppTest

from conftest import ROOT
from src.features import N_FEATURES, extract_features, preprocess_image

APP = str(ROOT / "app.py")
DATASET = ROOT / "Data" / "raw" / "COVID-19_Radiography_Dataset"
CLASSES = ["Normal", "COVID", "Viral Pneumonia", "Lung_Opacity"]
pytestmark = pytest.mark.skipif(not DATASET.is_dir(), reason="thiếu Data/raw (dataset không nằm trong git)")


TAB_MODEL, TAB_FEAT, TAB_EVAL = "3. Mô hình", "2. Trích xuất đặc trưng", "4. Đánh giá"
ALL_TABS = ["Tổng quan", "1. Tiền xử lý", TAB_FEAT, TAB_MODEL, TAB_EVAL]
FEATURE_VIEWS = ["Thống kê toàn phổi", "Lưới 4×4", "LBP", "GLCM", "HOG"]


def run_app(monkeypatch, model_dir=None, **query):
    """Chạy app; query là query param chọn tab / nhóm đặc trưng / model (vd tab=..., model=...)."""
    if model_dir is not None:
        monkeypatch.setenv("XRAY_MODEL_DIR", str(model_dir))
    else:
        monkeypatch.delenv("XRAY_MODEL_DIR", raising=False)
    at = AppTest.from_file(APP, default_timeout=600)
    for k, v in query.items():
        at.query_params[k] = v
    return at.run()


def all_text(at):
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def assert_clean(at):
    assert not at.exception, [e.value for e in at.exception]


def cards(at):
    return [m.value for m in at.markdown if 'class="card"' in m.value]


def dataset_index():
    rows = [(label, p) for label, c in enumerate(CLASSES)
            for p in list((DATASET / c / "images").glob("*.png")) if (DATASET / c / "masks" / p.name).exists()]
    y = np.array([r[0] for r in rows])
    i_train, _ = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    return rows, y, i_train


@pytest.fixture(scope="module")
def sample_features():
    """Đặc trưng thật của 25 ảnh mỗi lớp, đủ để train model mẫu."""
    rows, y, _ = dataset_index()
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(np.where(y == k)[0], 25, replace=False) for k in range(4)])
    x = []
    for i in pick:
        label, p = rows[i]
        m = DATASET / CLASSES[label] / "masks" / p.name
        x.append(extract_features(preprocess_image(cv.imread(str(p), 0), cv.imread(str(m), 0))))
    return np.array(x), y[pick]


@pytest.fixture(scope="module")
def fake_model_dir(tmp_path_factory, sample_features):
    """Model/ giả gồm 4 Pipeline và 2 model cây trần (đặc trưng gốc) đúng định dạng bàn giao."""
    xgb = pytest.importorskip("xgboost")
    d = tmp_path_factory.mktemp("models")
    x, y = sample_features

    joblib.dump(Pipeline([("scale", StandardScaler()), ("select", SelectKBest(k=200)),
                          ("clf", LogisticRegression(max_iter=2000))]).fit(x, y), d / "logreg.pkl")
    joblib.dump(Pipeline([("scale", StandardScaler()), ("clf", SVC())]).fit(x, y), d / "svm.pkl")
    joblib.dump(Pipeline([("scale", StandardScaler()),
                          ("clf", xgb.XGBClassifier(n_estimators=5, max_depth=2))]).fit(x, y),
                d / "xgboost.pkl")
    joblib.dump(DecisionTreeClassifier(max_depth=4, random_state=0).fit(x, y), d / "decision_tree.pkl")
    joblib.dump(RandomForestClassifier(n_estimators=15, random_state=0).fit(x, y), d / "random_forest.pkl")

    # KNN fit trên đúng số mẫu + nhãn của tập train, để app ghép được láng giềng với ảnh.
    _, y_all, i_train = dataset_index()
    x_train = np.random.default_rng(1).normal(size=(len(i_train), N_FEATURES)).astype(np.float32)
    joblib.dump(Pipeline([("scale", StandardScaler()), ("select", SelectKBest(k=20)),
                          ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance"))])
                .fit(x_train, y_all[i_train]), d / "knn.pkl")
    return d


# --- model thật ---

REAL_FILES = {"Logistic Regression": "baseline_LogReg.pkl", "KNN": "baseline_KNN.pkl",
              "SVM": "baseline_SVM.pkl", "Decision Tree": "decision_tree/decision_tree.pkl",
              "Random Forest": "random_forest/random_forest.pkl", "XGBoost": "xgboost_model.json"}
REAL_MODELS = [n for n, f in REAL_FILES.items() if (ROOT / "Model" / f).is_file()]


def test_real_models_default(monkeypatch):
    at = run_app(monkeypatch)
    assert_clean(at)
    assert not at.error
    names = " ".join(cards(at))
    for name in REAL_MODELS:
        assert name in names


@pytest.mark.parametrize("cls", range(4))
def test_real_models_every_class_and_split(monkeypatch, cls):
    at = run_app(monkeypatch)
    at.radio(key="cls").set_value(cls).run()
    for split in ["test", "validation", "train", "tất cả"]:
        at.selectbox(key="split").set_value(split).run()
        assert_clean(at)
        assert f"Nhãn thật: <b>{CLASSES[cls]}</b>" in all_text(at)


@pytest.mark.parametrize("tab", ALL_TABS)
def test_every_tab_renders(monkeypatch, tab):
    at = run_app(monkeypatch, tab=tab)
    assert_clean(at)
    assert not at.error


@pytest.mark.parametrize("view", FEATURE_VIEWS)
def test_every_feature_view_renders(monkeypatch, view):
    at = run_app(monkeypatch, tab=TAB_FEAT, nhom=view)
    assert_clean(at)
    assert not at.error


@pytest.mark.parametrize("model", REAL_MODELS)
def test_real_model_internals(monkeypatch, model):
    at = run_app(monkeypatch, tab=TAB_MODEL, model=model)
    assert_clean(at)
    assert "Giải thích dự đoán" in all_text(at)
    if model == "XGBoost":
        assert "learning_rate=0.08" in all_text(at)
    if model in ("Decision Tree", "Random Forest"):
        assert "Không chuẩn hóa" in all_text(at) and "scaler_mask" not in all_text(at)  # lấy từ xgboost_metrics.json


def test_evaluation_matches_notebook(monkeypatch):
    """Đánh giá trực tiếp trên tập test phải khớp accuracy notebook báo cáo cho mọi model.

    Lần đầu mất khoảng 1–2 phút (trích xuất đặc trưng 2,117 ảnh), sau đó đọc từ .cache/.
    """
    at = run_app(monkeypatch, tab=TAB_EVAL)
    if any(b.key == "run_eval_btn" for b in at.button):  # chưa có .cache
        at.button(key="run_eval_btn").click().run()
    assert_clean(at)
    table = at.dataframe[0].value.set_index("Mô hình")
    text = all_text(at)
    for name in REAL_MODELS:
        assert name in table.index
        assert f"{name}: accuracy khớp" in text, name


def test_random_button_picks_every_class(monkeypatch):
    """Mặc định là lớp Hỗn hợp: nút ngẫu nhiên phải ra ảnh của nhiều lớp, và bảng đếm cộng dồn."""
    at = run_app(monkeypatch)
    assert at.radio(key="cls").value == -1
    seen = set()
    for i in range(25):
        at.sidebar.button[0].click().run()
        assert_clean(at)
        assert cards(at)
        assert at.radio(key="cls").value == -1           # vẫn ở chế độ hỗn hợp
        assert at.selectbox(key="split").value == "test"
        seen.update(c for c in CLASSES if f"Nhãn thật: <b>{c}</b>" in all_text(at))
    assert len(seen) >= 3, seen
    assert "Đã xem" in all_text(at)


def test_random_button_in_one_class_stays_in_class(monkeypatch):
    at = run_app(monkeypatch)
    at.radio(key="cls").set_value(1).run()
    for _ in range(5):
        at.sidebar.button[0].click().run()
        assert at.radio(key="cls").value in range(4)
        cls = at.radio(key="cls").value
        assert f"Nhãn thật: <b>{CLASSES[cls]}</b>" in all_text(at)


def test_svm_card_shows_decision_score(monkeypatch):
    at = run_app(monkeypatch)
    svm = [c for c in cards(at) if ">SVM<" in c]
    if svm:
        assert "Điểm quyết định" in svm[0]



def test_upload_mode(monkeypatch):
    at = run_app(monkeypatch)
    at.sidebar.radio[0].set_value("Tải ảnh và mask lên").run()
    assert_clean(at)
    assert any("Chọn hoặc tải ảnh" in i.value for i in at.info)

    img = DATASET / "COVID" / "images" / "COVID-1.png"
    mask = DATASET / "COVID" / "masks" / "COVID-1.png"
    at.sidebar.file_uploader[0].set_value(("x.png", img.read_bytes(), "image/png"))
    at.sidebar.file_uploader[1].set_value(("m.png", mask.read_bytes(), "image/png"))
    at.run()
    assert_clean(at)
    assert cards(at) and not any("Đúng" in c or "Sai" in c for c in cards(at))  # không có nhãn thật


def test_upload_empty_mask_shows_error(monkeypatch):
    at = run_app(monkeypatch)
    at.sidebar.radio[0].set_value("Tải ảnh và mask lên").run()
    img = DATASET / "COVID" / "images" / "COVID-1.png"
    ok, black = cv.imencode(".png", np.zeros((256, 256), np.uint8))
    at.sidebar.file_uploader[0].set_value(("x.png", img.read_bytes(), "image/png"))
    at.sidebar.file_uploader[1].set_value(("m.png", black.tobytes(), "image/png"))
    at.run()
    assert_clean(at)
    assert any("mask không có vùng phổi" in e.value for e in at.error)


def test_upload_not_an_image(monkeypatch):
    at = run_app(monkeypatch)
    at.sidebar.radio[0].set_value("Tải ảnh và mask lên").run()
    at.sidebar.file_uploader[0].set_value(("x.png", b"not an image", "image/png"))
    at.sidebar.file_uploader[1].set_value(("m.png", b"not an image", "image/png"))
    at.run()
    assert_clean(at)
    assert any("Không đọc được ảnh" in e.value for e in at.sidebar.error)


# --- model mẫu đúng định dạng ---

HANDOFF = ["Logistic Regression", "KNN", "SVM", "Decision Tree", "Random Forest", "XGBoost"]


def test_handoff_format_pipelines(monkeypatch, fake_model_dir):
    at = run_app(monkeypatch, fake_model_dir)
    assert_clean(at)
    text = " ".join(cards(at))
    for name in HANDOFF:
        assert name in text


@pytest.mark.parametrize("model, expect", [
    ("Logistic Regression", ["SelectKBest", "Vì sao chọn"]),
    ("KNN", ["SelectKBest", "ảnh train gần nhất"]),
    ("SVM", ["support vector"]),
    ("XGBoost", ["Vì sao chọn", "SHAP"]),
    ("Decision Tree", ["Đường đi trong cây", "Không chuẩn hóa"]),
    ("Random Forest", ["Phiếu của 15 cây con", "Độ quan trọng theo nhóm"]),
])
def test_handoff_format_internals(monkeypatch, fake_model_dir, model, expect):
    at = run_app(monkeypatch, fake_model_dir, tab=TAB_MODEL, model=model)
    assert_clean(at)
    for e in expect:
        assert e in all_text(at), e


def test_handoff_format_evaluation(monkeypatch, fake_model_dir):
    at = run_app(monkeypatch, fake_model_dir, tab=TAB_EVAL)
    if any(b.key == "run_eval_btn" for b in at.button):
        at.button(key="run_eval_btn").click().run()
    assert_clean(at)
    assert set(at.dataframe[0].value["Mô hình"]) == set(HANDOFF)


def test_handoff_format_every_class(monkeypatch, fake_model_dir):
    at = run_app(monkeypatch, fake_model_dir)
    for cls in range(4):
        at.radio(key="cls").set_value(cls).run()
        assert_clean(at)


def test_calibrated_svm(monkeypatch, tmp_path, sample_features):
    """sklearn 1.9 khuyên CalibratedClassifierCV(SVC()) thay cho SVC(probability=True)."""
    from sklearn.calibration import CalibratedClassifierCV
    x, y = sample_features
    joblib.dump(Pipeline([("s", StandardScaler()),
                          ("c", CalibratedClassifierCV(SVC(), ensemble=False))]).fit(x, y),
                tmp_path / "svm.pkl")
    at = run_app(monkeypatch, tmp_path)
    assert_clean(at)
    assert "Xác suất" in " ".join(cards(at))


# --- file lỗi ---

def test_broken_and_wrong_size_models(monkeypatch, tmp_path, sample_features):
    x, y = sample_features
    (tmp_path / "logreg.pkl").write_bytes(b"day khong phai pickle")
    joblib.dump(Pipeline([("s", StandardScaler()), ("c", KNeighborsClassifier())]).fit(x[:, :100], y),
                tmp_path / "knn.pkl")
    joblib.dump(Pipeline([("s", StandardScaler()), ("c", SVC(probability=True))]).fit(x, y),
                tmp_path / "svm.pkl")
    at = run_app(monkeypatch, tmp_path)
    assert_clean(at)
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "Không nạp được logreg.pkl" in side
    assert "nhận 100 đặc trưng" in side
    assert "Chưa có file model" in side  # XGBoost
    text = " ".join(cards(at))
    assert "SVM" in text and "Xác suất" in text and "KNN" not in text


def test_bare_model_without_scaler(monkeypatch, tmp_path, sample_features):
    x, y = sample_features
    joblib.dump(LogisticRegression(max_iter=2000).fit(x, y), tmp_path / "logreg.pkl")
    at = run_app(monkeypatch, tmp_path)
    assert_clean(at)
    assert "thiếu scaler_mask.pkl" in " ".join(m.value for m in at.sidebar.markdown)


def test_no_models(monkeypatch, tmp_path):
    at = run_app(monkeypatch, tmp_path)
    assert_clean(at)
    assert any("Chưa có model nào" in e.value for e in at.error)
