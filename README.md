# Phân loại ảnh X-quang phổi

Bốn lớp: Normal, COVID, Viral Pneumonia, Lung Opacity. Dataset: COVID-19 Radiography Database,
đặt tại `Data/raw/COVID-19_Radiography_Dataset/` (không nằm trong git).

## Chạy app demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

App mở ở http://localhost:8501. Model được đọc từ `Model/` (LogReg, KNN, SVM, Decision Tree, Random Forest, XGBoost).
Tab "4. Đánh giá" lần đầu mất khoảng 1 phút để trích xuất đặc trưng tập test, sau đó lưu vào `.cache/`.

## Kiểm thử

```bash
python -m pytest tests -q
```

Các test kiểm tra app không lỗi và accuracy trên tập test khớp đúng số notebook báo cáo
(cần có dataset; thiếu dataset thì các test đó tự bỏ qua).

## Thêm model

Lưu một sklearn `Pipeline` (StandardScaler + model) bằng `joblib`, nhận 755 đặc trưng của
`src/features.py`, đặt vào `Model/` theo tên trong `MODELS` ở đầu `app.py`.
Model cây (Decision Tree, Random Forest, XGBoost) lưu trần, train trên đặc trưng gốc không chuẩn hóa;
chỉ số notebook để cạnh model trong `metrics.csv` (cột `test_accuracy`).
