# Decision Tree (T278)

Mục tiêu là tìm một cấu hình Decision Tree có precision và recall của **mỗi lớp** (Normal, COVID, Viral Pneumonia, Lung_Opacity) đều ≥ 0.55, đo bằng 5-fold CV trên train+validation (19 048 ảnh). Tiêu chí được ghi trước trong `preregistration_v2.json`.

**Kết quả: không đạt tiêu chí.** Đã thử 395 cấu hình nhưng không cấu hình nào đạt đủ cả 4 lớp. COVID là lớp nghẽn. T278 là cấu hình gần đạt nhất theo luật chọn đặt trước, không phải cấu hình đạt tiêu chí.

| Chỉ số (5-fold CV, train+val) | Giá trị |
|---|---|
| Tham số | max_depth=10, min_samples_leaf=50, min_samples_split=2, entropy, ccp_alpha=0.001, trọng số lớp α=0.25 |
| Macro-F1 | 0.650 ± 0.008 |
| Accuracy | 0.694 ± 0.005 |
| COVID precision / recall | 0.505 / 0.514 |
| Nested CV macro-F1 (độ lạc quan do chọn cấu hình) | 0.647 ± 0.006 |

**Chưa đánh giá trên tập test.** Các số trên là CV trên train+val, nên không so trực tiếp được với số test của XGBoost (`Model/xgboost_metrics.json`).

## File

| File | Nội dung |
|---|---|
| `decision_tree_metrics.json` | Tham số, chỉ số CV tổng và từng lớp, nested CV, cách chia dữ liệu |
| `decision_tree_classification_report_cv.csv` | Precision / recall / F1 từng lớp (trung bình ± độ lệch chuẩn qua 5 fold) |
| `decision_tree_confusion_matrix_cv.csv` | Ma trận nhầm lẫn gộp dự đoán out-of-fold của 5 fold (mỗi ảnh train+val xuất hiện đúng 1 lần) |
| `report.md` | Báo cáo đầy đủ: các bước, mọi kiểm tra, giới hạn |
| `preregistration_v2.json` | Tiêu chí và luật chọn, viết trước khi chạy thử nghiệm |
| `outputs/03_all_configs.csv` | Kết quả CV của cả 395 cấu hình đã thử |
| `outputs/03b_nested_selection.json` | Chi tiết nested CV theo từng fold ngoài |

## Code và mô hình

- Notebook: `src/decision_tree.ipynb`. Cell T278 chạy khoảng 30 giây. Cell lưới và cell nested CV mặc định tắt. Notebook không dùng tập test.
- Môi trường: Python 3.13, scikit-learn **1.9.0**, numpy 2.5.2, joblib 1.5.3.
- `decision_tree_T278.pkl` (31 KB, joblib, MD5 `f60a83ebdb0d1ff212abf393b9cc8c28`): T278 huấn luyện trên toàn bộ train+val, `random_state=42`. Phải load bằng scikit-learn 1.9.0. **Chưa đưa vào git**, chờ trưởng nhóm xác nhận.
- Dữ liệu `Data/Features/x_features.npy` và `y_labels.npy` không nằm trong repo. MD5 kỳ vọng ghi trong `decision_tree_metrics.json`.
