# Nhật ký Kiểm toán & Xác minh Hệ thống (Audit Log)

- **Tài liệu báo cáo chính:** [`VLM.md`](VLM.md)
- **Tệp quy tắc chuẩn:** [`rules.md`](../rules.md)
- **Ngày cập nhật:** 2026-11-28

---

## 1. Lịch sử Thay đổi & Kiểm chứng Thực nghiệm

| Thời điểm | Hạng mục kiểm toán | Vấn đề phát hiện / Hành động thực hiện | Trạng thái xác minh |
| :--- | :--- | :--- | :---: |
| **2026-11-21** | Đồng bộ tài liệu Topic 1 | Rà soát `README.md`, `docs/VLM.md`, `docs/TOPIC1_REVIEW_QA.md` tách bạch Topic 1 (CLIP Dual Encoder) và LVLM tạo sinh | **PASSED** |
| **2026-11-27** | Tính tái lập `InfoNCE Shuffled` | Ô 13 dùng `torch.randperm` cho ra kết quả ngẫu nhiên (`8.1390` vs `4.1481`). Đã cố định bằng `torch.roll(..., shifts=1)` trong `src/run_topic1_clip.py` và Ô 13 $\to$ cố định **9.8723** (**1339.3x**), lưu vào `summary_metrics.json` | **PASSED** |
| **2026-11-27** | Phép thử biên Ô 27 (`VLM_Topic1.ipynb`) | Bổ sung phép thử riêng cho biểu đồ (`sample_chart.png`: `Q4=90` `0.2655` vs `Q1=90` `0.2699`) và giải thích biên phân cách sát nút ở phân loại tài liệu (`0.0014 - 0.0289`) | **PASSED** |
| **2026-11-27** | Làm rõ Chiến lược 4 & Thứ tự mục | Chuẩn hóa tên prompt thành `"a black and white sketch of a {cls}."` (trên 40 ảnh thật) và sắp xếp lại `README.md` khớp thứ tự Mục 6 trước Mục 7 của Notebook | **PASSED** |
| **2026-11-27** | Quét sót số liệu cũ `4.1481` | Phát hiện dòng 74 trong `docs/TOPIC1_REVIEW_QA.md` còn ghi `4.1481` (`560.5 lần`). Đã sửa thành `9.8723` (`1339.3 lần`) và quét toàn repo xác nhận 0 sót | **PASSED** |
| **2026-11-28** | Tạo bộ slide & bộ tài liệu `/docs` | Tạo `slides_vlm_evolution.html` (12 slides, 11/11 ảnh hợp lệ) và bổ sung bộ tài liệu chuẩn `data.md`, `model.md`, `training.md`, `evaluation.md`, `demo.md`, `plan-progress-status.md`, `monitors_diagram.md`, `audit_log.md` | **PASSED** |

---

## 2. Kết quả Kiểm thử Sau cùng (Verification Snapshot)

- **Thực thi toàn trình Notebook:** `python -m jupyter nbconvert --to notebook --execute --inplace notebook/VLM_Topic1.ipynb` $\to$ Thành công (0 lỗi).
- **Kiểm thử tự động:** `pytest -v tests/test_vlm.py` $\to$ **10/10 tests PASSED** (bao gồm `test_zero_emojis_and_icons`).
- **Kiểm tra liên kết nội bộ & hình ảnh:** Tất cả đường dẫn tương đối trong `docs/*.md`, `README.md` và `slides_vlm_evolution.html` đều hợp lệ trên đĩa.
