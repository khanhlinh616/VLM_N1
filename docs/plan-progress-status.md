# Kế hoạch & Trạng thái Tiến độ (Plan & Progress Status)

- **Tài liệu báo cáo chính:** [`VLM.md`](VLM.md)
- **Quy trình chuẩn áp dụng:** `Describe -> Generate -> Smoke Run -> Run -> Check/Verify` (theo [`rules.md`](../rules.md))
- **Ngày cập nhật:** 2026-11-28

---

## 1. Bảng Trạng thái Các Giai đoạn Thực hiện

| Giai đoạn (Pipeline) | Mục tiêu cụ thể | Thành phần thực hiện | Trạng thái | Kết quả xác minh |
| :--- | :--- | :--- | :---: | :--- |
| **1. Describe** | Xác định phạm vi Topic 1 (Dual Encoder CLIP) vs LVLM; chuẩn hóa đặc tả dữ liệu 40 ảnh & 10 queries | [`VLM.md`](VLM.md), [`data.md`](data.md), [`model.md`](model.md) | **DONE** | Đầy đủ đặc tả I/O, kiến trúc, công thức |
| **2. Generate** | Cài đặt module `CLIPDualEncoder`, `symmetric_infonce_loss`, bộ nạp dataset, script chạy và Notebook 31 cells | [`src/topic1_clip.py`](../src/topic1_clip.py), [`src/topic1_dataset.py`](../src/topic1_dataset.py), [`notebook/VLM_Topic1.ipynb`](../notebook/VLM_Topic1.ipynb) | **DONE** | Code module hóa sạch, không lặp logic |
| **3. Smoke Run** | Kiểm thử đơn vị từng khối (`VisionEncoder`, `MLPProjector`, `extract_patches`, chuẩn hóa $L_2$, `symmetric_infonce_loss`) | [`tests/test_vlm.py`](../tests/test_vlm.py) | **DONE** | `10/10 passed` với `pytest` |
| **4. Run** | Chạy toàn trình pipeline xuất biểu đồ, JSON/CSV và thực thi lại toàn bộ Notebook từ đầu đến cuối | [`src/run_topic1_clip.py`](../src/run_topic1_clip.py), [`notebook/VLM_Topic1.ipynb`](../notebook/VLM_Topic1.ipynb) | **DONE** | 0 lỗi; tạo đủ 6 ảnh 300 DPI + `summary_metrics.json` + `retrieval_results.csv` |
| **5. Check / Verify** | Đối chiếu nhất quán số liệu giữa code, notebook và toàn bộ file `.md`; kiểm tra liên kết và quy tắc Zero Emoji | [`evaluation.md`](evaluation.md), [`audit_log.md`](audit_log.md), [`slides_vlm_evolution.html`](../slides_vlm_evolution.html) | **DONE** | 0 broken links; 0 emoji; số liệu khớp 100% |

---

## 2. Việc Tiếp theo (Future Improvements / TODO)
- Chạy đối chứng **Linear Probe** (Logistic Regression trên vector ảnh đóng băng của CLIP) so với trọng số Zero-Shot.
- Thử nghiệm tập ảnh vẽ chì / hoạt hình thực thụ (True Domain Shift) để đối chiếu với phép thử lệch phong cách văn bản (Strategy 4).
- Thử nghiệm nhãn đa nghĩa (*polysemy* như `"crane"`, `"boxer"`) để đo mức độ dịch chuyển Accuracy khi thay đổi prompt.
