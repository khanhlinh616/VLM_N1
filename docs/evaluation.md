# Kết quả Đánh giá Thực nghiệm (Evaluation Report)

- **Tài liệu báo cáo chính:** [`VLM.md`](VLM.md)
- **Nguồn số liệu gốc:** [`output/topic1/summary_metrics.json`](../output/topic1/summary_metrics.json), [`output/topic1/retrieval_results.csv`](../output/topic1/retrieval_results.csv)
- **Ngày cập nhật:** 2026-11-28

---

## 1. Đánh giá Phân loại Zero-Shot (40 ảnh / 8 danh mục — Mục 6)

| Chiến lược Prompt | Khuôn mẫu Prompt | Accuracy | Mean Top-1 Sim | Softmax Conf. | Cosine Margin |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Strategy 1: Raw** | `"{cls}"` | **100.0%** | `0.2684` | `98.74%` | `0.0634` |
| **Strategy 2: Template** | `"a photo of a {cls}."` | **100.0%** | `0.2833` | `99.46%` | `0.0719` (+13.4%) |
| **Strategy 3: Ensemble** | Trung bình 7 prompts | **100.0%** | `0.2849` | `99.56%` | `0.0752` (+18.6%) |
| **Strategy 4: Sketch** | `"a black and white sketch of a {cls}."` *(trên 40 ảnh thật)* | **100.0%** | `0.2358` (-17.2%) | `99.40%` | `0.0779` |

*Ghi chú:* Trên 8 lớp tách biệt rõ ràng, cả 4 chiến lược đều đạt 100% Accuracy. Thí nghiệm chứng minh sự thay đổi của điểm tương đồng tuyệt đối và biên phân cách (Margin) theo cấu trúc prompt; Strategy 4 cô lập tác động của lệch phong cách văn bản trên cùng tập 40 ảnh thật.

---

## 2. Đánh giá Truy xuất Hai chiều (Mục 7)

| Chiều truy xuất | Quy mô đánh giá | Recall@1 (Hit@1) | Recall@5 (Hit@5) | MRR |
| :--- | :---: | :---: | :---: | :---: |
| **Text-to-Image (T2I)** | 10 truy vấn -> 40 ảnh | **70.0%** (7/10) | **100.0%** (10/10) | **0.8250** |
| **Image-to-Text (I2T)** | 40 ảnh -> 40 source captions | **37.5%** (15/40) | **97.5%** (39/40) | **0.5517** |

### Phân tích 3 ca truy vấn không đạt Hit@1 (T2I)
1. **`Q07` ("an acoustic wooden guitar resting indoors", Medium):** Top-1 trả về `img_guitar_02` (`0.2972`) thay vì `img_guitar_01` (Rank 2, `0.2921`, RR=`0.50`). Từ khóa `"guitar"` lấn át tính từ `"acoustic wooden"`.
2. **`Q08` ("an electric guitar on stage under concert lights", Hard):** Top-1 trả về `img_guitar_03` (`0.3272`) thay vì `img_guitar_04` / `img_guitar_02` (RR=`0.50`). Ánh đèn vàng trong nhà gây tương quan giả với `"concert lights"`.
3. **`Q10` ("a mountain valley with clear reflection in lake water", Hard):** Top-1 trả về `img_mountain_01` (`0.2648`) thay vì `img_mountain_05` (Rank 4, `0.2520`, RR=`0.25`). Mô hình ưu tiên đỉnh núi đá sắc nét hơn quan hệ phản chiếu mặt nước.

---

## 3. Đánh giá Phép thử biên (Boundary Tests — Ô 27)

1. **Phân loại thể loại tài liệu (biên phân cách sát nút):**
   - Hóa đơn (`sample_receipt.png`): `0.2527` vs `0.2501` (chênh `0.0026`)
   - Biểu đồ (`sample_chart.png`): `0.2569` vs `0.2280` (chênh `0.0289`)
   - Hình học (`sample_geometry.png`): `0.2586` vs `0.2572` (chênh `0.0014`)
2. **OCR hóa đơn (`sample_receipt.png`):** Số tiền đúng `$45.50` (`0.2359`) thấp hơn số tiền bịa `$999.99` (`0.2511`) $\to$ thất bại OCR chữ nhỏ ở `224x224`.
3. **Đọc biểu đồ (`sample_chart.png`):** Mô tả đúng `Q4=90` (`0.2655`) thấp hơn mô tả sai `Q1=90` (`0.2699`) $\to$ không đối chiếu được nhãn trục với chiều cao cột.
4. **Ràng buộc thuộc tính (`sample_geometry.png`):** Mô tả đúng (`0.3235`) gần bằng mô tả đảo màu (`0.3243`) $\to$ lỗi túi từ (*Bag-of-Words*).

---

## 4. Kiểm thử Tự động (Unit & Integration Tests)

- Bộ kiểm thử [`tests/test_vlm.py`](../tests/test_vlm.py): **10/10 tests PASSED** (kiểm tra `VisionEncoder`, `MLPProjector`, `RealisticMiniVLM`, `extract_patches`, `test_zero_emojis_and_icons`, `LoRALinear`, dữ liệu POPE, chuẩn hóa $L_2$ & Cosine Similarity, `symmetric_infonce_loss`, tính `Recall@K` & `MRR`).
