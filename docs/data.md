# Đặc tả Dữ liệu Dự án (Data Specification)

- **Tài liệu báo cáo chính:** [`VLM.md`](VLM.md)
- **Module quản lý dữ liệu:** [`src/topic1_dataset.py`](../src/topic1_dataset.py), [`src/vlm_utils.py`](../src/vlm_utils.py)
- **Ngày cập nhật:** 2026-11-28

---

## 1. Tập dữ liệu chính Topic 1 (`data/dataset_topic1/`)

Tập dữ liệu thực nghiệm cốt lõi gồm **40 ảnh chụp thực tế** (`.jpg`) phân bố đều trên **8 danh mục**, được tải, kiểm tra tính toàn vẹn và lưu cục bộ qua hàm `ensure_topic1_dataset()` và `load_topic1_dataset()`.

| Thành phần | Đường dẫn | Quy mô / Định dạng | Mô tả chi tiết |
| :--- | :--- | :---: | :--- |
| **Kho ảnh thực tế** | [`data/dataset_topic1/images/`](../data/dataset_topic1/images/) | 40 tệp `.jpg` | 8 danh mục x 5 ảnh/danh mục: `beach`, `bicycle`, `car`, `cat`, `dog`, `guitar`, `mountain`, `pizza` |
| **Metadata ảnh** | [`data/dataset_topic1/metadata.json`](../data/dataset_topic1/metadata.json) | 40 bản ghi JSON | Chứa `image_id`, `filename`, `category`, `source_caption`, `file_path` |
| **Truy vấn Ground Truth** | [`data/dataset_topic1/queries_ground_truth.json`](../data/dataset_topic1/queries_ground_truth.json) | 10 truy vấn JSON | Phân tầng độ khó: Easy (`Q01–Q04`), Medium (`Q05–Q07`), Hard (`Q08–Q10`) |

### Phân tầng 10 câu truy vấn chuẩn (`queries_ground_truth.json`)
- **Mức Easy (`Q01–Q04`):** Mô tả trực diện thực thể chính (`dog`, `cat`, `pizza`, `mountain`), 5 ảnh đúng/truy vấn.
- **Mức Medium (`Q05–Q07`):** Bổ sung thuộc tính bối cảnh/chất liệu (`vintage bicycle`, `tropical beach`, `acoustic wooden guitar`), 2–4 ảnh đúng/truy vấn.
- **Mức Hard / Distractor (`Q08–Q10`):** Chứa bối cảnh gây nhiễu hoặc quan hệ không gian phức tạp (`electric guitar under concert lights`, `modern motor vehicle on asphalt`, `mountain valley with lake reflection`), 1–3 ảnh đúng/truy vấn.

---

## 2. Dữ liệu Phép thử biên & Minh họa Patches (`data/`)

Ngoài 40 ảnh chụp tự nhiên, thư mục [`data/`](../data/) chứa các ảnh tổng hợp/tài liệu để kiểm chứng giới hạn của CLIP (Ô 27 trong [`VLM_Topic1.ipynb`](../notebook/VLM_Topic1.ipynb)) và minh họa kiến trúc LVLM:

| Tệp dữ liệu | Kích thước / Số lượng | Mục đích sử dụng |
| :--- | :---: | :--- |
| [`data/sample_receipt.png`](../data/sample_receipt.png) | Ảnh hóa đơn mẫu | Thử nghiệm phân loại tài liệu và giới hạn OCR số tiền (`$45.50` vs `$999.99`) |
| [`data/sample_chart.png`](../data/sample_chart.png) | Ảnh biểu đồ cột mẫu | Thử nghiệm phân loại tài liệu và giới hạn đọc nhãn trục/độ cao cột (`Q4=90` vs `Q1=90`) |
| [`data/sample_geometry.png`](../data/sample_geometry.png) | Ảnh hình học (tròn đỏ, tam giác xanh, vuông vàng) | Kiểm tra lỗi ràng buộc thuộc tính *Bag-of-Words* |
| [`data/sample_geometry_64x64.png`](../data/sample_geometry_64x64.png) | Ảnh chuẩn hóa `64x64` | Đầu vào cho `VisionEncoder` (`RealisticMiniVLM`) và hàm `extract_patches(..., patch_size=16)` |
| [`data/patches/`](../data/patches/) | 16 ảnh `16x16` | 16 mẩu patch rời cắt từ lưới $4 \times 4$ của ảnh hình học |
| [`data/patch_extraction_pipeline.png`](../data/patch_extraction_pipeline.png) | Sơ đồ trực quan | Minh họa quy trình cắt ảnh thành patches và ánh xạ positional embedding |

---

## 3. Quy trình Tiền xử lý Dữ liệu (Preprocessing)

1. **Nhánh Thị giác CLIP (`CLIPProcessor`):**
   - Resize/Center-crop ảnh về kích thước cố định `224 x 224 x 3` (RGB).
   - Chuẩn hóa pixel theo thống kê CLIP (`mean ≈ [0.4815, 0.4578, 0.4082]`, `std ≈ [0.2686, 0.2613, 0.2758]`).
   - Chia thành lưới $7 \times 7 = 49$ patches kích thước `32 x 32`.
2. **Nhánh Ngôn ngữ CLIP (`CLIPProcessor` BPE Tokenizer):**
   - Tách từ con (subword) theo thuật toán Byte-Pair Encoding (từ điển 49.408 tokens).
   - Thêm token `[SOS]` ở đầu và `[EOS]` ở cuối, `padding=True`, `truncation=True` (tối đa 77 tokens).
3. **Nhánh Mở rộng LVLM (`RealisticMiniVLM`):**
   - Ảnh `64 x 64 x 3` được chia lưới $4 \times 4 = 16$ patches `16 x 16` qua `Conv2d` (`kernel_size=16, stride=16`).
   - Văn bản tiếng Việt được ánh xạ qua từ điển `VOCAB` bằng `text_to_ids()` trong [`src/vlm_utils.py`](../src/vlm_utils.py).
