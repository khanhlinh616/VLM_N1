# Topic 1: Vision-Language Models (VLMs) — Học biểu diễn và đối sánh ảnh–văn bản

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-yellow.svg)](https://huggingface.co/openai/clip-vit-base-patch32)
[![Tests Passing](https://img.shields.io/badge/Tests-10%2F10%20Passed-brightgreen.svg)](tests/test_vlm.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Dự án nghiên cứu, thực nghiệm và đánh giá chuyên sâu về **Vision-Language Models (VLMs)** theo đúng chuẩn đề cương **Topic 1**: tập trung vào **kiến trúc Mạng mã hóa kép (Dual Encoder / Bi-encoder)**, **Không gian biểu diễn chung (Shared Multimodal Space)** và **Học tương phản (Contrastive Learning - Symmetric InfoNCE Loss)** qua mô hình đại diện `openai/clip-vit-base-patch32`.

Toàn bộ thực nghiệm được đo đạc tự động trên tập dữ liệu chuẩn gồm **40 ảnh chụp thực tế** thuộc 8 danh mục và **10 câu truy vấn ground truth phân tầng**.

---

## 1. Truy cập nhanh Notebook Thực nghiệm Chính thức

Để theo dõi trực quan toàn bộ quy trình, bảng biểu và đồ thị phân tích mà không cần cài đặt môi trường cục bộ:

* **Xem trực tiếp trên nbviewer (khuyến nghị xem trực quan đầy đủ, không bị cắt trang):**  
  [Xem VLM_Topic1_Master.ipynb trên nbviewer](https://nbviewer.org/github/khanhlinh616/VLM_N1/blob/master/notebook/VLM_Topic1_Master.ipynb)
* **Mở và chạy trực tiếp trên Google Colab:**  
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/khanhlinh616/VLM_N1/blob/master/notebook/VLM_Topic1_Master.ipynb)
* **Tệp cục bộ trong kho mã nguồn:**  
  [`notebook/VLM_Topic1_Master.ipynb`](notebook/VLM_Topic1_Master.ipynb) (Đã lưu tĩnh 100% outputs của cả 31 cells, sẵn sàng xem offline).

---

## 2. Phân định Phạm vi Học thuật: Topic 1 (VLM Dual Encoder) vs. LVLM (Generative)

| Tiêu chí phân định | Topic 1: Vision-Language Models (Trọng tâm Đề tài) | Large Vision-Language Models (LVLM Mở rộng) |
| :--- | :--- | :--- |
| **Kiến trúc mạng lõi** | **Mạng mã hóa kép (Dual Encoder / Bi-encoder)**: Nhánh ảnh và nhánh văn bản độc lập song song. | **Kiến trúc kết hợp 3 khối**: Vision Encoder + Projection Connector + LLM Decoder. |
| **Mô hình đại diện** | **CLIP**, SigLIP, ALIGN | **LLaVA**, BLIP-2, MiniGPT-4, Qwen-VL |
| **Mục tiêu huấn luyện** | **Học tương phản (Contrastive Learning)** với hàm mất mát đối xứng Symmetric InfoNCE Loss. | Căn chỉnh đa tầng: Next-token prediction tự hồi quy và Visual Instruction Tuning. |
| **Định dạng đầu ra** | **Vector nhúng (Embeddings $\in \mathbb{R}^{512}$)**, Ma trận Cosine Similarity, Thứ hạng Top-K. | **Chuỗi token ngôn ngữ tự do** (sinh từng từ tự hồi quy Autoregressive Decoding). |
| **Tác vụ đặc trưng** | **Truy xuất hai chiều (Retrieval)**, Phân loại nhãn mở (Zero-shot Classification). | Hỏi đáp hình ảnh (Visual QA), Đọc hiểu hóa đơn chi tiết (OCR), Hội thoại đa vòng. |
| **Chỉ số đánh giá** | **Recall@K (R@1, R@5)**, Mean Reciprocal Rank (MRR), Top-1 Accuracy (%). | BLEU, ROUGE, CIDEr, Tỷ lệ ảo giác vật thể (POPE Benchmark). |

---

## 3. Cấu trúc Thư mục Dự án

```
VLM/
├── data/                                 Dữ liệu thực nghiệm đa phương thức
│   ├── dataset_topic1/                   Tập dữ liệu 40 ảnh chụp thực tế (Topic 1)
│   │   ├── images/                       40 file ảnh chụp .jpg (8 danh mục x 5 ảnh)
│   │   ├── metadata.json                 Metadata chi tiết 40 ảnh (id, filename, category, caption)
│   │   └── queries_ground_truth.json     10 câu truy vấn phân tầng (Easy, Medium, Hard/Distractor)
│   ├── patches/                          16 mẩu ảnh patch độc lập (16x16)
│   ├── patch_extraction_pipeline.png     Sơ đồ quy trình phân đoạn ảnh thành Patches
│   ├── sample_geometry.png               Ảnh mẫu hình học (hình tròn đỏ, tam giác xanh, hình vuông vàng)
│   ├── sample_geometry_64x64.png         Ảnh hình học chuẩn hóa 64x64 dùng chia Patch
│   ├── sample_receipt.png                Ảnh mẫu hóa đơn thanh toán (DocVQA / Thử nghiệm biên)
│   └── sample_chart.png                  Ảnh mẫu biểu đồ doanh thu (ChartQA / Thử nghiệm biên)
├── docs/                                 Tài liệu nghiên cứu và phản biện học thuật
│   ├── TOPIC1_REVIEW_QA.md               Báo cáo phản biện chuyên sâu 5 câu hỏi cốt lõi Topic 1
│   └── VLM.md                            Tài liệu nghiên cứu chuyên sâu (Phần I: Topic 1; Phần II: LVLM)
├── notebook/                             Notebook thực nghiệm tương tác có persisted output
│   └── VLM_Topic1_Master.ipynb           SỔ TAY CHÍNH THỨC: Hợp nhất toàn trình 31 cells chuẩn học thuật
├── output/                               Kết quả và đo lường định lượng
│   ├── topic1/                           6 biểu đồ trực quan 300 DPI, CSV và JSON đo lường Topic 1
│   │   ├── similarity_matrix_3x3.png     Ma trận Cosine Similarity 3x3 giữa ảnh và mô tả
│   │   ├── contrastive_batch_matrix.png  Ma trận 8x8 Contrastive Learning và InfoNCE Loss
│   │   ├── embedding_space_2d.png        Chiếu không gian biểu diễn chung 512d về 2D (PCA)
│   │   ├── zero_shot_prompt_sensitivity.png Biểu đồ độ nhạy Prompt 4 panel (Acc, Sim, Conf, Margin)
│   │   ├── retrieval_top5_grid.png       Lưới hiển thị Top-5 ảnh truy xuất cho câu mô tả
│   │   ├── error_analysis_cases.png      Đối sánh song song Top-1 sai vs Ground Truth đúng
│   │   ├── retrieval_results.csv         Bảng chi tiết 10 truy vấn (Hit@1, Hit@5, MRR)
│   │   └── summary_metrics.json          Tệp JSON tổng hợp toàn bộ số liệu đo lường
│   ├── vlm_experiment_results.csv        Bảng dữ liệu thực nghiệm điều hành LVLM
│   └── vlm_benchmark_results.csv         Bảng dữ liệu đo lường POPE Benchmark
├── src/                                  Gói mã nguồn thực thi độc lập
│   ├── __init__.py                       Khởi tạo package và export các module cốt lõi
│   ├── topic1_clip.py                    Dual Encoder CLIP ViT-B/32, InfoNCE Loss, Retrieval, Zero-shot
│   ├── topic1_dataset.py                 Bộ nạp, cache và kiểm tra tính toàn vẹn 40 ảnh thực tế
│   ├── run_topic1_clip.py                Script tự động chạy toàn trình thí nghiệm Topic 1 và xuất biểu đồ
│   ├── vlm_model.py                      Kiến trúc RealisticMiniVLM, VisionEncoder, MLPProjector
│   ├── vlm_utils.py                      Tiện ích trích xuất patch, LoRALinear, POPE benchmark
│   └── run_vlm_experiment.py             Script thực nghiệm suy luận tự hồi quy LVLM
├── tests/
│   └── test_vlm.py                       Bộ 10 unit test tự động (Code chạy, Test passed, Zero Emojis)
├── requirements.txt                      Danh mục phụ thuộc môi trường
├── slides.html                           Bản trình chiếu slide trực quan 16:9
├── VLM PPTX.pptx                         Slide PowerPoint thuyết trình
└── README.md                             Tài liệu tổng quan dự án
```

---

## 4. Kết quả Thực nghiệm Định lượng Topic 1

Tất cả các số liệu dưới đây được đo lường tự động từ mô hình pretrained `openai/clip-vit-base-patch32` trên tập **40 ảnh chụp thực tế** thuộc đúng 8 danh mục chuẩn (`beach`, `bicycle`, `car`, `cat`, `dog`, `guitar`, `mountain`, `pizza`) và **10 câu truy vấn ground truth** phân tầng độ khó:

### a. Bảng tổng hợp chỉ số hiệu năng (trích xuất từ `output/topic1/summary_metrics.json`):

| Nhóm tác vụ / Chỉ số | Giá trị thực nghiệm | Ghi chú kỹ thuật |
| :--- | :---: | :--- |
| **Không gian nhúng ($D$)** | **512 chiều** | Đã chuẩn hóa $L_2$ ($\|e\|_2 = 1.0$), tổng tham số ~151.3M |
| **Hệ số tỷ lệ Logit (`logit_scale`)** | **100.0** | Nhiệt độ Softmax tương ứng $\tau = 0.01$ |
| **InfoNCE Loss (Khớp đúng)** | **0.0074** | Đo trên batch 8 mẫu đại diện 8 danh mục ($I \to T$: 0.0035, $T \to I$: 0.0112) |
| **InfoNCE Loss (Xáo trộn nhãn)** | **4.1481** | Mất căn chỉnh ngữ nghĩa, bị phạt gấp 560 lần so với cặp đúng |
| **Truy xuất Text-to-Image (R@1)** | **70.0%** (7/10) | 7/10 câu truy vấn tìm thấy đúng ảnh mục tiêu ở Top-1 |
| **Truy xuất Text-to-Image (R@5)** | **100.0%** (10/10) | 100% câu truy vấn tìm thấy ảnh mục tiêu trong Top-5 |
| **Mean Reciprocal Rank (T2I MRR)** | **0.8250** | Trung bình nghịch đảo thứ hạng ở mức cao |
| **Truy xuất Image-to-Text (R@1)** | **37.5%** (15/40) | 15/40 ảnh tìm thấy câu mô tả gốc ở Top-1 |
| **Truy xuất Image-to-Text (R@5)** | **97.5%** (39/40) | 39/40 ảnh tìm thấy câu mô tả gốc trong Top-5 |
| **Mean Reciprocal Rank (I2T MRR)** | **0.5517** | Phản ánh tính đa dạng trong câu chữ mô tả cùng chủ đề |

### b. Đo đạc độ nhạy Prompt (Prompt Sensitivity Analysis) qua 4 chiến lược:

| Chiến lược Prompt | Khuôn mẫu Prompt | Top-1 Acc | Mean Top-1 Sim | Softmax Conf. | Cosine Margin | Nhận xét học thuật |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Strategy 1: Raw** | `"{cls}"` | **100.0%** | **0.2684** | **98.74%** | **0.0634** | Thiếu ngữ cảnh phân phối huấn luyện WIT 400M. |
| **Strategy 2: Template** | `"a photo of a {cls}."` | **100.0%** | **0.2833** | **99.46%** | **0.0719** | Căn chỉnh vào dạng câu mô tả tự nhiên; biên phân cách tăng +13.4%. |
| **Strategy 3: Ensemble** | Trung bình 7 prompts | **100.0%** | **0.2849** | **99.56%** | **0.0752** | Khử nhiễu ngữ nghĩa; độ tự tin cao nhất và biên phân cách tăng +18.6%. |
| **Strategy 4: Domain-Shift** | `"sketch of a {cls}."` | **100.0%** | **0.2358** | **99.40%** | **0.0779** | **Cosine Sim sụt giảm mạnh (-17.2%)** do lệch miền phong cách phác thảo. |

*Thử nghiệm phân loại chi tiết (Fine-grained Sensitivity trên 5 ảnh Guitar):*  
Khi chuyển từ prompt chi tiết (`acoustic guitar`, `electric guitar`, `bass guitar`, `classical guitar`) sang prompt mơ hồ (`wooden musical instrument`, `modern electric musical gadget`, `generic string instrument`), nhãn dự đoán dịch chuyển từ `[0, 0, 1, 2, 1]` sang `[0, 0, 2, 2, 0]`, chứng minh rõ ràng sự nhạy cảm của không gian đặc trưng CLIP đối với văn phong mô tả.

### c. Bảng chi tiết 10 câu truy vấn Text-to-Image (`output/topic1/retrieval_results.csv`):

| Query ID | Mức độ | Câu truy vấn văn bản | Top-1 Image | Cosine Sim | Hit@1 | Top-5 Images | Hit@5 | Reciprocal Rank |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| **Q01** | Easy | a cute domestic dog outdoors | `img_dog_05` | 0.2866 | True | dog_05, dog_01, dog_03, dog_04, dog_02 | True | 1.00 |
| **Q02** | Easy | a feline domestic cat portrait | `img_cat_01` | 0.3084 | True | cat_01, cat_05, cat_02, cat_04, cat_03 | True | 1.00 |
| **Q03** | Easy | a hot baked pepperoni pizza with cheese | `img_pizza_05` | 0.3062 | True | pizza_05, pizza_01, pizza_04, pizza_02, pizza_03 | True | 1.00 |
| **Q04** | Easy | a high mountain peak landscape | `img_mountain_03` | 0.2867 | True | mountain_03, mountain_04, mountain_01, mountain_02, mountain_05 | True | 1.00 |
| **Q05** | Medium | a vintage bicycle parked against a wall | `img_bicycle_01` | 0.2943 | True | bicycle_01, bicycle_03, bicycle_05, bicycle_04, bicycle_02 | True | 1.00 |
| **Q06** | Medium | tropical beach with turquoise ocean water and sand | `img_beach_03` | 0.2826 | True | beach_03, beach_01, beach_04, beach_02, beach_05 | True | 1.00 |
| **Q07** | Medium | an acoustic wooden guitar resting indoors | `img_guitar_02` | 0.2972 | False | guitar_02, guitar_01, guitar_04, guitar_03, cat_02 | True | 0.50 |
| **Q08** | Hard | an electric guitar on stage under concert lights | `img_guitar_03` | 0.3272 | False | guitar_03, guitar_04, guitar_02, guitar_01, guitar_05 | True | 0.50 |
| **Q09** | Hard | a modern motor vehicle on open asphalt road | `img_car_01` | 0.2355 | True | car_01, car_02, car_03, car_05, car_04 | True | 1.00 |
| **Q10** | Hard | a mountain valley with clear reflection in lake water | `img_mountain_01` | 0.2648 | False | mountain_01, mountain_03, mountain_04, mountain_05, mountain_02 | True | 0.25 |

### d. Trực quan hóa tiêu biểu từ Pipeline Thực nghiệm:

| 1. Ma trận Cosine Similarity 3x3 | 2. Phân tích Độ nhạy Prompt 4 Panel |
| :---: | :---: |
| ![Ma trận Cosine Similarity 3x3](output/topic1/similarity_matrix_3x3.png) | ![Độ nhạy Prompt](output/topic1/zero_shot_prompt_sensitivity.png) |

| 3. Lưới hiển thị Kết quả Truy xuất Top-5 | 4. Đối sánh Lỗi Top-1 vs Ground Truth |
| :---: | :---: |
| ![Lưới Truy xuất Top-5](output/topic1/retrieval_top5_grid.png) | ![Phân tích Lỗi](output/topic1/error_analysis_cases.png) |

---

## 5. Hướng dẫn Cài đặt & Chạy Lệnh Tái hiện

### a. Khởi tạo môi trường
```bash
pip install -r requirements.txt
```

### b. Chạy toàn trình thí nghiệm Topic 1 (Tải dữ liệu, đánh giá CLIP, xuất biểu đồ)
```bash
# 1. Tải và kiểm tra tính toàn vẹn của 40 ảnh thực tế (chạy 1 lần, các lần sau tự động offline):
python -m src.topic1_dataset

# 2. Chạy toàn bộ pipeline đo đạc CLIP ViT-B/32, tính InfoNCE loss, truy xuất, zero-shot:
python -m src.run_topic1_clip
```
Toàn bộ biểu đồ độ phân giải cao 300 DPI và tệp số liệu JSON/CSV sẽ được lưu tự động trong thư mục `output/topic1/`.

### c. Chạy bộ kiểm thử tự động (Unit Tests)
```bash
pytest -v tests/test_vlm.py
```
Bộ 10 unit test kiểm tra toàn diện logic toán học chuẩn hóa L2, hàm mất mát InfoNCE, tính toán Recall, phân đoạn Patch, tính cô lập gradient LoRA và quy tắc không chứa emoji/icon (`test_zero_emojis_and_icons`).

---

## 6. Phần Mở rộng Đối chiếu Kiến trúc (Generative LVLM Extension)

Bên cạnh mô hình đối sánh Dual Encoder của Topic 1, dự án giữ nguyên hợp phần nghiên cứu mở rộng về mô hình đa phương thức tạo sinh (Large Vision-Language Model) nhằm làm rõ ranh giới kiến trúc:

### a. Phép thử biên với CLIP trên tài liệu chuyên dụng:
- **`sample_receipt.png` (Hóa đơn):** CLIP phân loại đúng thể loại hóa đơn (sim 0.2527), nhưng khi thử phân biệt số tiền in nhỏ ($45.50 vs $999.99), điểm tương đồng không chênh lệch (0.2359 vs 0.2511) $\to$ CLIP ở độ phân giải 224x224 không đọc được chữ in nhỏ.
- **`sample_geometry.png` (Hình học):** CLIP đạt sim 0.3337 cho prompt đúng màu và 0.3394 cho prompt đảo màu $\to$ CLIP gặp hiện tượng "túi từ" (Bag-of-Words), không ràng buộc được quan hệ thuộc tính.
- *Kết luận:* Cần đến kiến trúc Generative LVLM với Projection Connector và LLM Decoder để đọc hiểu chi tiết và sinh câu trả lời tự do.

### b. Kết quả đo lường thử nghiệm LVLM (`output/vlm_benchmark_results.csv`):

| Nhóm tác vụ | Số mẫu thử nghiệm | Số mẫu đúng | Tỷ lệ chính xác (%) | Dạng lỗi phổ biến |
| :--- | :---: | :---: | :---: | :--- |
| **1. Mô tả ảnh & VQA cơ bản** | 5 | 5 | **100.0%** | Không có lỗi nghiêm trọng |
| **2. Đọc tài liệu (DocVQA)** | 5 | 4 | **80.0%** | Ký tự số bị mờ ở biên ảnh |
| **3. Toán hình học & Biểu đồ** | 5 | 3 | **60.0%** | Nhầm lẫn tỷ lệ cột; sai phép tính trừ đa bước |
| **4. Kiểm tra bẫy ảo giác (POPE)** | 5 | 3 | **60.0%** | Đoán mò vật thể theo thói quen ngôn ngữ (Language Prior) |
| **TỔNG HỢP TOÀN BỘ** | **20** | **15** | **75.0%** | Phản ánh đúng năng lực thực tế của mô hình sinh tự hồi quy |

---

## 7. Tài liệu Tham khảo Học thuật

1. **Radford et al. (2021)** — *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. ICML 2021.
2. **Vaswani et al. (2017)** — *Attention Is All You Need*. NIPS 2017.
3. **Dosovitskiy et al. (2020)** — *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)*. ICLR 2021.
4. **Jia et al. (2021)** — *Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision (ALIGN)*. ICML 2021.
5. **Liu et al. (2023)** — *Visual Instruction Tuning (LLaVA)*. NeurIPS 2023.
6. **Alayrac et al. (2022)** — *Flamingo: a Visual Language Model for Few-Shot Learning*. NeurIPS 2022.
7. **Li et al. (2023)** — *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*. ICML 2023.
8. **Li et al. (2023)** — *Evaluating Object Hallucination in Large Vision-Language Models (POPE)*. EMNLP 2023.
9. **Bai et al. (2023)** — *Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond*. arXiv:2308.12966.
10. **Wang et al. (2024)** — *Qwen2-VL: To See the World More Clearly*. arXiv:2409.12191.
