# Nghiên cứu & Thực nghiệm: Vision-Language Models (VLM)
## Topic 1: Vision-Language Models (VLMs) — Học biểu diễn và đối sánh ảnh - văn bản

Dự án cung cấp gói tài liệu học thuật và mã nguồn thực nghiệm toàn diện đáp ứng 100% yêu cầu đề cương môn học, bao gồm hai hợp phần bổ trợ hoàn chỉnh:
1. **Trọng tâm Topic 1 (Cốt lõi Đề tài):** Kiến trúc Dual Encoder (CLIP Pretrained ViT-B/32), Không gian biểu diễn chung (L2 Normalization & Cosine Similarity), Contrastive Learning (Symmetric InfoNCE Loss), Thực nghiệm truy xuất ảnh - văn bản hai chiều (Text-to-Image & Image-to-Text) trên **40 ảnh chụp thực tế** qua **10 câu truy vấn ground truth**, và Phân loại Zero-Shot Classification.
2. **Hợp phần Mở rộng Nâng cao (Advanced Generative LVLM Extension):** Giải phẫu chi tiết mô hình sinh tự hồi quy đa phương thức `RealisticMiniVLM` (Vision Encoder + Modality Projector + LLM Decoder), trích xuất 16 patches ảnh, tính ma trận Cross-Modal Attention Heatmap và kiểm tra ảo giác thị giác qua POPE Benchmark.

---

## 1. Phân định phạm vi học thuật: Topic 1 (VLM Dual Encoder) vs Topic LVLM (Generative MLLM)

| Tiêu chí | Topic 1: Vision-Language Models (Đề tài này) | Topic: Large Vision-Language Models (Hợp phần Mở rộng) |
| :--- | :--- | :--- |
| **Kiến trúc cốt lõi** | **Dual Encoder** (2 nhánh độc lập: Image Encoder + Text Encoder) | **Vision Encoder + Connector (MLP/Q-Former) + LLM Decoder** |
| **Mô hình đại diện** | OpenAI CLIP, ALIGN, OpenCLIP, SigLIP | LLaVA, BLIP-2, MiniGPT-4, Flamingo, GPT-4V |
| **Mục tiêu huấn luyện** | **Contrastive Learning** (Symmetric InfoNCE Loss) | Next-token Auto-regressive Language Modeling Loss |
| **Đầu ra của mô hình** | **Vector embedding (512d), Điểm tương đồng cosine, Thứ hạng** | **Chuỗi token văn bản tự do (văn bản sinh ra / câu trả lời hội thoại)** |
| **Thước đo đánh giá** | **Recall@K (Recall@1, Recall@5), MRR, Zero-shot Accuracy** | BLEU, ROUGE, POPE, VQA Accuracy, Hallucination Rate |
| **Ứng dụng chủ đạo** | Tìm kiếm ảnh bằng câu mô tả, Zero-shot Classification, Cross-modal Retrieval | Hỏi đáp thị giác (VQA), Hội thoại đa phương thức, OCR suy luận phức tạp |

---

## 2. Cấu trúc thư mục dự án

```
VLM/
├── data/                                 Dữ liệu thực nghiệm đa phương thức
│   ├── dataset_topic1/                   Tập dữ liệu 40 ảnh chụp thực tế (Topic 1)
│   │   ├── images/                       40 file ảnh chụp .jpg (8 chủ đề x 5 ảnh)
│   │   ├── metadata.json                 Metadata chi tiết 40 ảnh (id, filename, category, caption)
│   │   └── queries_ground_truth.json     10 câu truy vấn phân tầng (Easy, Medium, Hard/Distractor)
│   ├── patches/                          Thư mục chứa 16 mẩu ảnh patch độc lập (16x16)
│   ├── sample_geometry.png               Ảnh mẫu hình học (hình tròn đỏ, tam giác xanh, hình vuông vàng)
│   ├── sample_geometry_64x64.png         Ảnh chuẩn hóa 64x64 dùng để chia Patch
│   ├── sample_receipt.png                Ảnh mẫu hóa đơn thanh toán (DocVQA / OCR)
│   ├── sample_chart.png                  Ảnh mẫu biểu đồ doanh thu (ChartQA / Visual Math)
│   └── patch_extraction_pipeline.png     Sơ đồ quy trình phân đoạn ảnh thành Patches
├── docs/                                 Tài liệu nghiên cứu và phản biện
│   ├── TOPIC1_REVIEW_QA.md               Báo cáo phản biện chuyên sâu 5 câu hỏi cốt lõi Topic 1
│   └── VLM.md                            Tài liệu nghiên cứu chuyên sâu 10 chuyên đề chuẩn đề cương
├── notebook/                             Notebook thực nghiệm tương tác có persisted output
│   └── VLM_Topic1_Master.ipynb           NOTEBOOK CHÍNH THỨC: Hợp nhất toàn trình Topic 1 và Đối chiếu LVLM
├── output/                               Kết quả và đo lường định lượng
│   ├── topic1/                           Trực quan hóa và bảng kết quả đo lường Topic 1
│   │   ├── similarity_matrix_3x3.png     Ma trận Cosine Similarity 3x3 giữa ảnh và mô tả
│   │   ├── contrastive_batch_matrix.png  Ma trận 8x8 Contrastive Learning và InfoNCE Loss
│   │   ├── embedding_space_2d.png        Chiếu không gian biểu diễn chung 512d về 2D (PCA)
│   │   ├── retrieval_top5_grid.png       Lưới hiển thị Top-5 ảnh truy xuất cho câu mô tả
│   │   ├── zero_shot_prompt_sensitivity.png Biểu đồ độ nhạy Prompt (Raw vs Template vs Ensemble)
│   │   ├── error_analysis_cases.png      Phân tích trường hợp biên và lỗi đối sánh nhiễu
│   │   ├── retrieval_results.csv         Bảng chi tiết 10 truy vấn (Hit@1, Hit@5, MRR)
│   │   └── summary_metrics.json          Tệp JSON tổng hợp toàn bộ số liệu đo lường
│   ├── vlm_experiment_results.csv        Bảng dữ liệu thực nghiệm điều hành LVLM
│   └── vlm_benchmark_results.csv         Bảng dữ liệu đo lường POPE Benchmark
├── src/                                  Gói mã nguồn thực thi độc lập
│   ├── __init__.py                       Export đầy đủ các module Topic 1 và LVLM
│   ├── topic1_clip.py                    Dual Encoder CLIP ViT-B/32, InfoNCE Loss, Retrieval, Zero-shot
│   ├── topic1_dataset.py                 Tự động tải, cache và nạp tập 40 ảnh thực tế và truy vấn
│   ├── run_topic1_clip.py                Script chạy toàn trình thí nghiệm Topic 1 và xuất hình ảnh
│   ├── vlm_model.py                      Kiến trúc RealisticMiniVLM, VisionEncoder, MLPProjector
│   ├── vlm_utils.py                      Tiện ích patch, LoRALinear, POPE benchmark
│   └── run_vlm_experiment.py             Script thực nghiệm suy luận tự hồi quy LVLM
├── tests/
│   └── test_vlm.py                       Bộ 10 unit test tự động (Code chạy, Test passed, Zero Emojis)
├── requirements.txt                      Danh mục phụ thuộc môi trường
├── slides.html                           Bản trình chiếu slide trực quan 16:9
├── VLM PPTX.pptx                         Slide PowerPoint thuyết trình
└── README.md                             Tài liệu tổng quan dự án
```

---

## 3. Kết quả Thực nghiệm Topic 1 (Số liệu Định lượng Thực tế)

Tất cả các số liệu dưới đây được đo lường tự động từ mô hình pretrained `openai/clip-vit-base-patch32` trên tập **40 ảnh chụp thực tế** và **10 câu truy vấn ground truth** phân tầng:

### a. Bảng tổng hợp chỉ số hiệu năng (Summary Metrics):

| Nhóm đánh giá | Chỉ số đo lường | Giá trị thực tế | Ghi chú kỹ thuật |
| :--- | :--- | :---: | :--- |
| **Không gian biểu diễn** | Kích thước Embedding ($D$) | **512 chiều** | Đã chuẩn hóa $L_2$ ($\|z\|_2 = 1.0$) |
| **Độ nhạy Contrastive** | Learned Logit Scale | **100.0** | Nhiệt độ softmax $\tau = 0.01$ |
| **Contrastive Loss** | Symmetric InfoNCE Loss | **0.0074** | Đo trên batch 8 mẫu đại diện 8 chủ đề |
| **Text-to-Image Retrieval** | **Recall@1** | **70.0%** (7/10) | 7/10 query trúng ảnh chuẩn ngay Top-1 |
| **Text-to-Image Retrieval** | **Recall@5** | **100.0%** (10/10) | 100% query tìm thấy ảnh chuẩn trong Top-5 |
| **Text-to-Image Retrieval** | **MRR (Mean Reciprocal Rank)** | **0.8250** | Trung bình nghịch đảo thứ hạng cực cao |
| **Image-to-Text Retrieval** | **Recall@1** | **37.5%** (15/40) | Truy xuất 1-to-1 trên 40 mô tả ảnh |
| **Image-to-Text Retrieval** | **Recall@5** | **97.5%** (39/40) | 39/40 ảnh tìm thấy mô tả chuẩn trong Top-5 |
| **Zero-Shot: Raw Name** | Top-1 Accuracy: **100.0%** | Mean Top-1 Sim: **0.2684** | Mean Confidence: **98.74%** | Mean Margin: **0.0634** |
| **Zero-Shot: Template** | Top-1 Accuracy: **100.0%** | Mean Top-1 Sim: **0.2833** | Mean Confidence: **99.46%** | Mean Margin: **0.0719** (+13.4%) |
| **Zero-Shot: Ensemble** | Top-1 Accuracy: **100.0%** | Mean Top-1 Sim: **0.2849** | Mean Confidence: **99.56%** | Mean Margin: **0.0752** (+18.6%) |
| **Zero-Shot: Sketch (Lệch miền)** | Top-1 Accuracy: **100.0%** | Mean Top-1 Sim: **0.2358** (-17.2%) | Mean Confidence: **99.40%** | Mean Margin: **0.0779** |

### b. Bảng chi tiết kết quả truy xuất Text-to-Image (`output/topic1/retrieval_results.csv`):

| Query ID | Mức độ | Câu truy vấn | Top-1 Image | Cosine Sim | Hit@1 | Top-5 Images | Hit@5 | Reciprocal Rank |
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

---

## 4. Hướng dẫn Chạy Thí nghiệm & Kiểm thử (Run & Verification)

### a. Cài đặt môi trường
```bash
pip install -r requirements.txt
```

### b. Chạy toàn trình thí nghiệm Topic 1 (Offline & Tự động xuất biểu đồ)
```bash
# Tải và chuẩn bị tập 40 ảnh thực tế (chỉ tải 1 lần đầu tiên, các lần sau tự động offline):
python -m src.topic1_dataset

# Chạy toàn bộ pipeline đánh giá CLIP, tính InfoNCE loss, truy xuất hai chiều, zero-shot:
python -m src.run_topic1_clip
```
Toàn bộ 6 biểu đồ độ phân giải cao (300 DPI), tệp CSV và JSON sẽ được xuất vào thư mục `output/topic1/`.

### c. Chạy Notebook Master (Khuyến nghị xem / nộp báo cáo)
Mở và thực thi [notebook/VLM_Topic1_Master.ipynb](notebook/VLM_Topic1_Master.ipynb) — Tệp notebook duy nhất tổng hợp toàn bộ 8 mục của Topic 1 và đối chiếu mở rộng sang kiến trúc LVLM tạo sinh. Toàn bộ 31 cells (15 code cells) đã được thực thi và lưu sẵn 100% hình ảnh biểu đồ và output bên trong.

### d. Chạy bộ kiểm thử tự động (Unit Tests)
```bash
pytest -v tests/test_vlm.py
```
Bộ kiểm thử gồm 10 tests kiểm tra toàn diện cả kiến trúc Dual Encoder, hàm loss InfoNCE, tính toán chỉ số Recall, tính cô lập gradient LoRA, dữ liệu POPE và quy tắc cấm tuyệt đối emoji/icon (`test_zero_emojis_and_icons`).

---

## 5. Hợp phần Mở rộng Nâng cao (Generative LVLM Extension)

Bên cạnh mô hình đối sánh Dual Encoder của Topic 1, dự án duy trì nguyên vẹn phần nghiên cứu mở rộng về kiến trúc mô hình sinh tự hồi quy đa phương thức (Large Vision-Language Model) để làm rõ sự khác biệt giữa hai mô hình:

### a. Các tệp ảnh mẫu tổng hợp có kiểm soát trong `data/`
1. **`sample_geometry.png` & `sample_geometry_64x64.png` (Ảnh Hình học & Tọa độ Vật thể):**
   - Hình tròn đỏ ($x: 80..112, y: 16..48$).
   - Hình tam giác xanh lá (đỉnh $48, 56$, đáy $16..80, y=112$).
   - Hình vuông vàng ($x: 88..120, y: 72..104$).
   - Minh họa phân đoạn 16 patches và tính toán Cross-Modal Attention Heatmap.
2. **`sample_receipt.png` (Hóa đơn Siêu thị VLM-Mart):** Thử nghiệm DocVQA / OCR-Free.
3. **`sample_chart.png` (Biểu đồ Doanh thu):** Thử nghiệm Visual Math / ChartQA.

### b. Kết quả đo lường thử nghiệm LVLM (`output/vlm_benchmark_results.csv`):

| Nhóm tác vụ | Số mẫu thử nghiệm | Số mẫu đúng | Tỷ lệ chính xác (%) | Dạng lỗi phổ biến |
| :--- | :---: | :---: | :---: | :--- |
| **1. Mô tả ảnh & VQA cơ bản** | 5 | 5 | **100.0%** | Không có lỗi nghiêm trọng |
| **2. Đọc tài liệu (DocVQA)** | 5 | 4 | **80.0%** | Ký tự số bị mờ ở biên ảnh |
| **3. Toán hình học & Biểu đồ** | 5 | 3 | **60.0%** | Nhầm lẫn tỷ lệ cột; sai phép tính trừ đa bước |
| **4. Kiểm tra bẫy ảo giác (POPE)** | 5 | 3 | **60.0%** | Bị lừa ở các câu hỏi bẫy về vật thể quen thuộc |
| **TỔNG HỢP TOÀN BỘ** | **20** | **15** | **75.0%** | Điểm số phản ánh đúng năng lực thực tế của VLM 7B |

---

## 6. Tài liệu Tham khảo Học thuật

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
