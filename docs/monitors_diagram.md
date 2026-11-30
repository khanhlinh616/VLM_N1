# Sơ đồ Giám sát Kiến trúc & Luồng Kiểm chứng (Monitors Diagram)

- **Tài liệu báo cáo chính:** [`VLM.md`](VLM.md)
- **Ngày cập nhật:** 2026-11-28

---

## 1. Luồng Xử lý & Giám sát Dữ liệu Hệ thống VLM (Topic 1 + Mở rộng LVLM)

```mermaid
flowchart TD
    D1["data/dataset_topic1/ (40 anh that + 10 queries)"] --> L["src/topic1_dataset.py: load_topic1_dataset()"]
    L --> E["src/topic1_clip.py: CLIPDualEncoder (ViT-B/32)"]
    E --> V["Vision Branch: 224x224 -> 49 patches + CLS -> [B, 512] L2"]
    E --> T["Text Branch: BPE -> 12-layer Transformer -> [EOS] -> [M, 512] L2"]
    V --> S["Cosine Similarity Matrix: E_I @ E_T^T (x logit_scale 100.0)"]
    T --> S
    S --> M1["InfoNCE Loss (Aligned: 0.0074 vs Shuffled: 9.8723)"]
    S --> M2["Zero-Shot 4 chien luoc (Acc 100%, Margin +18.6%)"]
    S --> M3["Retrieval T2I (R@1=70%, R@5=100%) & I2T (R@1=37.5%, R@5=97.5%)"]
    S --> B["Boundary Tests (Receipt OCR, ChartQA, Geometry BoW)"]
    B -->|Gioi han CLIP| LVLM["Mo rong LVLM: RealisticMiniVLM (VisionEncoder + MLPProjector + LLM Decoder)"]
```

---

## 2. Luồng Kiểm soát Chất lượng (Describe - Generate - Smoke Run - Run - Check)

```mermaid
flowchart LR
    A["Describe: data.md, model.md, VLM.md"] --> B["Generate: src/ + VLM_Topic1.ipynb"]
    B --> C["Smoke Run: pytest tests/test_vlm.py (10/10)"]
    C --> D["Run: run_topic1_clip.py + nbconvert --execute"]
    D --> E["Output: summary_metrics.json + retrieval_results.csv + 6 PNGs"]
    E --> F["Check: Doi chieu so lieu, kiem tra link & Zero Emoji"]
    F -->|Pass 100%| G["Audit Log & Git Commit"]
```

---

## 3. Các Điểm Giám sát Tự động (Automated Verification Gates)

1. **Kiểm tra tính toàn vẹn dữ liệu (`ensure_topic1_dataset`):** Xác nhận đủ 40 ảnh hợp lệ, 8 danh mục và 10 câu truy vấn trước khi suy luận.
2. **Kiểm tra tái lập số liệu (`torch.roll`):** Dùng hoán vị vòng tròn cố định cho Shuffled InfoNCE Loss để kết quả luôn cố định tại **9.8723** (gấp **1339.3 lần**).
3. **Kiểm tra mã nguồn & tài liệu (`tests/test_vlm.py`):**
   - `test_dual_encoder_normalization_and_similarity`, `test_contrastive_loss_properties`, `test_retrieval_recall_computation`.
   - `test_zero_emojis_and_icons`: Quét toàn bộ `.py`, `.md`, `.ipynb`, `.json`, `.html` đảm bảo không chứa emoji hay pictograph.
4. **Kiểm tra liên kết nội bộ & ảnh nhúng:** Xác minh 100% đường dẫn tương đối trong `README.md`, `docs/*.md` và `slides_vlm_evolution.html` trỏ tới tệp tồn tại thực tế.
