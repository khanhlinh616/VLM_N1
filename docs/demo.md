# Hướng dẫn Trình diễn Demo (Demo Guide)

- **Tài liệu báo cáo chính:** [`VLM.md`](VLM.md)
- **Notebook chính thức:** [`notebook/VLM_Topic1.ipynb`](../notebook/VLM_Topic1.ipynb)
- **Slide trình chiếu:** [`slides_vlm_evolution.html`](../slides_vlm_evolution.html)
- **Ngày cập nhật:** 2026-11-28

---

## 1. Cấu trúc Trình diễn trên Notebook (`notebook/VLM_Topic1.ipynb`)

Notebook gồm **31 cells** đã lưu sẵn 100% outputs (biểu đồ và bảng số liệu), chia theo trình tự trình bày từ trên xuống dưới:

| Phân đoạn | Cell | Nội dung trình diễn | Hàm / Class chính |
| :--- | :---: | :--- | :--- |
| **Khởi tạo & Demo nhanh** | `00–03` | Nạp 40 ảnh thật, khởi tạo CLIP ViT-B/32, thử truy vấn `"a cute domestic dog outdoors"` | `load_topic1_dataset()`, `CLIPDualEncoder` |
| **Kiến trúc & Chia Patch** | `04–07` | Đếm ~151.3M tham số; minh họa cắt ảnh $64\times 64$ thành 16 patches & ảnh thật $224\times 224$ thành 49 patches | `extract_patches(..., patch_size=16)` |
| **Không gian chung & PCA** | `08–11` | Ma trận Cosine $3\times 3$; chiếu PCA 2D cho 40 ảnh + 8 text để quan sát *Modality Gap* | `compute_similarity_matrix()`, `PCA(n_components=2)` |
| **Contrastive & Tensor Trace** | `12–15` | Ma trận $8\times 8$ (`0.0074` vs `9.8723`, phạt `1339.3x`); bảng 10 bước dòng chảy Tensor | `symmetric_infonce_loss()`, `trace_batch_forward()` |
| **Mục 6: Zero-Shot & Prompt** | `16–19` | So sánh 4 chiến lược prompt (4 panel); khảo sát phân loại mịn trên 5 ảnh `guitar` | `evaluate_zero_shot()`, `build_zero_shot_weights()` |
| **Mục 7: Truy xuất 2 chiều** | `20–23` | Đánh giá Text-to-Image (`70% / 100%`) và Image-to-Text (`37.5% / 97.5%`) | `run_text_to_image_retrieval()`, `run_image_to_text_retrieval()` |
| **Mục 8: Lỗi & Phép thử biên** | `24–27` | Phân tích 3 ca sai (`Q07, Q08, Q10`); 4 phép thử biên trên Hóa đơn, Biểu đồ và Hình học | Phân tích định lượng trên `boundary_embeds` |
| **Mở rộng LVLM & Tổng kết** | `28–30` | Chạy `RealisticMiniVLM` trên ảnh hình học `64x64`; bảng tổng hợp & 5 câu hỏi bảo vệ | `RealisticMiniVLM`, `VisionEncoder`, `MLPProjector` |

---

## 2. Lệnh Chạy & Tái hiện Kết quả (CLI)

```bash
# 1. Chạy toàn trình pipeline Topic 1 (sinh 6 biểu đồ PNG, CSV và JSON)
python -m src.run_topic1_clip

# 2. Thực thi và lưu lại output cho toàn bộ Notebook
python -m jupyter nbconvert --to notebook --execute --inplace notebook/VLM_Topic1.ipynb

# 3. Chạy kịch bản mở rộng LVLM (RealisticMiniVLM)
python -m src.run_vlm_experiment

# 4. Chạy bộ kiểm thử tự động (10/10 tests)
pytest -v tests/test_vlm.py
```
