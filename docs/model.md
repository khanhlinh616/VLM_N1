# Đặc tả Mô hình (Model Specification)

- **Tài liệu báo cáo chính:** [`VLM.md`](VLM.md)
- **Create Date:** 2026-11-18
- **Updated:** 2026-11-28
- **Purpose:** Tài liệu hóa đầy đủ kiến trúc mô hình lõi Topic 1 (`CLIPDualEncoder` — học biểu diễn và đối sánh ảnh–văn bản) và mô hình đối chiếu mở rộng (`RealisticMiniVLM` — LVLM tạo sinh 3 khối).

---

## 1. Mô hình Chính (Topic 1): `CLIPDualEncoder`

| Thuộc tính | Giá trị thực tế trong dự án |
| :--- | :--- |
| **Initial Model** | Pretrained `openai/clip-vit-base-patch32` (Hugging Face `CLIPModel` & `CLIPProcessor`) |
| **Model Architecture** | **Dual Encoder (Bi-Encoder):** Nhánh ảnh `ViT-B/32` (12 tầng, hidden=768, 49 patches `32x32` + 1 `[CLS]`) + Nhánh văn bản `Transformer` (12 tầng, hidden=512, BPE max 77 tokens, pooling tại `[EOS]`) + 2 tầng chiếu tuyến tính (`visual_projection`: `768 -> 512`, `text_projection`: `512 -> 512`) + Chuẩn hóa $L_2$ |
| **Parameter Count** | Tổng ~**151.3M** tham số (Vision Encoder: ~87.4M, Text Encoder: ~63.2M, Projections: ~0.66M) |
| **In/Out Model** | **Input:** Ảnh RGB (`[B, 3, 224, 224]`) và Chuỗi văn bản (`input_ids [B, L]`, `L <= 77`).<br>**Output:** Vector nhúng ảnh chuẩn hóa $L_2$ (`[B, 512]`), vector nhúng văn bản chuẩn hóa $L_2$ (`[M, 512]`), ma trận Cosine Similarity (`[B, M]`), và logits nhân `logit_scale = 100.0` |
| **Source File** | [`src/topic1_clip.py`](../src/topic1_clip.py) (`CLIPDualEncoder`, `symmetric_infonce_loss`, `build_zero_shot_weights`, `evaluate_zero_shot`, `run_text_to_image_retrieval`, `run_image_to_text_retrieval`) |

### Dòng chảy Tensor 10 bước thực tế (`trace_batch_forward` với `B = 4`)
1. `pixel_values`: `[4, 3, 224, 224]` (ảnh RGB chuẩn hóa CLIP)
2. `vision_hidden_states`: `[4, 50, 768]` (1 `[CLS]` + 49 patches `32x32`)
3. `cls_token_vector`: `[4, 768]`
4. `visual_projection`: `[4, 512]`
5. `image_embeddings` ($L_2$): `[4, 512]` ($\|\hat{e}_I\|_2 = 1.0$)
6. `input_ids`: `[4, 8]` (BPE token IDs)
7. `text_hidden_states`: `[4, 8, 512]`
8. `eot_token_vector`: `[4, 512]` (tại vị trí `[EOS]`)
9. `text_embeddings` ($L_2$): `[4, 512]` ($\|\hat{e}_T\|_2 = 1.0$)
10. `scaled_similarity_matrix`: `[4, 4]` (`(E_I @ E_T.T) * 100.0`, $\tau = 0.01$)

---

## 2. Mô hình Mở rộng Đối chiếu (LVLM): `RealisticMiniVLM`

| Thuộc tính | Giá trị thực tế trong dự án |
| :--- | :--- |
| **Initial Model** | Khởi tạo ngẫu nhiên phục vụ minh họa kiến trúc 3 khối (PyTorch `nn.Module`) |
| **Model Architecture** | **Generative LVLM 3 khối:**<br>1. `VisionEncoder`: `Conv2d(3, 64, kernel_size=16, stride=16)` + `vis_pos (1, 16, 64)`<br>2. `MLPProjector`: `Linear(64, 64) -> GELU -> Linear(64, 64)`<br>3. `LLM Backbone`: 2 tầng `VLMDecoderLayer` (`MultiheadAttention` 2 heads + FFN + LayerNorm) với Multimodal Causal Mask + `lm_head` |
| **In/Out Model** | **Input:** Tensor ảnh `[B, 3, 64, 64]` + `text_ids [B, N_t]`.<br>**Output:** `logits [B, 16 + N_t, vocab_size]`, `attn_weights [B, seq_len, seq_len]`, `n_vis = 16`, `n_text = N_t` |
| **Source File** | [`src/vlm_model.py`](../src/vlm_model.py) (`VisionEncoder`, `MLPProjector`, `VLMDecoderLayer`, `RealisticMiniVLM`) |

---

## 3. Thành phần Thích nghi Tham số (`LoRALinear`)

- **Purpose:** Minh họa cơ chế đóng băng trọng số gốc $W_0$ (`requires_grad = False`) và chỉ cập nhật hai ma trận hạng thấp $A, B$ ($W = W_0 + \frac{\alpha}{r}(A \cdot B)$).
- **Source File:** [`src/vlm_utils.py`](../src/vlm_utils.py) (`LoRALinear`, kiểm thử cách ly gradient tại [`tests/test_vlm.py`](../tests/test_vlm.py)).
