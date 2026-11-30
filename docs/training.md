# Đặc tả Huấn luyện & Tối ưu hóa (Training & Contrastive Objective)

- **Tài liệu báo cáo chính:** [`VLM.md`](VLM.md)
- **Mã nguồn liên quan:** [`src/topic1_clip.py`](../src/topic1_clip.py), [`src/run_topic1_clip.py`](../src/run_topic1_clip.py), [`src/vlm_utils.py`](../src/vlm_utils.py)
- **Ngày cập nhật:** 2026-11-28

---

## 1. Cơ chế Huấn luyện của Topic 1: Contrastive Learning (CLIP)

Dự án sử dụng trọng số tiền huấn luyện sẵn `openai/clip-vit-base-patch32` (được OpenAI huấn luyện trên tập WebImageText gồm **400 triệu cặp ảnh–văn bản**) và cài đặt trực tiếp hàm mất mát đối xứng **Symmetric InfoNCE Loss** bằng PyTorch để kiểm chứng nguyên lý tối ưu hóa.

### Công thức Hàm mất mát (`symmetric_infonce_loss`)
Cho mini-batch gồm $N$ cặp ảnh–văn bản $(\hat{e}_{I_i}, \hat{e}_{T_i})$ đã chuẩn hóa $L_2$:
1. Tính ma trận logits tỷ lệ theo tham số nhiệt độ $\tau$:
   $$S_{i,j} = \frac{\hat{e}_{I_i} \cdot \hat{e}_{T_j}^T}{\tau} = (\hat{e}_{I_i} \cdot \hat{e}_{T_j}^T) \times \text{logit\_scale}$$
2. Tính Cross-Entropy đối xứng theo hai chiều:
   - **Image-to-Text (theo hàng):** $\mathcal{L}_{I \to T} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(S_{i,i})}{\sum_{j=1}^{N} \exp(S_{i,j})}$
   - **Text-to-Image (theo cột):** $\mathcal{L}_{T \to I} = -\frac{1}{N} \sum_{j=1}^{N} \log \frac{\exp(S_{j,j})}{\sum_{i=1}^{N} \exp(S_{i,j})}$
3. **Tổng mất mát:**
   $$\mathcal{L}_{\text{total}} = \frac{1}{2}(\mathcal{L}_{I \to T} + \mathcal{L}_{T \to I})$$

### Thực nghiệm Kiểm chứng Hàm mất mát trên Batch 8 Danh mục
- **Nhiệt độ học được:** $\tau = 0.01$ (`logit_scale = 100.0`).
- **Batch khớp đúng nhãn (Aligned Batch $8 \times 8$):**
  - $\mathcal{L}_{I \to T} = \mathbf{0.0035}$
  - $\mathcal{L}_{T \to I} = \mathbf{0.0112}$
  - $\mathcal{L}_{\text{total}} = \mathbf{0.0074}$
- **Batch xáo trộn vòng tròn cố định (`torch.roll(..., shifts=1)`):**
  - $\mathcal{L}_{\text{total}} = \mathbf{9.8723}$ (tăng gấp **1339.3 lần** so với cặp đúng).

---

## 2. Cơ chế Huấn luyện Mở rộng trên Generative LVLM (Đối chiếu)

Khi chuyển sang kiến trúc LVLM tạo sinh (như LLaVA), quá trình huấn luyện không dùng InfoNCE Loss mà chuyển sang **Next-token Cross-Entropy Loss** qua 2 giai đoạn:
1. **Giai đoạn 1 — Vision-Language Pretraining (Feature Alignment):** Đóng băng Vision Encoder và LLM Backbone, chỉ cập nhật trọng số khối `Projector` trên các cặp ảnh–chú thích để đưa Visual Tokens vào đúng không gian embedding của LLM.
2. **Giai đoạn 2 — Multimodal Instruction Tuning (Visual SFT):** Mở khóa LLM Backbone và Projector (hoặc dùng **PEFT / LoRA**) huấn luyện trên dữ liệu hội thoại đa phương thức.

### Kiểm chứng Cô lập Gradient của `LoRALinear`
Trong [`src/vlm_utils.py`](../src/vlm_utils.py) và [`tests/test_vlm.py`](../tests/test_vlm.py):
- Trọng số gốc `linear.weight` bị đóng băng hoàn toàn (`requires_grad = False`, `.grad is None`).
- Chỉ hai ma trận hạng thấp `lora_A` (`[64, 4]`) và `lora_B` (`[4, 64]`) nhận gradient khi lan truyền ngược.
