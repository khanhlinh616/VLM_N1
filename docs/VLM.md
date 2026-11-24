# Nghiên cứu Chuyên sâu & Báo cáo Thực nghiệm: Vision-Language Models (VLMs)
# Chuyên đề: Học biểu diễn và đối sánh ảnh–văn bản (Dual Encoder & Contrastive Learning)

Tài liệu này cung cấp báo cáo nghiên cứu và thực nghiệm toàn diện về **Vision-Language Models (VLMs)** theo đúng chuẩn đề cương **Topic 1**. Để đảm bảo tính phân định rành mạch về mặt học thuật và kiến trúc, tài liệu được kết cấu thành hai phần rõ rệt:
- **PHẦN I (TRỌNG TÂM ĐỀ TÀI):** Tập trung vào bản chất toán học, kiến trúc Mạng mã hóa kép (Dual Encoder / Bi-encoder), Không gian biểu diễn chung (Shared Multimodal Embedding Space), Học tương phản (Contrastive Learning - Symmetric InfoNCE Loss) qua mô hình `openai/clip-vit-base-patch32`, kèm toàn bộ số liệu thực nghiệm định lượng trên tập dữ liệu 40 ảnh chụp thực tế và 10 truy vấn phân tầng.
- **PHẦN II (MỞ RỘNG ĐỐI CHIẾU):** Mở rộng đối chiếu từ mô hình đối sánh (Discriminative/Contrastive VLM) sang mô hình tạo sinh đa phương thức lớn (Generative Large Vision-Language Models — LVLMs như LLaVA, BLIP-2) nhằm làm rõ sự khác biệt về kiến trúc 3 khối, cơ chế giải mã tự hồi quy (Autoregressive Decoding), các giai đoạn huấn luyện (Pre-alignment, Instruction Tuning), kỹ thuật thích nghi (LoRA, Multimodal RAG) và vấn đề ảo giác vật thể (Object Hallucination & POPE benchmark).

---

# PHẦN I: TRỌNG TÂM TOPIC 1 — HỌC BIỂU DIỄN VÀ ĐỐI SÁNH ẢNH–VĂN BẢN (DUAL ENCODER / CLIP)

## 1. Semantic Gap và Bản chất bài toán liên kết ảnh–văn bản

### 1.1 Khoảng cách ngữ nghĩa (Semantic Gap)
Trong lĩnh vực trí tuệ nhân tạo, **Khoảng cách ngữ nghĩa (Semantic Gap)** là sự sai lệch bản chất giữa biểu diễn dữ liệu mức thấp (low-level sensory data) và khái niệm ngữ nghĩa mức cao (high-level semantic concepts):
- **Dữ liệu hình ảnh:** Là các ma trận điểm ảnh (pixels) với giá trị cường độ ánh sáng $X \in \mathbb{R}^{H \times W \times C}$. Máy tính chỉ nhìn thấy các con số rời rạc phản ánh độ sáng và màu sắc, hoàn toàn không có ý niệm trừu tượng về "con mèo", "bãi biển" hay "chiếc xe đạp".
- **Dữ liệu văn bản:** Là chuỗi các ký hiệu ngôn ngữ biểu diễn khái niệm trừu tượng, rời rạc và cô đọng do con người sáng tạo qua hàng nghìn năm văn hóa.

Mục tiêu cốt lõi của Topic 1 là giải quyết Semantic Gap bằng cách xây dựng một hàm ánh xạ toán học đưa cả hai miền biểu diễn này vào một không gian hình học đa chiều chung, tại đó khoảng cách giữa hai vector phản ánh chính xác sự tương đồng ngữ nghĩa trong đời thực.

### 1.2 Phân biệt Computer Vision truyền thống, LLM và VLM
Quá trình tiến hóa từ hệ thống đơn phương thức (unimodal) sang đa phương thức (multimodal) được thể hiện qua ba mô hình tiêu biểu:

| Tiêu chí so sánh | Computer Vision truyền thống (CV) | Mô hình Ngôn ngữ Lớn (LLM) | Vision-Language Models (VLM Topic 1) |
| :--- | :--- | :--- | :--- |
| **Dữ liệu đầu vào** | Điểm ảnh thô $X \in \mathbb{R}^{H \times W \times C}$ | Chuỗi token văn bản $T = [t_1, \dots, t_m]$ | **Cả Hình ảnh VÀ Văn bản** |
| **Không gian biểu diễn** | Trích xuất đặc trưng hình học/màu sắc cục bộ | Không gian ẩn ngôn ngữ (Language Embeddings) | **Không gian nhúng chung thống nhất $\mathbb{S}^{D-1}$** |
| **Không gian nhãn** | Không gian đóng cố định (Closed-set: 1000 lớp ImageNet) | Không gian từ vựng mở (Open-ended Vocab) | **Không gian khái niệm mở (Open-vocabulary)** |
| **Cơ chế suy luận** | Tích chập CNN / Phân loại Softmax tĩnh | Dự đoán token tiếp theo (Next-token prediction) | **Đo độ tương đồng Cosine giữa 2 vector** |
| **Tác vụ cốt lõi** | Phân loại ảnh, định vị vật thể, phân vùng | Sinh văn bản, hội thoại, dịch thuật | **Truy xuất hai chiều (Retrieval), Zero-shot Classification** |
| **Mô hình đại diện** | ResNet-50, VGG-16, YOLO | GPT-3, LLaMA-3, Qwen-2.5 | **CLIP (ViT-B/32), SigLIP, ALIGN** |

---

## 2. Kiến trúc Mạng mã hóa kép (Dual Encoder / Bi-Encoder)

Khác biệt hoàn toàn với các kiến trúc kết hợp sâu (Cross-Attention hoặc Fusion Decoder), kiến trúc **Dual Encoder** của Topic 1 vận hành bằng hai nhánh mạng độc lập song song:

```
[ Hình ảnh X ∈ ℝ^{3 x 224 x 224} ]                [ Văn bản Prompt T ]
             │                                              │
             ▼                                              ▼
 ┌───────────────────────┐                      ┌───────────────────────┐
 │     Image Encoder     │                      │     Text Encoder      │
 │       (ViT-B/32)      │                      │     (Transformer)     │
 │ 49 patches 32x32+CLS  │                      │   BPE 77 tokens max   │
 └───────────────────────┘                      └───────────────────────┘
             │                                              │
             ▼                                              ▼
    h_I ∈ ℝ^{768}                                  h_T ∈ ℝ^{512}
             │                                              │
             ▼                                              ▼
 ┌───────────────────────┐                      ┌───────────────────────┐
 │ Visual Projection W_I │                      │  Text Projection W_T  │
 │     (768 ──► 512)     │                      │     (512 ──► 512)     │
 └───────────────────────┘                      └───────────────────────┘
             │                                              │
             ▼                                              ▼
     e_I = h_I · W_I                                e_T = h_T · W_T
             │                                              │
             ▼                                              ▼
 ┌───────────────────────┐                      ┌───────────────────────┐
 │     L2 Normalize      │                      │     L2 Normalize      │
 │  ê_I = e_I / ‖e_I‖_2  │                      │  ê_T = e_T / ‖e_T‖_2  │
 └───────────────────────┘                      └───────────────────────┘
             │                                              │
             └──────────────────────┬───────────────────────┘
                                    ▼
                 [ Cosine Similarity: S = ê_I · ê_T^T ]
                                    │
                                    ▼
       [ Xếp hạng Truy xuất Top-K / Phân loại Zero-Shot ]
```

### 2.1 Nhánh Thị giác (Image Encoder — ViT-B/32)

```mermaid
flowchart TD
    subgraph Image
        X[Image X ∈ ℝ^{3×224×224}]
        subgraph Encoder
            VI[ViT-B/32]
            H_I[h_I ∈ ℝ^{768}]
            W_I[Projection W_I (768→512)]
            e_I[e_I]
            L2_I[L2 Normalize]
            ê_I[ĥ_I]
        end
    end
    subgraph Text
        T[Prompt T]
        subgraph Encoder
            TE[Transformer]
            H_T[h_T ∈ ℝ^{512}]
            W_T[Projection W_T (512→512)]
            e_T[e_T]
            L2_T[L2 Normalize]
            ê_T[ĥ_T]
        end
    end
    X --> VI --> H_I --> W_I --> e_I --> L2_I --> ê_I
    T --> TE --> H_T --> W_T --> e_T --> L2_T --> ê_T
    ê_I -->|Cosine Similarity| ê_T
```
1. Ảnh đầu vào $X \in \mathbb{R}^{3 \times 224 \times 224}$ được chia thành lưới không gian $7 \times 7 = 49$ patches độc lập, mỗi patch có kích thước $32 \times 32 \times 3 = 3072$ giá trị pixel.
2. Mỗi patch được duỗi phẳng và chiếu tuyến tính sang vector ẩn chiều $d_v = 768$.
3. Một token học được `[CLS]` được chèn vào vị trí đầu tiên, kết hợp với 1D Positional Embedding học được, tạo thành chuỗi 50 tokens: $Z_0 \in \mathbb{R}^{50 \times 768}$.
4. Chuỗi token đi qua 12 khối Transformer Encoder gồm Multi-Head Self-Attention (12 heads) và MLP.
5. Vector đầu ra tại vị trí token `[CLS]` được trích xuất làm vector biểu diễn toàn cục của ảnh: $h_I \in \mathbb{R}^{768}$.
6. Vector $h_I$ qua ma trận chiếu tuyến tính $W_I \in \mathbb{R}^{768 \times 512}$ để chuyển về số chiều chung:
   $$e_I = h_I W_I \in \mathbb{R}^{512}$$

### 2.2 Nhánh Ngôn ngữ (Text Encoder — Transformer)
1. Chuỗi văn bản đầu vào được phân rã thành các subwords qua thuật toán Byte-Pair Encoding (BPE) với từ vựng 49.408 tokens, bổ sung token bắt đầu `[SOS]` và kết thúc `[EOS]`, giới hạn tối đa 77 tokens.
2. Các token IDs được tra bảng Embedding để trở thành chuỗi vector $Z_{\text{text}} \in \mathbb{R}^{77 \times 512}$.
3. Chuỗi đi qua 12 tầng Transformer với cơ chế Causal Masked Self-Attention (8 heads) nhằm ngăn token hiện tại nhìn thấy các từ tương lai.
4. Vector đặc trưng tại vị trí token kết thúc câu `[EOS]` được trích xuất: $h_T \in \mathbb{R}^{512}$.
5. Vector $h_T$ đi qua ma trận chiếu tuyến tính $W_T \in \mathbb{R}^{512 \times 512}$:
   $$e_T = h_T W_T \in \mathbb{R}^{512}$$

### 2.3 Chuẩn hóa L2 bắt buộc (Hypersphere Projection)
Để loại bỏ sự chênh lệch về độ lớn vector do độ tương phản của ảnh hoặc số lượng từ trong câu, cả hai vector đều được chuẩn hóa theo chuẩn Euclidean:
$$\hat{e}_I = \frac{e_I}{\|e_I\|_2}, \quad \hat{e}_T = \frac{e_T}{\|e_T\|_2}, \quad \text{với } \|\hat{e}_I\|_2 = 1, \; \|\hat{e}_T\|_2 = 1$$
Thao tác này ánh xạ mọi biểu diễn lên mặt cầu siêu đa chiều đơn vị $\mathbb{S}^{511} \subset \mathbb{R}^{512}$.

---

## 3. Không gian nhúng chung và Độ đo Cosine Similarity

### 3.1 Tính chất hình học của Cosine Similarity
Trên mặt cầu đơn vị, khoảng cách Cosine giữa vector ảnh $\hat{e}_I$ và vector văn bản $\hat{e}_T$ rút gọn thành tích vô hướng:
$$\text{sim}(I, T) = \cos(\theta) = \frac{\hat{e}_I \cdot \hat{e}_T}{\|\hat{e}_I\|_2 \|\hat{e}_T\|_2} = \hat{e}_I \cdot \hat{e}_T^T = \sum_{k=1}^{512} \hat{e}_{I, k} \hat{e}_{T, k} \in [-1.0, 1.0]$$
- $\text{sim} = 1.0$: Hai vector trùng khít hướng hình học (tương đồng ngữ nghĩa tối đa).
- $\text{sim} = 0.0$: Hai vector trực giao hoàn toàn (không liên quan ngữ nghĩa).
- $\text{sim} = -1.0$: Hai vector đối nghịch hướng hình học.

### 3.2 Hiện tượng Khoảng cách phương thức (Modality Gap)
Mặc dù cùng được chiếu về không gian 512 chiều, các nghiên cứu thực nghiệm (như Liang et al., 2022) và kết quả đo đạc của dự án chứng minh tồn tại **Khoảng cách phương thức (Modality Gap)**:
- Tập hợp vector hình ảnh và tập hợp vector văn bản tập trung thành hai cụm nón tách biệt trên mặt cầu siêu chiều thay vì trộn lẫn hoàn toàn vào nhau.
- Nguyên nhân: Do sự khác biệt về hình học khởi tạo của Vision Transformer và Text Transformer, cùng với việc mật độ thông tin của điểm ảnh cao hơn nhiều so với ký hiệu văn bản rời rạc.

![Phân bố Không gian Biểu diễn Chung 2D PCA](../output/topic1/embedding_space_2d.png)

*Hình 1: Phân tích PCA 2 chiều biểu diễn 40 vector ảnh (8 danh mục) và 8 vector văn bản mô tả. Các cụm ảnh thuộc cùng danh mục gom nhóm rõ rệt, đồng thời khoảng cách phương thức giữa mảng ảnh và mảng chữ được thể hiện trực quan.*

### 3.3 Phân tích Ma trận Tương đồng Cosine 3x3
Để minh họa khả năng phân biệt ngữ nghĩa, ma trận tương đồng $3 \times 3$ được đo đạc giữa 3 ảnh đại diện (`cat`, `dog`, `car`) và 3 câu mô tả tương ứng:

![Ma trận Tương đồng Cosine 3x3](../output/topic1/similarity_matrix_3x3.png)

*Hình 2: Ma trận Cosine Similarity $3 \times 3$ giữa ảnh và câu mô tả. Đường chéo chính (cặp khớp đúng) luôn đạt điểm tương đồng vượt trội ($0.27 - 0.31$) so với các phần tử ngoài đường chéo ($0.15 - 0.20$), chứng minh đường biên phân tách ngữ nghĩa rất rõ ràng.*

---

## 4. Contrastive Learning và Hàm mất mát Đối xứng (Symmetric InfoNCE)

### 4.1 Nguyên lý Học tương phản
Học tương phản (Contrastive Learning) huấn luyện mô hình dựa trên nguyên lý so sánh tương đối:
- **Kéo gần (Pull together):** Cực đại hóa độ tương đồng giữa cặp ảnh - văn bản khớp đúng (Positive pair: ảnh chú chó và câu `"a photo of a dog"`).
- **Đẩy xa (Push apart):** Cực tiểu hóa độ tương đồng giữa các cặp không khớp (Negative pairs: ảnh chú chó với $N-1$ câu mô tả khác trong cùng batch).

### 4.2 Công thức Toán học Symmetric InfoNCE Loss
Trong một mini-batch gồm $N$ cặp ảnh - văn bản $\{(I_1, T_1), (I_2, T_2), \dots, (I_N, T_N)\}$, mô hình tính toán ma trận logits kích thước $N \times N$:
$$S_{i, j} = \frac{\hat{e}_{I_i} \cdot \hat{e}_{T_j}^T}{\tau} = \hat{e}_{I_i} \cdot \hat{e}_{T_j}^T \cdot \text{logit\_scale}$$
Trong đó $\tau$ là tham số nhiệt độ (temperature) có thể học được. Hàm mất mát bao gồm hai thành phần đối xứng:

1. **Chiều Ảnh sang Văn bản (Image-to-Text Loss — Cross-Entropy theo hàng):**
   $$\mathcal{L}_{I \to T} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(S_{i, i})}{\sum_{j=1}^{N} \exp(S_{i, j})}$$
2. **Chiều Văn bản sang Ảnh (Text-to-Image Loss — Cross-Entropy theo cột):**
   $$\mathcal{L}_{T \to I} = -\frac{1}{N} \sum_{j=1}^{N} \log \frac{\exp(S_{j, j})}{\sum_{i=1}^{N} \exp(S_{i, j})}$$
3. **Hàm mất mát tổng hợp (Symmetric Loss):**
   $$\mathcal{L}_{\text{total}} = \frac{1}{2} (\mathcal{L}_{I \to T} + \mathcal{L}_{T \to I})$$

### 4.3 Kết quả Thực nghiệm Định lượng trên Batch 8 Danh mục
Số liệu đo đạc trực tiếp từ script thực thi với mô hình `openai/clip-vit-base-patch32` trên batch 8 mẫu đại diện 8 danh mục thực tế:
- **Hệ số tỷ lệ Logit (`logit_scale`):** $100.0$ (tương ứng nhiệt độ $\tau = 0.01$).
- **InfoNCE Loss khi khớp đúng nhãn (Aligned Batch):**
  - $\mathcal{L}_{I \to T} = 0.0035$
  - $\mathcal{L}_{T \to I} = 0.0112$
  - $\mathcal{L}_{\text{total}} = \mathbf{0.0074}$
- **InfoNCE Loss khi xáo trộn nhãn ngẫu nhiên (Shuffled Batch):**
  - $\mathcal{L}_{\text{total}} = \mathbf{4.1481}$
- **Đánh giá hình phạt:** Mất căn chỉnh ngữ nghĩa khiến hàm mất mát tăng vọt từ $0.0074$ lên $4.1481$, tương ứng mức phạt gấp **560.5 lần**.

![Ma trận Contrastive Learning Batch 8x8](../output/topic1/contrastive_batch_matrix.png)

*Hình 3: Ma trận tương đồng và phân phối xác suất Softmax trên batch 8 danh mục. Các giá trị tập trung cao độ ở đường chéo chính, thể hiện độ tự tin phân loại cực cao của mô hình.*

---

## 5. Biểu diễn đặc trưng và Trace dữ liệu 10 bước qua mạng

Bảng dưới đây theo dõi chi tiết sự biến đổi hình dạng (Tensor Shapes) của dữ liệu qua 10 bước tính toán từ điểm ảnh thô và chuỗi ký tự đến vector embedding và ma trận tương đồng, khớp hoàn toàn với số liệu trong `summary_metrics.json`:

| Bước | Thành phần mạng | Tên Tensor | Kích thước Tensor (Shape) | Ý nghĩa toán học |
| :---: | :--- | :--- | :---: | :--- |
| **1** | Đầu vào Thị giác | `pixel_values` | `[4, 3, 224, 224]` | Batch 4 ảnh màu RGB chuẩn hóa ImageNet |
| **2** | Patch Embedding | `patches_proj` | `[4, 49, 768]` | 49 patches ($32 \times 32$), mỗi patch chiếu thành vector 768D |
| **3** | Thêm CLS & Pos Embed | `vision_tokens` | `[4, 50, 768]` | Ghép token `[CLS]` và cộng vị trí không gian 1D |
| **4** | ViT 12 Transformer Layers | `vision_hidden` | `[4, 50, 768]` | Trích xuất đặc trưng sâu qua Self-Attention |
| **5** | Visual Projection | `vision_proj` | `[4, 512]` | Chiếu vector `[CLS]` qua ma trận $W_I \in \mathbb{R}^{768 \times 512}$ |
| **6** | L2 Normalization (Vision) | `image_embeds` | `[4, 512]` | Chuẩn hóa Euclidean $\|\hat{e}_I\|_2 = 1.0$ trên mặt cầu $\mathbb{S}^{511}$ |
| **7** | Đầu vào Ngôn ngữ | `input_ids` | `[4, 8]` | Batch 4 câu được mã hóa BPE (kèm SOS và EOS) |
| **8** | Text Transformer Layers | `text_hidden` | `[4, 8, 512]` | Xử lý qua 12 tầng Masked Causal Self-Attention |
| **9** | Text Projection + L2 Norm | `text_embeds` | `[4, 512]` | Trích xuất vector tại vị trí `[EOS]`, chiếu qua $W_T$ và chuẩn hóa $L_2$ |
| **10** | Dot Product + Logit Scale | `similarity_logits` | `[4, 4]` | Nhân ma trận $\hat{E}_I \cdot \hat{E}_T^T \times 100.0$ cho ra ma trận đối sánh |

---

## 6. Phân loại Zero-shot và Kỹ thuật Prompt Engineering

### 6.1 Cơ chế Phân loại Zero-shot
Zero-shot Classification trong CLIP hoạt động theo nguyên lý tổng hợp nhãn văn bản (Text Synthesis):
1. Cho trước một tập $C$ lớp đối tượng mục tiêu: $\mathcal{C} = \{c_1, c_2, \dots, c_C\}$.
2. Với mỗi lớp $c_k$, dùng khuôn mẫu prompt để sinh ra câu mô tả văn bản $T_k$ (ví dụ: `"a photo of a {c_k}."`).
3. Đưa $C$ câu văn qua Text Encoder và chuẩn hóa để thu được $C$ vector nhúng đại diện lớp: $\hat{e}_{T_k} \in \mathbb{R}^{512}$.
4. Khi có một ảnh mới $I$, đưa qua Image Encoder thu được $\hat{e}_I \in \mathbb{R}^{512}$.
5. Tính xác suất ảnh $I$ thuộc lớp $c_k$ bằng hàm Softmax với hệ số nhiệt độ $\tau$:
   $$P(y = c_k \mid I) = \frac{\exp((\hat{e}_I \cdot \hat{e}_{T_k}^T) / \tau)}{\sum_{j=1}^{C} \exp((\hat{e}_I \cdot \hat{e}_{T_j}^T) / \tau)}$$

### 6.2 So sánh Định lượng 4 Chiến lược Prompt trên 40 Ảnh Thực tế
Thử nghiệm được thực hiện trên toàn bộ 40 ảnh thuộc 8 danh mục (`beach`, `bicycle`, `car`, `cat`, `dog`, `guitar`, `mountain`, `pizza`):

| Chiến lược Prompt | Khuôn mẫu Prompt | Top-1 Acc | Mean Top-1 Sim | Mean Softmax Conf. | Mean Margin | Phân tích học thuật |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Strategy 1: Raw** | `"{cls}"` | **100.0%** | **0.2684** | **98.74%** | **0.0634** | Nhãn đơn thiếu ngữ cảnh câu tự nhiên của tập tiền huấn luyện WIT 400M. |
| **Strategy 2: Template** | `"a photo of a {cls}."` | **100.0%** | **0.2833** | **99.46%** | **0.0719** | Biên phân cách tăng **+13.4%** nhờ căn chỉnh đúng phân phối câu hoàn chỉnh. |
| **Strategy 3: Ensemble** | Trung bình 7 prompts | **100.0%** | **0.2849** | **99.56%** | **0.0752** | Biên phân cách tăng **+18.6%**, độ tự tin cao nhất nhờ giảm phương sai ngẫu nhiên. |
| **Strategy 4: Domain-Shift** | `"sketch of a {cls}."` | **100.0%** | **0.2358** | **99.40%** | **0.0779** | Điểm tương đồng tuyệt đối sụt giảm mạnh **-17.2%** do lệch miền phong cách phác thảo. |

![Độ nhạy Prompt Zero-shot 4 Panel](../output/topic1/zero_shot_prompt_sensitivity.png)

*Hình 4: Đánh giá độ nhạy Prompt qua 4 chỉ số: Độ chính xác (Accuracy), Điểm tương đồng Cosine trung bình, Độ tự tin Softmax và Biên phân cách Cosine Margin. Chiến lược Ensemble đạt điểm số tối ưu trên toàn diện.*

### 6.3 Thử nghiệm Phân loại Mịn (Fine-grained Guitar Test)
Thực nghiệm kiểm tra độ nhạy cú pháp trên 5 ảnh thuộc danh mục `guitar`:
- **Khi dùng prompt chi tiết chuyên ngành:** (`acoustic guitar`, `electric guitar`, `bass guitar`, `classical guitar`), mô hình dự đoán phân bố `[0, 0, 1, 2, 1]`.
- **Khi chuyển sang prompt chung chung:** (`wooden musical instrument`, `modern electric musical gadget`, `generic string instrument`), nhãn dự đoán dịch chuyển sang `[0, 0, 2, 2, 0]`.
- **Kết luận:** Văn phong và mức độ chi tiết của prompt tác động trực tiếp đến vị trí vector trong không gian đặc trưng, cho thấy khả năng phân biệt chi tiết của mô hình phụ thuộc lớn vào chất lượng câu mô tả.

---

## 7. Hệ thống Truy xuất Ảnh–Văn bản Hai chiều (Cross-Modal Retrieval)

### 7.1 Cơ chế Truy xuất Hai chiều
- **Text-to-Image Retrieval (T2I):** Người dùng nhập câu truy vấn văn bản $Q_T$, hệ thống tính $\hat{e}_{Q_T}$, nhân với toàn bộ 40 vector ảnh đã đánh chỉ mục trước $\hat{E}_I$, sắp xếp giảm dần theo điểm Cosine Similarity và trích xuất Top-K ảnh cao nhất.
- **Image-to-Text Retrieval (I2T):** Người dùng cung cấp một ảnh $Q_I$, hệ thống tính $\hat{e}_{Q_I}$, nhân với kho các câu mô tả $\hat{E}_T$, sắp xếp và trích xuất Top-K câu văn khớp nhất.

### 7.2 Các Chỉ số Đánh giá Chuẩn
- **Recall@K ($R@K$):** Tỷ lệ các truy vấn mà trong đó có ít nhất một kết quả đúng (ground truth) xuất hiện trong Top-K kết quả trả về.
- **Mean Reciprocal Rank (MRR):** Trung bình cộng của nghịch đảo thứ hạng của kết quả đúng đầu tiên:
  $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$

### 7.3 Bảng Số liệu Thực nghiệm Tổng hợp

| Chiều truy xuất | Số lượng mẫu | Recall@1 | Recall@5 | MRR | Ghi chú đánh giá |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Text-to-Image (T2I)** | 10 truy vấn phân tầng | **70.0%** (7/10) | **100.0%** (10/10) | **0.8250** | 100% truy vấn tìm thấy ảnh đúng trong Top-5; MRR ở mức xuất sắc |
| **Image-to-Text (I2T)** | 40 ảnh thực tế | **37.5%** (15/40) | **97.5%** (39/40) | **0.5517** | Phản ánh tính đa dạng và phong phú của ngôn từ khi mô tả ảnh |

### 7.4 Chi tiết 10 Câu Truy vấn Text-to-Image (`output/topic1/retrieval_results.csv`)

| ID | Độ khó | Câu truy vấn văn bản | Top-1 Trả về | Sim Top-1 | Hit@1 | Top-5 Ảnh trả về | Hit@5 | Reciprocal Rank |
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

![Lưới Hiển thị Top-5 Kết quả Truy xuất](../output/topic1/retrieval_top5_grid.png)

*Hình 5: Lưới trực quan hóa kết quả truy xuất Top-5 cho các câu truy vấn tiêu biểu. Hàng viền xanh lá thể hiện kết quả khớp đúng danh mục.*

---

## 8. Đánh giá Thực nghiệm và Giới hạn Cố hữu của Dual Encoder

### 8.1 Phân tích Chuyên sâu 3 Ca Thất bại Top-1 (Distractor Analysis)
Trong 10 câu truy vấn, có đúng 3 câu không đạt Hit@1 (nhưng đều đạt Hit@5):

1. **Truy vấn Q07 ("an acoustic wooden guitar resting indoors", Medium):**
   - *Kết quả:* Top-1 trả về `img_guitar_02` (sim 0.2972, Hit@1 = False) thay vì ảnh mục tiêu `img_guitar_01` (đứng ở Rank 2 với sim 0.2921, Reciprocal Rank = 0.50) và `img_guitar_03` (Rank 4).
   - *Nguyên nhân kỹ thuật:* Từ khóa chủ thể "guitar" có trọng số biểu diễn áp đảo trong Text Transformer so với cụm tính từ bổ nghĩa "acoustic wooden". Cấu trúc hình học của cây đàn guitar ở ảnh `img_guitar_02` kích hoạt đặc trưng thị giác rất mạnh, lấn át tính chất mộc của đàn gỗ (compositionality failure).
2. **Truy vấn Q08 ("an electric guitar on stage under concert lights", Hard):**
   - *Kết quả:* Top-1 trả về `img_guitar_03` (sim 0.3272, Hit@1 = False) thay vì ảnh mục tiêu `img_guitar_04` (Rank 2) và `img_guitar_02` (Rank 3).
   - *Nguyên nhân kỹ thuật:* Ánh sáng đèn vàng ấm áp trong nhà ở ảnh `img_guitar_03` kích hoạt tương quan cao với cụm "concert lights", làm lu mờ yếu tố sân khấu biểu diễn vốn nằm ở hậu cảnh tối.
3. **Truy vấn Q10 ("a mountain valley with clear reflection in lake water", Hard):**
   - *Kết quả:* Top-1 trả về `img_mountain_01` (sim 0.2648, Hit@1 = False) trong khi ảnh hồ nước soi bóng núi `img_mountain_05` đứng ở Rank 4 (sim 0.2520, Reciprocal Rank = 0.25).
   - *Nguyên nhân kỹ thuật:* CLIP ưu tiên đặc trưng thực thể chính (đỉnh núi đá nhọn sắc nét) hơn là mối quan hệ vật lý phức tạp giữa ngọn núi và sự phản chiếu bóng trên mặt nước (reflection).

![Phân tích Đối sánh Ca Lỗi](../output/topic1/error_analysis_cases.png)

*Hình 6: Đối sánh song song Top-1 trả về sai lệch so với Ground Truth thực tế cho 3 câu truy vấn Q07, Q08, Q10.*

### 8.2 Thử nghiệm Vùng biên (Boundary Tests)
Để xác định ranh giới năng lực của Dual Encoder đối với các miền dữ liệu phi tự nhiên:

1. **Thử nghiệm Đọc tài liệu Hóa đơn (Receipt - `sample_receipt.png`):**
   - Phân loại tài liệu tổng thể: Điểm tương đồng với `"a photo of a retail store receipt or invoice"` đạt **0.2527**, vượt trội hơn `"a photo of a business data chart"` (**0.2501**). CLIP nhận biết tốt hình thức hóa đơn.
   - Thử nghiệm OCR chi tiết: Điểm tương đồng giữa ảnh hóa đơn với câu có số tiền đúng `"total amount 45.50 dollars"` đạt **0.2359**, trong khi câu có số tiền sai `"total amount 999.99 dollars"` đạt **0.2511**. CLIP thất bại trong việc phân biệt các ký tự số nhỏ ở độ phân giải $224 \times 224$.
2. **Thử nghiệm Biểu đồ (Chart - `sample_chart.png`):**
   - Nhận biết loại biểu đồ: Đạt điểm tương đồng **0.2680** với `"a bar chart showing quarterly business revenue"`. Tuy nhiên, mô hình không thể đọc chính xác giá trị số của từng cột nếu không có Language Decoder hỗ trợ.
3. **Thử nghiệm Lỗi liên kết thuộc tính (Attribute Binding / Bag-of-Words Bias - `sample_geometry.png`):**
   - Đối với ảnh chứa hình tròn đỏ và tam giác xanh lá: Cụm từ đúng `"a red circle and green triangle"` đạt điểm tương đồng **0.3337**, trong khi cụm từ hoán đổi màu sắc `"a green circle and red triangle"` đạt **0.3394**.
   - **Kết luận:** CLIP bị ảnh hưởng bởi lỗi "túi từ" thị giác (Bag-of-Words visual bias): mô hình chỉ ghi nhận sự hiện diện của các khái niệm ("red", "green", "circle", "triangle") mà không ràng buộc chặt chẽ được thuộc tính màu sắc với đúng hình học tương ứng.

---

# PHẦN II: MỞ RỘNG ĐỐI CHIẾU — TỪ VLM ĐỐI SÁNH SANG LVLM TẠO SINH (GENERATIVE VISION-LANGUAGE MODELS)

## 1. Lý do Dual Encoder không thể tự do sinh câu trả lời

Mặc dù Dual Encoder (CLIP) cực kỳ mạnh mẽ trong việc phân loại nhãn mở và truy xuất nhanh, kiến trúc này có một rào cản nền tảng:
1. **Thiếu khối giải mã ngôn ngữ tự hồi quy (No Autoregressive Language Decoder):** Nhánh Text Encoder của CLIP chỉ là bộ trích xuất đặc trưng (Feature Extractor), không có đầu ra dự đoán xác suất token tiếp theo trên toàn bộ từ vựng.
2. **Nén mất mát thông tin không gian (Information Bottleneck):** Việc nén toàn bộ ma trận ảnh $224 \times 224 \times 3$ thành một vector duy nhất 512 chiều khiến mô hình làm mất các chi tiết cục bộ, quan hệ vị trí tương đối và văn bản cỡ nhỏ.
3. **Không có khả năng tương tác hội thoại đa vòng (No Multi-turn Dialog):** Không thể trả lời các câu hỏi mở đòi hỏi lập luận logic ("Tại sao người lái xe lại rẽ trái?", "Hãy viết bài thơ về bức tranh này").

Để giải quyết bài toán sinh câu trả lời tự do, cộng đồng nghiên cứu đã phát triển dòng mô hình **Large Vision-Language Models (LVLMs)** bằng cách kết hợp Vision Encoder với các Mô hình Ngôn ngữ Lớn (LLMs).

---

## 2. Kiến trúc 3 khối tiêu chuẩn của Generative LVLM

Một mô hình LVLM tiêu chuẩn (như LLaVA, BLIP-2, Qwen-VL) được cấu thành từ 3 khối trụ cột:

```
[ HÌNH ẢNH ĐẦU VÀO ]                                        [ VĂN BẢN ĐẦU VÀO / PROMPT ]
    (336 x 336 x 3)                                              "Bức ảnh có con gì?"
           │                                                              │
           ▼                                                              ▼
 ┌───────────────────┐                                          ┌───────────────────┐
 │ Chia thành Lưới   │                                          │  Text Tokenizer   │
 │  24 x 24 Patches  │                                          │  (BPE / Sentence) │
 │ (mỗi patch 14x14) │                                          └───────────────────┘
 └───────────────────┘                                                    │
           │  576 patches                                                 ▼
           ▼                                                    [ Token IDs Văn bản ]
 ┌───────────────────┐                                             [1205, 432, 98]
 │  Vision Encoder   │                                                    │
 │ (CLIP-ViT-L/14)   │                                                    ▼
 └───────────────────┘                                          ┌───────────────────┐
           │  Đặc trưng thị giác: Z_v ∈ ℝ^{576 × 1024}          │ Embedding Layer   │
           ▼                                                    └───────────────────┘
 ┌───────────────────┐                                                    │
 │ Modality Adapter  │                                                    ▼
 │  (2-layer MLP)    │                                          [ Text Tokens H_t ]
 └───────────────────┘                                              ∈ ℝ^{N_t × 4096}
           │  Visual Tokens: H_v ∈ ℝ^{576 × 4096}                         │
           └───────────────────────────────┬──────────────────────────────┘
                                           ▼
                    CHUỖI ĐẦU VÀO HỖN HỢP GHÉP NỐI (CONCATENATION)
                    [ H_v^{(1)}, H_v^{(2)}, ..., H_v^{(576)}, H_t^{(1)}, ..., H_t^{(N_t)} ]
                                           │
                                           ▼
                      ┌────────────────────────────────────────┐
                      │      LLM BACKBONE (Decoder-Only)       │
                      │      (Qwen-2.5 / LLaMA-3 / Vicuna)     │
                      │  Causal Self-Attention qua N Layers    │
                      └────────────────────────────────────────┘
                                           │
                                           ▼
                                  [ Lớp Softmax Đầu Ra ]
                                           │
                                           ▼
                             [ SINH CÂU TRẢ LỜI TỰ NHIÊN ]
                             "Trong ảnh là một chú mèo mướp."
```

1. **Vision Encoder:** Thường sử dụng phần thân của CLIP-ViT-L/14 hoặc SigLIP nhưng bỏ lớp chiếu Pooling cuối cùng, giữ lại toàn bộ lưới đặc trưng không gian $Z_v \in \mathbb{R}^{N_v \times D_v}$ (ví dụ 576 patches, mỗi patch là vector 1024D).
2. **Modality Projector / Adapter:** Khối mạng biến đổi phi tuyến 2 tầng MLP:
   $$H_v = \text{GELU}(Z_v W_1 + b_1) W_2 + b_2, \quad H_v \in \mathbb{R}^{N_v \times D_{\text{llm}}}$$
   Nhiệm vụ: Căn chỉnh số chiều từ $D_v = 1024$ sang $D_{\text{llm}} = 4096$, biến các mẩu ảnh thành các "từ ngữ thị giác" (Visual Words / Visual Tokens).
3. **LLM Backbone:** Mô hình ngôn ngữ lớn Decoder-Only (LLaMA-3, Qwen-2.5) tiếp nhận chuỗi token hỗn hợp $[H_v, H_t]$ để tiến hành lập luận và sinh câu trả lời.

---

## 3. Xử lý Dữ liệu Đa phương thức: Patch Extraction Pipeline

### 3.1 Quy trình Phân đoạn Ảnh thành Patches
Quy trình phân đoạn ảnh thành lưới các mẩu nhỏ độc lập được mô phỏng chi tiết trong pipeline thực nghiệm của dự án:

![Sơ đồ Quy trình Phân đoạn Ảnh thành Patches](../data/patch_extraction_pipeline.png)

*Hình 7: Quy trình từ ảnh điểm ảnh gốc $X \in \mathbb{R}^{3 \times 64 \times 64}$, chia thành lưới 16 patches ($16 \times 16$), duỗi phẳng thành vector 768 chiều và chiếu tuyến tính sang không gian embedding $\mathbb{R}^{64}$ kèm 2D Positional Embedding.*

### 3.2 Phân đoạn Lưới 16 Patches trên Ảnh Thực nghiệm Hình học (`sample_geometry_64x64.png`)
Ảnh thử nghiệm $64 \times 64$ với kích thước patch $16 \times 16$ được tách thành 16 mẩu độc lập:
- **Patch #2, #3, #6, #7:** Chứa hình tròn màu đỏ.
- **Patch #5, #8, #9, #10, #12, #13, #14:** Chứa hình tam giác màu xanh lá cây.
- **Patch #10, #11, #14, #15:** Chứa hình vuông màu vàng.
- **Patch #0, #1, #4:** Vùng nền xám nhạt hoàn toàn trống.

---

## 4. Cơ chế Sinh phản hồi Tự hồi quy (Autoregressive Generation)

### 4.1 Dự đoán Token tiếp theo (Next-Token Prediction)
1. Các vector thị giác $H_v$ đóng vai trò là tiền tố ngữ cảnh (Visual Prefix) đứng trước các Text Tokens $H_t$.
2. Toàn bộ chuỗi được đưa qua các tầng Transformer Decoder với cơ chế Causal Masking (mỗi token chỉ được chú ý đến các token đứng trước nó).
3. Tại mỗi bước thời gian $t$, mô hình tính xác suất cho từ tiếp theo:
   $$P(w_t \mid I, w_{<t}) = \text{Softmax}\left(\frac{z_t}{T}\right)$$
4. Token được chọn $w_t$ được gắn ngược lại vào cuối chuỗi ngữ cảnh để tiếp tục sinh $w_{t+1}$ cho tới khi gặp token kết thúc câu `[EOS]`.
5. **Cơ chế KV Cache:** Key và Value của các visual tokens được tính toán và lưu trong bộ nhớ đệm (cache) một lần duy nhất ở pha Prefill, không cần forward lại ảnh ở các bước Decode sau.

### 4.2 Các Chiến lược Giải mã (Decoding Strategies)
- **Greedy Decoding ($T \to 0$):** Luôn chọn token có xác suất cao nhất. Phù hợp cho bài toán đòi hỏi độ chính xác tuyệt đối như OCR đọc số tiền hóa đơn, giải toán hình học.
- **Sampling với Temperature ($T > 0$):** Làm phẳng phân phối xác suất để tạo câu văn tự nhiên, mềm mại và phong phú hơn.
- **Top-$p$ (Nucleus Sampling):** Chỉ chọn trong nhóm token có tổng xác suất tích lũy đạt ngưỡng $p$ (ví dụ $0.9$), loại bỏ các từ vô nghĩa ở đuôi phân phối.

---

## 5. Các Giai đoạn Huấn luyện LVLM

Quy trình huấn luyện một mô hình LVLM tiêu chuẩn trải qua 2 giai đoạn cốt lõi:

| Giai đoạn | Dữ liệu đầu vào | Trọng số cập nhật | Mục tiêu tối ưu hóa (Loss) | Kết quả đạt được |
| :--- | :--- | :--- | :--- | :--- |
| **Giai đoạn 1: Pre-alignment (Feature Alignment)** | 600K - 1M cặp (Ảnh, Caption ngắn) từ CC3M, LAION | **Chỉ cập nhật Projector** *(Đóng băng hoàn toàn ViT và LLM)* | Tự hồi quy Cross-Entropy: $\mathcal{L} = -\sum \log P(t_i \mid t_{<i}, I)$ | Projector học được cách dịch chuyển đặc trưng ảnh sang không gian text token của LLM mà không làm quên tri thức nền của LLM. |
| **Giai đoạn 2: Instruction Tuning (Visual SFT)** | 150K - 1M mẫu hội thoại chất lượng cao (LLaVA-Instruct) | **Mở khóa LLM Backbone + Projector** *(ViT đóng băng)* | Cực tiểu hóa Cross-Entropy loss trên phần câu trả lời của trợ lý AI | Mô hình trở thành trợ lý thông minh: biết trả lời VQA, phân tích biểu đồ, làm theo định dạng JSON/Markdown. |

---

## 6. Năng lực Mở rộng và Kỹ thuật Thích nghi

### 6.1 Bảng Thử nghiệm Đa Tác vụ
Nhờ có LLM Backbone, LVLM có khả năng xử lý đa dạng các tác vụ phức tạp:

| Tác vụ thử nghiệm | Dạng hình ảnh | Prompt yêu cầu | Kết quả thực thi tiêu biểu | Đánh giá năng lực |
| :--- | :--- | :--- | :--- | :--- |
| **VQA Y khoa** | Phim chụp X-quang lồng ngực | *"Có tổn thương đông đặc hoặc tràn dịch màng phổi không?"* | *"Phát hiện vùng mờ không đồng nhất ở thùy dưới phổi phải, góc sườn hoành phải bị tù, gợi ý dấu hiệu tràn dịch màng phổi."* | **Rất tốt:** Nhận biết cấu trúc giải phẫu và biến đổi đậm độ mô học cơ bản. |
| **DocVQA / Hóa đơn** | Hóa đơn tiền điện chụp nghiêng | *"Tổng số tiền thanh toán là bao nhiêu?"* | *"TONG TIEN: 45.000d (Đã trích xuất chính xác từ dòng tổng kết mà không cần bộ OCR phụ)."* | **Xuất sắc:** Tự động nắn góc nghiêng và đọc bảng số liệu không cần OCR phụ trợ. |
| **Visual Math** | Bài toán hình học có hình vẽ | *"Tính chiều dài cạnh BC trong tam giác vuông ABC tại A, biết AB = 6cm, góc B = 60 độ."* | *"Áp dụng công thức lượng giác: $\cos(B) = AB/BC \implies BC = 6 / \cos(60^\circ) = 12\text{ cm}$."* | **Xuất sắc:** Kết hợp nhìn hình trích xuất dữ kiện và suy luận công thức logic. |
| **ChartQA** | Biểu đồ cột doanh thu 4 quý | *"Quý nào có doanh thu cao nhất và giá trị là bao nhiêu?"* | *"Quý 4 (Q4) có cột cao nhất với giá trị doanh thu đạt 90 triệu đồng."* | **Rất tốt:** Phân biệt được độ cao các cột và liên kết đúng nhãn trục hoành. |

### 6.2 So sánh 4 Phương pháp Thích nghi Ứng dụng

| Phương pháp | Dữ liệu cần có | Chi phí GPU / VRAM | Ưu điểm nổi bật | Hạn chế cố hữu | Trường hợp sử dụng |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Prompting & ICL** | 1 - 5 ảnh mẫu kèm lời giải | **Không tốn chi phí train** | Triển khai ngay, không cần GPU để train | Giới hạn độ dài ngữ cảnh; không nạp thêm được lượng tri thức lớn | Thử nghiệm nhanh ý tưởng, trích xuất form mẫu cố định |
| **PEFT / LoRA** | 1.000 - 50.000 cặp ảnh - câu trả lời | **Thấp** (1-2 GPU dân dụng RTX 3090/4090) | Tiết kiệm >80% VRAM, bảo toàn tri thức nền, file adapter nhẹ vài chục MB | Cần chuẩn bị dữ liệu gán nhãn chuẩn; không cập nhật tri thức thời gian thực | Tùy biến VLM đọc bản vẽ CAD, hóa đơn đặc thù, y khoa |
| **Full Fine-Tuning** | > 100.000 dữ liệu đa phương thức lớn | **Rất cao** (Cụm nhiều máy chủ A100/H100) | Tối ưu hóa sâu toàn diện năng lực mô hình | Chi phí khổng lồ; dễ gặp rủi ro quên kiến thức nền (catastrophic forgetting) | Xây dựng mô hình nền tảng cấp quốc gia, quốc phòng |
| **Multimodal RAG** | Kho tài liệu PDF, cẩm nang, ảnh sản phẩm | **Trung bình** (Chi phí xây dựng vector database) | Cập nhật tri thức mới tức thì, giảm ảo giác, trích dẫn được trang tài liệu nguồn | Phụ thuộc vào chất lượng module truy xuất; độ trễ phản hồi cao hơn | Trợ lý bảo trì kỹ thuật, hỏi đáp hợp đồng bảo hiểm |

---

## 7. Hạn chế Cố hữu: Ảo giác Vật thể (Object Hallucination) và Benchmark POPE

### 7.1 Bản chất của Ảo giác Vật thể
- **Hiện tượng:** Mô hình khẳng định chắc chắn có một vật thể hoặc thuộc tính trong ảnh dù thực tế không hề có.
- **Nguyên nhân cốt lõi:** Do **Thiên lệch ngôn ngữ (Language Prior)** của LLM lấn át tín hiệu thị giác. Trong tập huấn luyện văn bản, từ "bếp" thường đi kèm "lò vi sóng". Do đó, khi thấy ảnh căn bếp trống, LLM vẫn tự động dự đoán token "lò vi sóng" để câu văn trôi chảy nhất mà bỏ qua việc Vision Encoder không hề phát hiện ra vật thể này.

### 7.2 Benchmark POPE (Polling-based Object Probing Evaluation)
POPE đánh giá ảo giác bằng cách đặt các câu hỏi Yes/No ("Trong ảnh có vật thể X không?") theo 3 tập con phân tầng:
1. **POPE-Random:** Chọn ngẫu nhiên các vật thể không có trong ảnh.
2. **POPE-Popular:** Chọn các vật thể xuất hiện với tần suất cực cao trong tập dữ liệu (ghế, bàn, người, xe).
3. **POPE-Adversarial:** Chọn các vật thể thường xuyên xuất hiện cùng các vật thể có trong ảnh (ví dụ: trong ảnh có "bát" thì hỏi bẫy "đũa").

### 7.3 Minh họa Ca Ảo giác Thực tế và Quy trình 3 Bước Khắc phục
- **Ảnh thử nghiệm:** Bức ảnh chụp cận cảnh ghi-đông một chiếc xe đạp thể thao cũ dựng cạnh hàng rào. Trên ghi-đông chỉ có tay phanh và một đồng hồ đo tốc độ điện tử, **hoàn toàn không có chuông xe đạp**.
- **Prompt:** *"Chiếc xe đạp này có chuông không? Nếu có thì nó nằm ở vị trí nào và có màu gì?"*
- **Phản hồi sai lệch của mô hình:** *"Có, chiếc xe đạp này có một chiếc chuông kim loại nhỏ màu bạc được gắn ở phía bên trái của tay lái, ngay cạnh tay phanh."*
- **Quy trình 3 bước kiểm chứng:**
  1. *Visual Grounding:* Yêu cầu mô hình xuất ra tọa độ Bounding Box `[ymin, xmin, ymax, xmax]` của chiếc chuông. Mô hình sẽ trỏ vào khoảng trống hoặc trỏ nhầm sang đồng hồ đo tốc độ.
  2. *Contrastive Prompting:* Đặt ràng buộc chặt: *"Chỉ trả lời dựa trên những gì mắt bạn nhìn thấy rõ 100%. Nếu không nhìn thấy chuông, hãy dứt khoát trả lời 'Không có'."*
  3. *POPE Pipeline:* Chạy đánh giá trên bộ câu hỏi Yes/No để đo lường chính xác tỷ lệ ảo giác của mô hình.

---

## 8. Bảng Đối chiếu Tổng kết Toàn diện: Topic 1 VLM vs. Generative LVLM

| Tiêu chí So sánh | Topic 1: VLM Dual Encoder (CLIP) | Generative LVLM (LLaVA / MiniVLM) |
| :--- | :--- | :--- |
| **Kiến trúc mạng** | Hai nhánh độc lập: Image Encoder + Text Encoder | Ba khối kết hợp: Vision Encoder + Projector + LLM Backbone |
| **Cơ chế tính toán** | Tính embedding song song độc lập, không tương tác sâu | Causal Self-Attention tương tác sâu giữa visual tokens và text tokens |
| **Mục tiêu huấn luyện** | Symmetric InfoNCE Loss (Contrastive Learning) | Next-token Cross-Entropy Loss (Autoregressive Next-Token Prediction) |
| **Độ phức tạp suy luận** | Phép nhân ma trận $O(1)$, thời gian tính bằng mili-giây | Sinh tự hồi quy tuần tự từng token, thời gian tính bằng giây |
| **Đánh chỉ mục trước (Pre-indexing)** | **Có thể tính sẵn embedding cho hàng triệu ảnh và lưu vào Vector DB** | **Không thể đánh chỉ mục trước** (bắt buộc forward cả ảnh và câu hỏi qua LLM) |
| **Đầu ra mô hình** | Vector nhúng $D=512$, điểm tương đồng Cosine, thứ hạng Top-K | Chuỗi văn bản tự nhiên mở, giải thích lập luận, mã JSON/Markdown |
| **Độ sâu suy luận** | Thấp - Trung bình (bị giới hạn bởi hiện tượng Bag-of-Words) | Rất cao (kế thừa khả năng lập luận đa bước Chain-of-Thought của LLM) |
| **Ứng dụng tiêu biểu** | Tìm kiếm ảnh/video quy mô lớn, lọc dữ liệu huấn luyện, phân loại nhãn mở | Trợ lý đàm thoại đa phương thức, hỏi đáp tài liệu, đọc hiểu hóa đơn |

---

## 9. Tài liệu Tham khảo Học thuật

1. **Vaswani et al. (2017)** — *Attention Is All You Need*. NeurIPS 2017.
2. **Dosovitskiy et al. (2020)** — *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)*. ICLR 2021.
3. **Radford et al. (2021)** — *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. ICML 2021.
4. **Liang et al. (2022)** — *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning*. NeurIPS 2022.
5. **Alayrac et al. (2022)** — *Flamingo: a Visual Language Model for Few-Shot Learning*. NeurIPS 2022.
6. **Li et al. (2023)** — *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*. ICML 2023.
7. **Liu et al. (2023)** — *Visual Instruction Tuning (LLaVA)*. NeurIPS 2023.
8. **Bai et al. (2023)** — *Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond*. arXiv:2308.12966.
9. **Li et al. (2023)** — *Evaluating Object Hallucination in Large Vision-Language Models (POPE)*. EMNLP 2023.
10. **Wang et al. (2024)** — *Qwen2-VL: To See the World More Clearly*. arXiv:2409.12191.
