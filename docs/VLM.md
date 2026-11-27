# Nghiên cứu Chuyên sâu & Báo cáo Thực nghiệm: Vision-Language Models (VLMs)
# Chuyên đề: Học biểu diễn và đối sánh ảnh–văn bản (Dual Encoder & Contrastive Learning)

Tài liệu này cung cấp báo cáo nghiên cứu và thực nghiệm chuyên sâu về **Vision-Language Models (VLMs)** bám sát phạm vi và yêu cầu của đề cương **Topic 1**. 

Trọng tâm của báo cáo tập trung vào:
- Bản chất toán học của bài toán liên kết ảnh–văn bản và khoảng cách ngữ nghĩa (Semantic Gap).
- Kiến trúc Mạng mã hóa kép (Dual Encoder / Bi-Encoder) với hai nhánh độc lập: Vision Transformer (ViT-B/32) và Text Transformer.
- Không gian biểu diễn chung (Shared Multimodal Embedding Space) và chuẩn hóa $L_2$ trên mặt cầu đơn vị.
- Cơ chế Học tương phản (Contrastive Learning) với hàm mất mát đối xứng (Symmetric InfoNCE Loss).
- Đo đạc và đánh giá thực nghiệm định lượng qua mô hình đại diện `openai/clip-vit-base-patch32` trên tập dữ liệu 40 ảnh chụp thực tế và 10 câu truy vấn ground truth phân tầng.

---

## 1. Semantic Gap và Bản chất bài toán liên kết ảnh–văn bản

### 1.1 Khoảng cách ngữ nghĩa (Semantic Gap)
Trong lĩnh vực trí tuệ nhân tạo, **Khoảng cách ngữ nghĩa (Semantic Gap)** là sự sai lệch bản chất giữa biểu diễn dữ liệu cảm biến mức thấp (low-level sensory data) và khái niệm ngữ nghĩa mức cao (high-level semantic concepts):
- **Dữ liệu hình ảnh:** Là các ma trận điểm ảnh (pixels) với giá trị cường độ ánh sáng $X \in \mathbb{R}^{H \times W \times C}$. Máy tính ban đầu chỉ tiếp nhận các con số rời rạc phản ánh độ sáng và màu sắc, hoàn toàn không có ý niệm trừu tượng về các thực thể như "con mèo", "bãi biển" hay "chiếc xe đạp".
- **Dữ liệu văn bản:** Là chuỗi các ký hiệu ngôn ngữ trừu tượng, rời rạc và cô đọng do con người sáng tạo để truyền tải thông điệp ngữ nghĩa.

Mục tiêu cốt lõi của Topic 1 là thu hẹp khoảng cách ngữ nghĩa bằng cách xây dựng một hàm ánh xạ toán học đưa cả hai miền biểu diễn này vào một không gian hình học đa chiều chung. Tại không gian này, khoảng cách hình học giữa hai vector phản ánh chính xác sự tương đồng ngữ nghĩa trong đời thực.

### 1.2 Phân biệt Computer Vision truyền thống, LLM và VLM
Quá trình tiến hóa từ hệ thống đơn phương thức (unimodal) sang đa phương thức (multimodal) được thể hiện qua ba mô hình tiêu biểu:

| Tiêu chí so sánh | Computer Vision truyền thống (CV) | Mô hình Ngôn ngữ Lớn (LLM) | Vision-Language Models (VLM Topic 1) |
| :--- | :--- | :--- | :--- |
| **Dữ liệu đầu vào** | Điểm ảnh thô $X \in \mathbb{R}^{H \times W \times C}$ | Chuỗi token văn bản $T = [t_1, \dots, t_m]$ | **Cả Hình ảnh VÀ Văn bản** |
| **Không gian biểu diễn** | Trích xuất đặc trưng hình học/màu sắc cục bộ | Không gian ẩn ngôn ngữ (Language Embeddings) | **Không gian nhúng chung thống nhất $\mathbb{S}^{D-1}$** |
| **Không gian nhãn** | Không gian đóng cố định (Closed-set: ví dụ 1000 lớp ImageNet) | Không gian từ vựng mở (Open-ended Vocab) | **Không gian khái niệm mở (Open-vocabulary)** |
| **Cơ chế suy luận** | Tích chập CNN / Phân loại Softmax tĩnh | Dự đoán token tiếp theo (Next-token prediction) | **Đo độ tương đồng Cosine giữa 2 vector** |
| **Tác vụ cốt lõi** | Phân loại ảnh, định vị vật thể, phân vùng | Sinh văn bản, hội thoại, dịch thuật | **Truy xuất hai chiều (Retrieval), Zero-shot Classification** |
| **Mô hình đại diện** | ResNet-50, VGG-16, YOLO | GPT-3, LLaMA-3, Qwen-2.5 | **CLIP (ViT-B/32), ALIGN** *(Ghi chú: SigLIP dùng Sigmoid Loss độc lập theo cặp, không dùng Softmax toàn batch)* |

### 1.3 Ứng dụng Thực tế của Biểu diễn Đa phương thức
Không gian biểu diễn chung giữa ảnh và văn bản mang lại những ứng dụng nền tảng:
1. **Tìm kiếm ảnh/video bằng ngôn ngữ tự nhiên (Cross-modal Retrieval):** Cho phép người dùng tìm kiếm dữ liệu trực quan bằng các câu mô tả tự do, giàu ngữ cảnh thay vì phụ thuộc vào thẻ từ khóa thủ công (tags).
2. **Lọc và gán nhãn tự động cho tập dữ liệu quy mô lớn:** Tự động lọc sạch các cặp ảnh–chú thích nhiễu trên Internet để phục vụ tiền huấn luyện các mô hình AI lớn.
3. **Phân loại nhãn mở (Zero-shot Classification):** Nhận diện các danh mục mới mà không cần thu thập ảnh có nhãn để huấn luyện lại mạng.

*Ví dụ minh họa luồng hoạt động:*
Khi người dùng nhập câu truy vấn $Q_T$: `"a cute domestic dog outdoors"`, hệ thống thực hiện:
- Text Encoder trích xuất vector văn bản đã chuẩn hóa $\hat{e}_T \in \mathbb{R}^{512}$.
- Tính tích vô hướng với kho vector ảnh đã trích xuất sẵn $\hat{E}_I$: $s_i = \hat{e}_T \cdot \hat{e}_{I_i}^T$.
- Xếp hạng và trả về Top-3 ảnh có độ tương đồng Cosine cao nhất:
  - **Top-1:** `img_dog_05` (sim: **0.2866**)
  - **Top-2:** `img_dog_01` (sim: **0.2838**)
  - **Top-3:** `img_dog_03` (sim: **0.2754**)
  *(Cả 3 ảnh trả về đều thuộc danh mục `dog`, thể hiện sự hội tụ ngữ nghĩa chính xác).*

---

## 2. Kiến trúc Mạng mã hóa kép (Dual Encoder / Bi-Encoder)

Khác biệt với các kiến trúc kết hợp sâu (Cross-Attention hoặc Fusion Decoder), kiến trúc **Dual Encoder** của Topic 1 vận hành bằng hai nhánh mạng độc lập song song:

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
                 [ Cosine Similarity: s = ê_I · ê_T^T ]
                                    │
                                    ▼
       [ Xếp hạng Truy xuất Top-K / Phân loại Zero-Shot ]
```

### 2.1 Nhánh Thị giác (Image Encoder — ViT-B/32)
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
3. Chuỗi đi qua 12 tầng Transformer với cơ chế Causal Masked Self-Attention (8 heads).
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
$$s = \text{sim}(I, T) = \cos(\theta) = \frac{\hat{e}_I \cdot \hat{e}_T}{\|\hat{e}_I\|_2 \|\hat{e}_T\|_2} = \hat{e}_I \cdot \hat{e}_T^T = \sum_{k=1}^{512} \hat{e}_{I, k} \hat{e}_{T, k} \in [-1.0, 1.0]$$
- $s = 1.0$: Hai vector trùng khít hướng hình học (tương đồng ngữ nghĩa tối đa).
- $s = 0.0$: Hai vector trực giao hoàn toàn (không liên quan ngữ nghĩa).
- $s = -1.0$: Hai vector đối nghịch hướng hình học.

*Lưu ý bản chất:* Phép chiếu tuyến tính và chuẩn hóa $L_2$ chỉ đảm bảo hai vector tương thích về mặt đại số (cùng số chiều, cùng độ dài) để có thể tính tích vô hướng. Chính quá trình huấn luyện tương phản (Contrastive Training) mới làm cho vector của cặp ảnh–văn bản tương ứng hội tụ về gần nhau. Nếu hai ma trận chiếu $W_I, W_T$ là ngẫu nhiên chưa học, điểm tương đồng Cosine thu được hoàn toàn vô nghĩa.

### 3.2 Hiện tượng Khoảng cách phương thức (Modality Gap)
Mặc dù cùng được chiếu về không gian 512 chiều, các nghiên cứu thực nghiệm (Liang et al., NeurIPS 2022) chỉ ra rằng tồn tại **Khoảng cách phương thức (Modality Gap)**:
- Tập hợp vector hình ảnh và tập hợp vector văn bản tập trung thành hai cụm nón tách biệt trên mặt cầu siêu chiều thay vì trộn lẫn hoàn toàn vào nhau.
- **Nguyên nhân chính xác:** Theo phân tích lý thuyết của Liang et al. (2022), khoảng cách này xuất phát từ:
  1. *Hiệu ứng hình nón (Cone Effect):* Do cách khởi tạo ngẫu nhiên của các mạng nơ-ron sâu, các vector đầu ra sau lớp tuyến tính có xu hướng tập trung vào một nón hẹp trong không gian.
  2. *Hệ số nhiệt độ thấp trong Contrastive Loss:* Nhiệt độ $\tau$ nhỏ tối ưu việc đẩy các cặp khác nhau trong batch ra xa, vô tình đẩy toàn bộ phân phối ảnh và phân phối chữ thành hai nón riêng biệt trên mặt cầu.
- **Giới hạn kiểm chứng:** Việc chỉ quan sát biểu đồ chiếu 2D PCA là chưa đủ để kết luận về khoảng cách tuyệt đối trong không gian gốc 512 chiều.
- **[TODO: cần chạy/bổ sung]:** Đề xuất tính toán khoảng cách Cosine hoặc khoảng cách Euclidean trực tiếp giữa hai trọng tâm (centroids) của tập vector ảnh và tập vector văn bản trong không gian 512 chiều:
  $$\text{dist}(\mathbf{c}_I, \mathbf{c}_T) = 1 - \frac{\mathbf{c}_I \cdot \mathbf{c}_T}{\|\mathbf{c}_I\|_2 \|\mathbf{c}_T\|_2}, \quad \mathbf{c}_I = \frac{1}{N}\sum_{i=1}^N \hat{e}_{I_i}, \; \mathbf{c}_T = \frac{1}{M}\sum_{j=1}^M \hat{e}_{T_j}$$

![Phân bố Không gian Biểu diễn Chung 2D PCA](../output/topic1/embedding_space_2d.png)

*Hình 1: Phân tích PCA 2 chiều biểu diễn 40 vector ảnh (8 danh mục) và 8 vector văn bản mô tả. Các cụm ảnh thuộc cùng danh mục gom nhóm rõ rệt, đồng thời khoảng cách phương thức giữa cụm ảnh và cụm chữ được thể hiện trực quan.*

### 3.3 Phân tích Ma trận Tương đồng Cosine 3x3
Để minh họa khả năng phân biệt ngữ nghĩa, ma trận tương đồng $3 \times 3$ được đo đạc giữa 3 ảnh đại diện (`img_dog_01`, `img_bicycle_01`, `img_pizza_01`) và 3 câu mô tả tương ứng (`"A cute domestic dog outdoors"`, `"A vintage bicycle parked by a wall"`, `"A hot pepperoni pizza with cheese"`):

![Ma trận Tương đồng Cosine 3x3](../output/topic1/similarity_matrix_3x3.png)

*Hình 2: Ma trận Cosine Similarity $3 \times 3$ giữa ảnh và câu mô tả. Đường chéo chính (cặp khớp đúng) luôn đạt điểm tương đồng vượt trội ($0.27 - 0.31$) so với các phần tử ngoài đường chéo ($0.15 - 0.20$), chứng minh ranh giới phân tách ngữ nghĩa rất rõ ràng.*

---

## 4. Contrastive Learning và Hàm mất mát Đối xứng (Symmetric InfoNCE)

### 4.1 Nguyên lý Học tương phản
Học tương phản (Contrastive Learning) huấn luyện mô hình dựa trên nguyên lý so sánh tương đối:
- **Kéo gần (Pull together):** Cực đại hóa độ tương đồng giữa cặp ảnh - văn bản khớp đúng (Positive pair: ảnh chú chó và câu `"a photo of a dog"`).
- **Đẩy xa (Push apart):** Cực tiểu hóa độ tương đồng giữa các cặp không khớp (Negative pairs: ảnh chú chó với $N-1$ câu mô tả khác trong cùng batch).

### 4.2 Công thức Toán học Symmetric InfoNCE Loss
Trong một mini-batch gồm $N$ cặp ảnh - văn bản $\{(I_1, T_1), (I_2, T_2), \dots, (I_N, T_N)\}$:

1. **Phân biệt độ tương đồng Cosine ($s$) và Logits ($z$):**
   - Độ tương đồng Cosine: $s_{i, j} = \hat{e}_{I_i} \cdot \hat{e}_{T_j}^T \in [-1.0, 1.0]$.
   - Điểm Logits sau khi co giãn nhiệt độ:
     $$z_{i, j} = \frac{s_{i, j}}{\tau} = s_{i, j} \cdot \text{logit\_scale}$$
   *Vai trò của tham số $\tau$ (logit_scale):* Do điểm cosine sau chuẩn hóa chỉ dao động trong đoạn hẹp $[0.15, 0.35]$, nếu đưa trực tiếp vào hàm Softmax thì phân phối xác suất sẽ rất phẳng, gradient bị triệt tiêu. Tham số $\tau = 0.01$ (tương ứng `logit_scale` $= 100.0$) khuếch đại khoảng cách logit, làm cho phân phối xác suất sau Softmax sắc nét, giúp mô hình tự tin phân loại và cung cấp gradient đủ mạnh.

2. **Cấu trúc Ma trận Đối sánh:**
   - **Cặp dương (Positive Pairs):** Các phần tử nằm trên đường chéo chính ($i = j$), mục tiêu là cực đại hóa $z_{i, i}$.
   - **Cặp âm (Negative Pairs):** Toàn bộ $N(N - 1)$ phần tử nằm ngoài đường chéo ($i \neq j$), mục tiêu là cực tiểu hóa $z_{i, j}$.

3. **Hàm mất mát hai chiều đối xứng:**
   - **Chiều Ảnh sang Văn bản ($\mathcal{L}_{I \to T}$ - Cross-Entropy theo hàng):**
     $$\mathcal{L}_{I \to T} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(z_{i, i})}{\sum_{j=1}^{N} \exp(z_{i, j})}$$
   - **Chiều Văn bản sang Ảnh ($\mathcal{L}_{T \to I}$ - Cross-Entropy theo cột):**
     $$\mathcal{L}_{T \to I} = -\frac{1}{N} \sum_{j=1}^{N} \log \frac{\exp(z_{j, j})}{\sum_{i=1}^{N} \exp(z_{i, j})}$$
   - **Mất mát tổng hợp:**
     $$\mathcal{L}_{\text{total}} = \frac{1}{2} (\mathcal{L}_{I \to T} + \mathcal{L}_{T \to I})$$

4. **Vai trò Mẫu âm và Tính đối xứng:**
   - Hiện tượng sụp đổ biểu diễn (Representation Collapse) được ngăn chặn nhờ **các cặp âm** (negative pairs liên tục đẩy các vector phân tán ra khắp bề mặt mặt cầu đơn vị).
   - Tính đối xứng giúp quá trình tối ưu lan truyền gradient đồng đều cho cả hai nhánh Image Encoder và Text Encoder.
   - Batch càng lớn càng cung cấp nhiều mẫu âm ($N^2 - N$) giúp học biểu diễn phân biệt tốt hơn (như CLIP dùng batch 32.768), song cũng tiềm ẩn nguy cơ mẫu âm giả (False Negatives — hai mẫu khác nhau trong batch có nội dung ngữ nghĩa trùng nhau).

### 4.3 Kết quả Thực nghiệm Định lượng trên Batch 8 Danh mục
Khảo sát ma trận đối sánh $8 \times 8$ trên batch gồm 8 ảnh đại diện cho 8 danh mục ngữ nghĩa khác nhau (`beach`, `bicycle`, `car`, `cat`, `dog`, `guitar`, `mountain`, `pizza`):
- **Hệ số tỷ lệ Logit (`logit_scale`):** $100.0$ (tương ứng nhiệt độ $\tau = 0.01$).
- **InfoNCE Loss khi khớp đúng nhãn (Aligned Batch):**
  - $\mathcal{L}_{I \to T} = 0.0035$
  - $\mathcal{L}_{T \to I} = 0.0112$
  - $\mathcal{L}_{\text{total}} = \mathbf{0.0074}$
- **InfoNCE Loss khi xáo trộn nhãn cố định (Shuffled Batch - hoán vị vòng tròn):**
  - $\mathcal{L}_{\text{total}} = \mathbf{9.8723}$
- **Đánh giá hình phạt:** Mất căn chỉnh ngữ nghĩa khiến hàm mất mát tăng vọt từ $0.0074$ lên $9.8723$, tương ứng mức phạt gấp **1339.3 lần**.

![Ma trận Contrastive Learning Batch 8x8](../output/topic1/contrastive_batch_matrix.png)

*Hình 3: Ma trận tương đồng và phân phối xác suất Softmax trên batch 8 danh mục. Các giá trị tập trung cao độ ở đường chéo chính (Positive pairs), thể hiện độ tự tin phân loại cực cao của mô hình.*

---

## 5. Biểu diễn đặc trưng và Trace dữ liệu 10 bước qua mạng

Để kiểm chứng cơ chế biến đổi đại số, quy trình thực hiện một lần duyệt chuyển tiếp (forward pass) trên mini-batch mẫu gồm $N = 4$ ảnh và 4 câu mô tả (chọn kích thước batch 4 nhằm mục đích minh họa và theo dõi hình dạng tensor một cách trực quan, khác với batch 8 ở mục 4 dùng để đánh giá ma trận đối sánh 8 danh mục):

| Bước | Thành phần mạng | Tên Tensor | Kích thước Tensor (Shape) | Ý nghĩa toán học |
| :---: | :--- | :--- | :---: | :--- |
| **1** | Đầu vào Thị giác | `pixel_values` | `[4, 3, 224, 224]` | Batch 4 ảnh màu RGB chuẩn hóa theo tham số CLIP (mean $\approx [0.4815, 0.4578, 0.4082]$, std $\approx [0.2686, 0.2613, 0.2758]$) |
| **2** | Patch Embedding | `patches_proj` | `[4, 49, 768]` | 49 patches ($32 \times 32$), mỗi patch chiếu thành vector 768D |
| **3** | Thêm CLS & Pos Embed | `vision_tokens` | `[4, 50, 768]` | Ghép token `[CLS]` và cộng vị trí không gian 1D |
| **4** | ViT 12 Transformer Layers | `vision_hidden` | `[4, 50, 768]` | Trích xuất đặc trưng sâu qua Self-Attention |
| **5** | Visual Projection | `vision_proj` | `[4, 512]` | Chiếu vector `[CLS]` qua ma trận $W_I \in \mathbb{R}^{768 \times 512}$ |
| **6** | L2 Normalization (Vision) | `image_embeds` | `[4, 512]` | Chuẩn hóa Euclidean $\|\hat{e}_I\|_2 = 1.0$ trên mặt cầu $\mathbb{S}^{511}$ |
| **7** | Đầu vào Ngôn ngữ | `input_ids` | `[4, 8]` | Batch 4 câu được mã hóa BPE (kèm SOS và EOS) |
| **8** | Text Transformer Layers | `text_hidden` | `[4, 8, 512]` | Xử lý qua 12 tầng Masked Causal Self-Attention |
| **9** | Text Projection + L2 Norm | `text_embeds` | `[4, 512]` | Trích xuất vector tại vị trí `[EOS]`, chiếu qua $W_T$ và chuẩn hóa $L_2$ |
| **10** | Dot Product + Logit Scale | `similarity_logits` | `[4, 4]` | Nhân ma trận $\hat{E}_I \cdot \hat{E}_T^T \times 100.0$ cho ra ma trận đối sánh logits $z_{i, j}$ |

---

## 6. Phân loại Zero-shot và Kỹ thuật Prompt Engineering

### 6.1 Cơ chế Phân loại Zero-shot
Zero-shot Classification trong CLIP thực chất là một bộ phân loại tuyến tính (Linear Classifier) trên không gian embedding chuẩn hóa:
1. Cho trước tập $C$ lớp đối tượng mục tiêu: $\mathcal{C} = \{c_1, c_2, \dots, c_C\}$.
2. Với mỗi lớp $c_k$, dùng khuôn mẫu prompt để sinh ra câu mô tả $T_k$ (ví dụ: `"a photo of a {c_k}."`).
3. Đưa $C$ câu văn qua Text Encoder và chuẩn hóa để thu được $C$ vector nhúng đại diện lớp: $\hat{w}_k = \hat{e}_{T_k} \in \mathbb{R}^{512}$.
4. Khi có ảnh mới $I$, trích xuất $\hat{e}_I \in \mathbb{R}^{512}$.
5. Tính điểm tương đồng Cosine $s_k = \hat{e}_I \cdot \hat{w}_k^T$, nhân tỷ lệ logit $z_k = s_k / \tau$, và tính xác suất Softmax:
   $$P(y = c_k \mid I) = \frac{\exp(z_k)}{\sum_{j=1}^{C} \exp(z_j)} = \frac{\exp((\hat{e}_I \cdot \hat{e}_{T_k}^T) / \tau)}{\sum_{j=1}^{C} \exp((\hat{e}_I \cdot \hat{e}_{T_j}^T) / \tau)}$$

*Bảng minh họa phân phối xác suất Softmax trên 8 lớp cho ảnh mẫu `img_dog_01` (với template `"a photo of a {cls}."`):*

| Lớp ($c$) | Câu Prompt ($T_c$) | Điểm Cosine ($s_c$) | Logit ($z_c = s_c \times 100$) | Xác suất Softmax ($P(c \mid I)$) |
| :--- | :--- | :---: | :---: | :---: |
| **dog** (Đúng) | `"a photo of a dog."` | **0.2838** | **28.38** | **99.98%** |
| **cat** | `"a photo of a cat."` | 0.1985 | 19.85 | 0.02% |
| **bicycle** | `"a photo of a bicycle."` | 0.1652 | 16.52 | < 0.01% |
| **car** | `"a photo of a car."` | 0.1540 | 15.40 | < 0.01% |
| **beach** | `"a photo of a beach."` | 0.1420 | 14.20 | < 0.01% |
| **mountain** | `"a photo of a mountain."` | 0.1385 | 13.85 | < 0.01% |
| **pizza** | `"a photo of a pizza."` | 0.1290 | 12.90 | < 0.01% |
| **guitar** | `"a photo of a guitar."` | 0.1215 | 12.15 | < 0.01% |

*Đánh giá học thuật:* Nhãn "Zero-shot" mang ý nghĩa mô hình không được huấn luyện lại trên tập 40 ảnh này. Tuy nhiên, tập tiền huấn luyện 400M cặp của CLIP có thể đã chứa các khái niệm này. Thêm vào đó, 8 lớp trong demo có sự tách biệt thị giác rất lớn nên kết quả 100% chưa khẳng định được năng lực phân loại trên các lớp khó hay tương đồng cao.
- **[TODO: cần chạy/bổ sung]:** Đề xuất thử nghiệm Linear Probe (huấn luyện Logistic Regression trên vector embedding đóng băng của CLIP) để so sánh với trọng số zero-shot.

### 6.2 So sánh Định lượng 4 Chiến lược Prompt trên 40 Ảnh Thực tế
Định nghĩa **Mean Margin**: Là hiệu số trung bình giữa điểm tương đồng Cosine của lớp dự đoán đúng (Top-1) và lớp có điểm cao thứ nhì (Top-2): $\text{Margin} = \text{sim}_{\text{Top-1}} - \text{sim}_{\text{Top-2}}$.

| Chiến lược Prompt | Khuôn mẫu Prompt | Top-1 Acc | Mean Top-1 Sim | Mean Softmax Conf. | Mean Margin | Phân tích học thuật |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Strategy 1: Raw** | `"{cls}"` | **100.0%** | **0.2684** | **98.74%** | **0.0634** | Nhãn đơn thiếu ngữ cảnh câu tự nhiên của tập tiền huấn luyện WIT 400M. |
| **Strategy 2: Template** | `"a photo of a {cls}."` | **100.0%** | **0.2833** | **99.46%** | **0.0719** | Biên phân cách tăng **+13.4%** nhờ căn chỉnh đúng phân phối câu hoàn chỉnh. |
| **Strategy 3: Ensemble** | Trung bình 7 prompts | **100.0%** | **0.2849** | **99.56%** | **0.0752** | Độ tự tin cao nhất nhờ giảm phương sai ngẫu nhiên của các từ riêng lẻ. |
| **Strategy 4: Prompt lệch phong cách** | `"a black and white sketch of a {cls}."` *(trên 40 ảnh thật)* | **100.0%** | **0.2358** | **99.40%** | **0.0779** | Điểm tương đồng tuyệt đối sụt giảm mạnh **-17.2%** do lệch văn phong mô tả giữa prompt phác thảo và ảnh thật, nhưng Mean Margin lại đạt cao nhất. |

![Độ nhạy Prompt Zero-shot 4 Panel](../output/topic1/zero_shot_prompt_sensitivity.png)

*Hình 4: Đánh giá độ nhạy Prompt qua 4 chỉ số: Accuracy, Mean Cosine Similarity, Softmax Confidence và Margin. Cần lưu ý Strategy 4 đạt Mean Margin cao nhất (0.0779), trong khi Ensemble đạt Mean Similarity cao nhất (0.2849).*

*Các nhận định học thuật cốt lõi:*
1. **Về kết quả phân loại:** Do cả 4 chiến lược đều đạt Accuracy 100.0%, thí nghiệm này **chỉ chứng minh thay đổi prompt làm thay đổi điểm tương đồng và biên phân cách (Margin), chưa chứng minh được làm thay đổi kết quả phân loại**.
2. **So sánh điểm tuyệt đối:** Điểm Cosine tuyệt đối giữa các prompt không thể so sánh trực tiếp để kết luận prompt nào tốt hơn, vì cấu trúc câu khác nhau tạo ra độ dịch chuyển hệ thống trong không gian vector; chỉ số Margin mới là tiêu chí phân tách đáng tin cậy.
3. **Phân biệt Domain Shift:** Gọi Strategy 4 là "prompt lệch phong cách" thay vì "Domain Shift", vì 40 ảnh thử nghiệm vẫn là ảnh chụp thực tế. Domain shift thực thụ cần ảnh vẽ chì hoặc hoạt hình thật.
4. **[TODO: cần chạy/bổ sung]:**
   - Đề xuất thử nghiệm trên ảnh thực sự thuộc miền khác (sketch/cartoon) để kiểm chứng Domain Shift thực thụ.
   - Đề xuất thử nghiệm trên từ đa nghĩa (ví dụ "crane", "boxer") hoặc tập nhãn chi tiết để xem prompt có làm đổi Accuracy hay không.

### 6.3 Thử nghiệm Phân loại Mịn (Fine-grained Guitar Test)
Khảo sát độ nhạy cú pháp trên 5 ảnh thuộc danh mục `guitar` với thông tin thực tế từ metadata:
- `img_guitar_01`: Đàn guitar gỗ acoustic đặt trong phòng trên giá đỡ.
- `img_guitar_02`: Đàn guitar điện trên sân khấu với ánh sáng biểu diễn.
- `img_guitar_03`: Chi tiết thùng đàn gỗ và dây đàn.
- `img_guitar_04`: Đàn guitar điện thân đặc đặt trên nền tối.
- `img_guitar_05`: Đầu cần đàn và các khóa lên dây.

*Nhận định phương pháp luận:* Hai lần thử nghiệm trước đây sử dụng hai tập nhãn khác nhau về số lượng và ngữ nghĩa (tập chi tiết gồm 4 lớp: `acoustic`, `electric`, `bass`, `classical`; tập mơ hồ gồm 3 lớp: `wooden musical instrument`, `modern electric musical gadget`, `generic string instrument`) và không có nhãn ground-truth cố định cho phân loại mịn. Do đó, hai kết quả này không tương đương và không thể so sánh định lượng trực tiếp. Kết quả chỉ dừng ở mức quan sát định tính: việc thay đổi tập nhãn ứng viên và độ chi tiết của prompt làm dịch chuyển phân phối dự đoán của mô hình.

---

## 7. Hệ thống Truy xuất Ảnh–Văn bản Hai chiều (Cross-Modal Retrieval)

### 7.1 Cơ chế Truy xuất Hai chiều
- **Text-to-Image Retrieval (T2I):** Người dùng nhập câu truy vấn văn bản $Q_T$, hệ thống tính $\hat{e}_{Q_T}$, nhân với toàn bộ 40 vector ảnh đã lưu trữ trước $\hat{E}_I$, sắp xếp giảm dần theo điểm Cosine Similarity và trích xuất Top-K ảnh cao nhất.
- **Image-to-Text Retrieval (I2T):** Người dùng cung cấp ảnh $Q_I$, hệ thống tính $\hat{e}_{Q_I}$, nhân với kho văn bản $\hat{E}_T$, sắp xếp và trích xuất Top-K câu mô tả khớp nhất.

### 7.2 Các Chỉ số Đánh giá Chuẩn
- **Hit@K:** Nhận giá trị 1 nếu có ÍT NHẤT một ảnh đúng thuộc Ground Truth xuất hiện trong Top-K kết quả trả về:
  $$\text{Hit}@K = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{I}\left( |\text{Top}_K(q) \cap \text{GT}(q)| \ge 1 \right)$$
- **Recall@K (R@K):** Tỷ lệ phần trăm tổng số ảnh đúng của truy vấn được tìm thấy trong Top-K:
  $$\text{Recall}@K(q) = \frac{|\text{Top}_K(q) \cap \text{GT}(q)|}{|\text{GT}(q)|}$$
- **Mean Reciprocal Rank (MRR):** Trung bình cộng nghịch đảo thứ hạng của kết quả đúng đầu tiên:
  $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$

### 7.3 Bảng Số liệu Thực nghiệm Tổng hợp

| Chiều truy xuất | Số lượng mẫu | Thư viện đối sánh (Gallery) | Hit@1 / R@1 | Hit@5 / R@5 | MRR | Ghi chú đánh giá |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Text-to-Image (T2I)** | 10 truy vấn phân tầng | Kho 40 ảnh thực tế | **70.0%** (7/10) | **100.0%** (10/10) | **0.8250** | 100% truy vấn có ít nhất 1 ảnh đúng trong Top-5; MRR đạt mức cao |
| **Image-to-Text (I2T)** | 40 ảnh thực tế | 40 câu mô tả gốc chi tiết | **37.5%** (15/40) | **97.5%** (39/40) | **0.5517** | 97.5% ảnh tìm thấy câu mô tả chính xác 1-1 trong Top-5 câu xếp hạng đầu |

*Phân tích kết quả thực nghiệm:*
1. **Về kết quả Hit@5 = 100.0% ở T2I:** Do mỗi danh mục trong tập dữ liệu chỉ gồm 5 ảnh, khi mô hình đã nhận diện đúng danh mục thô của câu truy vấn thì Top-5 kết quả trả về gần như bao trọn toàn bộ ảnh của danh mục đó. Vì vậy, Hit@5 = 100.0% gần như là hiển nhiên một khi đã phân loại đúng lớp; Hit@1 và MRR mới là các chỉ số thực sự mang tính phân biệt năng lực đối sánh chi tiết.
2. **Hiệu năng theo tầng độ khó (Hit@1):**
   - **Easy (Q01–Q04):** **100.0%** (4/4 truy vấn đúng ngay ở Rank 1).
   - **Medium (Q05–Q07):** **66.7%** (2/3 truy vấn đúng ở Rank 1; Q07 lỗi Top-1).
   - **Hard (Q08–Q10):** **33.3%** (1/3 truy vấn đúng ở Rank 1; Q08, Q10 lỗi Top-1).
3. **Giải thích chênh lệch giữa I2T ($R@1 = 37.5\%$) và Zero-shot Accuracy ($100\%$):**
   Trong Zero-shot Classification, mô hình chỉ chọn giữa 8 nhãn lớp thô (dog, cat, bicycle,...) vốn có ranh giới thị giác tách biệt. Ngược lại trong I2T, mô hình phải tìm chính xác câu mô tả 1-đối-1 duy nhất trong số 40 câu văn chi tiết (trong đó có tới 5 câu khác nhau đều mô tả về chó với ngữ cảnh gần nhau). Tuy nhiên, chỉ số $R@5 = 97.5\%$ (39/40) khẳng định câu mô tả chính xác hầu như luôn nằm sát trong Top-5.

### 7.4 Chi tiết 10 Câu Truy vấn Text-to-Image (`output/topic1/retrieval_results.csv`)
*(Tập Ground Truth được chốt cố định trước khi thực nghiệm trong file `data/dataset_topic1/queries_ground_truth.json`)*

| ID | Độ khó | Câu truy vấn văn bản | Ảnh đúng (Ground Truth) | Top-1 Trả về | Sim Top-1 | Hit@1 | Top-5 Ảnh trả về | Hit@5 | Recall@5 | MRR |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **Q01** | Easy | a cute domestic dog outdoors | dog_01, 02, 03, 04, 05 (5 ảnh) | `img_dog_05` | 0.2866 | True | dog_05, dog_01, dog_03, dog_04, dog_02 | True | 100% | 1.00 |
| **Q02** | Easy | a feline domestic cat portrait | cat_01, 02, 03, 04, 05 (5 ảnh) | `img_cat_01` | 0.3084 | True | cat_01, cat_05, cat_02, cat_04, cat_03 | True | 100% | 1.00 |
| **Q03** | Easy | a hot baked pepperoni pizza with cheese | pizza_01, 02, 03, 04, 05 (5 ảnh) | `img_pizza_05` | 0.3062 | True | pizza_05, pizza_01, pizza_04, pizza_02, pizza_03 | True | 100% | 1.00 |
| **Q04** | Easy | a high mountain peak landscape | mountain_01, 02, 03, 04, 05 (5 ảnh) | `img_mountain_03` | 0.2867 | True | mountain_03, mountain_04, mountain_01, mountain_02, mountain_05 | True | 100% | 1.00 |
| **Q05** | Medium | a vintage bicycle parked against a wall | bicycle_01, bicycle_04 (2 ảnh) | `img_bicycle_01` | 0.2943 | True | bicycle_01, bicycle_03, bicycle_05, bicycle_04, bicycle_02 | True | 100% | 1.00 |
| **Q06** | Medium | tropical beach with turquoise ocean water and sand | beach_01, 02, 03, 04 (4 ảnh) | `img_beach_03` | 0.2826 | True | beach_03, beach_01, beach_04, beach_02, beach_05 | True | 100% | 1.00 |
| **Q07** | Medium | an acoustic wooden guitar resting indoors | guitar_01, guitar_03 (2 ảnh) | `img_guitar_02` | 0.2972 | False | guitar_02, guitar_01, guitar_04, guitar_03, cat_02 | True | 100% | 0.50 |
| **Q08** | Hard | an electric guitar on stage under concert lights | guitar_02, guitar_04 (2 ảnh) | `img_guitar_03` | 0.3272 | False | guitar_03, guitar_04, guitar_02, guitar_01, guitar_05 | True | 100% | 0.50 |
| **Q09** | Hard | a modern motor vehicle on open asphalt road | car_01, car_04, car_05 (3 ảnh) | `img_car_01` | 0.2355 | True | car_01, car_02, car_03, car_05, car_04 | True | 100% | 1.00 |
| **Q10** | Hard | a mountain valley with clear reflection in lake water | mountain_05 (1 ảnh) | `img_mountain_01` | 0.2648 | False | mountain_01, mountain_03, mountain_04, mountain_05, mountain_02 | True | 100% | 0.25 |

![Lưới Hiển thị Top-5 Kết quả Truy xuất](../output/topic1/retrieval_top5_grid.png)

*Hình 5: Lưới trực quan hóa kết quả truy xuất Top-5 cho các câu truy vấn tiêu biểu. Hàng viền xanh lá thể hiện kết quả khớp đúng danh mục.*

---

## 8. Đánh giá Thực nghiệm và Giới hạn Cố hữu của Dual Encoder

### 8.1 Phân tích Chuyên sâu 3 Ca Lỗi Top-1 (Dưới dạng Giả thuyết)
Trong 10 câu truy vấn, có đúng 3 câu không đạt Hit@1 (nhưng đều đạt Hit@5):

1. **Truy vấn Q07 ("an acoustic wooden guitar resting indoors", Medium):**
   - *Hiện tượng:* Top-1 trả về `img_guitar_02` (sim 0.2972, Hit@1 = False) thay vì ảnh mục tiêu `img_guitar_01` (đứng Rank 2 với sim 0.2921) và `img_guitar_03` (Rank 4). Chênh lệch điểm số giữa Top-1 và Rank 2 chỉ là $0.0051$ (trạng thái gần như hòa nhau).
   - *Giả thuyết:* Từ khóa thực thể chính "guitar" kích hoạt đặc trưng thị giác rất mạnh, lấn át cụm từ bổ nghĩa "acoustic wooden". Cấu trúc đàn guitar ở `img_guitar_02` rất rõ nét, dẫn đến sự nhầm lẫn về phân loại thuộc tính chi tiết.
   - *Đề xuất kiểm chứng:* Thử nghiệm prompt loại bỏ từ "guitar", chỉ giữ `"an acoustic wooden instrument resting indoors"` để so sánh lại điểm số giữa `img_guitar_01` và `img_guitar_02`.
2. **Truy vấn Q08 ("an electric guitar on stage under concert lights", Hard):**
   - *Hiện tượng:* Top-1 trả về `img_guitar_03` (sim 0.3272, Hit@1 = False) thay vì ảnh mục tiêu `img_guitar_04` (Rank 2) và `img_guitar_02` (Rank 3).
   - *Giả thuyết:* Ánh đèn vàng ấm áp trong nhà ở ảnh `img_guitar_03` có thể đã kích hoạt tương quan giả với cụm từ "concert lights", làm giảm trọng số chú ý đến yếu tố sân khấu ở hậu cảnh tối.
   - *Đề xuất kiểm chứng:* Tách prompt thành `"an electric guitar on stage"` (loại bỏ cụm từ ánh sáng) để kiểm tra xem `img_guitar_04` hoặc `img_guitar_02` có vươn lên Top-1 hay không.
3. **Truy vấn Q10 ("a mountain valley with clear reflection in lake water", Hard):**
   - *Hiện tượng:* Top-1 trả về `img_mountain_01` (sim 0.2648, Hit@1 = False) trong khi ảnh hồ nước soi bóng núi `img_mountain_05` đứng ở Rank 4 (sim 0.2520, Reciprocal Rank = 0.25).
   - *Giả thuyết:* CLIP ưu tiên đặc trưng thực thể chính (đỉnh núi đá nhọn sắc nét tương phản cao) hơn là mối quan hệ phản chiếu hình học trên mặt nước (reflection).
   - *Đề xuất kiểm chứng:* Đổi prompt thành `"water reflecting mountains in a lake valley"` (đưa thực thể mặt nước lên đầu) để kiểm tra sự chuyển dịch trọng số chú ý.

![Phân tích Đối sánh Ca Lỗi](../output/topic1/error_analysis_cases.png)

*Hình 6: Đối sánh song song Top-1 trả về sai lệch so với Ground Truth thực tế cho 3 câu truy vấn Q07, Q08, Q10.*

### 8.2 Thử nghiệm Vùng biên (Boundary Tests)
Khảo sát phản ứng của Dual Encoder đối với các miền dữ liệu phi tự nhiên:

1. **Phân loại thể loại tài liệu (Document Classification trên 3 ảnh mẫu):**
   - Hóa đơn (`sample_receipt.png`): **0.2527** so với **0.2501** (chênh **0.0026**).
   - Biểu đồ (`sample_chart.png`): **0.2569** so với **0.2280** (chênh **0.0289**).
   - Hình học (`sample_geometry.png`): **0.2586** so với **0.2572** (chênh **0.0014**).
   - *Đánh giá:* Cả 3 ảnh đều phân loại đúng nhưng biên phân cách rất sát nút ($0.0014 - 0.0289$) do CLIP ViT-B/32 được tiền huấn luyện chủ yếu trên ảnh chụp tự nhiên (WIT 400M) nên độ phân tách kém trên đồ họa/tài liệu.
2. **Thử nghiệm Đọc tài liệu Hóa đơn (OCR trên `sample_receipt.png`):**
   - Câu có số tiền đúng (`"a receipt showing total amount 45.50 dollars"`) đạt sim **0.2359**, trong khi câu số tiền bịa (`"a receipt showing total amount 999.99 dollars"`) đạt **0.2511**. CLIP thất bại trong việc phân biệt các ký tự số nhỏ ở độ phân giải $224 \times 224$.
3. **Thử nghiệm Đọc giá trị Biểu đồ (ChartQA trên `sample_chart.png`):**
   - Câu mô tả đúng (`"a bar chart where Q4 has the highest revenue of 90"`) đạt sim **0.2655**, trong khi câu mô tả sai (`"a bar chart where Q1 has the highest revenue of 90"`) đạt **0.2699**. CLIP không thể đối chiếu nhãn trục hoành (Q1 vs Q4) với chiều cao cột tương ứng để suy luận định lượng.
4. **Thử nghiệm Lỗi liên kết thuộc tính (Attribute Binding / Bag-of-Words Bias trên `sample_geometry.png`):**
   - Cụm từ đúng (`"a digital graphic with a red circle at the top and a green triangle in the center"`) đạt sim **0.3235**, trong khi cụm từ đảo màu (`"a digital graphic with a green circle at the top and a red triangle in the center"`) đạt **0.3243**.
   - *Đánh giá:* CLIP xử lý văn bản gần như "túi từ" (Bag-of-Words), ghi nhận sự hiện diện của các khái niệm màu sắc và hình dạng nhưng không ràng buộc được đúng thuộc tính với từng vật thể.

---

## 9. Hướng Mở rộng: Từ Mô hình Đối sánh sang Mô hình Tạo sinh (LVLM)

Mô hình Dual Encoder (như CLIP) được thiết kế chuyên biệt cho tác vụ đối sánh (discriminative task): trích xuất đặc trưng và tính toán độ tương đồng hình học giữa hai vector độc lập. Kiến trúc này không thể trực tiếp sinh văn bản tự do, trả lời câu hỏi mở (VQA) hay đàm thoại đa phương thức vì ảnh không phải là đầu vào của nhánh ngôn ngữ và mô hình không có bộ giải mã tự hồi quy (Autoregressive Decoder).

Để thực hiện các tác vụ tạo sinh văn bản từ hình ảnh, hướng mở rộng tự nhiên là kết hợp bộ trích xuất đặc trưng thị giác (Vision Encoder) với một Mô hình Ngôn ngữ Lớn (LLM Backbone) thông qua các tầng điều hợp (Projector/Adapter) tạo thành các Large Vision-Language Models (LVLMs như LLaVA, BLIP-2, Qwen-VL), hoặc sử dụng các kiến trúc có bộ giải mã tạo sinh (như ClipCap, CoCa). Các kiến trúc tạo sinh này thuộc phạm vi của các đề tài nghiên cứu chuyên sâu khác.

---

## 10. Bảng Đối chiếu Tóm tắt: Dual Encoder (Topic 1) vs. Generative LVLM

| Tiêu chí So sánh | Topic 1: Dual Encoder (CLIP) | Generative LVLM (LLaVA / BLIP-2) |
| :--- | :--- | :--- |
| **Kiến trúc mạng** | Hai nhánh độc lập: Image Encoder + Text Encoder | Ba khối tích hợp: Vision Encoder + Projector + LLM Backbone |
| **Mục tiêu huấn luyện** | Symmetric InfoNCE Loss (Contrastive Learning) | Next-token Cross-Entropy Loss (Autoregressive Generation) |
| **Độ phức tạp & Suy luận** | Phép nhân ma trận $O(M \cdot D)$ (hoặc $O(\log M)$ với ANN); có thể đánh chỉ mục trước (Offline Pre-indexing) | Giải mã tự hồi quy từng token qua LLM; không thể đánh chỉ mục trước cho ảnh |
| **Đầu ra mô hình** | Vector nhúng $D=512$, điểm Cosine, thứ hạng Top-K | Chuỗi văn bản tự nhiên mở, phân tích lập luận, hội thoại đa vòng |

---

## 11. Tài liệu Tham khảo Học thuật

1. **Vaswani, A., et al. (2017).** *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS 2017).
2. **Dosovitskiy, A., et al. (2020).** *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)*. International Conference on Learning Representations (ICLR 2021).
3. **Radford, A., et al. (2021).** *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. International Conference on Machine Learning (ICML 2021).
4. **Liang, V. W., et al. (2022).** *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning*. Advances in Neural Information Processing Systems (NeurIPS 2022).
