# TOPIC 1: BÁO CÁO PHẢN BIỆN VÀ VẤN ĐÁP BẢO VỆ — VISION-LANGUAGE MODELS (VLMs)
# Chuyên đề: Học biểu diễn và đối sánh ảnh–văn bản (Dual Encoder & Contrastive Learning)

Tài liệu này cung cấp câu trả lời học thuật chuyên sâu và chính xác cho **5 câu hỏi phản biện cốt lõi** theo đúng chương trình và đề cương **Topic 1**, kết hợp nền tảng toán học với số liệu đo đạc thực nghiệm từ mô hình `openai/clip-vit-base-patch32` trên tập 40 ảnh chụp thực tế và 10 câu truy vấn ground truth phân tầng.

---

## Câu hỏi 1: Vì sao embedding ảnh và văn bản có thể so sánh với nhau?

### Câu trả lời chốt (1 dòng):
Mô hình sử dụng hai tầng chiếu tuyến tính độc lập (Projection Layers) để ánh xạ vector đặc trưng thị giác và văn bản về cùng một không gian ẩn chung $D = 512$, sau đó chuẩn hóa $L_2$ lên mặt cầu đơn vị $\mathbb{S}^{D-1}$, biến khoảng cách Cosine thành tích vô hướng đo độ tương đồng ngữ nghĩa.

### Cơ sở Toán học và Cơ chế Biến đổi:
Ban đầu, ảnh và văn bản thuộc hai miền dữ liệu hoàn toàn khác biệt:
- **Ảnh:** Ma trận điểm ảnh liên tục $X_{\text{image}} \in \mathbb{R}^{3 \times 224 \times 224}$, qua Vision Transformer (ViT-B/32) thành 49 patches $32 \times 32$ và 1 token `[CLS]`, trích xuất vector đặc trưng $h_I \in \mathbb{R}^{768}$.
- **Văn bản:** Chuỗi ký hiệu rời rạc qua BPE Tokenizer và Text Transformer 12 tầng, trích xuất vector tại token kết thúc câu `[EOS]` với số chiều $h_T \in \mathbb{R}^{512}$.

Để hai vector này có thể so sánh trực tiếp, mô hình thực hiện 3 bước toán học:

1. **Chiếu tuyến tính về không gian ẩn chung (Multimodal Projection):**
   Mô hình dùng hai ma trận chiếu học được $W_I$ và $W_T$:
   $$e_I = h_I W_I \in \mathbb{R}^{512}, \quad W_I \in \mathbb{R}^{768 \times 512}$$
   $$e_T = h_T W_T \in \mathbb{R}^{512}, \quad W_T \in \mathbb{R}^{512 \times 512}$$

2. **Chuẩn hóa vector L2 bắt buộc (Hypersphere Normalization):**
   Mỗi vector được chia cho độ dài Euclidean của chính nó:
   $$\hat{e}_I = \frac{e_I}{\|e_I\|_2}, \quad \hat{e}_T = \frac{e_T}{\|e_T\|_2}, \quad \text{với } \|\hat{e}_I\|_2 = 1, \; \|\hat{e}_T\|_2 = 1$$
   Thao tác này loại bỏ ảnh hưởng của độ lớn vector (vốn bị chi phối bởi độ sáng/tương phản của ảnh hoặc độ dài câu văn), chỉ giữ lại hướng hình học biểu diễn khái niệm ngữ nghĩa.

3. **Đồng nhất Cosine Similarity với Tích vô hướng (Dot Product):**
   Trên mặt cầu đơn vị $\mathbb{S}^{511}$, độ tương đồng Cosine rút gọn thành:
   $$\text{sim}(I, T) = \frac{\hat{e}_I \cdot \hat{e}_T}{\|\hat{e}_I\|_2 \|\hat{e}_T\|_2} = \hat{e}_I \cdot \hat{e}_T^T = \sum_{k=1}^{512} \hat{e}_{I, k} \hat{e}_{T, k} \in [-1.0, 1.0]$$
   Nhờ hàm mất mát Contrastive Loss (InfoNCE), mô hình tối ưu trọng số sao cho các cặp ảnh–văn bản có cùng nội dung sẽ hội tụ về cùng một hướng vector trên mặt cầu đơn vị.

---

## Câu hỏi 2: Contrastive learning sử dụng các cặp trong batch như thế nào?

### Câu trả lời chốt (1 dòng):
Trong một mini-batch gồm $N$ cặp ảnh–văn bản, Contrastive Learning lập ma trận tương đồng $N \times N$, tận dụng $N$ cặp khớp đúng trên đường chéo chính làm Cặp dương (Positive Pairs) để kéo gần lại, và lấy toàn bộ $N^2 - N$ cặp ngoài đường chéo làm Cặp âm (Negative Pairs) tự nhiên để đẩy xa ra mà không cần gán nhãn thủ công.

### Cơ chế Sử dụng Cặp trong Batch và Hàm mất mát Đối xứng:
Xét một mini-batch gồm $N$ cặp huấn luyện $\{(I_1, T_1), (I_2, T_2), \dots, (I_N, T_N)\}$:
1. **Lập ma trận Logits $N \times N$:**
   Mô hình tính toán tích vô hướng giữa mọi ảnh $i$ và mọi văn bản $j$, chia cho tham số nhiệt độ $\tau$:
   $$S_{i, j} = \frac{\hat{e}_{I_i} \cdot \hat{e}_{T_j}^T}{\tau} = \hat{e}_{I_i} \cdot \hat{e}_{T_j}^T \cdot \text{logit\_scale}$$

2. **Phân định Cặp dương và Cặp âm trong cùng batch:**
   - **Cặp dương (Positive Pairs):** $N$ cặp nằm trên đường chéo chính $(i = j)$, tức cặp $(I_i, T_i)$ cùng nguồn gốc. Mục tiêu: Cực đại hóa $S_{i, i}$.
   - **Cặp âm (Negative Pairs):** $N(N - 1)$ cặp nằm ngoài đường chéo $(i \neq j)$. Ảnh $I_i$ được ghép với $N - 1$ câu mô tả khác trong batch. Mục tiêu: Cực tiểu hóa $S_{i, j}$.

3. **Tối ưu hóa đối xứng hai chiều (Symmetric InfoNCE Loss):**
   - **Chiều Ảnh sang Văn bản ($\mathcal{L}_{I \to T}$ - Theo từng hàng):** Với mỗi ảnh $I_i$, phân loại xem trong $N$ văn bản của batch, văn bản nào là $T_i$:
     $$\mathcal{L}_{I \to T} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(S_{i, i})}{\sum_{j=1}^{N} \exp(S_{i, j})}$$
   - **Chiều Văn bản sang Ảnh ($\mathcal{L}_{T \to I}$ - Theo từng cột):** Với mỗi văn bản $T_j$, phân loại xem trong $N$ ảnh của batch, ảnh nào là $I_j$:
     $$\mathcal{L}_{T \to I} = -\frac{1}{N} \sum_{j=1}^{N} \log \frac{\exp(S_{j, j})}{\sum_{i=1}^{N} \exp(S_{i, j})}$$
   - **Mất mát tổng hợp:**
     $$\mathcal{L}_{\text{total}} = \frac{1}{2} (\mathcal{L}_{I \to T} + \mathcal{L}_{T \to I})$$

### Minh chứng Thực nghiệm trên Batch 8 Danh mục:
- Khi cặp đúng nhãn (Aligned Batch): $\mathcal{L}_{I \to T} = 0.0035, \mathcal{L}_{T \to I} = 0.0112 \implies \mathcal{L}_{\text{total}} = \mathbf{0.0074}$.
- Khi hoán đổi nhãn ngẫu nhiên (Shuffled Batch): $\mathcal{L}_{\text{total}} = \mathbf{4.1481}$ (Mức phạt tăng vọt **560.5 lần**).
- Tính đối xứng ngăn chặn hiện tượng sụp đổ biểu diễn (Representation Collapse) về điểm trung tâm (Hubness) và bảo toàn tính cân bằng gradient cho cả hai chiều truy xuất.

---

## Câu hỏi 3: Zero-shot classification khác phân loại bằng classifier được huấn luyện như thế nào?

### Câu trả lời chốt (1 dòng):
Classifier truyền thống sử dụng một ma trận trọng số cố định được tối ưu cho tập nhãn đóng (Closed-set), trong khi Zero-shot Classification của CLIP biến tên lớp thành các mô tả văn bản để tạo vector trọng số động bằng Text Encoder, cho phép phân loại bất kỳ lớp mới nào (Open-vocabulary) ngay lập tức mà không cần dữ liệu huấn luyện hay cập nhật lại mô hình.

### Bảng So sánh Chi tiết:

| Tiêu chí so sánh | Phân loại truyền thống (Trained Classifier) | Phân loại Zero-shot (CLIP) |
| :--- | :--- | :--- |
| **Không gian nhãn** | **Tập đóng (Closed-set):** Cố định trước số lớp $C$ (ví dụ: 1000 lớp ImageNet, 10 lớp CIFAR-10). | **Tập mở (Open-vocabulary):** Tùy biến linh hoạt theo ngôn ngữ tự nhiên bất kỳ. |
| **Trọng số phân loại** | **Ma trận trọng số tĩnh:** Lớp Linear $W \in \mathbb{R}^{D \times C}$ học qua lan truyền ngược. | **Vector trọng số động:** Sinh từ văn bản $w_c = \hat{e}_{T_c} = \text{TextEncoder}(\text{prompt}_c)$. |
| **Khi có lớp mới ($C+1$)** | **Bắt buộc huấn luyện lại:** Phải thu thập dữ liệu nhãn mới và fine-tune lại ít nhất lớp classification head. | **Không cần huấn luyện:** Chỉ cần gõ thêm tên lớp mới hoặc câu prompt mới vào danh sách. |
| **Bản chất tính điểm** | Điểm số tuyến tính không mang ngữ nghĩa: $z = x \cdot W + b$. | Điểm tương đồng Cosine ngữ nghĩa trên mặt cầu đơn vị: $\text{sim} = \hat{e}_I \cdot \hat{w}_c^T$. |
| **Nguồn tri thức** | Giới hạn trong phân phối của tập dữ liệu huấn luyện cụ thể. | Thừa hưởng tri thức thế giới mở từ 400 triệu cặp ảnh–văn bản (WIT). |
| **Tối ưu hóa phân loại** | Tối ưu bằng cách điều chỉnh learning rate, data augmentation. | Tối ưu bằng **Prompt Engineering** (thay đổi template, prompt ensemble). |

### Minh chứng Thực nghiệm trên Dự án:
Trên 8 danh mục thực tế (`beach`, `bicycle`, `car`, `cat`, `dog`, `guitar`, `mountain`, `pizza`), CLIP đạt **Accuracy 100.0%** trên toàn bộ 40 ảnh thử nghiệm mà không trải qua bất kỳ bước huấn luyện (training/fine-tuning) nào trên tập dữ liệu này.

---

## Câu hỏi 4: Vì sao thay đổi cách viết prompt có thể thay đổi kết quả?

### Câu trả lời chốt (1 dòng):
Thay đổi cách viết prompt làm thay đổi trực tiếp chuỗi token IDs và vector nhúng $\hat{e}_T$ do Text Transformer sinh ra, làm dịch chuyển vị trí hình học của vector đại diện lớp trên mặt cầu đơn vị và tác động trực tiếp đến biên phân cách Cosine Margin.

### Các Nguyên nhân Kỹ thuật Cốt lõi:

1. **Căn chỉnh với phân phối dữ liệu tiền huấn luyện (Distribution Alignment):**
   Tập dữ liệu 400 triệu cặp WIT của CLIP chứa các câu chú thích hoàn chỉnh thay vì các từ đơn độc. Do đó, prompt `"a photo of a {label}."` khớp tốt hơn nhiều so với nhãn trần `"{label}"`.
2. **Khử tính đa nghĩa của từ ngữ (Polysemy Disambiguation):**
   Từ đơn lẻ như "crane" có thể là "con chim sếu" hoặc "cần cẩu công trình"; "boxer" có thể là "võ sĩ quyền anh" hoặc "giống chó boxer". Cụm tiền tố định hình rõ ngữ cảnh thị giác thực thể ngoài đời.
3. **Mức độ chi tiết ngữ nghĩa (Semantic Granularity):**
   Văn phong mô tả cụ thể giúp định hướng các đặc trưng thị giác tương ứng; văn phong mơ hồ làm phân tán trọng số chú ý trong Text Transformer.
4. **Lệch miền phong cách (Domain Shift):**
   Dùng từ khóa mô tả lệch phong cách (ví dụ `"sketch of..."` cho ảnh chụp thực tế) kéo vector đại diện ra xa khỏi cụm vector ảnh thực.

### Số liệu Thực nghiệm Định lượng trên 40 Ảnh Thực tế:
- **Strategy 1 (Raw Label `"{cls}"`):** Accuracy: **100.0%**, Mean Sim: **0.2684**, Margin: **0.0634**.
- **Strategy 2 (Template `"a photo of a {cls}."`):** Accuracy: **100.0%**, Mean Sim: **0.2833**, Margin: **0.0719** (**Margin tăng +13.4%**).
- **Strategy 3 (7-Prompt Ensemble):** Accuracy: **100.0%**, Mean Sim: **0.2849**, Margin: **0.0752** (**Margin tăng +18.6%**, khử nhiễu phương sai tốt nhất).
- **Strategy 4 (Domain-Shifted `"sketch of a {cls}."`):** Mean Sim giảm mạnh từ 0.2849 xuống **0.2358 (-17.2%)** do lệch miền ảnh chụp sang phác thảo.
- **Thử nghiệm phân loại mịn trên 5 ảnh Guitar:** Prompt chi tiết (`acoustic`, `electric`, `bass`, `classical`) cho phân bố `[0, 0, 1, 2, 1]`; đổi sang prompt mơ hồ (`wooden musical instrument`, ...) phân bố chuyển thành `[0, 0, 2, 2, 0]`.

---

## Câu hỏi 5: Vì sao CLIP không trực tiếp sinh đoạn mô tả hoặc hội thoại?

### Câu trả lời chốt (1 dòng):
CLIP là mô hình đối sánh (Discriminative Dual Encoder) chỉ làm nhiệm vụ tính độ tương đồng hình học giữa hai vector, hoàn toàn không có bộ giải mã ngôn ngữ tự hồi quy (Autoregressive Language Decoder) để dự đoán phân phối xác suất sinh từng từ tiếp theo.

### 3 Rào cản Kiến trúc Nền tảng:

1. **Thiếu Autoregressive Language Decoder:**
   Nhánh Text Encoder của CLIP chỉ đóng vai trò trích xuất đặc trưng (Feature Extractor), chỉ xuất ra 1 vector duy nhất tại vị trí token `[EOS]`. Nó không có đầu ra phân loại trên toàn bộ từ vựng (LM Head) để thực hiện tác vụ sinh từ tiếp theo (Next-token prediction: $P(w_t \mid w_{<t}, I)$).
2. **Nút thắt cổ chai thông tin (Information Bottleneck):**
   Mô hình ép toàn bộ bức ảnh $224 \times 224 \times 3$ thành một vector nhúng duy nhất 512 chiều. Phép nén này bảo toàn khái niệm tổng quát nhưng làm mất hoàn toàn chi tiết vị trí không gian cục bộ, cấu trúc hình học nhỏ và quan hệ ngữ pháp phức tạp.
3. **Bản chất hàm mục tiêu huấn luyện:**
   Hàm mục tiêu InfoNCE chỉ huấn luyện mô hình trả lời câu hỏi: *"Ảnh này và văn bản này khớp nhau bao nhiêu điểm?"* chứ không huấn luyện mô hình tư duy: *"Bức ảnh này chứa những gì và tại sao lại như vậy?"*.

### Ranh giới Chuyển dịch sang Generative LVLM (LLaVA / Qwen-VL):
Để có thể sinh văn bản tự do và hội thoại đa phương thức:
- Cần giữ lại toàn bộ lưới đặc trưng thị giác ($N_v \times D_v$, ví dụ $576 \times 1024$ tokens từ CLIP Vision Encoder).
- Dùng một bộ chuyển đổi thích nghi (Modality Projector / MLP Adapter) chiếu sang không gian ngôn ngữ.
- Đưa vào một Mô hình Ngôn ngữ Lớn Decoder-Only (LLM Backbone như LLaMA-3 hoặc Qwen-2.5) để giải mã tự hồi quy.

---

## PHỤ LỤC BỔ TRỢ: BÁO CÁO THỰC NGHIỆM ĐỊNH LƯỢNG TRÊN 40 ẢNH VÀ 10 TRUY VẤN
*(Trích xuất tự động từ `output/topic1/summary_metrics.json` và `output/topic1/retrieval_results.csv`)*

### 1. Bảng Chỉ số Hiệu năng Hệ thống:
- **Mô hình đại diện:** `openai/clip-vit-base-patch32` (Kích thước nhúng $D = 512$, Tổng tham số ~151.3M).
- **Tập dữ liệu:** 40 ảnh chụp thực tế (8 danh mục x 5 ảnh).
- **Truy xuất Text-to-Image (T2I):**
  - **Recall@1:** **70.0%** (7/10 truy vấn tìm thấy đúng ảnh mục tiêu ở vị trí số 1).
  - **Recall@5:** **100.0%** (10/10 truy vấn tìm thấy đúng ảnh mục tiêu trong Top-5).
  - **Mean Reciprocal Rank (MRR):** **0.8250**.
- **Truy xuất Image-to-Text (I2T):**
  - **Recall@1:** **37.5%** (15/40), **Recall@5:** **97.5%** (39/40), **MRR:** **0.5517**.
- **Học tương phản Contrastive Loss (Batch 8):**
  - Cặp đúng: $\mathcal{L}_{\text{total}} = \mathbf{0.0074}$ ($\tau = 0.01$, Logit Scale $= 100.0$).
  - Hoán đổi ngẫu nhiên: $\mathcal{L}_{\text{total}} = \mathbf{4.1481}$ (Phạt gấp 560 lần).

### 2. Phân tích Chi tiết 3 Ca Lỗi Top-1 trong Thử nghiệm Truy xuất:
Trong 10 truy vấn phân tầng, có đúng 3 truy vấn ở mức Medium/Hard không đạt Hit@1 (nhưng 100% đều đạt Hit@5):
1. **Q07 ("an acoustic wooden guitar resting indoors", Medium):**
   Top-1 trả về `img_guitar_02` (sim 0.2972, Hit@1 = False) thay vì ảnh mục tiêu `img_guitar_01` (Rank 2, sim 0.2921, Hit@5 = True). Từ khóa chủ thể "guitar" có độ nổi bật áp đảo so với thuộc tính "acoustic wooden" (compositionality failure).
2. **Q08 ("an electric guitar on stage under concert lights", Hard):**
   Top-1 trả về `img_guitar_03` (sim 0.3272, Hit@1 = False) thay vì ảnh mục tiêu `img_guitar_04` (Rank 2). Ánh sáng đèn vàng trong nhà kích hoạt độ tương đồng cao với "concert lights", lấn át yếu tố sân khấu ở hậu cảnh tối.
3. **Q10 ("a mountain valley with clear reflection in lake water", Hard):**
   Top-1 trả về `img_mountain_01` (sim 0.2648, Hit@1 = False) trong khi ảnh hồ nước soi bóng núi `img_mountain_05` ở Rank 4 (sim 0.2520, Hit@5 = True, Reciprocal Rank = 0.25). Mô hình ưu tiên thực thể đỉnh núi đá nhọn hơn là mối quan hệ phản chiếu trên mặt nước.
