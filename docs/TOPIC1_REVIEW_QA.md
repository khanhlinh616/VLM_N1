# TOPIC 1: BÁO CÁO PHẢN BIỆN VÀ VẤN ĐÁP BẢO VỆ — VISION-LANGUAGE MODELS (VLMs)
# Học biểu diễn và đối sánh ảnh–văn bản (Dual Encoder & Contrastive Learning)

Tài liệu này cung cấp câu trả lời học thuật chuyên sâu cho 5 câu hỏi phản biện cốt lõi về Topic 1, dựa trên nền tảng lý thuyết và số liệu đo đạc thực tế từ mô hình `openai/clip-vit-base-patch32` trên tập 40 ảnh chụp thực tế và 10 câu truy vấn ground truth phân tầng, được lưu trữ và thực thi tại `notebook/VLM_Topic1_Master.ipynb`.

---

## Câu hỏi 1: Cơ chế nào giúp hai vector từ hai không gian hoàn toàn khác nhau (pixel ảnh và token văn bản) có thể so sánh trực tiếp bằng Cosine Similarity?

### Câu trả lời chốt (1 dòng):
Mô hình sử dụng hai tầng chiếu tuyến tính độc lập (Linear Projections) để ánh xạ đặc trưng thị giác và văn bản về cùng không gian ẩn $D = 512$, sau đó bắt buộc chuẩn hóa $L_2$ lên mặt cầu đơn vị, biến Cosine Similarity thành tích vô hướng đo độ tương đồng ngữ nghĩa.

### Cơ sở Toán học và Cơ chế Biến đổi:
Hai phương thức hình ảnh và văn bản ban đầu tồn tại ở hai miền biểu diễn hoàn toàn khác biệt:
- **Không gian thị giác:** Ảnh đầu vào $x_{\text{image}} \in \mathbb{R}^{3 \times 224 \times 224}$ được Vision Transformer (ViT-B/32) chia thành 49 patches kích thước $32 \times 32$ và 1 token `[CLS]`, xử lý qua 12 khối Transformer để tạo ra vector đặc trưng toàn cục $h_I \in \mathbb{R}^{768}$.
- **Không gian ngôn ngữ:** Chuỗi văn bản đầu vào được mã hóa thành các token IDs qua Byte-Pair Encoding (BPE), đi qua Text Transformer 12 tầng tạo thành vector biểu diễn tại vị trí token kết thúc câu `[EOS]` với số chiều $h_T \in \mathbb{R}^{512}$.

Để đồng nhất hai phương thức, mô hình thực hiện 3 bước kỹ thuật cốt lõi:

1. **Tầng chiếu tuyến tính đa phương thức (Linear Projection Layers):**
   Mô hình sử dụng hai ma trận chiếu học được $W_I$ và $W_T$ để ánh xạ cả hai biểu diễn về cùng một không gian ẩn chung có số chiều $D = 512$:
   $$e_I = h_I W_I \in \mathbb{R}^{512}, \quad W_I \in \mathbb{R}^{768 \times 512}$$
   $$e_T = h_T W_T \in \mathbb{R}^{512}, \quad W_T \in \mathbb{R}^{512 \times 512}$$

2. **Chuẩn hóa vector L2 bắt buộc (Hypersphere Projection):**
   Mỗi vector sau khi chiếu được chia cho chuẩn Euclidean ($L_2$ norm) của chính nó để trở thành vector đơn vị nằm trên mặt cầu siêu đa chiều $\mathbb{S}^{D-1}$:
   $$\hat{e}_I = \frac{e_I}{\|e_I\|_2}, \quad \hat{e}_T = \frac{e_T}{\|e_T\|_2}$$
   Vì $\|\hat{e}_I\|_2 = 1$ và $\|\hat{e}_T\|_2 = 1$, mọi vector đều bị triệt tiêu ảnh hưởng bởi độ lớn (magnitude) — vốn chỉ phản ánh độ sáng/tương phản của ảnh hoặc độ dài của câu văn — và chỉ giữ lại hướng hình học biểu diễn đặc trưng ngữ nghĩa.

3. **Đồng nhất Cosine Similarity với Tích vô hướng (Dot Product):**
   Khoảng cách Cosine giữa hai vector trên mặt cầu đơn vị rút gọn trực tiếp về tích vô hướng:
   $$\text{sim}(I, T) = \frac{\hat{e}_I \cdot \hat{e}_T}{\|\hat{e}_I\|_2 \|\hat{e}_T\|_2} = \hat{e}_I \cdot \hat{e}_T^T = \sum_{k=1}^{512} \hat{e}_{I, k} \hat{e}_{T, k}$$
   Nhờ hàm mất mát Symmetric InfoNCE Loss, các trọng số $W_I$ và $W_T$ được tối ưu hóa để căn chỉnh sao cho vector ảnh và vector văn bản của cùng một khái niệm sẽ hướng về cùng một tọa độ trên mặt cầu đơn vị.

---

## Câu hỏi 2: Tại sao hàm mất mát của CLIP lại cần đối xứng (Symmetric InfoNCE: Image-to-Text và Text-to-Image)? Nếu chỉ dùng một chiều thì điều gì sẽ xảy ra?

### Câu trả lời chốt (1 dòng):
Hàm mất mát đối xứng ép cả hai chiều phân loại trong batch cùng hội tụ, ngăn chặn hiện tượng sụp đổ biểu diễn (Representation Collapse) về điểm trung tâm (Hubness) và bảo toàn tính cân bằng gradient cho cả hai chiều truy xuất Text-to-Image và Image-to-Text.

### Cơ chế Đối xứng của Symmetric InfoNCE:
Trong một mini-batch kích thước $N$, có $N^2$ điểm tương đồng $S_{i,j} = (\hat{e}_{I_i} \cdot \hat{e}_{T_j}^T) / \tau$. Hàm mất mát gồm hai thành phần:
- **Chiều Ảnh sang Văn bản (Image-to-Text Loss - Hàng ma trận):** Với mỗi ảnh $I_i$, phân loại đúng mô tả $T_i$ trong số $N$ mô tả:
  $$\mathcal{L}_{I \to T} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(S_{i,i})}{\sum_{j=1}^{N} \exp(S_{i,j})}$$
- **Chiều Văn bản sang Ảnh (Text-to-Image Loss - Cột ma trận):** Với mỗi mô tả $T_j$, phân loại đúng ảnh $I_j$ trong số $N$ ảnh:
  $$\mathcal{L}_{T \to I} = -\frac{1}{N} \sum_{j=1}^{N} \log \frac{\exp(S_{j,j})}{\sum_{i=1}^{N} \exp(S_{i,j})}$$
- **Hàm mất mát tổng hợp:**
  $$\mathcal{L}_{\text{total}} = \frac{1}{2} (\mathcal{L}_{I \to T} + \mathcal{L}_{T \to I})$$

### Hậu quả nếu chỉ huấn luyện một chiều (Asymmetric Loss):
Nếu chỉ tối ưu hóa một chiều (chẳng hạn chỉ dùng $\mathcal{L}_{I \to T}$):
1. **Hiện tượng sụp đổ biểu diễn (Representation Collapse & Hubness Problem):**
   Nhiều vector ảnh khác nhau có thể bị hút về cùng một vector văn bản trung tâm duy nhất (Hub point), vì mẫu số của $\mathcal{L}_{I \to T}$ chỉ phạt khi một ảnh ghép nhầm với văn bản khác, chứ không phạt khi một văn bản bị ghép nhầm với hàng loạt ảnh khác nhau.
2. **Mất cân bằng dòng gradient:**
   Nhánh Text Encoder chỉ nhận tín hiệu gradient thụ động từ sự phân biệt của ảnh, không có áp lực phải phân bố đều trên mặt cầu đơn vị.
3. **Phá vỡ khả năng truy xuất hai chiều:**
   Mô hình có thể thực hiện Image-to-Text tương đối tốt, nhưng khi đảo ngược chiều truy vấn Text-to-Image, điểm số sẽ suy giảm nghiêm trọng vì các vector ảnh không được tối ưu để tách biệt nhau dưới góc nhìn của một câu truy vấn.

---

## Câu hỏi 3: Phân tích sự đánh đổi (Trade-offs) giữa kiến trúc Dual Encoder (CLIP) và Kiến trúc Fusion/Generative (LLaVA/Flamingo)?

### Câu trả lời chốt (1 dòng):
Dual Encoder tối ưu hóa tuyệt đối cho tốc độ so khớp $O(1)$ và khả năng đánh chỉ mục trước (pre-indexing) trên kho dữ liệu khổng lồ, trong khi Generative LVLM chấp nhận chi phí tính toán cao và độ trễ sinh từ tự hồi quy để đổi lấy chiều sâu lập luận và năng lực sinh ngôn ngữ tự do.

| Tiêu chí Đánh đổi | Dual Encoder (CLIP / Topic 1) | Generative LVLM (LLaVA / MiniVLM) |
| :--- | :--- | :--- |
| **Tốc độ suy luận (Inference Latency)** | **Cực nhanh (Phép nhân ma trận $O(1)$)**. Có thể so khớp hàng triệu vector trong vài mili-giây bằng FAISS. | **Chậm (Tự hồi quy Autoregressive Decoding)**. Phải sinh từng token tuần tự qua LLM, độ trễ từ hàng trăm mili-giây đến vài giây. |
| **Chi phí đánh chỉ mục (Pre-indexing)** | **Hỗ trợ đánh chỉ mục offline hoàn toàn**. Có thể tính sẵn embedding cho toàn bộ kho ảnh và lưu vào Vector DB một lần duy nhất. | **Không thể đánh chỉ mục offline**. Mỗi cặp hỏi-đáp buộc phải đưa cả ảnh và câu hỏi qua toàn bộ mạng LLM trong thời gian thực. |
| **Độ sâu suy luận (Reasoning Depth)** | **Hạn chế trong suy luận quan hệ logic**. Chỉ tính toán độ tương đồng toàn cục (global similarity); khó đọc văn bản nhỏ hoặc suy luận thuộc tính phức tạp. | **Rất cao**. Kế thừa khả năng lập luận chuỗi suy nghĩ (Chain-of-Thought) và tri thức phong phú của LLM Decoder. |
| **Khả năng mở rộng (Scalability)** | **Quy mô cực lớn (Web-scale)**. Phù hợp tuyệt đối cho hệ thống tìm kiếm ảnh, video search, lọc dữ liệu huấn luyện. | **Bị giới hạn bởi tài nguyên tính toán**. Chi phí phần cứng phục vụ (serving cost) cao gấp hàng trăm lần so với Dual Encoder. |

---

## Câu hỏi 4: Vai trò của Prompt Engineering trong Zero-Shot Classification: Tại sao "a photo of a {label}" vượt trội hơn nhãn đơn "{label}"? Ảnh hưởng của Multi-prompt Ensemble là gì?

### Câu trả lời chốt (1 dòng):
Prompt template và multi-prompt ensemble giúp căn chỉnh phân phối văn bản khớp với dữ liệu tiền huấn luyện WIT 400M, loại bỏ đa nghĩa và giảm phương sai, giúp tăng biên phân cách Cosine Margin lên đến +18.6%.

### Lý do Prompt Template vượt trội hơn Raw Label:
1. **Phù hợp với phân phối dữ liệu tiền huấn luyện (Distribution Alignment):**
   Trong tập dữ liệu 400 triệu cặp ảnh-văn bản (WIT) mà CLIP được huấn luyện, các chú thích ảnh hiếm khi chỉ là một từ đơn độc như "dog" hay "car". Chúng thường là một cụm từ hoặc câu hoàn chỉnh như "a photo of a cute dog on grass".
2. **Loại bỏ tính nhập nhằng về từ loại (Polysemy Disambiguation):**
   Nhiều từ đơn lẻ mang nhiều nghĩa khác nhau (ví dụ: "crane" có thể là "con chim sếu" hoặc "chiếc cần cẩu"; "boxer" có thể là "võ sĩ quyền anh" hoặc "giống chó boxer"). Khi thêm tiền tố "a photo of a {label}.", mô hình được định hướng rõ ràng đây là một thực thể thị giác tồn tại trong ảnh chụp đời thực.

### Ảnh hưởng của Multi-Prompt Ensemble:
Khi lấy trung bình cộng các vector biểu diễn từ nhiều mẫu prompt khác nhau (ví dụ 7 mẫu: "a photo of a...", "a close-up photo of a...", "a centered picture of a..."):
- **Giảm thiểu phương sai (Variance Reduction):** Triệt tiêu các thiên lệch ngữ cảnh ngẫu nhiên mà một mẫu câu đơn lẻ có thể vô tình mang lại.
- **Ổn định biên phân cách:** Tạo ra một vector khuôn mẫu (prototype vector) nằm ở trung tâm phân bố ngữ nghĩa của lớp đối tượng.

### Minh chứng Định lượng Thực nghiệm trên Tập 40 Ảnh Thực tế:
Mặc dù trên 8 danh mục thực tế (`beach`, `bicycle`, `car`, `cat`, `dog`, `guitar`, `mountain`, `pizza`), cả 4 chiến lược đều đạt Accuracy 100.0%, các chỉ số định lượng nội tại đã chứng minh rõ nét sự vượt trội của Prompt Engineering:
- **Strategy 1 (Raw Name):** Accuracy: **100.0%**, Mean Top-1 Sim: **0.2684**, Mean Confidence: **98.74%**, Mean Cosine Margin: **0.0634**.
- **Strategy 2 (Single Template):** Accuracy: **100.0%**, Mean Top-1 Sim: **0.2833**, Mean Confidence: **99.46%**, Mean Cosine Margin: **0.0719** (Biên phân cách tăng +13.4% so với Raw).
- **Strategy 3 (7-Prompt Ensemble):** Accuracy: **100.0%**, Mean Top-1 Sim: **0.2849**, Mean Confidence: **99.56%**, Mean Cosine Margin: **0.0752** (Biên phân cách tăng +18.6% so với Raw, độ tự tin cao nhất).
- **Strategy 4 (Domain-Shifted Sketch):** Accuracy: **100.0%**, Mean Top-1 Sim: **0.2358**, Mean Confidence: **99.40%**, Mean Cosine Margin: **0.0779**. Điểm tương đồng Cosine tuyệt đối sụt giảm mạnh từ 0.2849 xuống 0.2358 (-17.2%), chứng minh rõ rệt độ nhạy của CLIP khi prompt bị lệch khỏi miền ảnh chụp thực tế.
- **Thử nghiệm phân loại mịn (Fine-grained Sensitivity trên 5 ảnh Guitar):** Khi phân loại với prompt chi tiết (`acoustic guitar`, `electric guitar`, `bass guitar`, `classical guitar`), mô hình dự đoán phân bố `[0, 0, 1, 2, 1]`. Khi đổi sang prompt mơ hồ (`wooden musical instrument`, `modern electric musical gadget`, `generic string instrument`), dự đoán dịch chuyển sang `[0, 0, 2, 2, 0]`, chứng minh cú pháp văn bản tác động trực tiếp đến vị trí vector trong không gian đặc trưng.

---

## Câu hỏi 5: Phân tích kết quả thực nghiệm thực tế trên tập 40 ảnh và 10 query (Trích dẫn số liệu cụ thể từ summary_metrics.json và retrieval_results.csv)

### Câu trả lời chốt (1 dòng):
Hệ thống đạt Recall@1 = 70.0%, Recall@5 = 100.0% và MRR = 0.8250 trong Text-to-Image; 3 câu truy vấn không đạt Hit@1 (Q07, Q08, Q10) bộc lộ hạn chế cố hữu của Dual Encoder về độ lệch thành phần từ vựng và thiên lệch thực thể chính so với quan hệ nền.

### 1. Bảng Số liệu Tổng hợp Thực nghiệm:
- **Kiến trúc:** `openai/clip-vit-base-patch32` (Số chiều nhúng $D = 512$, Tổng tham số ~151.3M).
- **Tập dữ liệu thực tế:** 40 ảnh chụp thuộc 8 danh mục thật (`beach`, `bicycle`, `car`, `cat`, `dog`, `guitar`, `mountain`, `pizza`).
- **Truy xuất Văn bản sang Hình ảnh (Text-to-Image):**
  - **Recall@1:** **70.0%** (7/10 truy vấn tìm thấy đúng ảnh mục tiêu ở Top-1).
  - **Recall@5:** **100.0%** (10/10 truy vấn tìm thấy ảnh mục tiêu trong Top-5).
  - **MRR (Mean Reciprocal Rank):** **0.8250**.
- **Truy xuất Hình ảnh sang Văn bản (Image-to-Text):**
  - **Recall@1:** **37.5%** (15/40), **Recall@5:** **97.5%** (39/40), **MRR:** **0.5517**.
- **Học tương phản Contrastive Learning (Batch 8 danh mục):**
  - **InfoNCE Total Loss khi khớp đúng:** **0.0074** (Image-to-Text: 0.0035, Text-to-Image: 0.0112, $\tau = 0.01$, Logit Scale $= 100.0$).
  - **InfoNCE Total Loss khi xáo trộn nhãn:** **4.1481** (Bị phạt gấp 560 lần).

### 2. Phân tích Chuyên sâu các Trường hợp Lỗi và Nhiễu Ngữ nghĩa (Distractor Analysis):
Trong số 10 câu truy vấn thực nghiệm, có đúng 3 câu ở mức độ Medium và Hard không đạt Hit@1 (nhưng đều đạt Hit@5):

1. **Trường hợp Q07 ("an acoustic wooden guitar resting indoors", độ khó: Medium):**
   - **Kết quả:** Top-1 trả về `img_guitar_02` (sim 0.2972, Hit@1 = False) thay vì các ảnh mục tiêu được gán nhãn `img_guitar_01` (đứng ở Rank 2 với sim 0.2921, Hit@5 = True, Reciprocal Rank = 0.50) và `img_guitar_03` (đứng ở Rank 4).
   - **Nguyên nhân kỹ thuật:** Từ khóa chủ thể "guitar" có trọng số biểu diễn áp đảo trong Text Transformer so với cụm tính từ bổ nghĩa "acoustic wooden". Cấu trúc hình học của cây đàn guitar ở ảnh `img_guitar_02` kích hoạt đặc trưng thị giác rất mạnh, lấn át tính chất mộc của đàn gỗ (compositionality failure).
2. **Trường hợp Q08 ("an electric guitar on stage under concert lights", độ khó: Hard):**
   - **Kết quả:** Top-1 trả về `img_guitar_03` (sim 0.3272, Hit@1 = False) thay vì các ảnh mục tiêu `img_guitar_02` (Rank 3) và `img_guitar_04` (Rank 2, Reciprocal Rank = 0.50).
   - **Nguyên nhân kỹ thuật:** Ánh đèn vàng ấm áp trong nhà ở ảnh `img_guitar_03` kích hoạt tương quan mạnh với cụm "concert lights", làm lu mờ yếu tố sân khấu biểu diễn vốn nằm ở hậu cảnh tối.
3. **Trường hợp Q10 ("a mountain valley with clear reflection in lake water", độ khó: Hard):**
   - **Kết quả:** Top-1 trả về `img_mountain_01` (sim 0.2648, Hit@1 = False) trong khi ảnh hồ nước soi bóng núi `img_mountain_05` đứng ở Rank 4 (sim 0.2520, Hit@5 = True, Reciprocal Rank = 0.25).
   - **Nguyên nhân kỹ thuật:** CLIP ưu tiên đặc trưng thực thể chính (đỉnh núi đá nhọn sắc nét) hơn là mối quan hệ vật lý phức tạp giữa ngọn núi và sự phản chiếu bóng trên mặt nước (reflection).

### Kết luận về Giới hạn của CLIP và Ranh giới sang LVLM:
- CLIP xuất sắc trong việc nhận diện thực thể tổng thể và phân loại nhãn mở (Zero-shot đạt 100% và Recall@5 đạt 100%).
- Hạn chế cố hữu xuất phát từ việc nén toàn bộ bức ảnh về một vector duy nhất 512 chiều: mô hình gặp lỗi "túi từ" (Bag-of-Words visual bias), khó suy luận quan hệ không gian, không đọc được văn bản chi tiết trên hóa đơn ở độ phân giải 224x224, và không thể sinh câu trả lời tự do do thiếu Autoregressive Language Decoder.
- Để khắc phục các hạn chế này, cần chuyển dịch sang kiến trúc Large Vision-Language Models (LVLM) với bộ kết nối Projector và mô hình ngôn ngữ lớn LLM như đã đối chiếu trong Phần II của tài liệu chuyên đề.
