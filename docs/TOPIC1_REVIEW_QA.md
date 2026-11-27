# TOPIC 1: BÁO CÁO PHẢN BIỆN VÀ VẤN ĐÁP BẢO VỆ — VISION-LANGUAGE MODELS (VLMs)
# Chuyên đề: Học biểu diễn và đối sánh ảnh–văn bản (Dual Encoder & Contrastive Learning)

Tài liệu này cung cấp câu trả lời học thuật chuyên sâu và chính xác cho **5 câu hỏi phản biện cốt lõi** theo đúng chuẩn đề cương **Topic 1**, kết hợp nền tảng toán học với số liệu đo đạc thực nghiệm từ mô hình đại diện `openai/clip-vit-base-patch32` trên tập 40 ảnh chụp thực tế và 10 câu truy vấn ground truth phân tầng.

---

## Câu hỏi 1: Vì sao embedding ảnh và văn bản có thể so sánh với nhau?

### Câu trả lời chốt:
Chiếu tuyến tính (Projection) và chuẩn hóa $L_2$ chỉ là điều kiện cần về mặt hình học để đồng nhất số chiều ($D = 512$) và đưa vector về cùng độ dài đơn vị trên mặt cầu $\mathbb{S}^{D-1}$, giúp hai vector có thể tính toán tích vô hướng với nhau. Chính **quá trình huấn luyện tương phản (Contrastive Training)** mới là điều kiện đủ để kéo các vector của cặp ảnh–văn bản có cùng nội dung hội tụ về gần nhau. Nếu ma trận chiếu chưa qua huấn luyện, phép đo Cosine Similarity hoàn toàn vô nghĩa về mặt ngữ nghĩa.

### Cơ sở Toán học và Cơ chế Biến đổi:
Ban đầu, ảnh và văn bản thuộc hai miền dữ liệu hoàn toàn khác biệt:
- **Ảnh:** Ma trận điểm ảnh liên tục $X_{\text{image}} \in \mathbb{R}^{3 \times 224 \times 224}$, qua Vision Transformer (ViT-B/32) được chia thành 49 patches ($32 \times 32$) và 1 token `[CLS]`, trích xuất vector đặc trưng $h_I \in \mathbb{R}^{768}$.
- **Văn bản:** Chuỗi ký hiệu rời rạc qua BPE Tokenizer và Text Transformer 12 tầng, trích xuất vector tại vị trí token kết thúc câu `[EOS]` với số chiều $h_T \in \mathbb{R}^{512}$.

Để hai biểu diễn này có thể so sánh ngữ nghĩa với nhau, mô hình thực hiện các bước:

1. **Đồng nhất số chiều qua tầng chiếu tuyến tính (Multimodal Projection):**
   Mô hình áp dụng hai ma trận chiếu học được $W_I$ và $W_T$:
   $$e_I = h_I W_I \in \mathbb{R}^{512}, \quad W_I \in \mathbb{R}^{768 \times 512}$$
   $$e_T = h_T W_T \in \mathbb{R}^{512}, \quad W_T \in \mathbb{R}^{512 \times 512}$$
   *Lưu ý:* Phép nhân ma trận này mới chỉ giải quyết sự bất tương thích về số chiều đại số ($768 \to 512$), chưa hề tạo ra mối liên kết ngữ nghĩa nếu các trọng số chưa được tối ưu.

2. **Chuẩn hóa vector L2 bắt buộc (Hypersphere Normalization):**
   Mỗi vector được chia cho độ dài Euclidean của chính nó:
   $$\hat{e}_I = \frac{e_I}{\|e_I\|_2}, \quad \hat{e}_T = \frac{e_T}{\|e_T\|_2}, \quad \text{với } \|\hat{e}_I\|_2 = 1, \; \|\hat{e}_T\|_2 = 1$$
   Thao tác này ánh xạ mọi biểu diễn lên mặt cầu siêu đa chiều đơn vị $\mathbb{S}^{511}$, loại bỏ ảnh hưởng của độ lớn vector (vốn bị chi phối bởi độ sáng/tương phản của ảnh hoặc độ dài câu văn), biến khoảng cách Cosine thành tích vô hướng:
   $$\text{sim}(I, T) = \cos(\theta) = \hat{e}_I \cdot \hat{e}_T^T = \sum_{k=1}^{512} \hat{e}_{I, k} \hat{e}_{T, k} \in [-1.0, 1.0]$$

3. **Căn chỉnh ngữ nghĩa bằng Contrastive Learning:**
   Nhờ hàm mất mát Contrastive Loss (Symmetric InfoNCE), các trọng số $W_I, W_T$ và hai bộ encoder được cập nhật gradient đồng thời sao cho các cặp ảnh–văn bản tương ứng sẽ có hướng vector tiệm cận nhau trên mặt cầu đơn vị.

4. **Hiện tượng Khoảng cách phương thức (Modality Gap):**
   Cần lưu ý rằng ngay cả sau khi đã huấn luyện tối ưu, hai phương thức vẫn không trộn lẫn hoàn toàn vào nhau mà phân bố thành hai nón tách biệt trên mặt cầu đơn vị (Liang et al., 2022). Tuy nhiên, khoảng cách tương đối giữa các cặp khớp đúng vẫn nhỏ hơn đáng kể so với các cặp không khớp, đảm bảo khả năng xếp hạng và đối sánh chính xác.

---

## Câu hỏi 2: Contrastive learning sử dụng các cặp trong batch như thế nào?

### Câu trả lời chốt:
Trong một mini-batch gồm $N$ cặp ảnh–văn bản, Contrastive Learning lập ma trận tương đồng $N \times N$, tận dụng $N$ cặp trên đường chéo chính làm Cặp dương (Positive Pairs) để kéo gần lại, và lấy toàn bộ $N^2 - N$ cặp ngoài đường chéo làm Cặp âm (Negative Pairs) tự nhiên để đẩy xa ra mà không cần gán nhãn thủ công.

### Cơ chế Sử dụng Cặp trong Batch và Hàm mất mát Đối xứng:
Xét một mini-batch gồm $N$ cặp huấn luyện $\{(I_1, T_1), (I_2, T_2), \dots, (I_N, T_N)\}$:

1. **Phân định rõ ký hiệu Cosine Similarity và Logits:**
   - **Độ tương đồng Cosine thô ($s_{i, j}$):** Tích vô hướng giữa vector ảnh $i$ và vector văn bản $j$ đã chuẩn hóa $L_2$:
     $$s_{i, j} = \hat{e}_{I_i} \cdot \hat{e}_{T_j}^T \in [-1.0, 1.0]$$
   - **Độ đo Logits ($z_{i, j}$):** Điểm tương đồng được chia cho tham số nhiệt độ $\tau$ (hoặc nhân với `logit_scale` $= 1/\tau$):
     $$z_{i, j} = \frac{s_{i, j}}{\tau} = s_{i, j} \cdot \text{logit\_scale}$$
     *Vai trò của $\tau$:* Vì $s_{i, j} \in [-1, 1]$ và thường dao động hẹp trong khoảng $[0.15, 0.35]$, tham số $\tau = 0.01$ (`logit_scale` $= 100.0$) khuếch đại khoảng cách logit trước hàm Softmax, giúp phân phối xác suất sắc nét (sharp) và cung cấp gradient đủ lớn để học.

2. **Phân định Cặp dương và Cặp âm:**
   - **Cặp dương (Positive Pairs):** $N$ cặp nằm trên đường chéo chính $(i = j)$, tức $(I_i, T_i)$ cùng nguồn gốc. Mục tiêu: Cực đại hóa $z_{i, i}$.
   - **Cặp âm (Negative Pairs):** $N(N - 1)$ cặp nằm ngoài đường chéo $(i \neq j)$, tức ảnh $I_i$ ghép với $N - 1$ câu mô tả khác. Mục tiêu: Cực tiểu hóa $z_{i, j}$.

3. **Hàm mất mát Đối xứng (Symmetric InfoNCE Loss):**
   - **Chiều Ảnh sang Văn bản ($\mathcal{L}_{I \to T}$ - Cross-Entropy theo từng hàng):**
     $$\mathcal{L}_{I \to T} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(z_{i, i})}{\sum_{j=1}^{N} \exp(z_{i, j})}$$
   - **Chiều Văn bản sang Ảnh ($\mathcal{L}_{T \to I}$ - Cross-Entropy theo từng cột):**
     $$\mathcal{L}_{T \to I} = -\frac{1}{N} \sum_{j=1}^{N} \log \frac{\exp(z_{j, j})}{\sum_{i=1}^{N} \exp(z_{i, j})}$$
   - **Mất mát tổng hợp:**
     $$\mathcal{L}_{\text{total}} = \frac{1}{2} (\mathcal{L}_{I \to T} + \mathcal{L}_{T \to I})$$

4. **Vai trò của Mẫu âm và Tính đối xứng:**
   - **Ngăn chặn sụp đổ biểu diễn (Representation Collapse):** Hiện tượng sụp đổ (tất cả vector bị kéo về một điểm duy nhất) được ngăn chặn chủ yếu nhờ **các cặp âm** liên tục đẩy các vector tản ra khắp mặt cầu đơn vị.
   - **Vai trò của tính đối xứng:** Việc tối ưu đối xứng cả hai chiều $\mathcal{L}_{I \to T}$ và $\mathcal{L}_{T \to I}$ giúp lan truyền gradient cân bằng cho cả Image Encoder và Text Encoder, tránh trường hợp một nhánh áp đảo nhánh còn lại.
   - **Quy mô batch và rủi ro False Negatives:** Batch càng lớn thì số lượng mẫu âm càng phong phú ($N^2 - N$), giúp mô hình học biểu diễn phân biệt càng tốt (CLIP sử dụng kích thước batch lên tới 32.768). Tuy nhiên, batch cực lớn cũng làm tăng xác suất xuất hiện các mẫu âm giả (False Negatives — hai mẫu khác nhau trong batch nhưng thực chất có nội dung ngữ nghĩa tương đồng).

### Minh chứng Thực nghiệm trên Batch 8 Danh mục:
- Khi cặp đúng nhãn (Aligned Batch): $\mathcal{L}_{I \to T} = 0.0035, \mathcal{L}_{T \to I} = 0.0112 \implies \mathcal{L}_{\text{total}} = \mathbf{0.0074}$ ($\tau = 0.01$, `logit_scale` $= 100.0$).
- Khi hoán đổi vòng tròn cố định (Shuffled Batch): $\mathcal{L}_{\text{total}} = \mathbf{9.8723}$ (Mức phạt tăng vọt **1339.3 lần**).

---

## Câu hỏi 3: Zero-shot classification khác phân loại bằng classifier được huấn luyện như thế nào?

### Câu trả lời chốt:
Bản chất toán học của Zero-shot Classification trong CLIP thực chất cũng là một bộ phân loại tuyến tính (Linear Classifier) trên không gian embedding chuẩn hóa: $z_c = \hat{e}_I \cdot w_c$. Khác biệt cốt lõi là thay vì tối ưu hóa một ma trận trọng số tĩnh $W$ cố định từ dữ liệu gán nhãn của tập đóng (Closed-set), CLIP sinh vector trọng số động $w_c = \hat{e}_{T_c}$ từ Text Encoder dựa trên các prompt ngôn ngữ tự nhiên, cho phép phân loại tập nhãn mở (Open-vocabulary) ngay lập tức mà không cần huấn luyện lại.

### Bảng So sánh Chi tiết:

| Tiêu chí so sánh | Phân loại truyền thống (Trained Linear Classifier) | Phân loại Zero-shot (CLIP) |
| :--- | :--- | :--- |
| **Không gian nhãn** | **Tập đóng (Closed-set):** Cố định trước số lớp $C$ (ví dụ: 1000 lớp ImageNet, 10 lớp CIFAR-10). | **Tập mở (Open-vocabulary):** Tùy biến linh hoạt theo ngôn ngữ tự nhiên bất kỳ. |
| **Cách tạo trọng số** | **Ma trận tĩnh học từ dữ liệu:** Lớp Linear $W \in \mathbb{R}^{D \times C}$ học qua lan truyền ngược trên tập train có nhãn. | **Vector trọng số động từ văn bản:** Sinh từ Text Encoder $w_c = \hat{e}_{T_c} = \text{TextEncoder}(\text{prompt}_c)$. |
| **Khi có lớp mới ($C+1$)** | **Bắt buộc huấn luyện lại:** Phải thu thập thêm ảnh có nhãn và fine-tune lại ít nhất lớp classification head. | **Không cần huấn luyện:** Chỉ cần thêm câu prompt mô tả lớp mới vào danh sách đối sánh. |
| **Bản chất tính điểm** | Điểm logit tuyến tính $z = x \cdot W + b$, học trực tiếp trên phân phối tác vụ đóng. | Điểm tương đồng Cosine ngữ nghĩa trên mặt cầu đơn vị: $s_c = \hat{e}_I \cdot \hat{w}_c^T$, nhân hệ số tỷ lệ logit. |
| **Nguồn tri thức** | Giới hạn trong tập dữ liệu huấn luyện cụ thể của bài toán. | Thừa hưởng tri thức liên kết thị giác - ngôn ngữ thế giới mở từ 400 triệu cặp ảnh–văn bản (WIT). |
| **Cách tối ưu hóa** | Tinh chỉnh siêu tham số, hàm mất mát, tăng cường dữ liệu (Data Augmentation). | Tinh chỉnh văn phong câu lệnh (**Prompt Engineering**, Prompt Ensemble). |

### Đánh giá Kết quả Thực nghiệm và Giới hạn:
- Trên 8 danh mục thực tế của dự án (`beach`, `bicycle`, `car`, `cat`, `dog`, `guitar`, `mountain`, `pizza`), CLIP đạt **Accuracy 100.0%** trên toàn bộ 40 ảnh mà không cần huấn luyện lại trên tập này.
- **Lưu ý học thuật:** Thuật ngữ "Zero-shot" có nghĩa là mô hình không được huấn luyện riêng/tinh chỉnh trên tập dữ liệu tác vụ này (downstream task), nhưng tập tiền huấn luyện khổng lồ 400M cặp của CLIP nhiều khả năng đã chứa các khái niệm này. Hơn nữa, 8 lớp trong tập dữ liệu thử nghiệm có sự khác biệt thị giác rất lớn và tách bạch rõ ràng, nên kết quả 100% chưa phản ánh hết thách thức khi gặp các lớp có độ tương đồng cao (fine-grained) hoặc các ngữ cảnh phức tạp.
- **[TODO: cần chạy/bổ sung]:** Đề xuất triển khai thí nghiệm so sánh đối chứng giữa Zero-shot CLIP với Linear Probe (đóng băng Image Encoder của CLIP và huấn luyện một lớp hồi quy Logistic trên tập huấn luyện có nhãn) để đo lường định lượng khoảng cách hiệu năng giữa trọng số sinh từ văn bản và trọng số học trực tiếp từ dữ liệu hình ảnh.

---

## Câu hỏi 4: Vì sao thay đổi cách viết prompt có thể thay đổi kết quả?

### Câu trả lời chốt:
Thay đổi cách viết prompt làm thay đổi trực tiếp chuỗi token IDs và vector nhúng $\hat{e}_T$ do Text Transformer sinh ra, làm dịch chuyển vị trí hình học của vector đại diện lớp trên mặt cầu đơn vị $\mathbb{S}^{D-1}$, từ đó làm thay đổi điểm tương đồng Cosine và biên phân cách (Margin) giữa các lớp.

### Các Yếu tố Ảnh hưởng:
1. **Căn chỉnh với phân phối dữ liệu tiền huấn luyện:** Tập dữ liệu tiền huấn luyện của CLIP chứa các câu chú thích hoàn chỉnh thay vì các từ đơn độc. Do đó, template `"a photo of a {cls}."` khớp tốt hơn so với nhãn trần `"{cls}"`.
2. **Khử tính đa nghĩa (Polysemy Disambiguation):** Từ đơn lẻ có thể mang nhiều nghĩa (ví dụ: "crane" có thể là con chim sếu hoặc cần cẩu; "boxer" có thể là võ sĩ hoặc giống chó). Cụm từ bổ trợ trong prompt giúp neo giữ ngữ cảnh thị giác cụ thể.
3. **Mức độ chi tiết ngữ nghĩa:** Mô tả chi tiết giúp kích hoạt các đặc trưng thị giác tương ứng, trong khi mô tả mơ hồ làm phân tán trọng số chú ý.
4. **Lệch phong cách mô tả (Style Mismatch):** Sử dụng từ khóa phong cách lệch (như `"sketch of..."` cho ảnh chụp thực tế) kéo vector đại diện ra xa cụm vector ảnh thực.

### Số liệu Thực nghiệm Định lượng trên 40 Ảnh Thực tế:
- **Định nghĩa Mean Margin:** Hiệu số trung bình giữa điểm tương đồng Cosine của lớp dự đoán đúng (Top-1) và lớp có điểm cao thứ nhì (Top-2):
  $$\text{Margin} = \text{sim}_{\text{Top-1}} - \text{sim}_{\text{Top-2}}$$
- **Kết quả 4 chiến lược prompt:**
  - **Strategy 1 (Raw Label `"{cls}"`):** Accuracy: **100.0%**, Mean Sim: **0.2684**, Margin: **0.0634**.
  - **Strategy 2 (Template `"a photo of a {cls}."`):** Accuracy: **100.0%**, Mean Sim: **0.2833**, Margin: **0.0719** (Margin tăng **+13.4%**).
  - **Strategy 3 (7-Prompt Ensemble):** Accuracy: **100.0%**, Mean Sim: **0.2849**, Margin: **0.0752** (Margin tăng **+18.6%**).
  - **Strategy 4 (Prompt lệch phong cách `"a black and white sketch of a {cls}."` trên 40 ảnh thật):** Accuracy: **100.0%**, Mean Sim: **0.2358** (giảm **-17.2%**), nhưng Mean Margin đạt **0.0779** (cao nhất trong cả 4 chiến lược).

### Phân tích Học thuật Quan trọng:
1. **Về kết luận tối ưu:** Chiến lược Ensemble không "tối ưu toàn diện" trên mọi chỉ số, vì Strategy 4 có Margin cao nhất (**0.0779** > **0.0752**). 
2. **Về kết quả phân loại:** Do Accuracy đạt 100.0% ở cả 4 chiến lược trên tập 40 ảnh này, thí nghiệm hiện tại **chỉ chứng minh prompt làm thay đổi điểm tương đồng tuyệt đối và biên phân cách (Margin), chưa chứng minh được làm thay đổi kết quả phân loại (Accuracy)**.
3. **So sánh điểm Cosine:** Điểm tương đồng Cosine tuyệt đối giữa các cấu trúc prompt khác nhau không thể so sánh trực tiếp để kết luận prompt nào tốt hơn, vì việc đổi cấu trúc câu có thể tạo độ dịch chuyển hệ thống (systematic shift) trong không gian embedding; giá trị Margin mới là thước đo phân tách đáng tin cậy hơn.
4. **Bản chất Strategy 4:** Cần gọi chính xác là "prompt lệch phong cách" thay vì "Domain Shift", bởi vì 40 ảnh thử nghiệm vẫn hoàn toàn là ảnh chụp thực tế. Hiện tượng Domain Shift thực thụ đòi hỏi tập ảnh thực sự thuộc miền khác (ảnh vẽ chì, cartoon).
5. **Về thử nghiệm trên 5 ảnh Guitar (Mục 6.3):** Hai lần chạy dùng hai tập nhãn khác nhau về số lượng và ngữ nghĩa (4 lớp chi tiết vs 3 lớp mơ hồ) và không có nhãn ground-truth cố định, nên không thể so sánh định lượng trực tiếp. Đây chỉ là khảo sát định tính bước đầu cho thấy cú pháp prompt làm thay đổi phân phối dự đoán.
6. **[TODO: cần chạy/bổ sung]:**
   - Đề xuất thử nghiệm trên tập ảnh thực tế thuộc miền khác (sketch/cartoon) để kiểm chứng Domain Shift thực thụ.
   - Đề xuất thử nghiệm trên các nhãn đa nghĩa (polysemous words như "crane", "boxer") hoặc các lớp khó để kiểm chứng việc thay đổi prompt có làm thay đổi Accuracy hay không.

---

## Câu hỏi 5: Vì sao CLIP không trực tiếp sinh đoạn mô tả hoặc hội thoại?

### Câu trả lời chốt:
CLIP là mô hình đối sánh (Discriminative Dual Encoder) gồm hai nhánh độc lập nhằm tính độ tương đồng hình học giữa hai vector. Hình ảnh không phải là đầu vào của nhánh ngôn ngữ, mô hình hoàn toàn không có bộ giải mã ngôn ngữ tự hồi quy (Autoregressive Language Decoder) và không có đầu dự đoán xác suất token tiếp theo (Language Modeling Head) trên toàn bộ từ vựng để sinh chuỗi văn bản tự do.

### 3 Rào cản Kiến trúc Nền tảng:

1. **Nhánh ảnh không cấp đầu vào cho nhánh văn bản và thiếu Autoregressive Decoder:**
   - Trong kiến trúc Dual Encoder, nhánh thị giác và nhánh ngôn ngữ xử lý song song và hoàn toàn độc lập, không có cơ chế tương tác sâu (Cross-Attention) giữa các visual tokens và text tokens. Do ảnh không phải đầu vào của nhánh văn bản, mô hình không thể điều kiện hóa quá trình sinh từ theo ảnh ($P(w_t \mid w_{<t}, I)$).
   - Nhánh Text Encoder của CLIP chỉ đóng vai trò trích xuất đặc trưng (Feature Extractor). Dù sử dụng Causal Masking, mô hình chỉ được huấn luyện để lấy ra 1 vector duy nhất tại vị trí token `[EOS]`, hoàn toàn không có đầu phân loại ngôn ngữ (LM Head) để dự đoán xác suất phân phối trên từ vựng ($V = 49.408$ tokens).

2. **Nút thắt cổ chai thông tin (Information Bottleneck):**
   Mô hình nén toàn bộ bức ảnh $224 \times 224 \times 3$ thành một vector nhúng toàn cục 512 chiều. Phép nén này bảo toàn khái niệm tổng quát nhưng làm mất phần lớn chi tiết vị trí không gian cục bộ, cấu trúc hình học nhỏ và các mối quan hệ tương tác phức tạp giữa các vật thể.

3. **Bản chất hàm mục tiêu phân biệt (Discriminative vs Generative):**
   Hàm mục tiêu InfoNCE chỉ huấn luyện mô hình thực hiện phép đối sánh: *"Ảnh này và câu này khớp nhau bao nhiêu điểm?"* thay vì nhiệm vụ tạo sinh: *"Bức ảnh này chứa những gì và hãy mô tả chi tiết bằng lời"*.

### Hướng mở rộng sang Mô hình Tạo sinh Đa phương thức:
Để có thể sinh văn bản tự do và hội thoại đa phương thức:
- Cần ghép nối vector đặc trưng thị giác với một bộ giải mã ngôn ngữ (như mô hình ClipCap) hoặc kết hợp hàm mất mát đối sánh với hàm mất mát tạo sinh tự hồi quy (như mô hình CoCa - Contrastive Captioner).
- Ở quy mô lớn hơn, các mô hình Large Vision-Language Models (LVLM như LLaVA, BLIP-2, Qwen-VL) giữ lại toàn bộ lưới đặc trưng thị giác (không qua pooling nén 512D) và đưa qua bộ chuyển đổi (Projector/Adapter) vào thẳng một LLM Backbone để giải mã tự hồi quy. Đây là hướng nghiên cứu thuộc phạm vi đề tài khác.

---

## PHỤ LỤC BỔ TRỢ: BÁO CÁO THỰC NGHIỆM ĐỊNH LƯỢNG TRÊN 40 ẢNH VÀ 10 TRUY VẤN
*(Số liệu trích xuất từ `output/topic1/summary_metrics.json` và `output/topic1/retrieval_results.csv`)*

### 1. Bảng Chỉ số Hiệu năng Hệ thống:
- **Mô hình đại diện:** `openai/clip-vit-base-patch32` (Kích thước nhúng $D = 512$, Tổng tham số ~151.3M).
- **Tập dữ liệu:** 40 ảnh chụp thực tế (8 danh mục x 5 ảnh).
- **Truy xuất Văn bản sang Ảnh (Text-to-Image / T2I):**
  - **Hit@1:** **70.0%** (7/10 truy vấn tìm thấy ít nhất 1 ảnh đúng ở vị trí số 1).
  - **Hit@5:** **100.0%** (10/10 truy vấn tìm thấy ít nhất 1 ảnh đúng trong Top-5).
  - **Mean Reciprocal Rank (MRR):** **0.8250**.
  - **Phân tích theo độ khó:**
    - Dễ (Easy, Q01–Q04): Hit@1 = **100.0%** (4/4).
    - Trung bình (Medium, Q05–Q07): Hit@1 = **66.7%** (2/3).
    - Khó (Hard, Q08–Q10): Hit@1 = **33.3%** (1/3).
  - *Nhận xét về Hit@5 = 100.0%:* Do mỗi danh mục trong tập dữ liệu chỉ có 5 bức ảnh, khi mô hình đã nhận diện đúng danh mục thô của câu truy vấn thì Top-5 kết quả trả về gần như bao trọn toàn bộ ảnh của danh mục đó. Vì vậy, Hit@5 = 100% gần như là hiển nhiên một khi đã phân loại đúng lớp; Hit@1 và MRR mới là các chỉ số thực sự mang tính phân biệt năng lực đối sánh chi tiết.
- **Truy xuất Ảnh sang Văn bản (Image-to-Text / I2T):**
  - **Thư viện văn bản (Gallery):** Gồm đúng 40 câu mô tả gốc chi tiết (source captions) tương ứng 1-1 với 40 bức ảnh trong `metadata.json`.
  - **Recall@1:** **37.5%** (15/40 ảnh tìm đúng câu mô tả tương ứng ở Rank 1).
  - **Recall@5:** **97.5%** (39/40 ảnh tìm thấy câu mô tả tương ứng trong Top-5).
  - **MRR:** **0.5517**.
  - *Giải thích chênh lệch:* Zero-shot Classification đạt 100% vì chỉ phải chọn giữa 8 nhãn lớp thô (dog, cat, car,... có ranh giới thị giác rất rõ). Trong khi đó ở I2T, mô hình phải chọn chính xác câu mô tả cụ thể 1-đối-1 duy nhất trong số 40 câu văn chi tiết (trong đó có 5 câu khác nhau đều mô tả về chó với ngữ cảnh gần nhau). Dù vậy, R@5 đạt 97.5% chứng minh câu mô tả chính xác hầu như luôn nằm trong Top-5.
- **Học tương phản Contrastive Loss (Batch 8 danh mục):**
  - Cặp đúng (Aligned Batch): $\mathcal{L}_{\text{total}} = \mathbf{0.0074}$ ($\tau = 0.01$, Logit Scale $= 100.0$).
  - Hoán đổi vòng tròn cố định (Shuffled Batch): $\mathcal{L}_{\text{total}} = \mathbf{9.8723}$ (Mức phạt tăng gấp **1339.3 lần**).

### 2. Phân tích Chi tiết 3 Ca Lỗi Top-1 trong Thử nghiệm Truy xuất (Dưới dạng Giả thuyết):
Trong 10 truy vấn phân tầng, có đúng 3 truy vấn ở mức Medium/Hard không đạt Hit@1 (nhưng 100% đều đạt Hit@5):

1. **Q07 ("an acoustic wooden guitar resting indoors", Medium):**
   - *Kết quả:* Top-1 trả về `img_guitar_02` (sim 0.2972, Hit@1 = False) thay vì ảnh mục tiêu `img_guitar_01` (Rank 2, sim 0.2921, Hit@5 = True).
   - *Ghi chú:* Điểm tương đồng giữa Top-1 và Rank 2 gần như hòa nhau (chênh lệch chỉ $0.2972 - 0.2921 = \mathbf{0.0051}$).
   - *Giả thuyết:* Từ khóa chủ thể "guitar" có độ nổi bật áp đảo so với thuộc tính "acoustic wooden" trong Text Transformer, trong khi ảnh `img_guitar_02` có hình dáng cây đàn rất rõ ràng.
   - *Đề xuất kiểm chứng:* Thử nghiệm prompt lược bỏ từ "guitar", ví dụ `"an acoustic wooden instrument resting indoors"` để so sánh lại thứ hạng giữa `img_guitar_01` và `img_guitar_02`.
2. **Q08 ("an electric guitar on stage under concert lights", Hard):**
   - *Kết quả:* Top-1 trả về `img_guitar_03` (sim 0.3272, Hit@1 = False) thay vì ảnh mục tiêu `img_guitar_04` (Rank 2) và `img_guitar_02` (Rank 3).
   - *Giả thuyết:* Ánh sáng đèn vàng ấm áp trong nhà ở ảnh `img_guitar_03` có thể đã kích hoạt tương quan cao với cụm từ "concert lights", làm giảm trọng số chú ý đến yếu tố sân khấu ở hậu cảnh tối.
   - *Đề xuất kiểm chứng:* Thử nghiệm tách prompt thành `"an electric guitar on stage"` (bỏ cụm `"under concert lights"`) để kiểm tra xem `img_guitar_04` hoặc `img_guitar_02` có vươn lên Top-1 hay không.
3. **Q10 ("a mountain valley with clear reflection in lake water", Hard):**
   - *Kết quả:* Top-1 trả về `img_mountain_01` (sim 0.2648, Hit@1 = False) trong khi ảnh hồ nước soi bóng núi `img_mountain_05` đứng ở Rank 4 (sim 0.2520, Hit@5 = True, Reciprocal Rank = 0.25).
   - *Giả thuyết:* Mô hình CLIP bị chi phối mạnh bởi thực thể chính (đỉnh núi đá nhọn tương phản cao) hơn là mối quan hệ phản chiếu hình học trên mặt nước.
   - *Đề xuất kiểm chứng:* Thay đổi trật tự prompt đặt thực thể phản chiếu lên trước, ví dụ `"water reflecting mountains in a lake valley"` để quan sát sự thay đổi thứ hạng của `img_mountain_05`.
