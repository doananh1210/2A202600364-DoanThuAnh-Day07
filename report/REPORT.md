# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Đoàn Thư Ánh
**Nhóm:** 63
**Ngày:** 10/04/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
High cosine similarity nghĩa là hai embeddings có hướng gần giống nhau trong vector space, tức là hai câu mang ý nghĩa ngữ nghĩa tương tự nhau.

**Ví dụ HIGH similarity:**
- Sentence A: “VF5 có quãng đường di chuyển 326 km mỗi lần sạc.”
- Sentence B: “VinFast VF5 chạy được tối đa 326 km sau mỗi lần nạp đầy pin.”
- Tại sao tương đồng: → Cùng diễn đạt một ý nghĩa.

**Ví dụ LOW similarity:**
- Sentence A: “VF5 có giá niêm yết 458 triệu đồng.”
- Sentence B: “Hà Nội hôm nay trời mưa lớn.”
- Tại sao khác: → Khác hoàn toàn chủ đề.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
Vì cosine similarity đo góc giữa vectors nên tập trung vào ngữ nghĩa hơn là độ lớn vector; phù hợp hơn cho text embeddings.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
- Step size: 500 - 50 = 450
- Chunk count: ceil((10000 - 500)/450) + 1 = ceil(9500/450) + 1 = 22 + 1 = 23 chunks
- **Đáp án:** 23 chunks

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
- Step size = 400 → số chunks tăng.
- **Lý do:** → overlap lớn giữ context tốt hơn giữa chunks.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** VinFast EV Product Specifications

**Tại sao nhóm chọn domain này?**
Nhóm chọn domain này vì dữ liệu rõ ràng, có cấu trúc thống nhất giữa các mẫu xe, dễ benchmark retrieval và phù hợp với chatbot tư vấn xe điện.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | HERIO GREEN.txt | vinfast (clean_docs) | 1,999 | source, car_model, chunk_id |
| 2 | LIMO GREEN.txt | vinfast (clean_docs) | 3,268 | source, car_model, chunk_id |
| 3 | NERIO GREEN.txt | vinfast (clean_docs) | 2,584 | source, car_model, chunk_id |
| 4 | VINFAST EC VAN.txt | vinfast (clean_docs) | 3,586 | source, car_model, chunk_id |
| 5 | VINFAST GREEN.txt | vinfast (clean_docs) | 2,323 | source, car_model, chunk_id |
| 6 | VINFAST VF 7.txt | vinfast (clean_docs) | 6,710 | source, car_model, chunk_id |
| 7 | VINFAST VF 8.txt | vinfast (clean_docs) | 6,412 | source, car_model, chunk_id |
| 8 | VINFAST VF3.txt | vinfast (clean_docs) | 3,988 | source, car_model, chunk_id |
| 9 | VINFAST VF5.txt | vinfast (clean_docs) | 13,955 | source, car_model, chunk_id |
| 10 | VINFAST VF6.txt | vinfast (clean_docs) | 5,153 | source, car_model, chunk_id |
| 11 | VINFAST VF9.txt | vinfast (clean_docs) | 4,372 | source, car_model, chunk_id |

### Metadata Schema

| Trường metadata | Kiểu   | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|--------|---------------|--------------------------------|
| car_model      | string | VINFAST VF5   | Dùng để pre-filter (lọc trước) chính xác các đoạn thông tin thuộc về dòng xe user đang hỏi, giới hạn không gian tìm kiếm và tăng độ chính xác trả lời. |
| source         | string | VINFAST VF5.txt | Dùng để truy vết nguồn cội (document origin) của thông tin, cho phép chatbot trích dẫn nguồn uy tín cho người dùng. |
| chunk_id       | số nguyên | 18            | Định danh duy nhất cho từng chunk, giúp quá trình đối chiếu, debug và map lại array index với metadata dễ dàng. |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis
Chạy `ChunkingStrategyComparator().compare()` trên 2 tài liệu (VF5.txt và VF6.txt):

| Tài liệu | Strategy                       | Chunk Count | Avg Length | Preserves Context? |
|----------|--------------------------------|-------------|------------|--------------------|
| VF5      | FixedSizeChunker (fixed_size)  | 43          | 299        | Medium             |
| VF5      | SentenceChunker (by_sentences) | 22          | 488        | High               |
| VF5      | RecursiveChunker (recursive)   | 121         | 88         | Low                |
| VF6      | FixedSizeChunker (fixed_size)  | 16          | 295        | Medium             |
| VF6      | SentenceChunker (by_sentences) | 7           | 566        | High               |
| VF6      | RecursiveChunker (recursive)   | 121         | 32         | Low                |

### Strategy Của Tôi
**Loại:** SentenceChunker

**Mô tả cách hoạt động:**
SentenceChunker cắt văn bản theo ranh giới tự nhiên của ngôn ngữ thay vì giới hạn độ dài số ký tự cố định. Thuật toán phân vùng đoạn văn dựa trên các dấu câu kết thúc như dấu chấm, chấm hỏi hoặc chấm than. Từ đó, tiến hành gom 2-3 câu liên tiếp vào chung một khối (chunk) kết hợp tham số overlap để giữ tính liên tục. Điều này đảm bảo mỗi chunk đều chứa đựng những ý nghĩa đầy đủ của câu chữ gốc.

**Tại sao tôi chọn strategy này cho domain này?**
Domain dữ liệu nhóm là thông số xe ô tô điện VinFast (giá, quãng đường, động cơ), nơi mỗi câu chứa những "dữ kiện cứng" (factual data) rời rạc nhưng rất quan trọng. Bằng việc phân chia theo ranh giới câu, thuật toán bảo vệ các con số chuyên ngành không bị gãy vỡ (ví dụ không bị tách đôi chữ số ra khỏi đơn vị), giúp search vector trả về kết quả truy vấn chính xác và đầy đủ ngữ nghĩa nhất.

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy         | Chunk Count | Avg Length | Retrieval Quality? |
|----------|------------------|-------------|------------|--------------------|
| VF5      | best baseline (Fixed) | 43          | 299        | Medium (cắt vỡ fact, mất số liệu) |
| VF5      | của tôi (Sentence)| 22          | 488        | High (giữ trọn câu ngữ nghĩa) |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy         | Retrieval Score (/10) | Điểm mạnh                           | Điểm yếu                                       |
|------------|------------------|-----------------------|-------------------------------------|------------------------------------------------|
| Đoàn Thư Ánh        | SentenceChunker  | 9/10                  | Giữ facts số liệu tốt, không gãy ý  | Token không đều, dễ bị dài nếu câu thiếu dấu chấm |
| Trương Đức Thái | RecursiveChunker | 8/10                  | Chia rất linh hoạt, bao quát context | Chia ra quá nhiều chunks vụn |

| Đặng Phan Bảo Huy | RecursiveChunker | 7/10 | Giữ được ngữ cảnh | Thuật toán đệ quy chậm |

### Strategy nào tốt nhất cho domain này? Tại sao?

Nhìn chung, **SentenceChunker** vẫn là chiến lược tỏ ra tối ưu nhất phân khúc cho nhóm domain xe điện này do đặc thù lượng thông số kỹ thuật (fact) rất dày đặc. Thay vì phải cover một bối cảnh (context) rất dài như đọc tiểu thuyết hay báo chí, các truy vấn chatbot thường sẽ hỏi trực tiếp vào một điểm dữ liệu duy nhất (ví dụ "giá xe bao nhiêu?", "động cơ hãng nào?"). Do đó, chia theo cấp độ câu bảo toàn chuẩn xác 100% ngữ nghĩa chứa fact đó làm tăng tính chính xác của LLM khi sinh câu trả lời.

---

## 4. My Approach — Cá nhân (10 điểm)

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
Sử dụng Regular Expression `re.split(r'(?<=[.!?])(?:\s+|\n)', text.strip())` để dò các dấu kết thúc văn bản (. ? !) kết hợp nhóm khoảng trắng hoặc xuống dòng. Sau đó vòng lặp sẽ gom chuỗi liên tiếp đến khi đạt giới hạn tham số `max_sentences_per_chunk` (không dùng kỹ thuật overlap).

**`RecursiveChunker.chunk` / `_split`** — approach:
Sử dụng đệ quy `_split` để chia nhỏ chunk. Mức độ chia tuân theo Default Separators Hierarchy: `["\n\n", "\n", ". ", " ", ""]`. Nếu một đoạn văn chia xong vẫn dài hơn `chunk_size`, hàm tiếp tục hạ cấp xuống bộ separator nhỏ hơn (xuống dòng -> cấu trúc câu -> từng khoảng trắng của từ) đến khi đạt quy chuẩn.

### EmbeddingStore

**`add_documents` + `search`** — approach:
Đối với Vector Store, có tích hợp ChromaDB adapter và cơ chế In-memory fallback (`_store: list[dict]`). Tại in-memory, `add` trực tiếp embed vector và lưu record. `search` sẽ dùng generator kết hợp hàm `_dot` tự build để tính toán tích vô hướng (hoạt động như cosine similarity) và trả về `top_k` text có score mạnh nhất.

**`search_with_filter` + `delete_document`** — approach:
`search_with_filter` sẽ dùng List Comprehension duyệt qua Store và kiểm tra tất cả item trong `metadata` của record xem có match điều kiện `metadata_filter` truyền vào không (Pre-filtering), rồi mới gửi mớ chunk đó qua `_search_records`. `delete_document` thực thi List Comprehension đơn giản để loại bỏ hoàn toàn các dict có trường `doc_id` tương ứng.

### KnowledgeBaseAgent

**`answer`** — approach:
Đóng vai trò điều phối RAG (Retrieval-Augmented Generation). Agent nhận query, pass query xuống `store.search` để lấy các chunks. Sau đó nối ghép (`\n.join(chunk["content"])`) để hình thành bối cảnh thực tại trong biến `context`. Cấu trúc Prompt nạp cả bối cảnh + câu hỏi gốc để ép LLM function sinh câu trả lời bám sát vào những dữ liệu retrieved được.

Test Results
# Paste output of: pytest tests/ -v
Số tests pass: 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A                              | Sentence B                              | Similarity Score | Predicted | Gold | Correct? |
|------|-----------------------------------------|-----------------------------------------|------------------|-----------|------|----------|
| 1    | VF3 giá bao nhiêu?                     | VINFAST VF3 VinFast VF 3: 299.000.000 VNĐ (Mua Pin) | 0.7790           | High      | High | ✔        |
| 2    | VF5 đi bao xa?                         | VINFAST VF5 529.000.000₫ GIÁ XE Ô TÔ ĐIỆN VINFAST VF 5 VinFast VF 5: 529.000.000 VNĐ ~300 km/1 lần sạc | 0.6121           | High      | High | ✔        |
| 3    | VF6 công suất?                         | VinFast VF 6 Plus: 749.000.000 VNĐ 399~ km/1 lần sạc | 0.6454           | High      | High | ✔        |
| 4    | VF7 sạc nhanh bao lâu?                 | No chunks retrieved                     | 0.0              | Low       | Low  | ✔        |
| 5    | VF9 có bao nhiêu túi khí?              | Thiết kế để đáp ứng tiêu chuẩn an toàn cao nhất, hạng 5 sao của NHTSA và được trang bị 11 túi khí | 0.6973           | High      | High | ✔        |

### Similarity Predictions — Nhận xét

Kết quả bất ngờ nhất là query "VF7 sạc nhanh bao lâu?" không trả về chunk nào relevant, mặc dù các query khác đều có kết quả tốt. Điều này cho thấy embeddings có thể gặp khó khăn khi biểu diễn các câu hỏi yêu cầu thông tin rất cụ thể hoặc không có dữ liệu tương ứng trong tập huấn luyện. Điều này nhấn mạnh tầm quan trọng của việc đảm bảo dữ liệu huấn luyện bao phủ đầy đủ các trường hợp sử dụng thực tế.

---

## 6. Results — Cá nhân (10 điểm)

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query                  | Gold Answer       |
|---|------------------------|-------------------|
| 1 | VF3 giá bao nhiêu?     | 299.000.000 VNĐ       |
| 2 | VF5 đi bao xa?         | 300 km           |
| 3 | VF6 công suất?         | 59.6 kWh       |
| 4 | VF7 sạc nhanh bao lâu? | 24 phút          |
| 5 | VF9 có bao nhiêu túi khí? | 11 túi khí    |

### Kết Quả Của Tôi

| # | Query                  | Top-1 Chunk             | Score  | Relevant? | Agent Answer       |
|---|------------------------|-------------------------|--------|-----------|--------------------|
| 1 | VF3 giá bao nhiêu?     | VF3 chunk (Text: VINFAST VF3 VinFast VF 3: 299.000.000 VNĐ ( Mua Pin))  | 0.7790 | Yes       | 299.000.000 VNĐ    |
| 2 | VF5 đi bao xa?         | VF5 chunk (Text: VINFAST VF5 529.000.000₫ GIÁ XE Ô TÔ ĐIỆN VINFAST VF 5 VinFast VF 5: 529.000.000 VNĐ ~300 km/1 lần sạc | Công suất tối đa 100 kW – 134hp)  | 0.6121 | Yes       | ~300 km            |
| 3 | VF6 công suất?         | VF6 chunk (VinFast VF 6 Plus: 749.000.000 VNĐ 399~ km/1 lần sạc | Công suất tối đa 59.6 kWh – 174 hp)  | 0.6454 | Yes       | 59.6 kWh           |
| 4 | VF7 sạc nhanh bao lâu? |  No chunks retrieved  | 0.0    | No        | Không trả lời được |
| 5 | VF9 có bao nhiêu túi khí? | VF9 chunk (Thiết kế để đáp ứng tiêu chuẩn an toàn cao nhất, hạng 5 sao của NHTSA và được trang bị 11 túi khí) | 0.6973 | Yes       | 11 túi khí         |

Bao nhiêu queries trả về chunk relevant trong top-3? 4 / 5
---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
Tôi học được rằng recursive chunking và sentence chunking giúp giữ ngữ nghĩa tốt hơn so với fixed-size chunking, đặc biệt với dữ liệu kỹ thuật như thông số xe điện.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
Tôi sẽ thêm metadata filtering theo model xe để retrieval chính xác hơn.

## Tự Đánh Giá

| Tiêu chí                | Loại   | Điểm tự đánh giá |
|-------------------------|--------|------------------|
| Warm-up                | Cá nhân| 5/ 5              |
| Document selection     | Nhóm   | 9/ 10             |
| Chunking strategy      | Nhóm   | 13/ 15             |
| My approach            | Cá nhân| 9/ 10             |
| Similarity predictions | Cá nhân| 5/ 5              |
| Results                | Cá nhân| 8/ 10             |
| Core implementation (tests) | Cá nhân| 29/ 30       |
| Demo                   | Nhóm   | 3/ 5              |
| **Tổng**              |        | **81/ 100**        |
