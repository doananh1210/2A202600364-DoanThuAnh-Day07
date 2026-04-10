import re
import os
import json

class SentenceChunker:
    def __init__(self, max_sentences_per_chunk: int = 3):
        self.max_sentences_per_chunk = max(1, max_sentences_per_chunk)

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []

        # Tách câu theo dấu . ! ? + khoảng trắng/newline
        sentences = re.split(r'(?<=[.!?])(?:\s+|\n)', text.strip())

        chunks = []
        current_chunk = []

        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                current_chunk.append(sentence)

            if len(current_chunk) >= self.max_sentences_per_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks


# =========================
# MAIN PROGRAM
# =========================

# Xác định root project
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Folder input/output
input_folder = os.path.join(base_dir, "rag_project/clean_docs")
output_folder = os.path.join(base_dir, "rag_project/chunked_output")

# Tạo folder output nếu chưa có
os.makedirs(output_folder, exist_ok=True)

# Khởi tạo chunker
chunker = SentenceChunker(max_sentences_per_chunk=1)

# Lưu toàn bộ chunk metadata
all_chunks = []

# Kiểm tra folder input
if not os.path.exists(input_folder):
    print(f"Không tìm thấy folder: {input_folder}")
    exit()

# Duyệt toàn bộ file txt
for file in os.listdir(input_folder):
    if file.endswith(".txt"):
        file_path = os.path.join(input_folder, file)

        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = chunker.chunk(text)

        print(f"Đang xử lý: {file} | {len(chunks)} chunks")

        # ===== Lưu file txt riêng cho từng document =====
        output_txt_path = os.path.join(
            output_folder,
            file.replace(".txt", "_chunks.txt")
        )

        with open(output_txt_path, "w", encoding="utf-8") as out_f:
            for i, chunk in enumerate(chunks, start=1):
                out_f.write(f"Chunk {i}:\n")
                out_f.write(chunk + "\n")
                out_f.write("-" * 50 + "\n")

        # ===== Lưu metadata JSON =====
        for i, chunk in enumerate(chunks, start=1):
            all_chunks.append({
                "source": file,
                "car_model": file.replace(".txt", "").upper(),
                "chunk_type": "sentence",
                "chunk_id": i,
                "text": chunk
            })

# ===== Lưu file JSON tổng =====
json_output_path = os.path.join(output_folder, "all_chunks.json")

with open(json_output_path, "w", encoding="utf-8") as json_f:
    json.dump(all_chunks, json_f, ensure_ascii=False, indent=4)

print("\nHoàn tất chia chunk!")
print(f"Tổng số chunks: {len(all_chunks)}")
print(f"Kết quả lưu tại: {output_folder}")