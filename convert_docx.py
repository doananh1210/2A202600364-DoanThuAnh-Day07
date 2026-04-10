from docx import Document
import os

input_folder = "rag_project/raw_docs"
output_folder = "rag_project/clean_docs"

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if file.endswith(".docx"):
        doc = Document(os.path.join(input_folder, file))
        text = ""

        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"

        output_file = file.replace(".docx", ".txt")

        with open(os.path.join(output_folder, output_file), "w", encoding="utf-8") as f:
            f.write(text)

print("Chuyển đổi xong!")