import os
import json
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

INPUT_DIR = "chunks"
OUTPUT_DIR = "embeddings"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for file in os.listdir(INPUT_DIR):
    if file.endswith(".json"):

        input_path = os.path.join(INPUT_DIR, file)
        output_path = os.path.join(OUTPUT_DIR, file)

        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        chunks = data["chunks"]

        texts = [chunk["text"] for chunk in chunks]

        print(f"Processing embeddings: {file} ")

        embeddings = model.encode(texts)

        # Add embeddings to chunks
        for i, chunk in enumerate(chunks):
            chunk["embedding"] = embeddings[i].tolist()

        # Save new JSON
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

        print(f" Saved embeddings: {output_path}")

print("\n All embeddings created!")
