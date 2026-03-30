import os
import json
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import joblib



model = SentenceTransformer("all-MiniLM-L6-v2")

EMBEDDINGS_DIR = "embeddings"
all_rows = []


for file in os.listdir(EMBEDDINGS_DIR):
    if file.endswith(".json"):

        file_path = os.path.join(EMBEDDINGS_DIR, file)
        print(f"Reading: {file}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for chunk in data["chunks"]:
            all_rows.append({
                "file": data["file"],
                "chunk_id": chunk["id"],
                "chunk_name": chunk["chunk_name"],
                "start": chunk["start_time"],
                "end": chunk["end_time"],
                "duration": chunk["duration"],
                "text": chunk["text"],
                "embedding": chunk["embedding"]
            })

df = pd.DataFrame(all_rows)

print("\n Total rows:", len(df))
print(" Total files:", df["file"].nunique())

print("\n Files present:")
print(df["file"].unique())

print("\n Chunks per file:")
print(df["file"].value_counts())

print("\n🔍 Sample rows from EACH file:\n")

for file_name in df["file"].unique():
    print(f"\n===== {file_name} =====")
    print(df[df["file"] == file_name].head(2))


question = input("\n Ask your question: ")


question_embedding = model.encode(question)

print("\n Question:", question)
print("\n Question embedding (first 10 values):")
print(question_embedding[:10])



# Convert embeddings
chunk_embeddings = np.array(df["embedding"].tolist())
question_embedding_np = np.array(question_embedding)

# Normalize (important for accuracy)
chunk_embeddings = chunk_embeddings / np.linalg.norm(chunk_embeddings, axis=1, keepdims=True)
question_embedding_np = question_embedding_np / np.linalg.norm(question_embedding_np)

# Compute cosine similarity
similarities = np.dot(chunk_embeddings, question_embedding_np)

# Add to dataframe
df["similarity"] = similarities


top_results = df.sort_values(by="similarity", ascending=False).head(5)


print("\n Top Matching Chunks:\n")

for i, row in top_results.iterrows():
    print(f" File: {row['file']}")
    print(f"Time: {row['start']} - {row['end']}")
    print(f" Similarity: {row['similarity']:.4f}")
    print(f" Text: {row['text']}")
    print("-" * 80)

output_path = "embeddings.joblib"

joblib.dump(df, output_path)

print(f"\n DataFrame saved successfully to {output_path}")

