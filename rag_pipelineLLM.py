import os
import json
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline


embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Use stable local model (works on your setup)
generator = pipeline("text-generation", model="distilgpt2")

EMBEDDINGS_DIR = "embeddings"
RESPONSES_DIR = "responses"


if not os.path.exists(RESPONSES_DIR):
    os.makedirs(RESPONSES_DIR)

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


question = input("\n Ask your question: ")


question_embedding = embedding_model.encode(question)


chunk_embeddings = np.array(df["embedding"].tolist())
question_embedding_np = np.array(question_embedding)

chunk_embeddings = chunk_embeddings / np.linalg.norm(chunk_embeddings, axis=1, keepdims=True)
question_embedding_np = question_embedding_np / np.linalg.norm(question_embedding_np)

similarities = np.dot(chunk_embeddings, question_embedding_np)

df["similarity"] = similarities


top_results = df.sort_values(by="similarity", ascending=False).head(5)

print("\n Top chunks retrieved!")


context = ""

for row in top_results.itertuples():
    context += f"""
Video: {row.file}
Timestamp: {row.start} - {row.end}
Content: {row.text}
"""

prompt = f"""
Answer the question in simple human language.

Question:
{question}

Context:
{context}

Explain clearly and guide which video and timestamp to watch.
"""

response = generator(prompt, max_length=300, num_return_sequences=1)

final_answer = response[0]["generated_text"]

print("\n🤖 FINAL ANSWER:\n")
print(final_answer)

output_text = f"""
QUESTION:
{question}

----------------------------------------

ANSWER:
{final_answer}

----------------------------------------

REFERENCES:

"""

for row in top_results.itertuples():
    output_text += (
        f"Video: {row.file}\n"
        f"Timestamp: {row.start} - {row.end}\n"
        f"{'-'*40}\n"
    )

# Clean filename
file_name = question.replace(" ", "_").replace("?", "")[:50] + ".txt"
file_path = os.path.join(RESPONSES_DIR, file_name)

with open(file_path, "w", encoding="utf-8") as f:
    f.write(output_text)

print(f"\n Answer saved in: {file_path}")