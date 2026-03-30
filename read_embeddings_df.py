import os
import json
import pandas as pd

EMBEDDINGS_DIR = "embeddings"

all_rows = []

# Read all JSON files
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

# Create DataFrame
df = pd.DataFrame(all_rows)


print("\n Total rows:", len(df))
print(" Total files:", df["file"].nunique())


print("\n Files present in DataFrame:")
print(df["file"].unique())


print("\n Chunks per file:")
print(df["file"].value_counts())


print("\n Sample rows from EACH file:\n")

for file_name in df["file"].unique():
    print(f"\n===== {file_name} =====")
    print(df[df["file"] == file_name].head(2))