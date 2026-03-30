import os
import json
import whisper

# Fix OpenMP issue
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

model = whisper.load_model("base")

AUDIO_DIR = "audios"
OUTPUT_DIR = "chunks"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for file in os.listdir(AUDIO_DIR):
    if file.endswith(".mp3"):

        audio_path = os.path.join(AUDIO_DIR, file)
        print(f"\nProcessing: {file} ")

        result = model.transcribe(
            audio=audio_path,
            language="hi",
            task="translate",
            word_timestamps=False
        )

        output_file = os.path.join(
            OUTPUT_DIR,
            file.replace(".mp3", ".json")
        )

        chunks = []

        for segment in result["segments"]:
            chunk = {
                "id": segment["id"],
                "file_name": file,
                "chunk_name": f"{file}_chunk_{segment['id']}",
                "start_time": segment["start"],
                "end_time": segment["end"],
                "duration": segment["end"] - segment["start"],
                "text": segment["text"].strip(),
                "task": "translate"
            }

            chunks.append(chunk)

            #  LIVE UPDATE JSON AFTER EACH CHUNK
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump({
                    "file": file,
                    "total_chunks": len(chunks),
                    "chunks": chunks
                }, f, indent=4, ensure_ascii=False)

        print(f"Saved: {output_file}")

print("\n All files processed successfully!")