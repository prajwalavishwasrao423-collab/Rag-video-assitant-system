import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import whisper

model = whisper.load_model("base")

result = model.transcribe(
    audio="audios/2 _Your First HTML Website ｜ Sigma Web Development Course - Tutorial #2 [kJEsTjH5mVg].webm.mp3",
    language="hi",
    task="translate",
    word_timestamps=False
)

# Create chunked dictionary output
chunks = []

for segment in result["segments"]:
    chunk = {
        "id": segment["id"],
        "start": segment["start"],
        "end": segment["end"],
        "text": segment["text"],
        "task": "translate"
    }
    chunks.append(chunk)

from pprint import pprint
pprint(chunks)


