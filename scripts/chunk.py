"""Step 2: cut every document into small overlapping pieces (chunks).

Run:    python scripts/chunk.py
Reads:  dataset/<corpus>/documents/
Writes: chunks/<corpus>.json
"""
import json
from pathlib import Path

WORDS_PER_CHUNK = 200
OVERLAP_WORDS = 40   # repeated in the next chunk, so a sentence on the border is not lost

project_folder = Path(__file__).resolve().parent.parent
dataset_folder = project_folder / "dataset"
chunks_folder = project_folder / "chunks"


def split_into_chunks(text):
    """Cut one document's text into pieces of 200 words."""
    words = text.split()
    pieces = []
    start = 0
    while start < len(words):
        piece = words[start:start + WORDS_PER_CHUNK]
        pieces.append(" ".join(piece))
        start += WORDS_PER_CHUNK - OVERLAP_WORDS
    return pieces


chunks_folder.mkdir(exist_ok=True)

for corpus_folder in sorted(dataset_folder.glob("corpus*")):
    documents = json.loads((corpus_folder / "documents.json").read_text(encoding="utf-8"))
    all_chunks = []

    for document in documents:
        doc_id = document["doc_id"]
        text = (corpus_folder / "documents" / f"{doc_id}.txt").read_text(encoding="utf-8")

        for number, piece in enumerate(split_into_chunks(text), start=1):
            all_chunks.append({
                "chunk_id": f"{doc_id}_c{number:03d}",
                "doc_id": doc_id,
                "position": document["position"],
                "text": piece,
            })

    output_file = chunks_folder / f"{corpus_folder.name}.json"
    output_file.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{corpus_folder.name}: {len(all_chunks)} chunks")
