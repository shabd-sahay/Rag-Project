"""Step 3: turn every chunk into a vector.

Run:    python scripts/embed.py
Reads:  chunks/<corpus>.json, dataset/<corpus>/documents.json
Writes: vectors/<corpus>.npy              (chunk text only: the "before" search)
        vectors/<corpus>_with_title.npy   (document title + chunk text: the "after" search)

Row 0 is the first chunk, row 1 the second, and so on.
"""
import json
from pathlib import Path

import numpy as np

from embedding_model import get_vectors

BATCH_SIZE = 64   # chunks sent to the model at once, much faster than one by one

project_folder = Path(__file__).resolve().parent.parent
chunks_folder = project_folder / "chunks"
vectors_folder = project_folder / "vectors"
vectors_folder.mkdir(exist_ok=True)


def save_vectors(texts, output_file):
    # nomic-embed-text expects this label in front of the text being searched
    texts = ["search_document: " + text for text in texts]

    batches = []
    for start in range(0, len(texts), BATCH_SIZE):
        batches.append(get_vectors(texts[start:start + BATCH_SIZE]))
    vectors = np.vstack(batches)

    np.save(output_file, vectors)
    print(f"{output_file.name}: {len(vectors)} vectors")


for chunks_file in sorted(chunks_folder.glob("corpus*.json")):
    corpus = chunks_file.stem
    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
    documents = json.loads((project_folder / "dataset" / corpus / "documents.json").read_text(encoding="utf-8"))
    title_of = {document["doc_id"]: document["title"] for document in documents}

    save_vectors([chunk["text"] for chunk in chunks], vectors_folder / f"{corpus}.npy")

    # A chunk from the middle of a report doesn't say which company or year it is about.
    # With the title in front, it does.
    save_vectors([title_of[chunk["doc_id"]] + "\n" + chunk["text"] for chunk in chunks],
                 vectors_folder / f"{corpus}_with_title.npy")
