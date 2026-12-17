"""Step 3: turn every chunk into a vector.

Run:    python scripts/embed.py
Reads:  chunks/<corpus>.json
Writes: vectors/<corpus>.npy   (row 0 is the first chunk, row 1 the second, and so on)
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

for chunks_file in sorted(chunks_folder.glob("corpus*.json")):
    corpus_name = chunks_file.stem
    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))

    # nomic-embed-text expects this label in front of the text being searched
    texts = ["search_document: " + chunk["text"] for chunk in chunks]

    batches = []
    for start in range(0, len(texts), BATCH_SIZE):
        batches.append(get_vectors(texts[start:start + BATCH_SIZE]))
    vectors = np.vstack(batches)

    np.save(vectors_folder / f"{corpus_name}.npy", vectors)
    print(f"{corpus_name}: {len(vectors)} vectors")
