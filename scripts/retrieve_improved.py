"""Step 8: search again with both fixes.

Run:    python scripts/retrieve_improved.py
Reads:  dataset/, chunks/, vectors/<corpus>_with_title.npy
Writes: results/improved_retrieved_chunks.json         (single-document questions)
        results/improved_multi_retrieved_chunks.json   (questions that need two documents)

Fix 1: every chunk's vector includes the title of its document.
Fix 2: a two-part question is searched one part at a time.
"""
import json
from pathlib import Path

import numpy as np

from embedding_model import get_vectors

SCALES = [20, 30, 40, 50, 60, 70, 80, 90, 100]
TOP_K = 5
PART_1_CHUNKS = 3   # the other 2 places go to part 2

project_folder = Path(__file__).resolve().parent.parent
results_folder = project_folder / "results"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def split_question(question):
    """Take "Answer both parts. Part 1: ... Part 2: ..." apart into its two questions."""
    part_1, part_2 = question.removeprefix("Answer both parts. Part 1: ").split(" Part 2: ")
    return part_1, part_2


def embed_questions(questions):
    return get_vectors(["search_query: " + question for question in questions])


single_records = []
multi_records = []

for corpus_folder in sorted((project_folder / "dataset").glob("corpus*")):
    corpus = corpus_folder.name
    chunks = load_json(project_folder / "chunks" / f"{corpus}.json")
    chunk_vectors = np.load(project_folder / "vectors" / f"{corpus}_with_title.npy")
    chunk_positions = np.array([chunk["position"] for chunk in chunks])

    single_questions = load_json(corpus_folder / "questions" / "scale_020.json")
    single_vectors = embed_questions([item["question"] for item in single_questions])

    multi_questions = load_json(corpus_folder / "multi_document" / "questions.json")
    parts = [split_question(item["question"]) for item in multi_questions]
    part_1_vectors = embed_questions([part_1 for part_1, part_2 in parts])
    part_2_vectors = embed_questions([part_2 for part_1, part_2 in parts])

    for scale in SCALES:
        in_library = np.flatnonzero(chunk_positions <= scale)

        def rank_chunks(question_vector):
            """Return all chunks in the library, closest to the question first."""
            similarities = chunk_vectors[in_library] @ question_vector
            return [chunks[i] for i in in_library[np.argsort(-similarities)]]

        for item, vector in zip(single_questions, single_vectors):
            top_chunks = rank_chunks(vector)[:TOP_K]
            single_records.append({
                "corpus": corpus,
                "scale": scale,
                "question_version": "with_name",
                "qid": item["qid"],
                "question": item["question"],
                "correct_document": item["doc_id"],
                "top_chunks": [chunk["chunk_id"] for chunk in top_chunks],
            })

        for item, vector_1, vector_2 in zip(multi_questions, part_1_vectors, part_2_vectors):
            top_chunks = rank_chunks(vector_1)[:PART_1_CHUNKS]
            for chunk in rank_chunks(vector_2):
                if len(top_chunks) == TOP_K:
                    break
                if chunk not in top_chunks:
                    top_chunks.append(chunk)

            top_documents = {chunk["doc_id"] for chunk in top_chunks}
            multi_records.append({
                "corpus": corpus,
                "scale": scale,
                "question_version": "with_name",
                "qid": item["qid"],
                "question": item["question"],
                "correct_documents": item["doc_ids"],
                "documents_found": len(top_documents & set(item["doc_ids"])),
                "top_chunks": [chunk["chunk_id"] for chunk in top_chunks],
            })

    print(f"{corpus}: done")

save_json(results_folder / "improved_retrieved_chunks.json", single_records)
save_json(results_folder / "improved_multi_retrieved_chunks.json", multi_records)
