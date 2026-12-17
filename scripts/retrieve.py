"""Step 4: search for every question and measure the hit-rate.

Run:    python scripts/retrieve.py
Reads:  dataset/, chunks/, vectors/
Writes: results/retrieval_scores.csv    (the results table)
        results/retrieved_chunks.json   (which chunks each question got)

A hit means: at least one of the top k chunks comes from the correct document.
"""
import csv
import json
from pathlib import Path

import numpy as np

from embedding_model import get_vectors

SCALES = [20, 30, 40, 50, 60, 70, 80, 90, 100]   # how many documents are in the library
TOP_K = 5

project_folder = Path(__file__).resolve().parent.parent
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_top_chunks(question_vector, chunks, chunk_vectors):
    """Return the TOP_K chunks closest in meaning to the question, best first."""
    similarities = chunk_vectors @ question_vector
    best_first = np.argsort(-similarities)
    return [chunks[i] for i in best_first[:TOP_K]]


score_rows = []
search_records = []

for corpus_folder in sorted((project_folder / "dataset").glob("corpus*")):
    corpus = corpus_folder.name
    chunks = load_json(project_folder / "chunks" / f"{corpus}.json")
    chunk_vectors = np.load(project_folder / "vectors" / f"{corpus}.npy")
    chunk_positions = np.array([chunk["position"] for chunk in chunks])

    # The same 40 questions are used at every scale.
    # They are all about the first 20 documents, so they can be answered at scale 20 too.
    questions = load_json(corpus_folder / "questions" / "scale_020.json")
    answers = load_json(corpus_folder / "answers" / "scale_020.json")
    original_wording = {answer["qid"]: answer["original_question"] for answer in answers}

    # Every question is tested with the document's name in it, and without.
    question_versions = {
        "with_name": [question["question"] for question in questions],
        "without_name": [original_wording[question["qid"]] for question in questions],
    }

    for version, question_texts in question_versions.items():
        question_vectors = get_vectors(["search_query: " + text for text in question_texts])

        for scale in SCALES:
            # Keep only the chunks of the first `scale` documents
            in_library = np.flatnonzero(chunk_positions <= scale)
            library_chunks = [chunks[i] for i in in_library]
            library_vectors = chunk_vectors[in_library]

            hits = {1: 0, 3: 0, 5: 0}
            for question, question_text, question_vector in zip(questions, question_texts, question_vectors):
                top_chunks = find_top_chunks(question_vector, library_chunks, library_vectors)
                found_documents = [chunk["doc_id"] for chunk in top_chunks]

                for k in hits:
                    if question["doc_id"] in found_documents[:k]:
                        hits[k] += 1

                search_records.append({
                    "corpus": corpus,
                    "scale": scale,
                    "question_version": version,
                    "qid": question["qid"],
                    "question": question_text,
                    "correct_document": question["doc_id"],
                    "top_chunks": [chunk["chunk_id"] for chunk in top_chunks],
                })

            score_rows.append({
                "corpus": corpus,
                "question_version": version,
                "scale": scale,
                "questions": len(questions),
                "hit@1": round(hits[1] / len(questions), 3),
                "hit@3": round(hits[3] / len(questions), 3),
                "hit@5": round(hits[5] / len(questions), 3),
            })

        print(f"{corpus}, {version}: done")

with open(results_folder / "retrieval_scores.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=score_rows[0].keys())
    writer.writeheader()
    writer.writerows(score_rows)

with open(results_folder / "retrieved_chunks.json", "w", encoding="utf-8") as file:
    json.dump(search_records, file, indent=2, ensure_ascii=False)
