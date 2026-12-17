"""Step 4b: search for the questions that need two documents.

Run:    python scripts/retrieve_multi.py
Reads:  dataset/<corpus>/multi_document/, chunks/, vectors/
Writes: results/multi_retrieval_scores.csv    (the results table)
        results/multi_retrieved_chunks.json   (which chunks each question got)

A hit means: both documents are in the top 5 chunks.
"""
import csv
import json
from pathlib import Path

import numpy as np

from embedding_model import get_vectors

SCALES = [20, 30, 40, 50, 60, 70, 80, 90, 100]
TOP_K = 5

project_folder = Path(__file__).resolve().parent.parent
results_folder = project_folder / "results"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


score_rows = []
search_records = []

for corpus_folder in sorted((project_folder / "dataset").glob("corpus*")):
    corpus = corpus_folder.name
    chunks = load_json(project_folder / "chunks" / f"{corpus}.json")
    chunk_vectors = np.load(project_folder / "vectors" / f"{corpus}.npy")
    chunk_positions = np.array([chunk["position"] for chunk in chunks])

    questions = load_json(corpus_folder / "multi_document" / "questions.json")
    answers = load_json(corpus_folder / "multi_document" / "answers.json")
    question_versions = {
        "with_name": [question["question"] for question in questions],
        "without_name": [answer["original_question"] for answer in answers],
    }

    for version, question_texts in question_versions.items():
        question_vectors = get_vectors(["search_query: " + text for text in question_texts])

        for scale in SCALES:
            in_library = np.flatnonzero(chunk_positions <= scale)
            # How many questions found 0, 1 or 2 of their documents
            documents_found = {0: 0, 1: 0, 2: 0}

            for question, question_text, question_vector in zip(questions, question_texts, question_vectors):
                similarities = chunk_vectors[in_library] @ question_vector
                best_first = in_library[np.argsort(-similarities)]
                top_chunks = [chunks[i] for i in best_first[:TOP_K]]

                top_documents = {chunk["doc_id"] for chunk in top_chunks}
                found = len(top_documents & set(question["doc_ids"]))
                documents_found[found] += 1

                search_records.append({
                    "corpus": corpus,
                    "scale": scale,
                    "question_version": version,
                    "qid": question["qid"],
                    "question": question_text,
                    "correct_documents": question["doc_ids"],
                    "documents_found": found,
                    "top_chunks": [chunk["chunk_id"] for chunk in top_chunks],
                })

            score_rows.append({
                "corpus": corpus,
                "question_version": version,
                "scale": scale,
                "questions": len(questions),
                "both_found": documents_found[2] / len(questions),
                "only_one_found": documents_found[1] / len(questions),
                "none_found": documents_found[0] / len(questions),
            })

        print(f"{corpus}, {version}: done")

with open(results_folder / "multi_retrieval_scores.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=score_rows[0].keys())
    writer.writeheader()
    writer.writerows(score_rows)

with open(results_folder / "multi_retrieved_chunks.json", "w", encoding="utf-8") as file:
    json.dump(search_records, file, indent=2, ensure_ascii=False)
