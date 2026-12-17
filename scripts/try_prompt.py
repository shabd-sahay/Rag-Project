"""Step 6: try the prompt on 10 practice questions, 2 from each corpus.

Run:    python scripts/try_prompt.py
Writes: results/prompt_test.json

Every question is asked twice:
  normal:  search looks through all 100 documents
  removed: the correct document is taken out, so the right reply is NOT IN DOCUMENTS
"""
import json
import random
from pathlib import Path

import numpy as np

from answer_model import ask_qwen
from embedding_model import get_vectors

QUESTIONS_PER_CORPUS = 2
TOP_K = 5

project_folder = Path(__file__).resolve().parent.parent
random.seed(42)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_answer(question, question_vector, chunks, chunk_vectors, document_titles):
    """Search for the best chunks, then let Qwen answer from them."""
    best_first = np.argsort(-(chunk_vectors @ question_vector))
    top_chunks = [chunks[i] for i in best_first[:TOP_K]]
    return ask_qwen(question, top_chunks, document_titles), top_chunks


records = []

for corpus_folder in sorted((project_folder / "dataset").glob("corpus*")):
    corpus = corpus_folder.name
    chunks = load_json(project_folder / "chunks" / f"{corpus}.json")
    chunk_vectors = np.load(project_folder / "vectors" / f"{corpus}.npy")
    document_titles = {doc["doc_id"]: doc["title"] for doc in load_json(corpus_folder / "documents.json")}
    correct_answers = {answer["qid"]: answer for answer in load_json(corpus_folder / "train" / "answers.json")}
    practice_questions = load_json(corpus_folder / "train" / "questions.json")

    for item in random.sample(practice_questions, QUESTIONS_PER_CORPUS):
        question = item["question"]
        question_vector = get_vectors(["search_query: " + question])[0]

        normal_answer, top_chunks = get_answer(
            question, question_vector, chunks, chunk_vectors, document_titles)

        other_documents = [i for i, chunk in enumerate(chunks) if chunk["doc_id"] != item["doc_id"]]
        removed_answer, _ = get_answer(
            question, question_vector, [chunks[i] for i in other_documents],
            chunk_vectors[other_documents], document_titles)

        record = {
            "corpus": corpus,
            "qid": item["qid"],
            "question": question,
            "correct_answer": correct_answers[item["qid"]]["answer"],
            "document_found": item["doc_id"] in [chunk["doc_id"] for chunk in top_chunks],
            "top_chunks": [chunk["chunk_id"] for chunk in top_chunks],
            "normal_answer": normal_answer,
            "removed_answer": removed_answer,
        }
        records.append(record)

        print(f"\n{question}")
        print(f"  correct: {record['correct_answer']}")
        print(f"  normal:  {normal_answer}")
        print(f"  removed: {removed_answer}")

output_file = project_folder / "results" / "prompt_test.json"
output_file.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
