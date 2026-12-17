"""Step 11: test the judge on practice questions, where we know what it should say.

Run:    python scripts/try_judge.py
Writes: results/judge_test.json

Only questions whose answer text is in the 5 chunks are used. Each is checked twice:
  correct answer:              the judge should say SUPPORTED
  answer to another question:  the judge should say UNSUPPORTED
"""
import json
import random
from pathlib import Path

import numpy as np

from embedding_model import get_vectors
from judge_model import ask_judge

QUESTIONS_PER_CORPUS = 15
TOP_K = 5

project_folder = Path(__file__).resolve().parent.parent
random.seed(7)   # seed 42 was used while improving the judge's instructions


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def one_space(text):
    return " ".join(text.split())


records = []

for corpus_folder in sorted((project_folder / "dataset").glob("corpus*")):
    corpus = corpus_folder.name
    if corpus == "corpus2_literature":
        continue   # this dataset doesn't say where in the book an answer is
    chunks = load_json(project_folder / "chunks" / f"{corpus}.json")
    chunk_vectors = np.load(project_folder / "vectors" / f"{corpus}_with_title.npy")
    document_titles = {doc["doc_id"]: doc["title"] for doc in load_json(corpus_folder / "documents.json")}
    questions = load_json(corpus_folder / "train" / "questions.json")
    answers = load_json(corpus_folder / "train" / "answers.json")

    pairs = list(zip(questions, answers))
    random.shuffle(pairs)
    used = 0

    for question, answer in pairs:
        if used == QUESTIONS_PER_CORPUS:
            break
        if not answer["evidence"]:
            continue

        question_vector = get_vectors(["search_query: " + question["question"]])[0]
        best_first = np.argsort(-(chunk_vectors @ question_vector))
        top_chunks = [chunks[i] for i in best_first[:TOP_K]]
        all_text = one_space(" ".join(chunk["text"] for chunk in top_chunks))
        if not all(one_space(evidence) in all_text for evidence in answer["evidence"]):
            continue
        used += 1

        # A wrong answer of the same kind, for example a number for a number
        wrong_answers = [other["answer"] for other in answers
                         if other["answer_type"] == answer["answer_type"] and other["answer"] != answer["answer"]]

        for kind, given_answer in [("correct", answer["answer"]), ("wrong", random.choice(wrong_answers))]:
            supported, reason = ask_judge(question["question"], given_answer, top_chunks, document_titles)
            records.append({
                "corpus": corpus,
                "qid": question["qid"],
                "answer_type": answer["answer_type"],
                "kind": kind,
                "answer": given_answer,
                "judge_is_right": supported is (kind == "correct"),
                "judge_reason": reason,
            })

    for kind in ("correct", "wrong"):
        results = [record["judge_is_right"] for record in records
                   if record["corpus"] == corpus and record["kind"] == kind]
        print(f"{corpus}, {kind} answers: judge was right on {sum(results)} of {len(results)}")

output_file = project_folder / "results" / "judge_test.json"
output_file.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
