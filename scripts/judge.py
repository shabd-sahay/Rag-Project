"""Step 12: let the judge check every answer.

Run:    python scripts/judge.py
Reads:  results/scored_answers.jsonl, chunks/, dataset/
Writes: results/judged_answers.jsonl      (every answer with the judge's decision)
        results/faithfulness_scores.csv   (the results table)

Faithful:      the chunks support the answer.
Hallucination: Qwen answered, but the chunks do not support it.
Abstained:     Qwen gave no answer at all, so there is nothing to judge.
Not judged:    the judge gave no clear decision.
"""
import csv
import json
from pathlib import Path

from judge_model import ask_judge

project_folder = Path(__file__).resolve().parent.parent
results_folder = project_folder / "results"
judged_file = results_folder / "judged_answers.jsonl"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def gave_no_answer(answer):
    """True if nothing is left after removing the labels and every "NOT IN DOCUMENTS"."""
    left_over = answer.lower()
    for text in ("part 1:", "part 2:", "not in documents", "."):
        left_over = left_over.replace(text, "")
    return left_over.strip() == ""


chunks = {}
document_titles = {}
for corpus_folder in (project_folder / "dataset").glob("corpus*"):
    corpus = corpus_folder.name
    chunks[corpus] = {chunk["chunk_id"]: chunk for chunk in load_json(project_folder / "chunks" / f"{corpus}.json")}
    document_titles[corpus] = {doc["doc_id"]: doc["title"] for doc in load_json(corpus_folder / "documents.json")}

# Continue an earlier run, if there is one. The same answer with the same chunks is judged only once.
judged = load_lines(judged_file) if judged_file.exists() else []
known = {(record["qid"], tuple(record["top_chunks"]), record["answer"]): (record["support"], record["judge_reason"])
         for record in judged}

answers = load_lines(results_folder / "scored_answers.jsonl")
print(f"{len(answers)} answers needed, {len(judged)} already done")

with open(judged_file, "a", encoding="utf-8") as file:
    for number, record in enumerate(answers[len(judged):], start=len(judged) + 1):
        corpus = record["corpus"]
        key = (record["qid"], tuple(record["top_chunks"]), record["answer"])

        if key not in known:
            if gave_no_answer(record["answer"]):
                known[key] = ("abstained", "")
            else:
                top_chunks = [chunks[corpus][chunk_id] for chunk_id in record["top_chunks"]]
                supported, reason = ask_judge(record["question"], record["answer"], top_chunks, document_titles[corpus])
                support = {True: "faithful", False: "hallucination", None: "not_judged"}[supported]
                known[key] = (support, reason)

        support, reason = known[key]
        judged.append({**record, "support": support, "judge_reason": reason})
        file.write(json.dumps(judged[-1], ensure_ascii=False) + "\n")
        file.flush()

        if number % 500 == 0:
            print(f"{number} of {len(answers)}", flush=True)

# Count the results for every version, question type, corpus and library size
counts = {}
for record in judged:
    group = (record["version"], record["question_type"], record["corpus"], record["scale"])
    counts.setdefault(group, {"faithful": 0, "hallucination": 0, "abstained": 0, "not_judged": 0})
    counts[group][record["support"]] += 1

with open(results_folder / "faithfulness_scores.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["version", "question_type", "corpus", "scale", "questions",
                     "faithful", "hallucination", "abstained", "not_judged"])
    for group, count in counts.items():
        writer.writerow([*group, sum(count.values()), *count.values()])

print("At 100 documents:")
for (version, question_type, corpus, scale), count in counts.items():
    if scale == 100:
        print(f"{version:7}{question_type:7}{corpus:20}", count)
