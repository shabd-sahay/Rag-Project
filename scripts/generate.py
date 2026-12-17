"""Step 7: let Qwen answer every question, at every library size.

Run:    python scripts/generate.py before     (answers with the first search)
        python scripts/generate.py after      (answers with the improved search)
Reads:  the search results in results/, chunks/
Writes: results/answers.jsonl or results/improved_answers.jsonl   (one answer per line)

Every answer is saved right away. If the run stops, start it again and it continues.
"""
import json
import sys
from pathlib import Path

from answer_model import ask_qwen

if len(sys.argv) != 2 or sys.argv[1] not in ("before", "after"):
    raise SystemExit("Write \"before\" or \"after\" behind the command")

# The files of the improved search have the same names with "improved_" in front
prefix = "improved_" if sys.argv[1] == "after" else ""

project_folder = Path(__file__).resolve().parent.parent
results_folder = project_folder / "results"
answers_file = results_folder / f"{prefix}answers.jsonl"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# Collect everything that needs an answer. Only the questions that name their document are used:
# without the name, many questions have no single right answer.
to_answer = []
for question_type, file_name in [("single", "retrieved_chunks.json"), ("multi", "multi_retrieved_chunks.json")]:
    for search in load_json(results_folder / f"{prefix}{file_name}"):
        if search["question_version"] == "with_name":
            to_answer.append({
                "question_type": question_type,
                "corpus": search["corpus"],
                "scale": search["scale"],
                "qid": search["qid"],
                "question": search["question"],
                "top_chunks": search["top_chunks"],
            })

# Load the answers from an earlier run, if there are any
finished = set()
known_answers = {}
if answers_file.exists():
    for line in answers_file.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        finished.add((record["corpus"], record["scale"], record["qid"]))
        known_answers[record["qid"], tuple(record["top_chunks"])] = record["answer"]
print(f"{len(to_answer)} answers needed, {len(finished)} already done")

chunks = {}
document_titles = {}
for corpus_folder in (project_folder / "dataset").glob("corpus*"):
    corpus = corpus_folder.name
    chunks[corpus] = {chunk["chunk_id"]: chunk for chunk in load_json(project_folder / "chunks" / f"{corpus}.json")}
    document_titles[corpus] = {doc["doc_id"]: doc["title"] for doc in load_json(corpus_folder / "documents.json")}

with open(answers_file, "a", encoding="utf-8") as file:
    for number, item in enumerate(to_answer, start=1):
        corpus = item["corpus"]
        if (corpus, item["scale"], item["qid"]) in finished:
            continue

        # If a bigger library gives the same 5 chunks, Qwen would read exactly the same text,
        # so the earlier answer is reused.
        key = (item["qid"], tuple(item["top_chunks"]))
        if key not in known_answers:
            top_chunks = [chunks[corpus][chunk_id] for chunk_id in item["top_chunks"]]
            known_answers[key] = ask_qwen(item["question"], top_chunks, document_titles[corpus])

        file.write(json.dumps({**item, "answer": known_answers[key]}, ensure_ascii=False) + "\n")
        file.flush()

        if number % 100 == 0:
            print(f"{number} of {len(to_answer)}", flush=True)

print("Done")
