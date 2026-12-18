"""Step 13: make the sheet for checking 50 answers by hand.

Run:    python scripts/make_hand_check.py
Reads:  results/judged_answers.jsonl, chunks/, dataset/, scripts/hand_check_page.html
Writes: results/hand_check_sheet.html   (open it in a browser)

The answers are picked at random: 7 single and 3 two-document answers per corpus,
from the improved system with 100 documents. The decisions of the judge and of the
keyword scoring are left out of the sheet, so they cannot influence the person checking.
"""
import json
import random
import re
from pathlib import Path

ANSWERS_PER_CORPUS = {"single": 7, "multi": 3}
WORDS_NOT_HIGHLIGHTED = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "from", "and", "or",
                         "is", "are", "was", "were", "be", "it", "its", "as", "that", "this",
                         "part", "yes", "no", "not", "documents"}

project_folder = Path(__file__).resolve().parent.parent
results_folder = project_folder / "results"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def join_accepted_answers(answer_key):
    return "  |  or: ".join(dict.fromkeys([answer_key["answer"]] + answer_key["aliases"]))


def get_correct_answer(answer_key):
    if "parts" not in answer_key:
        return join_accepted_answers(answer_key)
    return "\n".join(f"Part {number}: {join_accepted_answers(part)}"
                     for number, part in enumerate(answer_key["parts"], start=1))


judged = [json.loads(line) for line in (results_folder / "judged_answers.jsonl").read_text(encoding="utf-8").splitlines()]
# An answer that says nothing cannot be supported or unsupported, so it is not checked
candidates = [record for record in judged
              if record["version"] == "after" and record["scale"] == 100 and record["support"] != "abstained"]

random.seed(42)
items = []
for corpus_folder in sorted((project_folder / "dataset").glob("corpus*")):
    corpus = corpus_folder.name
    chunks = {chunk["chunk_id"]: chunk for chunk in load_json(project_folder / "chunks" / f"{corpus}.json")}
    titles = {doc["doc_id"]: doc["title"] for doc in load_json(corpus_folder / "documents.json")}
    answer_keys = {key["qid"]: key for key in load_json(corpus_folder / "answers" / "scale_020.json")
                   + load_json(corpus_folder / "multi_document" / "answers.json")}

    for question_type, amount in ANSWERS_PER_CORPUS.items():
        group = [record for record in candidates
                 if record["corpus"] == corpus and record["question_type"] == question_type]
        for record in random.sample(group, amount):
            top_chunks = [chunks[chunk_id] for chunk_id in record["top_chunks"]]
            words = set(re.findall(r"[^\W_]+", record["answer"].lower()))
            items.append({
                "qid": record["qid"],
                "question": record["question"],
                "answer": record["answer"],
                "correct_answer": get_correct_answer(answer_keys[record["qid"]]),
                "answer_words": sorted(words - WORDS_NOT_HIGHLIGHTED),
                "chunks": [{"title": titles[chunk["doc_id"]], "text": chunk["text"]} for chunk in top_chunks],
            })

random.shuffle(items)

page = (project_folder / "scripts" / "hand_check_page.html").read_text(encoding="utf-8")
items_text = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")   # "</" could end the page's script early
(results_folder / "hand_check_sheet.html").write_text(page.replace("ITEMS_GO_HERE", items_text), encoding="utf-8")
print(f"{len(items)} answers written to results/hand_check_sheet.html")
