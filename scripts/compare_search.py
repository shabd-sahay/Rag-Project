"""Step 9: compare the search before and after the two fixes.

Run:    python scripts/compare_search.py
Reads:  results/*retrieved_chunks.json, chunks/, dataset/
Writes: results/search_before_after.csv

Only the questions that name their document are compared. All scores are shares from 0 to 1.
"""
import csv
import json
from pathlib import Path

WORDS_IN_A_ROW = 5

project_folder = Path(__file__).resolve().parent.parent
results_folder = project_folder / "results"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def word_sequences(text):
    """Return every sequence of 5 words in the text."""
    words = text.lower().split()
    last_start = max(1, len(words) - WORDS_IN_A_ROW + 1)
    return {tuple(words[start:start + WORDS_IN_A_ROW]) for start in range(last_start)}


def answer_text_found(evidence_list, chunk_texts):
    """True if at least half of every evidence passage is in the chunks."""
    in_chunks = set()
    for text in chunk_texts:
        in_chunks |= word_sequences(text)

    for evidence in evidence_list:
        needed = word_sequences(evidence)
        if len(needed & in_chunks) < len(needed) / 2:
            return False
    return True


def share(values):
    """Share of True values, or an empty string if there is nothing to count."""
    return round(sum(values) / len(values), 3) if values else ""


chunk_text = {}
evidence_of = {}
for corpus_folder in sorted((project_folder / "dataset").glob("corpus*")):
    corpus = corpus_folder.name
    for chunk in load_json(project_folder / "chunks" / f"{corpus}.json"):
        chunk_text[corpus, chunk["chunk_id"]] = chunk["text"]
    for answer in load_json(corpus_folder / "answers" / "scale_020.json"):
        evidence_of[answer["qid"]] = answer["evidence"]

searches = {
    "before": ("retrieved_chunks.json", "multi_retrieved_chunks.json"),
    "after": ("improved_retrieved_chunks.json", "improved_multi_retrieved_chunks.json"),
}
rows = []

for version, (single_file, multi_file) in searches.items():
    single = [record for record in load_json(results_folder / single_file) if record["question_version"] == "with_name"]
    multi = [record for record in load_json(results_folder / multi_file) if record["question_version"] == "with_name"]

    groups = sorted({(record["corpus"], record["scale"]) for record in single})
    for corpus, scale in groups:
        hits_at_1 = []
        hits_at_5 = []
        text_found = []
        for record in single:
            if (record["corpus"], record["scale"]) != (corpus, scale):
                continue
            # "doc_007_c003" belongs to document "doc_007"
            found_documents = [chunk_id.rsplit("_", 1)[0] for chunk_id in record["top_chunks"]]
            hits_at_1.append(found_documents[0] == record["correct_document"])
            hits_at_5.append(record["correct_document"] in found_documents)
            if evidence_of[record["qid"]]:
                texts = [chunk_text[corpus, chunk_id] for chunk_id in record["top_chunks"]]
                text_found.append(answer_text_found(evidence_of[record["qid"]], texts))

        both_found = [record["documents_found"] == 2 for record in multi
                      if (record["corpus"], record["scale"]) == (corpus, scale)]

        rows.append({
            "version": version,
            "corpus": corpus,
            "scale": scale,
            "hit@1": share(hits_at_1),
            "hit@5": share(hits_at_5),
            "answer_text_found": share(text_found),
            "questions_with_answer_text": len(text_found),
            "both_documents_found": share(both_found),
        })

with open(results_folder / "search_before_after.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("At 100 documents:")
for row in rows:
    if row["scale"] == 100:
        print(row["version"], row["corpus"], "hit@1", row["hit@1"], "hit@5", row["hit@5"],
              "answer text", row["answer_text_found"], "both documents", row["both_documents_found"])
