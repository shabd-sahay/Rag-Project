"""Make questions that need two documents, by joining two of the fixed questions.

Run:    python scripts/build_multi_questions.py     (after build_dataset.py)
Reads:  dataset/<corpus>/questions/scale_020.json and answers/scale_020.json
Writes: dataset/<corpus>/multi_document/questions.json and answers.json

Both documents are always among the first 20, so every question can be answered at every scale.
"""
import json
from pathlib import Path

dataset_folder = Path(__file__).resolve().parent.parent / "dataset"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def join_questions(first, second):
    return f"Answer both parts. Part 1: {first} Part 2: {second}"


for corpus_folder in sorted(dataset_folder.glob("corpus*")):
    questions = load_json(corpus_folder / "questions" / "scale_020.json")
    answers = load_json(corpus_folder / "answers" / "scale_020.json")
    answer_of = {answer["qid"]: answer for answer in answers}

    # Every document has two fixed questions, one after the other in the file
    first_questions = questions[0::2]
    second_questions = questions[1::2]

    multi_questions = []
    multi_answers = []

    for number, part_1 in enumerate(first_questions):
        # Join this document's first question with the next document's second question.
        # The last document is joined with the first one, so every question is used once.
        part_2 = second_questions[(number + 1) % len(second_questions)]
        answer_1 = answer_of[part_1["qid"]]
        answer_2 = answer_of[part_2["qid"]]

        qid = f"{corpus_folder.name.split('_')[0]}_m{number + 1:02d}"
        doc_ids = [part_1["doc_id"], part_2["doc_id"]]

        multi_questions.append({
            "qid": qid,
            "doc_ids": doc_ids,
            "question": join_questions(part_1["question"], part_2["question"]),
        })
        multi_answers.append({
            "qid": qid,
            "doc_ids": doc_ids,
            "original_question": join_questions(answer_1["original_question"], answer_2["original_question"]),
            "parts": [answer_1, answer_2],
        })

    multi_folder = corpus_folder / "multi_document"
    multi_folder.mkdir(exist_ok=True)
    save_json(multi_folder / "questions.json", multi_questions)
    save_json(multi_folder / "answers.json", multi_answers)
    print(f"{corpus_folder.name}: {len(multi_questions)} multi-document questions")
