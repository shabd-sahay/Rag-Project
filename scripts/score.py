"""Step 10: check which answers are correct, by comparing keywords.

Run:    python scripts/score.py
Reads:  results/answers.jsonl, results/improved_answers.jsonl, dataset/
Writes: results/answer_scores.csv      (the results table)
        results/scored_answers.jsonl   (every answer with its result)

The rules are in EVAL_PROTOCOL.md.
"""
import csv
import json
import re
from pathlib import Path

from answer_model import NO_ANSWER

SMALL_WORDS = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "from", "and", "or",
               "is", "are", "was", "were", "be", "it", "its", "as", "that", "this"}
NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}

# A number that is not part of a word: 1.5, 3,625.6, -8.9 (but not the 2 in "word2vec")
NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![a-z])")

project_folder = Path(__file__).resolve().parent.parent
results_folder = project_folder / "results"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_numbers_and_words(text):
    """Split a text into its numbers and its keywords."""
    text = text.lower()
    numbers = {float(number.replace(",", "")) for number in NUMBER.findall(text)}

    keywords = set()
    for word in re.findall(r"\w+", NUMBER.sub(" ", text)):
        if word in NUMBER_WORDS:
            numbers.add(float(NUMBER_WORDS[word]))
        elif word not in SMALL_WORDS:
            keywords.add(word)
    return numbers, keywords


def matches(correct_answer, given_answer):
    """Compare Qwen's answer with one accepted answer."""
    correct_numbers, correct_words = get_numbers_and_words(correct_answer)
    given_numbers, given_words = get_numbers_and_words(given_answer)

    if correct_words in ({"yes"}, {"no"}) and not correct_numbers:
        return given_words == correct_words and not given_numbers
    if not correct_numbers and not correct_words:
        return given_answer.strip().lower() == correct_answer.strip().lower()

    all_numbers_match = correct_numbers <= given_numbers
    enough_words_match = len(correct_words & given_words) >= len(correct_words) / 2
    return all_numbers_match and enough_words_match


def says_no_answer(given_answer):
    return NO_ANSWER.lower() in given_answer.lower()


def is_correct(answer_key, given_answer):
    if says_no_answer(given_answer):
        return False
    accepted_answers = [answer_key["answer"]] + answer_key["aliases"]
    return any(matches(accepted, given_answer) for accepted in accepted_answers)


def split_parts(given_answer):
    """Split "Part 1: ... Part 2: ..." into two answers. Without these labels, use the whole text for both."""
    if "Part 2:" not in given_answer:
        return given_answer, given_answer
    part_1, part_2 = given_answer.split("Part 2:", 1)
    return part_1.replace("Part 1:", ""), part_2


answer_keys = {}
for corpus_folder in (project_folder / "dataset").glob("corpus*"):
    for answer_key in load_json(corpus_folder / "answers" / "scale_020.json"):
        answer_keys[answer_key["qid"]] = answer_key
    for answer_key in load_json(corpus_folder / "multi_document" / "answers.json"):
        answer_keys[answer_key["qid"]] = answer_key

scored = []
for version, file_name in [("before", "answers.jsonl"), ("after", "improved_answers.jsonl")]:
    for line in (results_folder / file_name).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        answer_key = answer_keys[record["qid"]]

        if record["question_type"] == "single":
            parts_correct = [is_correct(answer_key, record["answer"])]
        else:
            parts_correct = [is_correct(part, given)
                             for part, given in zip(answer_key["parts"], split_parts(record["answer"]))]

        if all(parts_correct):
            result = "correct"
        elif says_no_answer(record["answer"]):
            result = "abstained"   # for two-part questions: at least one part
        else:
            result = "wrong"
        scored.append({"version": version, **record, "parts_correct": parts_correct, "result": result})

with open(results_folder / "scored_answers.jsonl", "w", encoding="utf-8") as file:
    for record in scored:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

# Count the results for every version, question type, corpus and library size
counts = {}
for record in scored:
    group = (record["version"], record["question_type"], record["corpus"], record["scale"])
    counts.setdefault(group, {"correct": 0, "wrong": 0, "abstained": 0})
    counts[group][record["result"]] += 1

with open(results_folder / "answer_scores.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["version", "question_type", "corpus", "scale", "questions", "correct", "wrong", "abstained"])
    for group, count in counts.items():
        writer.writerow([*group, sum(count.values()), count["correct"], count["wrong"], count["abstained"]])

print("At 100 documents:")
for (version, question_type, corpus, scale), count in counts.items():
    if scale == 100:
        print(f"{version:7}{question_type:7}{corpus:20}", count)
