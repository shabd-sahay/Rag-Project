"""Step 1: build the dataset (5 corpora, 100 documents each) from public datasets.

Run:    python scripts/build_dataset.py     (deletes and rebuilds dataset/corpus*)
Writes: dataset/

The documents of a corpus have a fixed order. At scale 60, only documents 1 to 60 are used.
Each document has 3 questions: 1 for practice (train) and 2 for the test.
The random seed is fixed, so every run gives exactly the same dataset.
"""
import json
import random
import re
import shutil
from pathlib import Path

from datasets import concatenate_datasets, load_dataset

RANDOM_SEED = 42
DOCUMENTS_PER_CORPUS = 100
QUESTIONS_PER_DOCUMENT = 3
SCALES = [20, 30, 40, 50, 60, 70, 80, 90, 100]
MIXED_DOCUMENTS_PER_SOURCE = 25

project_folder = Path(__file__).resolve().parent.parent
dataset_folder = project_folder / "dataset"


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def make_question(question, answer, other_answers=(), evidence=(), answer_type="", evidence_location="text"):
    """Put a question and its answer in the same format, whichever dataset it came from."""
    answer = str(answer).strip()

    aliases = []   # other accepted answers, without repeats
    for other in other_answers:
        other = str(other).strip()
        if other and other != answer and other not in aliases:
            aliases.append(other)

    return {
        "question": question.strip(),
        "answer": answer,
        "aliases": aliases,
        "evidence": [text for text in evidence if text and text.strip()],
        "evidence_location": evidence_location,
        "answer_type": answer_type,
    }


def make_document(source, source_id, title, text, questions):
    return {
        "source": source,
        "source_id": source_id,
        "title": title.strip(),
        "text": text.strip(),
        "questions": questions,
    }


# ---------- Corpus 1: research papers (QASPER) ----------

def read_paper_answer(annotation):
    """Return (answer, answer type), or None if the question has no answer in the paper."""
    if annotation["unanswerable"]:
        return None
    spans = [span.strip() for span in annotation["extractive_spans"] if span.strip()]
    if spans:
        return "; ".join(spans), "extractive"
    if annotation["free_form_answer"].strip():
        return annotation["free_form_answer"].strip(), "abstractive"
    if annotation["yes_no"] is not None:
        return ("Yes" if annotation["yes_no"] else "No"), "yes_no"
    return None


def load_research_papers():
    parts = [load_dataset("allenai/qasper", split=split, revision="refs/convert/parquet")
             for split in ("train", "validation", "test")]
    documents = []

    for paper in concatenate_datasets(parts):
        questions = []
        for question, annotations in zip(paper["qas"]["question"], paper["qas"]["answers"]):
            # Several people answered each question. Keep the ones who found an answer.
            usable = []
            for annotation in annotations["answer"]:
                parsed = read_paper_answer(annotation)
                if parsed:
                    usable.append((parsed, annotation))
            if not usable:
                continue

            (answer, answer_type), first_annotation = usable[0]
            other_answers = [parsed[0] for parsed, _ in usable[1:]]

            # "FLOAT SELECTED" means the answer is inside a table or figure image.
            # Our documents only have the caption of it, so keep that evidence separate.
            text_evidence = []
            figure_evidence = []
            for evidence in first_annotation["evidence"]:
                if evidence.startswith("FLOAT SELECTED"):
                    figure_evidence.append(evidence.removeprefix("FLOAT SELECTED:").strip())
                else:
                    text_evidence.append(evidence)

            if figure_evidence and text_evidence:
                location = "figure_or_table+text"
            elif figure_evidence:
                location = "figure_or_table"
            elif text_evidence:
                location = "text"
            else:
                location = "none"

            item = make_question(question, answer, other_answers, text_evidence, answer_type, location)
            item["figure_table_evidence"] = figure_evidence
            questions.append(item)

        if len(questions) < QUESTIONS_PER_DOCUMENT:
            continue

        text_parts = [f"# {paper['title']}", "## Abstract", paper["abstract"]]
        for section, paragraphs in zip(paper["full_text"]["section_name"], paper["full_text"]["paragraphs"]):
            text_parts.append(f"## {section or 'Section'}")
            text_parts.extend(paragraph for paragraph in paragraphs if paragraph.strip())
        captions = paper["figures_and_tables"].get("caption", [])
        if captions:
            text_parts.append("## Figure and table captions")
            text_parts.extend(captions)

        documents.append(make_document("qasper", paper["id"], paper["title"], "\n\n".join(text_parts), questions))
    return documents


# ---------- Corpus 2: book summaries (NarrativeQA) ----------

def load_book_summaries():
    parts = [load_dataset("deepmind/narrativeqa", split=split) for split in ("test", "validation")]
    columns = ["document.id", "document.kind", "document.summary.title", "document.summary.text",
               "question.text", "answers"]
    # Reading row by row loses the columns with dots in their names, so read whole columns.
    data = concatenate_datasets(parts).flatten().select_columns(columns).data.to_pydict()

    books = {}
    for book_id, kind, title, summary, question, answers in zip(*(data[column] for column in columns)):
        if kind != "gutenberg":   # the rest are movie scripts
            continue
        if book_id not in books:
            books[book_id] = {"title": title, "summary": summary, "questions": []}
        answer_texts = [answer["text"] for answer in answers]
        books[book_id]["questions"].append(make_question(
            question, answer_texts[0], answer_texts[1:],
            answer_type="abstractive", evidence_location="document"))

    documents = []
    for book_id, book in books.items():
        if len(book["questions"]) >= QUESTIONS_PER_DOCUMENT:
            text = f"# {book['title']}\n\n{book['summary']}"
            documents.append(make_document("narrativeqa", book_id, book["title"], text, book["questions"]))
    return documents


# ---------- Corpus 3: Wikipedia articles (SQuAD) ----------

def load_wikipedia_articles():
    parts = [load_dataset("rajpurkar/squad", split=split) for split in ("train", "validation")]

    # SQuAD has one row per question. Collect the rows of the same article together.
    articles = {}
    for row in concatenate_datasets(parts):
        article = articles.setdefault(row["title"], {"paragraphs": [], "questions": []})
        if row["context"] not in article["paragraphs"]:
            article["paragraphs"].append(row["context"])
        answer_texts = row["answers"]["text"]
        article["questions"].append(make_question(
            row["question"], answer_texts[0], answer_texts[1:], [row["context"]], "extractive"))

    documents = []
    for title, article in articles.items():
        name = title.replace("_", " ")
        text = f"# {name}\n\n" + "\n\n".join(article["paragraphs"])
        documents.append(make_document("squad", title, name, text, article["questions"]))
    return documents


# ---------- Corpus 4: company annual reports (FinQA) ----------

def row_to_text(row):
    return "| " + " | ".join(cell.replace("\n", " ") for cell in row) + " |"


def table_to_text(table):
    lines = [row_to_text(row) for row in table]
    if lines:
        lines.insert(1, "|" + " --- |" * len(table[0]))
    return "\n".join(lines)


def simplify(text):
    """Lowercase and single spaces, so small differences don't stop a match."""
    return re.sub(r"\s+", " ", text).strip().lower()


def find_matching_row(sentence, rows, label_pattern):
    """Find the table row a sentence talks about: its label must match, then most cells in common wins."""
    best_row = None
    best_score = 0
    for row in rows:
        label = simplify(row[0]) if row else ""
        if not label or label_pattern.format(label) not in sentence:
            continue
        score = 1
        for cell in row[1:]:
            if simplify(cell) and simplify(cell) in sentence:
                score += 1
        if score > best_score:
            best_row = row
            best_score = score
    return best_row


def find_financial_evidence(evidence_list, page_text, table):
    """Make the evidence match the exact text in our document.

    FinQA describes a table row as a sentence ("the other main line of 2014 is 6943 ;").
    That sentence is not in the document, so replace it with the real table row.
    """
    found = []
    locations = set()
    for evidence in evidence_list:
        evidence = evidence.strip()
        if evidence and evidence in page_text:
            found.append(evidence)
            locations.add("text")
            continue

        sentence = simplify(evidence)
        # Try the data rows first. The header row is only a backup, because
        # column names appear in every sentence.
        row = find_matching_row(sentence, table[1:], "the {} of")
        if row is None:
            row = find_matching_row(sentence, table[:1], "{}")

        if row is not None:
            found.append(row_to_text(row))
            locations.add("table")
        else:
            found.append(evidence)
            locations.add("unmatched")

    without_repeats = list(dict.fromkeys(found))
    return without_repeats, "+".join(sorted(locations)) or "none"


def load_financial_reports():
    parts = [load_dataset("dreamerdeo/finqa", split=split, revision="refs/convert/parquet")
             for split in ("train", "validation", "test")]

    # An id looks like "ADI/2009/page_49.pdf-1": company / year / page - question number.
    # All pages of one company and year together make one document.
    reports = {}
    for row in concatenate_datasets(parts):
        company, year, _ = row["id"].split("/", 2)
        page = row["id"].rsplit("-", 1)[0]
        report = reports.setdefault((company, year), {"pages": {}, "questions": []})

        page_text = "\n\n".join([
            " ".join(row["pre_text"]),
            table_to_text(row["table"]),
            " ".join(row["post_text"]),
        ])
        if page not in report["pages"]:
            report["pages"][page] = page_text

        answer = str(row["answer"]).strip()
        is_number = re.fullmatch(r"[-$\d.,% ()]+", answer)
        evidence, location = find_financial_evidence(row["gold_evidence"], page_text, row["table"])
        report["questions"].append(make_question(
            row["question"], answer, evidence=evidence,
            answer_type="numeric" if is_number else "text", evidence_location=location))

    documents = []
    for (company, year), report in reports.items():
        questions = [question for question in report["questions"] if question["answer"]]
        if len(questions) < QUESTIONS_PER_DOCUMENT:
            continue
        title = f"{company} {year} annual report"
        text = "\n\n".join([f"# {title}"] + list(report["pages"].values()))
        documents.append(make_document("finqa", f"{company}/{year}", title, text, questions))
    return documents


# ---------- Writing a corpus to disk ----------

# Many questions never say which document they are about ("What datasets are used?"),
# so the document's name is added to every question. The answers files keep the original wording.
DOCUMENT_NAME = {
    "qasper": 'the paper "{}"',
    "narrativeqa": 'the book "{}"',
    "squad": 'the Wikipedia article "{}"',
    "finqa": "the {}",
}


def write_corpus(corpus_name, documents):
    """Write one corpus folder and return a short summary of it."""
    corpus_folder = dataset_folder / corpus_name
    for subfolder in ("documents", "questions", "answers", "train"):
        (corpus_folder / subfolder).mkdir(parents=True)

    document_list = []
    train_questions, train_answers = [], []
    test_questions, test_answers = [], []
    question_number = 0

    for position, document in enumerate(documents, start=1):
        doc_id = f"doc_{position:03d}"
        # The smallest scale that includes this document
        first_scale = min(scale for scale in SCALES if position <= scale)

        (corpus_folder / "documents" / f"{doc_id}.txt").write_text(document["text"] + "\n", encoding="utf-8")
        document_list.append({
            "doc_id": doc_id,
            "title": document["title"],
            "source": document["source"],
            "source_id": document["source_id"],
            "position": position,
            "added_at_scale": first_scale,
            "words": len(document["text"].split()),
        })

        name = DOCUMENT_NAME[document["source"]].format(document["title"])
        picked = random.sample(document["questions"], QUESTIONS_PER_DOCUMENT)

        for number, item in enumerate(picked):
            question_number += 1
            qid = f"{corpus_name.split('_')[0]}_q{question_number:04d}"
            original_question = item["question"]
            answer_fields = {key: value for key, value in item.items() if key != "question"}

            question = {"qid": qid, "doc_id": doc_id, "question": f"About {name}: {original_question}"}
            answer = {"qid": qid, "doc_id": doc_id, "original_question": original_question, **answer_fields}

            if number == 0:   # first question is for practice, the other two are for the test
                train_questions.append(question)
                train_answers.append(answer)
            else:
                scale_info = {"added_at_scale": first_scale, "in_fixed_set": first_scale == SCALES[0]}
                test_questions.append({**question, **scale_info})
                test_answers.append({**answer, **scale_info})

    save_json(corpus_folder / "documents.json", document_list)
    save_json(corpus_folder / "train" / "questions.json", train_questions)
    save_json(corpus_folder / "train" / "answers.json", train_answers)

    questions_at_scale = {}
    for scale in SCALES:
        questions = [question for question in test_questions if question["added_at_scale"] <= scale]
        answers = [answer for answer in test_answers if answer["added_at_scale"] <= scale]
        save_json(corpus_folder / "questions" / f"scale_{scale:03d}.json", questions)
        save_json(corpus_folder / "answers" / f"scale_{scale:03d}.json", answers)
        questions_at_scale[scale] = len(questions)

    sources = [document["source"] for document in documents]
    total_words = sum(document["words"] for document in document_list)
    return {
        "documents": len(documents),
        "train_questions": len(train_questions),
        "test_questions_at_scale": questions_at_scale,
        "sources": {source: sources.count(source) for source in sorted(set(sources))},
        "avg_words_per_doc": round(total_words / len(documents)),
    }


# ---------- Build everything ----------

random.seed(RANDOM_SEED)

dataset_folder.mkdir(exist_ok=True)
for old_corpus in dataset_folder.glob("corpus*"):
    shutil.rmtree(old_corpus)

loaders = {
    "corpus1_research": load_research_papers,
    "corpus2_literature": load_book_summaries,
    "corpus3_wikipedia": load_wikipedia_articles,
    "corpus4_financial": load_financial_reports,
}
corpus_summaries = {}
mixed_documents = []

for corpus_name, load_documents in loaders.items():
    print(f"Loading {corpus_name}...")
    documents = load_documents()
    random.shuffle(documents)

    documents_needed = DOCUMENTS_PER_CORPUS + MIXED_DOCUMENTS_PER_SOURCE
    if len(documents) < documents_needed:
        raise SystemExit(f"{corpus_name}: only {len(documents)} usable documents")

    corpus_summaries[corpus_name] = write_corpus(corpus_name, documents[:DOCUMENTS_PER_CORPUS])
    # The next 25 go to the mixed corpus, so no document is in both
    mixed_documents.extend(documents[DOCUMENTS_PER_CORPUS:documents_needed])

random.shuffle(mixed_documents)
corpus_summaries["corpus5_mixed"] = write_corpus("corpus5_mixed", mixed_documents)

summary = {
    "seed": RANDOM_SEED,
    "scales": SCALES,
    "qa_per_doc": {"train": 1, "test": QUESTIONS_PER_DOCUMENT - 1},
    "corpora": corpus_summaries,
}
save_json(dataset_folder / "dataset_summary.json", summary)
print("Done")
