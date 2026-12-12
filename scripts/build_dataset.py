"""Build the 5-corpus RAG evaluation dataset under dataset/.

Each corpus: 100 documents in a fixed random order. At scale N the index holds
documents 1..N. Every document has 3 QA pairs: 1 goes to train/ (for tuning
prompts, chunk size, top-k) and 2 go to the test set reported per scale.

Every question is prefixed with its document's name (no model involved), so the
build is fully deterministic.
"""
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from datasets import concatenate_datasets, load_dataset

SEED = 42
N_DOCS = 100
QA_PER_DOC = 3
SCALES = list(range(20, 101, 10))
FIXED_SET_SCALE = 20
MIXED_PER_SOURCE = 25

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dataset"


def qa(question, answer, aliases=(), evidence=(), answer_type="", evidence_location="text"):
    answer = str(answer).strip()
    aliases = [a for a in dict.fromkeys(str(x).strip() for x in aliases) if a and a != answer]
    return {
        "question": question.strip(),
        "answer": answer,
        "aliases": aliases,
        "evidence": [e for e in evidence if e and e.strip()],
        "evidence_location": evidence_location,
        "answer_type": answer_type,
    }


def doc(source, source_id, title, text, qas):
    return {"source": source, "source_id": source_id, "title": title.strip(), "text": text.strip(), "qas": qas}


# ---------------------------------------------------------------- QASPER
def qasper_answer(ann):
    if ann["unanswerable"]:
        return None
    spans = [s.strip() for s in ann["extractive_spans"] if s.strip()]
    if spans:
        return "; ".join(spans), "extractive"
    if ann["free_form_answer"].strip():
        return ann["free_form_answer"].strip(), "abstractive"
    if ann["yes_no"] is not None:
        return ("Yes" if ann["yes_no"] else "No"), "yes_no"
    return None


def load_research():
    splits = [load_dataset("allenai/qasper", split=s, revision="refs/convert/parquet")
              for s in ("train", "validation", "test")]
    docs = []
    for ex in concatenate_datasets(splits):
        qas = []
        for question, answers in zip(ex["qas"]["question"], ex["qas"]["answers"]):
            parsed = [(qasper_answer(a), a) for a in answers["answer"]]
            parsed = [(p, a) for p, a in parsed if p]
            if not parsed:
                continue
            (answer, kind), first = parsed[0]
            # "FLOAT SELECTED: Table 3: ..." means the answer is inside a table/figure image,
            # which is not part of the document text (only its caption is).
            text_ev = [e for e in first["evidence"] if not e.startswith("FLOAT SELECTED")]
            float_ev = [e.removeprefix("FLOAT SELECTED:").strip() for e in first["evidence"]
                        if e.startswith("FLOAT SELECTED")]
            location = "+".join(n for n, has in (("figure_or_table", float_ev), ("text", text_ev)) if has)
            item = qa(question, answer, [p[0] for p, _ in parsed[1:]], text_ev, kind, location or "none")
            item["figure_table_evidence"] = float_ev
            qas.append(item)
        if len(qas) < QA_PER_DOC:
            continue
        parts = [f"# {ex['title']}", "## Abstract", ex["abstract"]]
        for name, paras in zip(ex["full_text"]["section_name"], ex["full_text"]["paragraphs"]):
            parts.append(f"## {name or 'Section'}")
            parts.extend(p for p in paras if p.strip())
        captions = ex["figures_and_tables"].get("caption", [])
        if captions:
            parts.append("## Figure and table captions")
            parts.extend(captions)
        docs.append(doc("qasper", ex["id"], ex["title"], "\n\n".join(parts), qas))
    return docs


# ----------------------------------------------------------- NarrativeQA
def load_literature():
    splits = [load_dataset("deepmind/narrativeqa", split=s) for s in ("test", "validation")]
    cols = ["document.id", "document.kind", "document.summary.title", "document.summary.text",
            "question.text", "answers"]
    # Row access drops dotted column names on this datasets version, so read columns directly.
    data = concatenate_datasets(splits).flatten().select_columns(cols).data.to_pydict()
    by_doc = {}
    for doc_id, kind, title, summary, question, answers in zip(*(data[c] for c in cols)):
        if kind != "gutenberg":
            continue
        d = by_doc.setdefault(doc_id, {"title": title, "summary": summary, "qas": []})
        answers = [a["text"] for a in answers]
        d["qas"].append(qa(question, answers[0], answers[1:], answer_type="abstractive",
                           evidence_location="document"))
    return [doc("narrativeqa", doc_id, d["title"], f"# {d['title']}\n\n{d['summary']}", d["qas"])
            for doc_id, d in by_doc.items() if len(d["qas"]) >= QA_PER_DOC]


# ----------------------------------------------------------------- SQuAD
def load_wikipedia():
    splits = [load_dataset("rajpurkar/squad", split=s) for s in ("train", "validation")]
    by_title = defaultdict(lambda: {"paragraphs": [], "qas": []})
    for ex in concatenate_datasets(splits):
        d = by_title[ex["title"]]
        if ex["context"] not in d["paragraphs"]:
            d["paragraphs"].append(ex["context"])
        texts = ex["answers"]["text"]
        d["qas"].append(qa(ex["question"], texts[0], texts[1:], [ex["context"]], "extractive"))
    docs = []
    for title, d in by_title.items():
        name = title.replace("_", " ")
        text = f"# {name}\n\n" + "\n\n".join(d["paragraphs"])
        docs.append(doc("squad", title, name, text, d["qas"]))
    return docs


# ----------------------------------------------------------------- FinQA
def table_row_line(row):
    return "| " + " | ".join(c.replace("\n", " ") for c in row) + " |"


def table_markdown(rows):
    lines = [table_row_line(row) for row in rows]
    if lines:
        lines.insert(1, "|" + " --- |" * len(rows[0]))
    return "\n".join(lines)


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def finqa_evidence(evidence, page_text, table):
    """Map each gold_evidence piece to text that appears verbatim in the document.

    FinQA writes a table row as "[corner cell] the <row label> of <column header> is <value> ; ..."
    and gives no row index. Column headers also appear in that sentence, so the header row is only
    a fallback; data rows must match "the <row label> of", and cell values break ties between rows
    with the same label. The row is stored as its markdown line, exactly as written into the document.
    """
    def best_row(e, rows, pattern):
        best, best_score = None, 0
        for row in rows:
            label = norm(row[0]) if row else ""
            if not label or (pattern.format(label) not in e):
                continue
            score = 1 + sum(1 for c in row[1:] if norm(c) and norm(c) in e)
            if score > best_score:
                best, best_score = row, score
        return best

    out, where = [], set()
    for ev in evidence:
        if ev.strip() and ev.strip() in page_text:
            out.append(ev.strip())
            where.add("text")
            continue
        e = norm(ev)
        best = best_row(e, table[1:], "the {} of") or best_row(e, table[:1], "{}")
        if best is not None:
            out.append(table_row_line(best))
            where.add("table")
        else:
            out.append(ev.strip())
            where.add("unmatched")
    return list(dict.fromkeys(out)), "+".join(sorted(where)) or "none"


def load_financial():
    # FinQA ids look like "ADI/2009/page_49.pdf-1": ticker / fiscal year / page - question number.
    # All pages of one ticker-year form one document (an annual report).
    splits = [load_dataset("dreamerdeo/finqa", split=s, revision="refs/convert/parquet")
              for s in ("train", "validation", "test")]
    reports = defaultdict(lambda: {"pages": {}, "qas": []})
    for ex in concatenate_datasets(splits):
        ticker, year, _ = ex["id"].split("/", 2)
        page = ex["id"].rsplit("-", 1)[0]
        r = reports[(ticker, year)]
        page_text = "\n\n".join([" ".join(ex["pre_text"]), table_markdown(ex["table"]),
                                 " ".join(ex["post_text"])])
        if page not in r["pages"]:
            r["pages"][page] = page_text
        answer = str(ex["answer"]).strip()
        kind = "numeric" if re.fullmatch(r"[-$\d.,% ()]+", answer) else "text"
        evidence, location = finqa_evidence(ex["gold_evidence"], page_text, ex["table"])
        r["qas"].append(qa(ex["question"], answer, evidence=evidence, answer_type=kind,
                           evidence_location=location))
    docs = []
    for (ticker, year), r in reports.items():
        answered = [q for q in r["qas"] if q["answer"]]
        if len(answered) < QA_PER_DOC:
            continue
        title = f"{ticker} {year} annual report"
        text = "\n\n".join([f"# {title}"] + list(r["pages"].values()))
        docs.append(doc("finqa", f"{ticker}/{year}", title, text, answered))
    return docs


# ------------------------------------------------------ naming questions
# The source questions were written by annotators looking at one known document, so many never say
# which ("What datasets are used?"). Every question gets its document's name, uniformly across
# corpora; the original wording is kept in the answer key as `original_question`.
NAME_PHRASE = {
    "qasper": 'the paper "{}"',
    "narrativeqa": 'the book "{}"',
    "squad": 'the Wikipedia article "{}"',
    "finqa": "the {}",
}


def with_document_name(question, d):
    return f"About {NAME_PHRASE[d['source']].format(d['title'])}: {question}"


# -------------------------------------------------------------- writing
def write_corpus(name, docs, rng):
    root = OUT / name
    for sub in ("documents", "questions", "answers", "train"):
        (root / sub).mkdir(parents=True)

    manifest, test_items, train_q, train_a = [], [], [], []
    qn = 0
    for i, d in enumerate(docs, start=1):
        doc_id = f"doc_{i:03d}"
        added_at = next(s for s in SCALES if i <= s)
        (root / "documents" / f"{doc_id}.txt").write_text(d["text"] + "\n", encoding="utf-8")
        manifest.append({"doc_id": doc_id, "title": d["title"], "source": d["source"],
                         "source_id": d["source_id"], "position": i, "added_at_scale": added_at,
                         "words": len(d["text"].split())})
        picked = rng.sample(d["qas"], QA_PER_DOC)
        for j, item in enumerate(picked):
            qn += 1
            qid = f"{name.split('_')[0]}_q{qn:04d}"
            original = item["question"]
            q = {"qid": qid, "doc_id": doc_id, "question": with_document_name(original, d)}
            a = {"qid": qid, "doc_id": doc_id, "original_question": original,
                 **{k: v for k, v in item.items() if k != "question"}}
            if j == 0:
                train_q.append(q)
                train_a.append(a)
            else:
                test_items.append((i, added_at, q, a))

    dump = lambda path, obj: path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    dump(root / "documents.json", manifest)
    dump(root / "train" / "questions.json", train_q)
    dump(root / "train" / "answers.json", train_a)
    for scale in SCALES:
        qs, ans = [], []
        for pos, added_at, q, a in test_items:
            if pos > scale:
                continue
            flags = {"added_at_scale": added_at, "in_fixed_set": added_at == FIXED_SET_SCALE}
            qs.append({**q, **flags})
            ans.append({**a, **flags})
        dump(root / "questions" / f"scale_{scale:03d}.json", qs)
        dump(root / "answers" / f"scale_{scale:03d}.json", ans)

    return {"documents": len(docs), "train_questions": len(train_q),
            "test_questions_at_scale": {s: sum(1 for p, *_ in test_items if p <= s) for s in SCALES},
            "sources": {s: sum(1 for d in docs if d["source"] == s) for s in sorted({d["source"] for d in docs})},
            "avg_words_per_doc": round(sum(len(d["text"].split()) for d in docs) / len(docs))}


def main():
    rng = random.Random(SEED)
    if OUT.exists():
        for child in OUT.iterdir():
            if child.is_dir() and child.name.startswith("corpus"):
                shutil.rmtree(child)
    OUT.mkdir(exist_ok=True)

    loaders = [("corpus1_research", load_research), ("corpus2_literature", load_literature),
               ("corpus3_wikipedia", load_wikipedia), ("corpus4_financial", load_financial)]
    pools, summary = {}, {}
    for name, loader in loaders:
        print(f"Loading {name}...")
        pool = loader()
        rng.shuffle(pool)
        if len(pool) < N_DOCS + MIXED_PER_SOURCE:
            raise SystemExit(f"{name}: only {len(pool)} usable documents")
        pools[name] = pool
        summary[name] = write_corpus(name, pool[:N_DOCS], rng)
        print(f"  {summary[name]}")

    mixed = [d for pool in pools.values() for d in pool[N_DOCS:N_DOCS + MIXED_PER_SOURCE]]
    rng.shuffle(mixed)
    summary["corpus5_mixed"] = write_corpus("corpus5_mixed", mixed, rng)
    print(f"  corpus5_mixed: {summary['corpus5_mixed']}")

    (OUT / "dataset_summary.json").write_text(json.dumps(
        {"seed": SEED, "scales": SCALES, "qa_per_doc": {"train": 1, "test": QA_PER_DOC - 1},
         "corpora": summary}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
