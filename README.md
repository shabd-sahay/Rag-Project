# RAG Answer Quality Lab

A small question-answering system that finds answers in a library of documents (RAG),
plus an evaluation that measures:

- **Hit-rate:** does the search find the right document?
- **Correctness:** is the answer right?
- **Faithfulness:** do the found chunks support the answer, or is it a hallucination?

Everything runs locally on one laptop GPU (8 GB). Nothing is trained or fine-tuned.

**Write-up of what failed and why:** [WRITEUP.md](WRITEUP.md) *(one page, coming soon)*
**Full report (13 pages):** [results/project_document.pdf](results/project_document.pdf)
**Evaluation rules, written before the results:** [EVAL_PROTOCOL.md](EVAL_PROTOCOL.md)

## The experiment

- **5 corpora with 100 documents each:** research papers (QASPER), book summaries
  (NarrativeQA), Wikipedia articles (SQuAD), company annual reports (FinQA), and a mix of all four.
- **The library grows from 20 to 100 documents**, in steps of 10. The same 40 questions per corpus
  (about the first 20 documents) are asked at every size. If a score drops, it's because of the added
  documents, not because the questions changed.
- **20 two-document questions per corpus**, each needing two different documents.
- **Before and after:** the first system was measured, its two main problems were found, and a
  fixed version was measured on the same questions.

## How it works

```
documents ─► chunks (200 words, 40 overlap) ─► vectors (nomic-embed-text)
question  ─► vector ─► cosine similarity ─► top 5 chunks ─► Qwen2.5 7B ─► answer
                                                                            │
                     keyword rules (correct?)  ◄────────────────────────────┤
                     Llama 3.1 8B judge (supported?)  ◄─────────────────────┘
```

| Part | Choice |
|---|---|
| Embedding model | `nomic-embed-text` (768 numbers per chunk) |
| Search | Exact cosine similarity in NumPy. There are at most 3,237 chunks per corpus, so a vector database such as FAISS isn't needed |
| Answer model | `qwen2.5:7b-instruct` (4-bit), temperature 0, seed 42. It must reply `NOT IN DOCUMENTS` when the chunks don't contain the answer |
| Judge model | `llama3.1:8b`, a different model from the answer model |

**The two fixes ("after"):**
1. The document's title is added to every chunk before its vector is made.
2. A two-part question is searched one part at a time (3 chunks for part 1, 2 for part 2).

## Main results (100 documents, after the fixes)

| Corpus | Hit@5 | Answer text in top 5 | Correct (of 40) | Hallucinations (of 40) | No answer (of 40) |
|---|---|---|---|---|---|
| Research papers | 100% | 32% | 10 | 3 | 14 |
| Book summaries | 100% | n/a | 29 | 1 | 1 |
| Wikipedia | 100% | 98% | 31 | 0 | 2 |
| Annual reports | 100% | 90% | 8 | 13* | 1 |
| Mixed | 100% | 77% | 30 | 5 | 3 |
| **Total** | | | **108 of 200** | | |

\* The judge is unreliable on numbers (61% right in its test), so the annual-report hallucination
count is not used for conclusions.

**Before → after the fixes, at 100 documents:**

| | Before | After |
|---|---|---|
| Both documents found (two-document questions) | 54 of 100 | **100 of 100** |
| Answer text found in the top 5 | 90 of 147 (61%) | **110 of 147 (75%)** |
| Correct, one-document questions | 97 of 200 | 108 of 200 |
| Correct, two-document questions | 12 of 100 | **28 of 100** |
| Hallucinations, one-document (without annual reports) | 8 of 160 | 9 of 160 |
| Hallucinations, two-document (without annual reports) | 4 of 80 | 6 of 80 |

**In short:**
- **Search is no longer the main problem.** After the fixes, the right document is almost always found.
- **Answers are.** Even with the right chunks, only about half of the answers are correct. Annual
  reports fail most (8 of 40), because the answers need calculations from tables.
- **The fixes didn't reduce hallucination.** They mostly turned "not in documents" replies into real answers.
- **Hand check:** *(coming soon)* 50 answers checked by hand, to measure how far the judge
  and the keyword rules can be trusted.

All result tables are CSV files in [`results/`](results/):

| File | What it has |
|---|---|
| `retrieval_scores.csv` | Hit@1, Hit@3, Hit@5 at every library size, before the fixes |
| `multi_retrieval_scores.csv` | Two-document questions: both / one / no document found |
| `search_before_after.csv` | Search quality before and after the fixes |
| `answer_scores.csv` | Correct / wrong / no answer, for every corpus and size |
| `faithfulness_scores.csv` | Faithful / hallucination / no answer, from the judge |
| `hit_rate.png` | Graph of hit-rate as the library grows |

## How to run it

**1. Set up** (details in [SETUP.md](SETUP.md)): Python 3, [Ollama](https://ollama.com), and the three models.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b
```

Ollama must be running (`ollama serve`) for steps 3 to 7.

**2. Run the scripts in this order.** Each one reads what the previous one wrote.
The dataset is already in `dataset/`, so you can start at step 2.

| Step | Command | What it does |
|---|---|---|
| 1 | `python scripts/build_dataset.py` then `python scripts/build_multi_questions.py` | Rebuild the dataset (optional; gives exactly the same files) |
| 2 | `python scripts/chunk.py` | Cut documents into chunks |
| 3 | `python scripts/embed.py` | Make the vectors |
| 4 | `python scripts/retrieve.py`, `python scripts/retrieve_multi.py`, `python scripts/retrieve_improved.py` | Search for every question, before and after the fixes |
| 5 | `python scripts/generate.py before`, `python scripts/generate.py after` | Qwen answers every question (slow; can be stopped and restarted) |
| 6 | `python scripts/score.py` | **Evaluation:** is each answer correct? |
| 7 | `python scripts/judge.py` | **Evaluation:** is each answer supported? (slow; can be restarted) |
| 8 | `python scripts/compare_search.py`, `python scripts/plot.py`, `python scripts/document.py` | Tables, graph and PDF report |

**Optional:**

| Command | What it does |
|---|---|
| `python scripts/try_prompt.py` | Tests the answer prompt on practice questions |
| `python scripts/try_judge.py` | Tests how often the judge is right, on practice questions |
| `python scripts/make_hand_check.py` | Makes the sheet for checking 50 answers by hand |

Files in `scripts/` ending in `_model.py` are helpers used by the others; you don't run them.

## Try it in the browser

```bash
python app.py
```

Then open http://127.0.0.1:7860. Pick a library (and how many documents it holds) and the search
version, then ask a question or click an example. You'll see the answer, the 5 chunks it's based on,
and, if you tick the box, the judge's decision. Ollama must be running, and step 2 (`chunk.py`) and
step 3 (`embed.py`) must have been run first.

The app uses the same chunks, vectors, models and prompts as the experiment, so it gives the
same answers.

![The web app](results/app_screenshot.png)

## Limits

- The questions name their document (`About the paper "X": ...`). This makes the search easier than with real users' questions.
- Two-document questions are two questions joined together, not true comparisons.
- Correctness uses keyword rules with exact numbers, so a correct but rounded answer counts as wrong.
- The judge is a small model: right 82% of the time on text answers, 61% on numbers.
- One run per setting (temperature 0), on 40 questions per corpus, so small differences may be chance.

## Data sources

| Corpus | Source | Licence |
|---|---|---|
| Research papers | [QASPER](https://huggingface.co/datasets/allenai/qasper) | CC BY 4.0 |
| Book summaries | [NarrativeQA](https://huggingface.co/datasets/deepmind/narrativeqa) | Apache 2.0 |
| Wikipedia | [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) | CC BY-SA 4.0 |
| Annual reports | [FinQA](https://github.com/czyssrs/FinQA) | MIT |

## AI tools used

I used Claude (Claude Code). It was used to refine and optimize the code, assist in selecting appropriate
parameters, identified and resolved errors, and improve the overall effeciency, hit rate and readability of
implementation.
