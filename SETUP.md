# Environment setup

## What is installed

| Thing | Where | Version |
|---|---|---|
| Python virtual environment | `.venv/` | Python 3.14.4 |
| Python packages | `.venv/` (listed in `requirements.txt`) | datasets 5.2.0, numpy 2.5.5, requests 2.34.2, matplotlib 3.11.2 |
| Ollama (local model server, no root needed) | `~/.local/ollama/bin/ollama` | 0.40.22 |
| Answering model | Ollama: `qwen2.5:7b-instruct` | 4-bit, 4.7 GB |
| Embedding model | Ollama: `nomic-embed-text` | 274 MB, 768-dim vectors |
| Judge model | Ollama: `llama3.1:8b` | 4.9 GB |

GPU: NVIDIA RTX 5060 Laptop, 8 GB VRAM, driver 595.99 (CUDA 13.2). Ollama uses it automatically.

## Download the models (once)

```bash
~/.local/ollama/bin/ollama pull nomic-embed-text
~/.local/ollama/bin/ollama pull qwen2.5:7b-instruct
~/.local/ollama/bin/ollama pull llama3.1:8b
```

## Every time you start working

```bash
cd ~/Desktop/rag
source .venv/bin/activate
~/.local/ollama/bin/ollama serve > ~/.local/ollama/serve.log 2>&1 &
```

Check the server is up (prints a version number):

```bash
curl -s localhost:11434/api/version
```

To stop it: `pkill -f "ollama serve"`

## Talking to the models from Python

Ollama listens on `http://localhost:11434`.

```python
import requests

# Embeddings: one vector per input text
r = requests.post("http://localhost:11434/api/embed",
                  json={"model": "nomic-embed-text", "input": ["first text", "second text"]})
vectors = r.json()["embeddings"]

# Chat / answer generation
r = requests.post("http://localhost:11434/api/chat", json={
    "model": "qwen2.5:7b-instruct",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": False,
    "options": {"temperature": 0, "num_ctx": 8192},
})
answer = r.json()["message"]["content"]
```

Notes:
- `nomic-embed-text` was trained with task prefixes: put `search_document: ` before passages and `search_query: ` before questions.
- Ollama's default context is 4096 tokens on this GPU; pass `num_ctx` if your prompts are longer.
- `temperature: 0` plus a fixed `seed` in `options` makes answers repeatable.

## The dataset

Built by `scripts/build_dataset.py` (deterministic, seed 42). Rebuild with:

```bash
python scripts/build_dataset.py
```

| Folder | Source | Documents |
|---|---|---|
| `dataset/corpus1_research` | QASPER (NLP papers) | 100 papers, ~4,000 words each |
| `dataset/corpus2_literature` | NarrativeQA (book plot summaries) | 100 summaries, ~470 words each |
| `dataset/corpus3_wikipedia` | SQuAD (Wikipedia articles) | 100 articles, ~5,100 words each |
| `dataset/corpus4_financial` | FinQA (company annual reports) | 100 reports, ~2,600 words each |
| `dataset/corpus5_mixed` | 25 unused documents from each source above | 100 documents |

Inside each corpus:

```
documents/doc_001.txt ... doc_100.txt   the documents (index holds doc_001..doc_N at scale N)
documents.json                          title, source, position, scale each document is added at
questions/scale_020.json ... _100.json  test questions for that scale (2 per document in the index)
answers/scale_020.json ... _100.json    answer key: answer, aliases, evidence text, original wording
train/questions.json, answers.json      1 extra question per document, for tuning (not for reporting)
```

Useful fields:
- `in_fixed_set: true`: questions about documents 1-20; they appear at every scale, so they compare scales on identical questions.
- Every question starts with its document's name, e.g. `About the paper "X": What datasets are used?`. The source questions were written by people looking at one document, so many never say which one. The original wording is in `answers/...json` as `original_question`, if you want to test vague questions too.
- `evidence`: text containing the answer, copied exactly as it appears in the document, so "does a retrieved chunk contain this text?" works as a passage-level hit check. For financial tables it is the table row, e.g. `| other main line | 6943 | 6766 |`. Empty for literature, which has none.
- `evidence_location`: where the answer is. `text`, `table` (financial), `document` (literature: only the document is known, so use document-level hit), `figure_or_table` (research: the answer is inside a table/figure image that is not in the text), `none` (no evidence given). Two places are joined with `+`, e.g. `table+text`.
- `figure_table_evidence` (research only): captions of the table/figure images the answer comes from.
- `answer_type`: e.g. `extractive`, `abstractive`, `yes_no`, `numeric`.

`dataset/dataset_summary.json` has the counts per corpus.

## Things to know about the data (for your write-up)

- **Literature is plot summaries, not full books.** NarrativeQA's full books are too long for this project, so each document is the book's summary (~470 words). Literature questions also have no evidence passages, so only document-level hit-rate works there.
- **Document length varies about 10x across corpora** (literature ~470 words, Wikipedia ~5,100). If one corpus fails at a smaller scale than another, length may be part of the reason, not only the topic.
- **Some research answers are only in images.** 10 of 200 research test questions (1 in the fixed set) and 1 in the mixed corpus are tagged `figure_or_table`: the answer is in a table or figure picture, which a text-only system cannot read. Leave them out or report them separately as "out of scope".
- **Financial evidence was rewritten to match the document.** FinQA gives table evidence as a sentence ("the other main line of 2014 is 6943 ;"); the build replaces it with the matching table row as it appears in the document. In 1 case out of 459 the row label could not be matched and the table's header row is stored instead.
- **2 evidence pieces still do not appear in the document text:** one maths equation in a research paper (corpus 1) and one financial sentence tagged `table+unmatched` (corpus 4). Out of about 1,500 evidence pieces.
- **Questions start with the document's name** (see above). This makes questions clear but also makes retrieval easier than real users' vague questions. The original wording is in `original_question` if you want to test both.
- **Generic research questions repeat across papers** (e.g. "What was the baseline?"). They are about different papers, so this is not train/test leakage.
