"""A web page to try the RAG system: ask a question, see the answer and the chunks it came from.

Run:    python app.py          (Ollama must be running)
Open:   http://127.0.0.1:7860

It uses the same chunks, vectors, models and prompts as the experiment.
"""
import json
import re
import sys
from pathlib import Path

import gradio as gr
import numpy as np

project_folder = Path(__file__).resolve().parent
sys.path.insert(0, str(project_folder / "scripts"))   # so the helper files can be imported

from answer_model import ask_qwen   # noqa: E402
from embedding_model import get_vectors   # noqa: E402
from judge_model import ask_judge   # noqa: E402

TOP_K = 5
PART_1_CHUNKS = 3   # for two-part questions; the other 2 places go to part 2

CORPUS_NAMES = {
    "corpus1_research": "Research papers",
    "corpus2_literature": "Book summaries",
    "corpus3_wikipedia": "Wikipedia",
    "corpus4_financial": "Annual reports",
    "corpus5_mixed": "Mixed",
}
AFTER = "After the fixes (title in the vectors, parts searched separately)"
BEFORE = "Before the fixes"

# A two-part question looks like: "... Part 1: <question> Part 2: <question>"
TWO_PARTS = re.compile(r"Part 1:\s*(.+?)\s*Part 2:\s*(.+)", re.DOTALL)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# Load everything once, when the app starts
library = {}
for corpus in CORPUS_NAMES:
    documents = load_json(project_folder / "dataset" / corpus / "documents.json")
    chunks = load_json(project_folder / "chunks" / f"{corpus}.json")
    library[corpus] = {
        "chunks": chunks,
        "positions": np.array([chunk["position"] for chunk in chunks]),
        "titles": {document["doc_id"]: document["title"] for document in documents},
        BEFORE: np.load(project_folder / "vectors" / f"{corpus}.npy"),
        AFTER: np.load(project_folder / "vectors" / f"{corpus}_with_title.npy"),
    }


def rank_chunks(corpus, library_size, search, question):
    """Return (chunk, similarity) for every chunk in the library, closest to the question first."""
    data = library[corpus]
    in_library = np.flatnonzero(data["positions"] <= library_size)
    question_vector = get_vectors(["search_query: " + question])[0]
    similarities = data[search][in_library] @ question_vector
    best_first = np.argsort(-similarities)
    return [(data["chunks"][in_library[i]], float(similarities[i])) for i in best_first]


def find_top_chunks(corpus, library_size, search, question):
    parts = TWO_PARTS.search(question)
    if search == BEFORE or parts is None:
        return rank_chunks(corpus, library_size, search, question)[:TOP_K]

    # Fix 2: search each part on its own
    top = rank_chunks(corpus, library_size, search, parts.group(1))[:PART_1_CHUNKS]
    for chunk, similarity in rank_chunks(corpus, library_size, search, parts.group(2)):
        if len(top) == TOP_K:
            break
        if chunk not in [chosen for chosen, _ in top]:
            top.append((chunk, similarity))
    return top


def show_chunks(top, titles):
    lines = []
    for number, (chunk, similarity) in enumerate(top, start=1):
        lines.append(f"**Chunk {number}** · {titles[chunk['doc_id']]} · similarity {similarity:.3f}\n\n"
                     f"> {chunk['text']}\n")
    return "\n".join(lines)


def answer_question(corpus, library_size, search, question, use_judge):
    question = question.strip()
    if not question:
        return "Please type a question.", ""

    top = find_top_chunks(corpus, int(library_size), search, question)
    titles = library[corpus]["titles"]
    top_chunks = [chunk for chunk, _ in top]
    answer = ask_qwen(question, top_chunks, titles)

    result = f"### Answer\n{answer}"
    if use_judge:
        supported, reason = ask_judge(question, answer, top_chunks, titles)
        verdict = {True: "✅ Supported by the chunks", False: "❌ Not supported by the chunks",
                   None: "❔ The judge gave no clear decision"}[supported]
        result += f"\n\n### Judge (Llama 3.1 8B)\n**{verdict}**\n\n{reason}"
    return result, show_chunks(top, titles)


# Questions whose answer is not in the library. Qwen may know some of these answers itself,
# but it must reply NOT IN DOCUMENTS because the sources don't contain them.
NOT_IN_DOCUMENTS_EXAMPLES = {
    "corpus1_research": 'About the paper "Attention Is All You Need": How many attention heads does the base Transformer use?',
    "corpus2_literature": 'About the book "Harry Potter and the Philosopher\'s Stone": What is the name of Harry\'s owl?',
    "corpus3_wikipedia": 'About the Wikipedia article "Python (programming language)": Who created Python?',
    "corpus4_financial": "About the Tesla 2023 annual report: How many cars did Tesla deliver in 2023?",
    "corpus5_mixed": 'About the book "The Adventure of the Devil\'s Foot": What is the ISBN of the first edition?',
}


def example_questions():
    """For every library: two one-document questions, one two-document question, and one
    question that should get NOT IN DOCUMENTS. The one-document questions are practice
    questions, which are never in the results."""
    examples = []
    for corpus, name in CORPUS_NAMES.items():
        practice = load_json(project_folder / "dataset" / corpus / "train" / "questions.json")
        two_document = load_json(project_folder / "dataset" / corpus / "multi_document" / "questions.json")
        for item in practice[:2]:
            examples.append(["One document", name, item["question"]])
        examples.append(["Two documents", name, two_document[0]["question"]])
        examples.append(["Not in the documents", name, NOT_IN_DOCUMENTS_EXAMPLES[corpus]])
    return examples


EXAMPLES = example_questions()
CORPUS_BY_NAME = {name: corpus for corpus, name in CORPUS_NAMES.items()}


def use_example(event: gr.SelectData):
    """When an example row is clicked, put its library and question in the form."""
    question_type, name, question = EXAMPLES[event.index[0]]
    return CORPUS_BY_NAME[name], question


with gr.Blocks(title="RAG Answer Quality Lab") as app:
    gr.Markdown("# RAG Answer Quality Lab\n"
                "Ask a question about one of the document libraries. The system finds the 5 closest chunks, "
                "and Qwen2.5 7B answers using only those chunks. It replies `NOT IN DOCUMENTS` "
                "when the chunks don't contain the answer.")
    with gr.Row():
        corpus_choice = gr.Dropdown([(name, corpus) for corpus, name in CORPUS_NAMES.items()],
                                    value="corpus3_wikipedia", label="Library")
        size_choice = gr.Slider(20, 100, value=100, step=10, label="Number of documents in the library")
    search_choice = gr.Radio([AFTER, BEFORE], value=AFTER, label="Search")
    question_box = gr.Textbox(label="Question", lines=2,
                              placeholder='About the Wikipedia article "...": ...')
    judge_choice = gr.Checkbox(label="Also ask the judge if the chunks support the answer (slower)")
    ask_button = gr.Button("Ask", variant="primary")

    answer_output = gr.Markdown()
    with gr.Accordion("The 5 chunks the answer is based on", open=False):
        chunks_output = gr.Markdown()

    gr.Markdown("### Example questions\nClick a row to use it. **One document:** the answer is in one document. "
                "**Two documents:** a two-part question, each part about a different document. "
                "**Not in the documents:** the answer isn't in the library, so the right reply is `NOT IN DOCUMENTS`.")
    example_table = gr.Dataframe(EXAMPLES, headers=["Type", "Library", "Question"], interactive=False,
                                 wrap=True, column_widths=["16%", "14%", "70%"], max_height=900, show_label=False)

    inputs = [corpus_choice, size_choice, search_choice, question_box, judge_choice]
    ask_button.click(answer_question, inputs, [answer_output, chunks_output])
    question_box.submit(answer_question, inputs, [answer_output, chunks_output])
    example_table.select(use_example, None, [corpus_choice, question_box])

app.launch(server_name="127.0.0.1", server_port=7860)
