"""Make a PDF that explains the whole project.

Run:    python scripts/document.py
Reads:  results/retrieval_scores.csv (through plot.py), results/multi_retrieval_scores.csv
Writes: results/project_document.pdf

To change the text, edit EXPLANATION below. Leave an empty line between paragraphs.
"""
import csv
import textwrap

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Importing plot.py runs it, so the graph in the PDF always shows the latest scores.
from plot import CORPUS_TITLES, get_line, results_folder
from plot import figure as hit_rate_graph

TITLE = "RAG Answer Quality Lab"

# A text that starts with TODO is not written yet.
EXPLANATION = {
    "1. What this project is about": """
RAG means retrieval augmented generation. As the name suggests, the model does not answer only
from what it learned before. First it retrieves text from the given documents, by comparing the
question with them using cosine similarity, and then it generates the answer from that text.
Better vectors usually give better answers, but a similar text is not always the right answer.
RAG can reduce hallucination, but it does not remove it.

My project runs a RAG system on a growing number of documents, under different conditions, to see
where it actually starts to fail.
""",
    "2. The data": """
I use five groups of documents (corpora): research papers, literature, Wikipedia, finance, and a
mixed one. Each has exactly 100 documents, and I test with 20, 30, and so on up to 100 of them.

Some questions are only for practice. I do not train any model. The practice questions are for
choosing settings, such as the prompt. The test questions show how the system really behaves, so
they are never used for choosing anything.
""",
    "3. How the system works": """
We cut the documents into chunks of 200 words, so that it is easier to compare them with the
question and find the matching part. Each chunk repeats the last 40 words of the one before it.
This is for context: if a sentence falls on the cut, one of the two chunks will usually still
have all of it.

A vector is a list of numbers that shows the meaning of a text. Texts with a similar meaning get
similar vectors, and cosine similarity measures how close two vectors are.

When a question comes in, the system makes one vector of the whole question, compares it with
the vectors of all the chunks, and gives the best 5 chunks. A language model (Qwen2.5 7B) then
reads these 5 chunks and writes the answer. If the answer is not in them, it must reply
"NOT IN DOCUMENTS".
""",
    "4. How I measure it": """
Every question has one right document. Hit@1 means the best chunk comes from the right document.
Hit@5 means at least one of the best 5 chunks does. Hit@5 is my main number, because the language
model reads 5 chunks. High similarity alone is not a hit, because a wrong document can also
be very similar to the question.

I use the same 40 questions at every library size, like giving the same exam each time. If the
score falls, it is because of the added documents and not because the questions changed.

I also join these questions in pairs, to make 20 questions per corpus that need two documents.
They count as a hit only if both documents are found. They are always reported separately.
""",
    "5. Results so far": """
When the question names the document, search almost never fails: Hit@5 stays between 97.5% and
100% in every corpus. The name gives the document away.

Without the name, every corpus gets worse as documents are added. Wikipedia, for example, goes
from 97.5% with 20 documents to 85% with 100. There is no sudden breaking point, only a slow
decline. Hit@1 usually falls more than Hit@5: similar new documents push the right one out of
first place, but it often stays in the top 5.
""",
    "6. What failed and why": """
Research failed the most without names: Hit@5 is only 45% with 100 documents. The reason I see in
the failed questions is that they are vague. "What datasets are used?" is similar to almost every
research paper, so the search cannot know which paper is meant.

Financial failed because different documents are too similar, which confuses the search and makes
it hit the wrong document. 55 of the 100 reports share a company with another report. Even with
the name in the question, 11 of the 40 questions had a wrong report in first place, and in 7 of
those it was the same company in a different year.
""",
    "7. The main problems I found": """
Problem 1: right document, wrong part. The search finds the right document, but often not the
chunk that has the answer. With 100 documents, the answer text was missing from the 5 chunks in 25
of 37 research questions. So a good hit-rate can hide a bad search.

Problem 2: two documents at once. When a question needs two documents, the search often finds
only one. In the financial corpus, both were found for 70% of the questions with 20 documents, but
only 20% with 100. The whole question becomes one vector, so two topics get mixed, and often one
document takes most of the 5 places.

What can fix it: I compared several changes on the practice questions only. Adding the document's
title to every chunk before making its vector raised the questions with the answer text found from
210 to 266 out of 365. Searching for each part of a two-part question separately, together with
the titles, found both documents in 497 of 500 practice pairs, compared with 296 before.

On the test questions, with 100 documents, the two fixes raised the questions with the answer text
found from 61% to 75%, and the two-document questions with both documents found from 54% to 100%.
The graphs and tables in this document still show the search before the fixes.

Is this overfitting? No model was trained, so there is no overfitting in the usual sense. The risk
is choosing a setup that only suits the test questions. I chose it on the practice questions, and
the gain in answer text found was similar on both sets: 58% to 73% on practice, 61% to 75% on test.
""",
    "8. Limits of this work": """
There are only 40 questions per corpus, so one question changes the score by 2.5%. Small drops
may be luck. Questions that name the document make the search easier than it is for real users.

A hit only says that the right document was found. The chunk may still not contain the answer.
Qwen has answered all the questions, but the answers are not scored yet. The check for missing
answer text compares overlapping words, so its numbers are approximate.

Searching each part separately was tried once on the test questions before I chose it, so that
result is not fully independent. The practice and test questions also come from the same documents,
so the fixes are tested on new questions but not on new documents. The two-part questions say
"Part 1" and "Part 2", which makes them easier to split than real questions.

Qwen may already know some answers from its own training, for example about Wikipedia articles and
famous books. A correct answer does not always mean that the search helped.
""",
    "9. AI tools I used": """
I used Claude (Claude Code). It wrote the Python scripts and drafted most of the evaluation
protocol. I designed the experiment: the five kinds of documents, growing the library from 20 to
100, and which things to measure. For this document, I wrote the first version of most
explanations and Claude corrected and edited them. Claude drafted sections 5, 7 and 8.
""",
}

A4_PAGE = (8.27, 11.69)   # inches
WIDE_PAGE = (13, 6)       # same size as the graph from plot.py
LETTERS_PER_LINE = 82
LINE_HEIGHT = 0.019       # as a part of the page height
PAGE_TOP = 0.93
PAGE_BOTTOM = 0.07

DARK = "#191919"
GREY = "#666666"
BLUE = "#257de0"


def draw_box(graph, x, y, title, text, done=True):
    """Draw one step of the architecture. Steps that are not built yet get a dashed grey border."""
    graph.add_patch(plt.Rectangle(
        (x, y), 2.2, 1.5, facecolor="#eef5fd" if done else "white",
        edgecolor=BLUE if done else GREY, linestyle="-" if done else "--", linewidth=1.5))
    graph.text(x + 1.1, y + 1.15, title, ha="center", va="center", fontsize=11, weight="bold", color=DARK)
    graph.text(x + 1.1, y + 0.55, text, ha="center", va="center", fontsize=9.5, color=DARK)


def draw_arrow(graph, start, end):
    graph.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": GREY, "linewidth": 1.5})


def draw_architecture():
    page, graph = plt.subplots(figsize=WIDE_PAGE)
    graph.set_xlim(-0.1, 14.3)
    graph.set_ylim(0, 6)
    graph.axis("off")
    graph.set_title("Architecture", fontsize=14)

    # Top row: the search half
    draw_box(graph, 0, 3.8, "1. build_dataset.py", "5 corpora,\n100 documents each")
    draw_box(graph, 3, 3.8, "2. chunk.py", "pieces of 200 words,\n40 words overlap")
    draw_box(graph, 6, 3.8, "3. embed.py", "one vector\nper piece")
    draw_box(graph, 9, 3.8, "4. retrieve.py", "top 5 pieces\nand hit-rate")
    draw_box(graph, 12, 3.8, "5. plot.py", "graph of\nthe hit-rate")
    for x in (2.2, 5.2, 8.2, 11.2):
        draw_arrow(graph, (x, 4.55), (x + 0.8, 4.55))

    # Bottom row: the questions, and the answer half
    draw_box(graph, 6, 1.2, "Questions", "40 per corpus,\nturned into vectors")
    draw_box(graph, 9, 1.2, "6. generate.py", "Qwen answers from\nthe top 5 pieces")
    draw_box(graph, 12, 1.2, "7. Scoring", "keywords, faithfulness,\nhallucination", done=False)
    draw_arrow(graph, (8.2, 2.7), (9, 3.8))
    draw_arrow(graph, (10.1, 3.8), (10.1, 2.7))
    draw_arrow(graph, (11.2, 1.95), (12, 1.95))

    graph.text(0, 0.4, "Solid blue: built.   Dashed grey: planned.", fontsize=10, color=GREY)
    page.tight_layout()
    return page


def draw_table(title, headings, table_rows):
    page, graph = plt.subplots(figsize=WIDE_PAGE)
    graph.axis("off")
    graph.set_title(title, fontsize=14)
    table = graph.table(cellText=table_rows, colLabels=headings, cellLoc="center", loc="center", edges="horizontal")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)
    return page


def draw_results_table():
    """Scores with 20 documents and with 100 documents, side by side."""
    table_rows = []
    for corpus, title in CORPUS_TITLES.items():
        table_row = [title]
        for version in ("with_name", "without_name"):
            for metric in ("hit@5", "hit@1"):
                _, scores = get_line(corpus, version, metric)
                table_row.append(f"{scores[0]:.4g} → {scores[-1]:.4g}")
        table_rows.append(table_row)

    return draw_table(
        "Hit-rate (%) with 20 documents → with 100 documents",
        ["Corpus", "Hit@5, with name", "Hit@1, with name", "Hit@5, no name", "Hit@1, no name"],
        table_rows)


def draw_multi_table():
    """How many of the two documents were found, for the questions that need two."""
    with open(results_folder / "multi_retrieval_scores.csv", newline="") as file:
        scores = {(row["corpus"], row["question_version"], row["scale"]): row for row in csv.DictReader(file)}

    table_rows = []
    for corpus, title in CORPUS_TITLES.items():
        small = scores[corpus, "with_name", "20"]
        large = scores[corpus, "with_name", "100"]
        table_row = [title]
        for column in ("both_found", "only_one_found", "none_found"):
            table_row.append(f"{float(small[column]) * 100:.4g} → {float(large[column]) * 100:.4g}")
        table_rows.append(table_row)

    return draw_table(
        "Questions that need two documents (%), with 20 documents → with 100 documents",
        ["Corpus", "Both found", "Only one found", "None found"], table_rows)


def new_text_page():
    return plt.figure(figsize=A4_PAGE)


pictures = {
    "3. How the system works": [draw_architecture()],
    "5. Results so far": [hit_rate_graph, draw_results_table()],
    "7. The main problems I found": [draw_multi_table()],
}

output_file = results_folder / "project_document.pdf"

with PdfPages(output_file) as pdf:
    page = new_text_page()
    page.text(0.12, PAGE_TOP, TITLE, fontsize=20, weight="bold", color=DARK)
    y = PAGE_TOP - 0.06   # how far down the page we are: 1 is the top, 0 is the bottom

    for heading, text in EXPLANATION.items():
        if y < PAGE_BOTTOM + 5 * LINE_HEIGHT:   # don't leave a heading alone at the bottom
            pdf.savefig(page)
            page = new_text_page()
            y = PAGE_TOP

        page.text(0.12, y, heading, fontsize=14, weight="bold", color=DARK)
        y -= 0.03

        if text.strip().startswith("TODO"):
            print(f"Not written yet: {heading}")
            text = "[Not written yet]"

        for paragraph in text.strip().split("\n\n"):
            for line in textwrap.wrap(" ".join(paragraph.split()), LETTERS_PER_LINE):
                if y < PAGE_BOTTOM:
                    pdf.savefig(page)
                    page = new_text_page()
                    y = PAGE_TOP
                page.text(0.12, y, line, fontsize=10.5, color=DARK, parse_math=False)
                y -= LINE_HEIGHT
            y -= 0.01
        y -= 0.02

        # Pictures get their own wide page, right after the section they belong to
        if heading in pictures:
            pdf.savefig(page)
            for picture in pictures[heading]:
                pdf.savefig(picture)
            page = new_text_page()
            y = PAGE_TOP

    pdf.savefig(page)

print("Saved results/project_document.pdf")
