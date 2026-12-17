"""Step 5: draw the hit-rate graph.

Run:    python scripts/plot.py
Reads:  results/retrieval_scores.csv
Writes: results/hit_rate.png

One column per corpus. Top row is Hit@5 (the main number), bottom row is Hit@1.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

CORPUS_TITLES = {
    "corpus1_research": "Research",
    "corpus2_literature": "Literature",
    "corpus3_wikipedia": "Wikipedia",
    "corpus4_financial": "Financial",
    "corpus5_mixed": "Mixed",
}
METRICS = {"hit@5": "Hit@5 (%)", "hit@1": "Hit@1 (%)"}
LINES = {
    "with_name": {"label": "Question names the document", "color": "#257de0", "marker": "o"},
    "without_name": {"label": "Original question, no name", "color": "#f47230", "marker": "s"},
}

results_folder = Path(__file__).resolve().parent.parent / "results"

with open(results_folder / "retrieval_scores.csv", newline="") as file:
    rows = list(csv.DictReader(file))


def get_line(corpus, version, metric):
    """Return the points of one line: library sizes, and the score in percent at each size."""
    sizes = []
    scores = []
    for row in rows:
        if row["corpus"] == corpus and row["question_version"] == version:
            sizes.append(int(row["scale"]))
            scores.append(float(row[metric]) * 100)
    return sizes, scores


# sharex/sharey: the same axes everywhere, so the small graphs can be compared
figure, axes = plt.subplots(len(METRICS), len(CORPUS_TITLES), figsize=(13, 6), sharex=True, sharey=True)

for row_number, (metric, metric_label) in enumerate(METRICS.items()):
    for column_number, (corpus, title) in enumerate(CORPUS_TITLES.items()):
        graph = axes[row_number, column_number]

        for version, style in LINES.items():
            sizes, scores = get_line(corpus, version, metric)
            graph.plot(sizes, scores, linewidth=2, markersize=5, clip_on=False, **style)
            # Write the score at 100 documents next to the end of the line
            graph.annotate(f"{scores[-1]:.4g}", (sizes[-1], scores[-1]), xytext=(7, 0),
                           textcoords="offset points", va="center", fontsize=9, color="#666666")

        if row_number == 0:
            graph.set_title(title, fontsize=12, pad=12)
        if column_number == 0:
            graph.set_ylabel(metric_label)
        graph.set_ylim(0, 100)
        graph.set_xlim(20, 100)
        graph.set_xticks([20, 40, 60, 80, 100])
        graph.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        graph.spines[["top", "right", "left"]].set_visible(False)
        graph.spines["bottom"].set_color("#c2c2c2")
        graph.tick_params(length=0, colors="#666666")

figure.suptitle("How often search finds the right document as the library grows", fontsize=14)
figure.supxlabel("Documents in the library (same 40 questions per corpus at every size)", fontsize=11)
handles, labels = axes[0, 0].get_legend_handles_labels()
figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False)

figure.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.5, h_pad=2)
figure.savefig(results_folder / "hit_rate.png", dpi=160)
print("Saved results/hit_rate.png")
