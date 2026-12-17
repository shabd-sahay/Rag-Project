"""Shared helper: asks a judge model (Llama) if an answer is supported by its chunks.

You don't run this file. Ollama must be running for it to work.
The judge is not Qwen, because a model tends to be too kind to its own answers.
"""
import json

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
JUDGE_MODEL = "llama3.1:8b"

ROLE = """You are a strict fact checker. You are given sources, a question, and a student's answer.
You do not answer the question yourself. You only decide whether the sources support the student's answer."""

# The task comes after the sources. When it came first, the judge forgot it
# and answered the question itself.
TASK = """The sources end here.

Question: {question}
Student's answer: "{answer}"

Does the text of the sources support the student's answer to this question?
- Different wording and rounding are fine.
- If the answer is a number that had to be calculated, check that the needed numbers are in the sources and that the result is right.
- If the student's answer is missing from the sources, contradicts them, or does not fit the question, it is not supported.
- Ignore a part that was answered with "NOT IN DOCUMENTS"."""

# The judge must reply in exactly this form
REPLY_FORMAT = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "supported": {"type": "boolean"}},
    "required": ["reason", "supported"],
}


def ask_judge(question, answer, chunks, document_titles):
    """Return (True or False, the judge's reason). None means: no clear decision."""
    sources = []
    for number, chunk in enumerate(chunks, start=1):
        title = document_titles[chunk["doc_id"]]
        sources.append(f"[Source {number}, from \"{title}\"]\n{chunk['text']}")

    message = "\n\n".join(sources) + "\n\n" + TASK.format(question=question, answer=answer)

    response = requests.post(OLLAMA_URL, json={
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": ROLE},
            {"role": "user", "content": message},
        ],
        "stream": False,
        "format": REPLY_FORMAT,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 500},
    })
    response.raise_for_status()
    reply_text = response.json()["message"]["content"]

    try:
        reply = json.loads(reply_text)
    except json.JSONDecodeError:   # sometimes the judge repeats itself until it is cut off
        return None, reply_text
    return reply["supported"], reply["reason"]
