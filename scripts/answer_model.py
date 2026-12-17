"""Shared helper: asks Qwen to answer a question from the chunks that search found.

You don't run this file. Ollama must be running for it to work.
"""
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
ANSWER_MODEL = "qwen2.5:7b-instruct"
NO_ANSWER = "NOT IN DOCUMENTS"

INSTRUCTIONS = f"""You answer questions using only the sources you are given.

Rules:
1. Use only facts from the sources. Do not use anything you know from elsewhere.
2. Check the name of each source. If the question names a document, use only sources from that document.
3. Give only the answer, as short as possible. No explanation and no full sentence unless it is needed.
4. If the answer needs a calculation, use only numbers from the sources and give only the final result.
5. If the sources do not contain the answer, reply with exactly: {NO_ANSWER}"""


def ask_qwen(question, chunks, document_titles):
    """Return Qwen's answer. document_titles gives the title for each doc_id."""
    sources = []
    for number, chunk in enumerate(chunks, start=1):
        title = document_titles[chunk["doc_id"]]
        sources.append(f"[Source {number}, from \"{title}\"]\n{chunk['text']}")

    message = "\n\n".join(sources) + f"\n\nQuestion: {question}\nAnswer:"

    response = requests.post(OLLAMA_URL, json={
        "model": ANSWER_MODEL,
        "messages": [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": message},
        ],
        "stream": False,
        # temperature 0 and a fixed seed: the same question should get the same answer every time
        "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 300},
    })
    response.raise_for_status()
    return response.json()["message"]["content"].strip()
