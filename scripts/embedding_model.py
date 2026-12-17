"""Shared helper: turns text into vectors. Used by embed.py and retrieve.py.

You don't run this file. Ollama must be running for it to work.
"""
import numpy as np
import requests

OLLAMA_URL = "http://localhost:11434/api/embed"
EMBEDDING_MODEL = "nomic-embed-text"


def get_vectors(texts):
    """Return one vector (768 numbers) for each text."""
    response = requests.post(OLLAMA_URL, json={
        "model": EMBEDDING_MODEL,
        "input": texts,
        "truncate": False,   # give an error if a text is too long, don't cut it silently
    })
    response.raise_for_status()
    vectors = np.array(response.json()["embeddings"], dtype=np.float32)

    # Make every vector length 1. Then multiplying two vectors gives their cosine similarity.
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / lengths
