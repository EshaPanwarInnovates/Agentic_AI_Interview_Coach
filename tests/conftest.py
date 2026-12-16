"""Shared test setup.

The tests never call Gemini and never download the MiniLM model,
so they run fast, for free, and without an API key.
"""
import hashlib
import os
import sys

import numpy as np
import pytest

# Make "import backend..." work when pytest is run from the project folder.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# A dummy key so nothing complains that it is missing. It is never used:
# no test calls the LLM.
os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")


def _fake_embed(texts):
    """Stand-in for the MiniLM embeddings: each word becomes a fixed random
    vector, and a text is the normalised sum of its words. Texts that share
    words get similar vectors, which is all the search tests need."""
    vectors = []
    for text in texts:
        v = np.zeros(64, dtype="float32")
        for word in text.lower().split():
            seed = int(hashlib.md5(word.encode()).hexdigest()[:8], 16)
            v += np.random.default_rng(seed).standard_normal(64).astype("float32")
        norm = np.linalg.norm(v)
        vectors.append(v / norm if norm else v)
    return np.asarray(vectors, dtype="float32")


@pytest.fixture(autouse=True)
def no_real_embeddings(monkeypatch):
    from backend import rag
    monkeypatch.setattr(rag, "embed", _fake_embed)
