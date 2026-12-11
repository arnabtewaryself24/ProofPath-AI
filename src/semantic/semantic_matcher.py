"""
ProofPath AI - Semantic Matching Engine

Uses a pretrained Sentence Transformer to encode text
and calculate cosine similarity.
"""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_embedding_model():
    """Load the embedding model once and reuse it."""

    print(f"Loading embedding model: {MODEL_NAME}")

    return SentenceTransformer(MODEL_NAME)


def encode_texts(texts):
    """Convert a list of text strings into embeddings."""

    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return embeddings


def cosine_similarity_matrix(query_embeddings, document_embeddings):
    """
    Calculate pairwise cosine similarity.

    Embeddings are normalized, so their dot product
    is equivalent to cosine similarity.
    """

    if len(query_embeddings) == 0 or len(document_embeddings) == 0:
        return np.empty(
            (len(query_embeddings), len(document_embeddings))
        )

    return np.asarray(query_embeddings) @ np.asarray(
        document_embeddings
    ).T


def match_texts(query_texts, document_texts):
    """Return similarity scores between queries and documents."""

    if not query_texts or not document_texts:
        return np.empty(
            (len(query_texts), len(document_texts))
        )

    query_embeddings = encode_texts(query_texts)
    document_embeddings = encode_texts(document_texts)

    return cosine_similarity_matrix(
        query_embeddings,
        document_embeddings,
    )