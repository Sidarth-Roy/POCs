"""
Shared Ollama utilities for all POCs.
Import this from any POC to get LLM generation + embeddings via Ollama.

Usage:
    from ollama_utils import ollama_generate, ollama_embed, ollama_embed_batch

Models:
    Generation: llama3.2 (2 GB, fast, good quality)
    Embeddings: nomic-embed-text (274 MB, 768 dimensions)
"""

import ollama
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# LLM Generation
# ──────────────────────────────────────────────────────────────────────────────

def ollama_generate(
    prompt: str,
    system: str = "",
    model: str = "llama3.2",
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> str:
    """Generate text with Ollama. Returns the response string."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = ollama.chat(
        model=model,
        messages=messages,
        options={"temperature": temperature, "num_predict": max_tokens},
    )
    return response["message"]["content"]


# ──────────────────────────────────────────────────────────────────────────────
# Embeddings
# ──────────────────────────────────────────────────────────────────────────────

def ollama_embed(text: str, model: str = "nomic-embed-text") -> np.ndarray:
    """Embed a single text. Returns a numpy array."""
    response = ollama.embed(model=model, input=text)
    return np.array(response["embeddings"][0], dtype="float32")


def ollama_embed_batch(texts: list[str], model: str = "nomic-embed-text") -> np.ndarray:
    """Embed a batch of texts. Returns (N, D) numpy array."""
    response = ollama.embed(model=model, input=texts)
    return np.array(response["embeddings"], dtype="float32")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
