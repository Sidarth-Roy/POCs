"""
POC 1 -- The Atom: Text -> Vector -> Cosine Similarity
=======================================================
Goal: Understand WHY semantic search works and WHERE it beats keyword search.

Mental model before we touch any code:
  - Every sentence can be represented as a point in high-dimensional space.
  - Sentences with similar meaning end up as nearby points.
  - "Nearby" = small angle between vectors = high cosine similarity.
  - This is the entire foundation of RAG retrieval.

Powered by: Ollama (nomic-embed-text for embeddings, 768-dim, runs locally)

Run:
    ollama pull nomic-embed-text
    python poc1_embeddings.py
"""

import sys
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

import numpy as np
from ollama_utils import ollama_embed, ollama_embed_batch, cosine_similarity


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 -- What does an embedding actually look like?
# ──────────────────────────────────────────────────────────────────────────────
# ollama_embed() converts a string into a fixed-length float array.
# This array is the "meaning fingerprint" of that sentence.
#
# Model: nomic-embed-text (768-dimensional vectors, runs locally via Ollama)
#
# In production you'd swap to OpenAI or Azure OpenAI:
#   from openai import OpenAI
#   client = OpenAI()
#   vector = client.embeddings.create(input=text, model="text-embedding-3-small").data[0].embedding

sample = "How do I cancel my flight?"
vector = ollama_embed(sample)

print(f"Sentence     : '{sample}'")
print(f"Vector shape : {vector.shape}")           # (768,) -- 768 numbers
print(f"First 5 vals : {vector[:5].round(4)}")    # meaningless alone, powerful as a group
print(f"Model        : nomic-embed-text (Ollama, 768 dimensions)")
print()

# Key insight for the interview:
# "The numbers themselves mean nothing. What matters is the DISTANCE between vectors.
#  Two sentences with similar meaning will have a small angle between their vectors."


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 -- Cosine similarity (understand the math)
# ──────────────────────────────────────────────────────────────────────────────
# Cosine similarity = dot product of unit vectors
#                   = (A . B) / (|A| * |B|)
# Range: -1 (opposite meaning) to +1 (identical meaning/direction)
#
# WHY cosine and not Euclidean distance?
#   Cosine ignores magnitude (sentence length), only cares about direction.
#   "Cancel flight" and "I would really like to cancel my flight please" have
#   the same meaning -- cosine scores them ~1.0, Euclidean would penalise length.
#
# The cosine_similarity() function is in ollama_utils.py:
#   def cosine_similarity(a, b):
#       return dot(a, b) / (norm(a) * norm(b))


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 -- The core proof: semantic similarity despite different words
# ──────────────────────────────────────────────────────────────────────────────
# Keyword/TF-IDF would score ALL THREE PAIRS as 0 (zero shared words).
# Embeddings score by MEANING -- this is the entire reason they exist.

pairs = [
    (
        "How do I cancel my flight?",
        "What is the refund policy for cancellations?",
        "EXPECT HIGH -- same topic, zero shared meaningful words"
    ),
    (
        "How do I cancel my flight?",
        "The sky is blue and the sun is bright.",
        "EXPECT LOW  -- completely unrelated"
    ),
    (
        "How do I cancel my flight?",
        "I want to abort my booking and get money back.",
        "EXPECT HIGH -- same intent, totally different vocabulary"
    ),
]

print("=" * 65)
print("STEP 3: SEMANTIC SIMILARITY -- where keyword search scores 0")
print("=" * 65)

for a, b, expectation in pairs:
    score = cosine_similarity(ollama_embed(a), ollama_embed(b))
    print(f"\n  A: {a}")
    print(f"  B: {b}")
    print(f"  {expectation}")
    print(f"  Cosine score: {score:.4f}")

print()


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 -- Minimal semantic retriever (the atom of RAG)
# ──────────────────────────────────────────────────────────────────────────────
# This is EXACTLY the same logic every vector database runs internally:
#
#   INDEX TIME  (done once, offline):
#     embed all documents -> store vectors in DB
#
#   QUERY TIME  (done on every user question):
#     embed the query -> score against all stored vectors -> return top-k
#
# In production: FAISS / pgvector / Pinecone do this instead of a Python list.
# The math is identical -- we're just skipping the DB layer for now.

documents = [
    "Checked baggage allowance is 15 kg for economy class passengers.",
    "You can cancel your booking and receive a full refund within 24 hours.",
    "Pets are allowed in the cabin if they are under 8 kg including the carrier.",
    "Online check-in opens 48 hours before departure and closes 60 minutes prior.",
    "Extra legroom seats are available for purchase during booking or check-in.",
    "Lost baggage claims must be filed at the airport within 4 hours of arrival.",
]

# INDEX TIME: embed all documents once (batch call -- more efficient)
doc_vectors = ollama_embed_batch(documents)   # shape: (6, 768)
print(f"Indexed {len(documents)} documents. Matrix shape: {doc_vectors.shape}\n")


def semantic_search(query: str, top_k: int = 2) -> list[dict]:
    """
    The retrieve() function at the heart of every RAG pipeline.
    embed query -> score every doc -> return top_k by cosine similarity.
    """
    q_vec = ollama_embed(query)   # same model = same vector space

    scores = [cosine_similarity(q_vec, dv) for dv in doc_vectors]

    ranked = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)[:top_k]
    return [{"score": round(s, 4), "text": d} for s, d in ranked]


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 -- Queries that would BREAK keyword search but work here
# ──────────────────────────────────────────────────────────────────────────────
# "money back" != "refund"    |    "luggage" != "baggage"
# Keyword search: score 0.    |    Semantic search: correct doc surfaces.

queries = [
    "Can I get my money back if I cancel?",      # cancel/refund -- no shared words
    "What is the weight limit for my luggage?",  # luggage/baggage -- no shared words
    "My flight is delayed, what about my bags?", # hard: "delayed" not in any doc
]

print("=" * 65)
print("STEP 5: RETRIEVAL -- synonym queries, no keyword overlap")
print("=" * 65)

for query in queries:
    print(f"\n  Query: '{query}'")
    for i, r in enumerate(semantic_search(query), 1):
        print(f"    [{i}] score={r['score']}  {r['text']}")

print()


# ──────────────────────────────────────────────────────────────────────────────
# STEP 6 -- Where embeddings FAIL (motivates hybrid search in POC 3)
# ──────────────────────────────────────────────────────────────────────────────
# Embeddings blur exact tokens. Specific numbers, IDs, and codes don't
# "mean" anything semantically, so their vectors are vague.
# BM25/keyword search aces these. That's why hybrid = dense + sparse.
# We prove this in POC 3.

print("=" * 65)
print("STEP 6: WHERE VECTOR SEARCH FAILS -- exact tokens")
print("=" * 65)

exact_queries = [
    "what is the rule for exactly 15 kg",  # "15 kg" is verbatim in doc 1
    "4 hours arrival",                     # exact phrase in doc 6
]

for query in exact_queries:
    print(f"\n  Query: '{query}'")
    for i, r in enumerate(semantic_search(query), 1):
        print(f"    [{i}] score={r['score']}  {r['text']}")

# Scores will be mediocre even though the numbers are IN the docs.
# Keyword/BM25 would nail these instantly. POC 3 fixes this with hybrid search.

print()
print("=" * 65)
print("KEY TAKEAWAYS -- what to say in the interview")
print("=" * 65)
print("""
1. Embeddings = fixed-length float vectors encoding MEANING, not exact words.
2. Cosine similarity measures the angle between vectors = semantic closeness.
3. Same model must embed BOTH documents (index time) AND query (search time).
4. Semantic search handles synonyms/paraphrases that keyword search can't.
5. But embeddings blur exact tokens (numbers, IDs, codes) -- pure vector search
   fails there. Hybrid search (vector + BM25) is the production default.

One-liner for the interview:
  "We embed query and chunks into the same vector space, rank by cosine
   similarity. It handles meaning; it struggles with exact terms -- which is
   why I'd layer BM25 on top in production."
""")
