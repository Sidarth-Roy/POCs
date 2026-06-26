"""
POC 4 -- Reranking: Two-Stage Retrieval with Bi-Encoder + LLM-based Reranker
=============================================================================

INTERVIEW CONCEPT: "Retrieve-then-Rerank" (Two-Stage Retrieval)
----------------------------------------------------------------
Most production RAG systems do NOT rely on a single retrieval step. They use
a two-stage pipeline:

    Stage 1: Bi-Encoder (fast, approximate) -- cast a wide net, retrieve top-N
    Stage 2: Cross-Encoder / Reranker (slow, precise) -- reorder top-N to top-K

WHY TWO STAGES?
    Imagine searching 1 million documents. You can't run an expensive model on
    all 1M. Instead:
        1. Bi-encoder scores 1M docs in milliseconds (vector similarity)
        2. Reranker carefully reads only the top 20 and picks the best 3

This is the SAME pattern used in web search engines (BM25 + neural reranker),
and in Azure AI Search's "semantic ranking" feature (which is literally a
built-in cross-encoder applied after the initial keyword/vector retrieval).

BI-ENCODER vs CROSS-ENCODER -- THE KEY DISTINCTION
---------------------------------------------------
BI-ENCODER (Stage 1):
    - Embeds query and document SEPARATELY into fixed vectors
    - Similarity = cosine(query_vec, doc_vec)
    - WHY FAST: Each document is embedded ONCE at index time, stored in a
      vector DB. At query time, only the query is embedded. Comparison is
      just a dot product -- O(1) per document with approximate nearest
      neighbor indexes (HNSW, IVF).
    - WHY APPROXIMATE: Because query and document never "see" each other
      during encoding, the model can't capture fine-grained interactions.
      "cancel and get refund" vs "cancel with penalty" both contain "cancel"
      and will have similar embeddings, even though the INTENT is opposite.
    - Examples: nomic-embed-text (our choice), OpenAI text-embedding-3-small,
      Cohere embed-v3, BGE-large, E5-mistral

CROSS-ENCODER / RERANKER (Stage 2):
    - Reads query AND document TOGETHER as a single input
    - Produces a single relevance score (not an embedding)
    - WHY PRECISE: Full attention between all query tokens and all doc tokens.
      The model "understands" that "cancel + refund" is DIFFERENT from
      "cancel + penalty" because it reads both the query and the document
      in the same transformer pass.
    - WHY SLOW: Cannot precompute anything. Every (query, doc) pair requires
      a full forward pass. For 1M documents, that's 1M forward passes.
      This is why we only apply it to the top-N candidates from Stage 1.

PRODUCTION RERANKERS (what to mention in interviews):
    - Cohere Rerank API: Hosted cross-encoder, drop-in reranker, very popular
    - BGE-reranker (BAAI): Open-source, runs locally, BERT-based
    - ms-marco-MiniLM-L-12-v2: Classic cross-encoder trained on MS MARCO
    - ColBERT: Late-interaction model (a middle ground between bi/cross)
    - Azure AI Search "Semantic Ranking": Microsoft's built-in cross-encoder
      applied automatically after initial retrieval -- you just enable it

OUR APPROACH (LLM-as-Reranker):
    Since we're using Ollama locally without a dedicated cross-encoder model,
    we use llama3.2 AS the reranker. We prompt it to read query+doc TOGETHER
    and output a relevance score 0-10 in JSON. This is conceptually identical
    to a cross-encoder -- the LLM performs full attention over both query and
    document simultaneously. In production you'd use a purpose-built model
    (Cohere Rerank, BGE-reranker) for speed, but the PRINCIPLE is the same.

Run: python poc4_reranking.py
Requires: Ollama running with nomic-embed-text and llama3.2 pulled
"""

import sys
import json

# ---------------------------------------------------------------------------
# PATH SETUP: Import shared Ollama utilities from the parent rag-pocs folder.
# We add the parent directory to sys.path so Python can find ollama_utils.py.
# ---------------------------------------------------------------------------
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

import numpy as np
from ollama_utils import ollama_generate, ollama_embed, ollama_embed_batch, cosine_similarity


# ===========================================================================
# DOCUMENT CORPUS -- Airline FAQ theme
# ===========================================================================
# IMPORTANT: These documents are deliberately designed to CONFUSE the bi-encoder.
#
# The trap pairs:
#   Doc 0 vs Doc 1: Both mention "cancel" but one is about REFUNDS, the other
#                    about PENALTIES. A bi-encoder encodes them to similar vectors
#                    because the words overlap heavily. A reranker reading the full
#                    text understands the opposite meanings.
#
#   Doc 3 vs Doc 4: "Checked baggage" vs "cabin bag" -- both mention weight
#                    limits and baggage. The bi-encoder sees "baggage + kg" in
#                    both and scores them similarly for a "checked bag" query.
#
#   Doc 1 vs Doc 8: Both mention "cancellation" and "Flexi" fare types, but
#                    Doc 1 says penalty is 100%, Doc 8 says penalty is ZERO.
#                    The bi-encoder can't distinguish "penalty = high" from
#                    "penalty = none" because the word distributions overlap.
# ===========================================================================

DOCUMENTS = [
    # Doc 0: Cancel + REFUND (positive outcome)
    "You can cancel your booking and receive a full refund within 24 hours of purchase.",

    # Doc 1: Cancel + PENALTY (negative outcome) -- designed to confuse with Doc 0
    "The cancellation penalty for non-refundable fares is 100% of the ticket price.",

    # Doc 2: Delay-related refund -- tangentially related to "refund" queries
    "Passengers affected by flight delays exceeding 4 hours may be eligible for a refund or rebooking.",

    # Doc 3: CHECKED baggage weight limit
    "Checked baggage allowance is 15 kg for economy class and 25 kg for business class.",

    # Doc 4: CABIN bag weight limit -- designed to confuse with Doc 3
    "Each passenger may carry one cabin bag not exceeding 7 kg and dimensions 55x40x20 cm.",

    # Doc 5: Check-in info -- unrelated filler
    "Online check-in opens 48 hours before departure and closes 60 minutes prior.",

    # Doc 6: Baggage fee refund -- overlaps with both "baggage" and "refund" topics
    "Baggage fees paid for cancelled flights operated by AeroStream will be refunded.",

    # Doc 7: Flight schedule -- completely unrelated, should score low
    "Flight AS-2142 from Delhi to Mumbai operates daily at 0630 hours.",

    # Doc 8: Cancel + Flexi Plus + ZERO penalty -- opposite of Doc 1
    "The cancellation penalty for Flexi Plus fare bookings is zero.",

    # Doc 9: Flexi Plus date changes -- related to Flexi Plus but NOT about cancellation
    "Flexi Plus fare allows unlimited free date changes up to 3 hours before departure.",
]


# ===========================================================================
# STAGE 1: BI-ENCODER EMBEDDING (nomic-embed-text via Ollama)
# ===========================================================================
# In a real system, this embedding step happens at INDEX TIME (when documents
# are ingested). The vectors are stored in a vector database (Pinecone, Weaviate,
# pgvector, Azure AI Search, etc.). At query time, only the query is embedded
# and compared against stored vectors via approximate nearest neighbor search.
#
# nomic-embed-text produces 768-dimensional vectors. It's a solid open-source
# embedding model (~274 MB) that runs efficiently on CPU via Ollama.
# ===========================================================================

print("=" * 75)
print("STAGE 1 PREP: Embedding all documents with nomic-embed-text (bi-encoder)")
print("=" * 75)
print("  In production, this happens ONCE at index time, not per query.")
print(f"  Embedding {len(DOCUMENTS)} documents...")

doc_vectors = ollama_embed_batch(DOCUMENTS)

print(f"  Done. Document matrix shape: {doc_vectors.shape}")
print(f"  Each document is now a {doc_vectors.shape[1]}-dimensional vector.\n")


# ===========================================================================
# BI-ENCODER RETRIEVAL FUNCTION
# ===========================================================================
# This is the "Stage 1" retriever. It:
#   1. Embeds the query SEPARATELY (no knowledge of documents during encoding)
#   2. Computes cosine similarity between query vector and every doc vector
#   3. Returns the top-K most similar documents
#
# WHY THIS IS FAST:
#   - cosine_similarity is just a dot product + normalization = O(D) per doc
#   - With ANN indexes (HNSW), you don't even scan all docs -- O(log N)
#   - The bottleneck is only the single query embedding call
#
# WHY THIS IS APPROXIMATE:
#   - The query embedding and doc embedding are computed INDEPENDENTLY
#   - The model compresses all meaning into a fixed-size vector (768 dims)
#   - Fine semantic distinctions (refund vs penalty) get lost in compression
#   - Two documents with similar WORDS but different MEANINGS get similar vectors
# ===========================================================================

def bi_encoder_retrieve(query: str, top_k: int = 5) -> list[dict]:
    """
    Stage 1: Bi-encoder retrieval using cosine similarity.

    Returns top_k candidates sorted by bi-encoder score (descending).
    Each result is a dict with idx, bi_score, and text.
    """
    # Embed query SEPARATELY -- this is the defining trait of a bi-encoder
    query_vec = ollama_embed(query)

    # Compute similarity against ALL pre-embedded document vectors
    scores = []
    for i, doc_vec in enumerate(doc_vectors):
        sim = cosine_similarity(query_vec, doc_vec)
        scores.append((i, sim))

    # Sort by similarity descending, take top_k
    scores.sort(key=lambda x: x[1], reverse=True)
    top = scores[:top_k]

    return [
        {"idx": idx, "bi_score": round(score, 4), "text": DOCUMENTS[idx]}
        for idx, score in top
    ]


# ===========================================================================
# STAGE 2: LLM-BASED RERANKER (llama3.2 via Ollama)
# ===========================================================================
# This replaces a dedicated cross-encoder model with an LLM "judge".
#
# HOW IT WORKS:
#   - For each candidate from Stage 1, we construct a prompt containing
#     BOTH the query and the document text (they are read TOGETHER)
#   - The LLM performs full self-attention over all tokens from both
#     query and document -- this is what makes it a "cross-encoder" pattern
#   - It outputs a relevance score (0-10) and a brief reason
#
# WHY THIS IS MORE ACCURATE THAN BI-ENCODER:
#   - The model sees "cancel + refund" in the query AND "cancel + penalty"
#     in the document AT THE SAME TIME, so it can reason about mismatches
#   - It can understand negation, conditionality, and nuance
#   - "Flexi Plus penalty is zero" vs "penalty is 100%" -- the LLM gets this
#
# WHY THIS IS SLOWER:
#   - Each (query, document) pair requires a full LLM inference call
#   - For 5 candidates, that's 5 separate LLM calls (sequential on CPU)
#   - This is why we only rerank the TOP candidates, not all 1M documents!
#
# IN PRODUCTION, you would use purpose-built rerankers instead of a full LLM:
#   - Cohere Rerank: ~50ms per batch of 100 documents (API call)
#   - BGE-reranker-large: ~5ms per (query, doc) pair on GPU
#   - An LLM reranker is expensive but works great for prototyping
# ===========================================================================

RERANK_PROMPT = """Rate the relevance of this document to the query on a scale of 0-10.

Query: {query}
Document: {document}

Respond with ONLY a JSON object: {{"score": <0-10>, "reason": "<brief reason>"}}"""


def llm_rerank(query: str, candidates: list[dict], top_k: int = 3) -> list[dict]:
    """
    Stage 2: LLM-based reranking (cross-encoder pattern).

    Reads query+document TOGETHER (unlike bi-encoder which encodes separately).
    For each candidate, asks llama3.2 to score relevance 0-10 with a reason.
    Returns the top_k candidates sorted by rerank score.
    """
    for candidate in candidates:
        # KEY INSIGHT: The prompt contains BOTH query and document text.
        # The LLM's self-attention mechanism attends across all tokens from
        # both -- this is exactly what a cross-encoder does, just with a
        # general-purpose LLM instead of a fine-tuned BERT model.
        prompt = RERANK_PROMPT.format(query=query, document=candidate["text"])

        raw_response = ollama_generate(prompt, temperature=0.0)

        # Parse the JSON response -- LLMs can be finicky with JSON output,
        # so we extract the JSON object from the response defensively.
        try:
            start = raw_response.index("{")
            end = raw_response.rindex("}") + 1
            parsed = json.loads(raw_response[start:end])
            candidate["rerank_score"] = parsed.get("score", 0)
            candidate["rerank_reason"] = parsed.get("reason", "")
        except (ValueError, json.JSONDecodeError):
            # If parsing fails, assign score 0 so this candidate ranks last.
            # In production, you'd log this and possibly retry.
            candidate["rerank_score"] = 0
            candidate["rerank_reason"] = "[parse error -- LLM response was not valid JSON]"

    # Sort by rerank score descending, return top_k
    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidates[:top_k]


# ===========================================================================
# TEST QUERIES -- Designed to expose bi-encoder weaknesses
# ===========================================================================
# We use only 2 queries to keep LLM calls manageable on CPU.
# Each query has:
#   - "correct": the index of the BEST document (ground truth)
#   - "trap": explanation of WHY the bi-encoder might get confused
#
# The bi-encoder encodes query and docs SEPARATELY, so it can't distinguish:
#   - "cancel + refund" (positive) from "cancel + penalty" (negative)
#   - "checked baggage limit" from "cabin bag limit"
# The reranker reads them TOGETHER and understands the difference.
# ===========================================================================

test_queries = [
    {
        "query": "Can I cancel my booking and get a refund?",
        "correct": 0,
        "trap": (
            "Bi-encoder trap: 'cancel+refund' (Doc 0) vs 'cancel+penalty' (Doc 1) "
            "have nearly identical embeddings because the WORDS overlap. But the "
            "MEANING is opposite -- one gives money back, the other takes it away. "
            "The reranker reads both and understands the user wants the REFUND doc."
        ),
    },
    {
        "query": "What is the checked baggage weight limit?",
        "correct": 3,
        "trap": (
            "Bi-encoder trap: 'checked baggage 15/25 kg' (Doc 3) vs 'cabin bag 7 kg' "
            "(Doc 4) both mention baggage + kg. The bi-encoder embeds them to similar "
            "vectors. The reranker reads 'checked' in the query and 'checked' in Doc 3 "
            "TOGETHER, and correctly distinguishes it from 'cabin' in Doc 4."
        ),
    },
]


# ===========================================================================
# RUN THE TWO-STAGE PIPELINE AND COMPARE RESULTS
# ===========================================================================

print("=" * 75)
print("  POC 4: BI-ENCODER RETRIEVAL  vs  LLM-BASED RERANKING")
print("  Stage 1: nomic-embed-text (bi-encoder, fast, approximate)")
print("  Stage 2: llama3.2 (LLM reranker, slow, precise)")
print("=" * 75)

for case in test_queries:
    query = case["query"]

    print(f"\n{'=' * 75}")
    print(f"  QUERY: \"{query}\"")
    print(f"  EXPECTED BEST: Doc {case['correct']} = \"{DOCUMENTS[case['correct']][:60]}...\"")
    print(f"  TRAP: {case['trap']}")
    print(f"{'=' * 75}")

    # -----------------------------------------------------------------------
    # STAGE 1: Bi-encoder retrieval
    # -----------------------------------------------------------------------
    # Retrieve top-5 candidates using cosine similarity of embeddings.
    # In production, you'd retrieve more (e.g., top-20 from a vector DB with
    # HNSW index), then rerank down to top-3.
    # -----------------------------------------------------------------------
    candidates = bi_encoder_retrieve(query, top_k=5)

    print(f"\n  STAGE 1 -- Bi-Encoder Results (nomic-embed-text, cosine similarity):")
    print(f"  (Query and docs encoded SEPARATELY -- fast but can't see interactions)")
    print(f"  {'':>4}{'Rank':<6}{'Score':<10}{'Doc':<6}{'Text'}")
    print(f"  {'':>4}{'-'*5:<6}{'-'*8:<10}{'-'*4:<6}{'-'*45}")

    for rank, c in enumerate(candidates, 1):
        marker = " << CORRECT" if c["idx"] == case["correct"] else ""
        text_preview = c["text"][:50] + "..."
        print(f"  {'':>4}#{rank:<5}{c['bi_score']:<10}[{c['idx']}]{'':>3}{text_preview}{marker}")

    # -----------------------------------------------------------------------
    # STAGE 2: LLM-based reranking
    # -----------------------------------------------------------------------
    # Take the top-5 from Stage 1 and rerank them using llama3.2.
    # The LLM reads query+doc TOGETHER (cross-encoder pattern) and assigns
    # a relevance score 0-10. This is much slower (5 LLM calls) but much
    # more accurate because the model can reason about semantic differences.
    # -----------------------------------------------------------------------
    print(f"\n  STAGE 2 -- Reranking with llama3.2 (reading query+doc TOGETHER)...")
    reranked = llm_rerank(query, candidates, top_k=3)

    print(f"\n  STAGE 2 -- LLM Reranker Results (llama3.2, cross-encoder pattern):")
    print(f"  (Query and doc read TOGETHER -- slow but captures fine-grained meaning)")
    print(f"  {'':>4}{'Rank':<6}{'ReScore':<10}{'BiScore':<10}{'Doc':<6}{'Text'}")
    print(f"  {'':>4}{'-'*5:<6}{'-'*8:<10}{'-'*8:<10}{'-'*4:<6}{'-'*40}")

    for rank, c in enumerate(reranked, 1):
        marker = " << CORRECT" if c["idx"] == case["correct"] else ""
        text_preview = c["text"][:45] + "..."
        print(
            f"  {'':>4}#{rank:<5}"
            f"{str(c['rerank_score']) + '/10':<10}"
            f"{c['bi_score']:<10}"
            f"[{c['idx']}]{'':>3}"
            f"{text_preview}{marker}"
        )
        print(f"  {'':>4}      Reason: {c['rerank_reason'][:65]}")


# ===========================================================================
# KEY TAKEAWAYS FOR INTERVIEWS
# ===========================================================================

print(f"\n\n{'=' * 75}")
print("  KEY TAKEAWAYS")
print("=" * 75)
print("""
  1. BI-ENCODER (Stage 1) is FAST but APPROXIMATE:
     - Embeds query and document SEPARATELY into fixed vectors
     - Similarity is just a dot product -- works at million-doc scale
     - But misses fine semantic distinctions (refund vs penalty)
     - Examples: nomic-embed-text, OpenAI ada-002, Cohere embed-v3

  2. CROSS-ENCODER / RERANKER (Stage 2) is SLOW but PRECISE:
     - Reads query and document TOGETHER in a single forward pass
     - Full token-level attention captures nuance and negation
     - Too expensive for all docs -- only applied to top-N from Stage 1
     - Examples: Cohere Rerank, BGE-reranker, ms-marco-MiniLM

  3. THE TWO-STAGE PATTERN is universal in production search:
     - Stage 1: Cast wide net (bi-encoder or BM25), retrieve top-20
     - Stage 2: Rerank to top-3 with cross-encoder for precision
     - Azure AI Search "semantic ranking" = exactly this pattern

  4. LLM-AS-RERANKER (our approach) is a valid substitute:
     - Same principle as cross-encoder: reads query+doc together
     - More flexible (can explain reasoning) but much slower
     - In production, use purpose-built models for latency
""")

print("=" * 75)
print("  INTERVIEW ONE-LINER:")
print('  "Bi-encoders embed query and doc separately for speed;')
print('   cross-encoders read them together for precision.')
print('   Production RAG uses both: retrieve many with bi-encoder,')
print('   rerank the top-N with a cross-encoder."')
print("=" * 75)
