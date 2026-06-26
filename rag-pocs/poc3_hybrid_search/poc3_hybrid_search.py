"""
POC 3 -- Hybrid Search: Dense + Sparse + Reciprocal Rank Fusion (RRF)
======================================================================

INTERVIEW TOPIC: Why do production RAG systems use HYBRID search instead
of pure vector search or pure keyword search?

THE CORE INSIGHT:
    - Vector (dense) search understands MEANING: "refund" matches "get my money back"
    - Keyword (sparse/BM25) search matches EXACT TOKENS: phone numbers, flight codes, IDs
    - Neither alone covers all query types. Hybrid search combines both via rank fusion.

PRODUCTION RELEVANCE:
    Azure AI Search, Pinecone, Elasticsearch 8+, Weaviate, and Qdrant all offer
    hybrid search as a first-class feature. Microsoft's own benchmarks showed hybrid
    search outperforms pure vector by 5-15% on real-world retrieval tasks.

This POC implements:
    1. Dense search    -- cosine similarity over Ollama nomic-embed-text embeddings
    2. Sparse search   -- BM25 (Okapi BM25) implemented from scratch
    3. Hybrid search   -- Reciprocal Rank Fusion (RRF) to merge the two ranked lists

Run: python poc3_hybrid_search.py
Requires: Ollama running with nomic-embed-text pulled (`ollama pull nomic-embed-text`)
"""

import sys
import math
import re
import numpy as np
from collections import Counter

# ---------------------------------------------------------------------------
# Import shared Ollama utilities (embeddings + cosine similarity)
# ---------------------------------------------------------------------------
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")
from ollama_utils import ollama_embed, ollama_embed_batch, cosine_similarity


# ===========================================================================
# SECTION 1: Document Corpus (Airline FAQ -- IndiGo theme)
# ===========================================================================
# We deliberately include:
#   - A phone number (0124-6173838)  --> exact-token query target
#   - A flight number (6E-2142)      --> alphanumeric code query target
#   - A PNR prefix (R1X)             --> another exact-token target
# These expose the weakness of pure vector search: embedding models compress
# tokens into a dense vector and lose the ability to do exact lexical matching.

DOCUMENTS = [
    "Checked baggage allowance is 15 kg for economy class passengers on domestic flights.",
    "You can cancel your booking and receive a full refund within 24 hours of purchase.",
    "Pets are allowed in the cabin if they are under 8 kg including the carrier.",
    "For complaints, contact IndiGo customer care at 0124-6173838 or email customercare@goindigo.in.",
    "Flight 6E-2142 from Delhi to Mumbai operates daily at 0630 hours.",
    "Excess baggage is charged at INR 500 per kg for domestic sectors.",
    "Lost baggage claims must be filed using Property Irregularity Report within 4 hours.",
    "Passengers with PNR starting with R1X can check status on the IndiGo website.",
    "Online check-in opens 48 hours before departure and closes 60 minutes prior.",
    "The cancellation penalty for bookings made under fare type Flexi Plus is zero.",
]


# ===========================================================================
# SECTION 2: BM25 (Okapi BM25) -- Sparse/Keyword Retrieval from Scratch
# ===========================================================================
#
# BM25 is the gold standard for keyword-based retrieval. It ranks documents by
# how relevant they are to a query based on EXACT term matching. It is called
# "sparse" because the representation is a sparse vector (most terms are zero).
#
# THE BM25 FORMULA (per query term t, per document d):
#
#   score(t, d) = IDF(t) * [ TF(t,d) * (k1 + 1) ]
#                           ---------------------------
#                           [ TF(t,d) + k1 * (1 - b + b * |d| / avgdl) ]
#
# WHERE:
#   TF(t, d) = Term Frequency
#       How many times term t appears in document d.
#       More occurrences = more relevant, but with diminishing returns (saturation).
#
#   IDF(t) = Inverse Document Frequency
#       IDF(t) = log( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )
#       where N = total documents, df(t) = number of documents containing term t.
#       Rare terms get HIGH IDF (they are discriminative).
#       Common terms get LOW IDF (they appear everywhere, not useful for ranking).
#       Example: "the" has low IDF, "6E-2142" has high IDF.
#
#   k1 = 1.5 (typical default)
#       Controls term frequency saturation. Higher k1 = TF matters more.
#       At k1=0, TF is ignored (binary: present or not).
#
#   b = 0.75 (typical default)
#       Controls document length normalization. b=1 means full normalization
#       (long documents are penalized more). b=0 means no length normalization.
#
#   |d| / avgdl = ratio of document length to average document length.
#       This penalizes long documents that match simply because they have more words.
#
# WHY BM25 IS GREAT:
#   - Exact token matching: "0124-6173838" matches the phone number perfectly
#   - No ML model needed, no embeddings, fast to compute
#   - Interpretable: you can see exactly which terms contributed to the score
#
# WHY BM25 FAILS:
#   - "get my money back" will NOT match "refund" (no synonym understanding)
#   - "luggage" will NOT match "baggage" (different surface forms, same concept)
#   - Zero semantic understanding -- purely lexical

class BM25:
    """
    BM25 (Okapi BM25) implementation from scratch.

    This is the same algorithm used inside Elasticsearch, Lucene, and Solr
    as the default ranking function.
    """

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1       # Term frequency saturation parameter
        self.b = b          # Document length normalization parameter
        self.n = len(documents)  # Total number of documents (N)

        # ---- Step 1: Tokenize each document ----
        # Simple tokenization: lowercase + extract alphanumeric tokens.
        # Production systems use more sophisticated tokenizers (stemming,
        # lemmatization, stopword removal), but this captures the core idea.
        self.doc_tokens = [
            re.findall(r'[a-z0-9]+', doc.lower()) for doc in documents
        ]

        # ---- Step 2: Compute document lengths ----
        # Needed for length normalization in the BM25 formula.
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.avg_dl = sum(self.doc_lens) / self.n  # Average document length

        # ---- Step 3: Compute Term Frequencies (TF) per document ----
        # TF(t, d) = count of term t in document d.
        # We use Counter for O(1) lookup per term.
        self.doc_tfs = [Counter(tokens) for tokens in self.doc_tokens]

        # ---- Step 4: Compute Document Frequencies (DF) across corpus ----
        # DF(t) = number of documents that contain term t.
        # Used to compute IDF: rare terms get higher scores.
        self.df = Counter()
        for tf in self.doc_tfs:
            for term in tf:
                self.df[term] += 1

    def _idf(self, term: str) -> float:
        """
        Inverse Document Frequency for a term.

        IDF(t) = log( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )

        The +1 inside the log prevents negative values for very common terms.
        The 0.5 smoothing prevents division by zero.

        Intuition: A term appearing in 1 out of 10 documents is more
        discriminative than one appearing in 9 out of 10.
        """
        df_t = self.df.get(term, 0)
        return math.log((self.n - df_t + 0.5) / (df_t + 0.5) + 1.0)

    def _term_score(self, term: str, doc_idx: int) -> float:
        """
        BM25 score contribution of a single term for a single document.

        score = IDF(t) * [ TF * (k1 + 1) ] / [ TF + k1 * (1 - b + b * dl/avgdl) ]

        The denominator has two parts:
          - TF alone would grow linearly; the denominator SATURATES it
          - The length normalization (b * dl/avgdl) penalizes longer documents
        """
        tf = self.doc_tfs[doc_idx].get(term, 0)
        if tf == 0:
            return 0.0  # Term not in this document -- no contribution

        idf = self._idf(term)
        dl = self.doc_lens[doc_idx]

        # Numerator: TF with saturation boost
        numerator = tf * (self.k1 + 1)

        # Denominator: TF + length-normalized saturation
        denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)

        return idf * (numerator / denominator)

    def score(self, query: str) -> list[float]:
        """
        Score ALL documents against the query.

        The total BM25 score for a document is the SUM of per-term scores
        across all query terms. This is why multi-word queries work: each
        query term contributes independently.

        Returns: list of floats, one score per document.
        """
        query_terms = re.findall(r'[a-z0-9]+', query.lower())

        scores = []
        for doc_idx in range(self.n):
            # Sum the BM25 contribution of each query term for this document
            doc_score = sum(
                self._term_score(term, doc_idx)
                for term in query_terms
            )
            scores.append(doc_score)
        return scores


# ===========================================================================
# SECTION 3: Dense Search (Vector/Semantic Search)
# ===========================================================================
#
# Dense search embeds both the query and documents into a continuous vector
# space using a neural model (here: nomic-embed-text via Ollama, 768 dims).
#
# Similarity is measured by cosine similarity:
#   cos(a, b) = dot(a, b) / (||a|| * ||b||)
#   Range: -1 to 1 (1 = identical direction, 0 = orthogonal, -1 = opposite)
#
# WHY DENSE SEARCH IS GREAT:
#   - Understands synonyms: "refund" ~ "get my money back"
#   - Understands paraphrasing: "luggage weight limit" ~ "baggage allowance"
#   - Captures semantic relationships learned from massive training corpora
#
# WHY DENSE SEARCH FAILS:
#   - Exact tokens get LOST in the embedding. The vector for "0124-6173838"
#     does not encode the exact digits -- it encodes "looks like a phone number".
#   - Flight numbers, PNR codes, product IDs, serial numbers -- all get
#     compressed into fuzzy semantic representations.
#   - This is called the "lexical gap" of dense retrieval.

print("=" * 75)
print("  POC 3: Hybrid Search -- Dense + BM25 + Reciprocal Rank Fusion")
print("=" * 75)
print()
print("Embedding documents with Ollama nomic-embed-text...")
doc_vectors = ollama_embed_batch(DOCUMENTS)
print(f"  Embedded {doc_vectors.shape[0]} documents into {doc_vectors.shape[1]}-dim vectors")

# Initialize BM25 index (no ML needed -- pure statistics)
bm25 = BM25(DOCUMENTS)
print(f"  Built BM25 index: {bm25.n} docs, avg length = {bm25.avg_dl:.1f} tokens")
print()


def dense_search(query: str, top_k: int = 3) -> list[dict]:
    """
    Pure vector search: embed query, compute cosine similarity against all
    document embeddings, return top-k results.
    """
    query_vec = ollama_embed(query)
    scored = [
        (i, cosine_similarity(query_vec, doc_vec))
        for i, doc_vec in enumerate(doc_vectors)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [
        {"rank": rank, "doc_idx": i, "score": round(s, 4), "text": DOCUMENTS[i]}
        for rank, (i, s) in enumerate(scored[:top_k], 1)
    ]


def sparse_search(query: str, top_k: int = 3) -> list[dict]:
    """
    Pure BM25 keyword search: tokenize query, compute BM25 scores against
    all documents, return top-k results.
    """
    scores = bm25.score(query)
    scored = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [
        {"rank": rank, "doc_idx": i, "score": round(s, 4), "text": DOCUMENTS[i]}
        for rank, (i, s) in enumerate(scored[:top_k], 1)
    ]


# ===========================================================================
# SECTION 4: Hybrid Search with Reciprocal Rank Fusion (RRF)
# ===========================================================================
#
# THE PROBLEM:
#   Dense and sparse search return scores on DIFFERENT SCALES:
#     - Cosine similarity: typically 0.3 to 0.9 for relevant results
#     - BM25 scores: can be 0 to 20+ depending on corpus
#   You CANNOT simply add or average these scores -- they are not comparable.
#
# THE SOLUTION: Reciprocal Rank Fusion (RRF)
#   Instead of combining SCORES, combine RANKS.
#   Each retriever produces a ranked list. RRF converts ranks to fusion scores:
#
#     RRF_score(doc) = SUM over all retrievers:  1 / (k + rank_i(doc))
#
#   WHERE:
#     k = 60 (constant, from the original RRF paper by Cormack, Clarke & Buettcher, 2009)
#     rank_i(doc) = the rank of the document in retriever i's result list (1-indexed)
#
# WHY RANKS INSTEAD OF SCORES?
#   1. Scale-invariant: doesn't matter if BM25 returns 15.3 and cosine returns 0.87
#   2. Distribution-invariant: no need to normalize or calibrate score distributions
#   3. Robust to outliers: a single very high score doesn't dominate
#
# WHY k = 60?
#   The constant k controls how much higher ranks are favored over lower ranks.
#   - Small k (e.g., 1): rank 1 gets score 1/2 = 0.50, rank 10 gets 1/11 = 0.09
#     --> HUGE gap between top and bottom ranks (top-heavy)
#   - Large k (e.g., 60): rank 1 gets score 1/61 = 0.016, rank 10 gets 1/70 = 0.014
#     --> Small gap between ranks (more democratic)
#   k=60 was found empirically to work well across many IR benchmarks.
#   It means: "don't trust any single retriever too much -- let agreement matter."
#
# HOW A DOCUMENT WINS IN HYBRID:
#   - Ranked #1 in BOTH retrievers:  1/61 + 1/61 = 0.0328  (highest possible)
#   - Ranked #1 in one, #5 in other: 1/61 + 1/65 = 0.0318
#   - Ranked #1 in one, absent in other: only 1/61 = 0.0164 (much lower)
#   Documents that BOTH retrievers agree on rise to the top.
#
# WHERE HYBRID SEARCH IS USED IN PRODUCTION:
#   - Azure AI Search: hybrid mode combines vector + BM25 with RRF by default
#   - Pinecone: hybrid search with sparse-dense vectors in the same index
#   - Elasticsearch 8+: kNN vector search + BM25, combined via RRF
#   - Weaviate: hybrid search with configurable alpha (vector vs keyword weight)
#   - Qdrant: hybrid search via prefetch + RRF fusion
#   - Vespa: supports both RRF and linear combination of scores

def hybrid_search(query: str, top_k: int = 3, k: int = 60) -> list[dict]:
    """
    Hybrid search using Reciprocal Rank Fusion (RRF).

    Steps:
      1. Run dense (vector) search -- get ranked list
      2. Run sparse (BM25) search -- get ranked list
      3. For each document, compute: RRF = 1/(k + dense_rank) + 1/(k + sparse_rank)
      4. Sort by RRF score descending -- documents agreed on by both methods rise to top

    Args:
        query: The search query string
        top_k: Number of results to return
        k: RRF constant (default 60 from the original paper)
    """
    # Step 1: Dense retrieval -- rank ALL documents by cosine similarity
    query_vec = ollama_embed(query)
    dense_scored = sorted(
        [(i, cosine_similarity(query_vec, dv)) for i, dv in enumerate(doc_vectors)],
        key=lambda x: x[1],
        reverse=True,
    )

    # Step 2: Sparse retrieval -- rank ALL documents by BM25 score
    bm25_scores = bm25.score(query)
    sparse_scored = sorted(
        enumerate(bm25_scores),
        key=lambda x: x[1],
        reverse=True,
    )

    # Step 3: Compute RRF fusion scores
    # Each document gets credit from BOTH ranked lists.
    # A document ranked high in both lists gets the highest combined score.
    rrf_scores = {}

    # Add dense retrieval contribution: 1 / (k + rank)
    for rank, (doc_idx, _raw_score) in enumerate(dense_scored, start=1):
        rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank)

    # Add sparse retrieval contribution: 1 / (k + rank)
    for rank, (doc_idx, _raw_score) in enumerate(sparse_scored, start=1):
        rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank)

    # Step 4: Sort by fused RRF score and return top-k
    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    # Also capture per-retriever ranks for analysis
    dense_rank_map = {doc_idx: rank for rank, (doc_idx, _) in enumerate(dense_scored, 1)}
    sparse_rank_map = {doc_idx: rank for rank, (doc_idx, _) in enumerate(sparse_scored, 1)}

    return [
        {
            "rank": rank,
            "doc_idx": i,
            "rrf_score": round(s, 6),
            "dense_rank": dense_rank_map[i],
            "sparse_rank": sparse_rank_map[i],
            "text": DOCUMENTS[i],
        }
        for rank, (i, s) in enumerate(fused[:top_k], 1)
    ]


# ===========================================================================
# SECTION 5: Test Queries That Expose Each Method's Weakness
# ===========================================================================
#
# We carefully choose queries that demonstrate:
#   1. WHERE dense wins (synonyms, paraphrasing)
#   2. WHERE BM25 wins (exact tokens: phone numbers, flight codes)
#   3. WHERE hybrid wins (combines strengths of both)

test_queries = [
    # ---- Query 1: Synonym / Paraphrase ----
    # "money back" is a synonym for "refund". BM25 cannot match these because
    # the word "money" does not appear in any document. Dense search understands
    # the semantic equivalence because the embedding model learned that
    # "money back" and "refund" occur in similar contexts during training.
    (
        "How do I get my money back?",
        "SYNONYM/PARAPHRASE -- Dense wins, BM25 struggles",
        "Dense understands 'money back' = 'refund'. BM25 has no match for 'money'.",
    ),

    # ---- Query 2: Exact Phone Number ----
    # The phone number 0124-6173838 is an exact token. Dense search compresses
    # this into a fuzzy vector that says "something like a phone number" but
    # loses the exact digits. BM25 does exact string matching and finds it
    # immediately because "0124" and "6173838" appear as tokens.
    (
        "What is the phone number 0124-6173838?",
        "EXACT TOKEN -- BM25 nails it, Dense may blur it",
        "BM25 matches '0124' and '6173838' exactly. Dense sees 'a phone number query'.",
    ),

    # ---- Query 3: Flight Code ----
    # "6E-2142" is an alphanumeric code. Similar to the phone number case:
    # BM25 can match the exact token, while dense search may confuse it with
    # other flight-related documents.
    (
        "flight 6E-2142 schedule",
        "EXACT CODE -- Flight number is a lexical token",
        "BM25 matches '6e' and '2142' directly. Dense may rank other flight docs higher.",
    ),

    # ---- Query 4: Mixed Semantic + Exact ----
    # This query has both semantic content ("penalty", "cancellation") and an
    # exact term ("Flexi Plus"). Hybrid should excel because dense captures
    # the semantic meaning while BM25 anchors on "Flexi Plus" as an exact match.
    (
        "What is the penalty for Flexi Plus cancellation?",
        "MIXED -- Semantic understanding + exact term matching",
        "Both methods contribute: dense gets 'penalty/cancellation', BM25 gets 'Flexi Plus'.",
    ),

    # ---- Query 5: Paraphrased question with no keyword overlap ----
    # "carry my pet on board" paraphrases the document about pets in the cabin.
    # None of the exact words "carry", "my", "board" appear in the pet document.
    # Dense search should handle this well; BM25 will struggle.
    (
        "Can I carry my pet on board?",
        "PARAPHRASE -- Dense wins via semantic similarity",
        "Dense maps 'carry pet on board' close to 'pets allowed in cabin'. BM25 may miss.",
    ),
]


# ===========================================================================
# SECTION 6: Run Comparisons and Display Results
# ===========================================================================

print("-" * 75)
print("  COMPARING: Dense (Vector) vs Sparse (BM25) vs Hybrid (RRF)")
print("-" * 75)

for query, label, explanation in test_queries:
    print(f"\n{'=' * 75}")
    print(f"  QUERY: \"{query}\"")
    print(f"  TEST:  {label}")
    print(f"  WHY:   {explanation}")
    print(f"{'=' * 75}")

    # Run all three search methods
    dense_results = dense_search(query, top_k=3)
    sparse_results = sparse_search(query, top_k=3)
    hybrid_results = hybrid_search(query, top_k=3)

    # Display Dense (Vector) results
    print(f"\n  DENSE (Vector) Search -- top 3:")
    for r in dense_results:
        print(f"    #{r['rank']}  cosine={r['score']:.4f}  {r['text'][:72]}...")

    # Display Sparse (BM25) results
    print(f"\n  SPARSE (BM25) Search -- top 3:")
    for r in sparse_results:
        print(f"    #{r['rank']}  bm25={r['score']:.4f}    {r['text'][:72]}...")

    # Display Hybrid (RRF) results
    print(f"\n  HYBRID (RRF) Search -- top 3:")
    for r in hybrid_results:
        print(
            f"    #{r['rank']}  rrf={r['rrf_score']:.6f}  "
            f"(dense_rank={r['dense_rank']}, sparse_rank={r['sparse_rank']})  "
            f"{r['text'][:60]}..."
        )


# ===========================================================================
# SECTION 7: KEY TAKEAWAYS (Interview Prep)
# ===========================================================================
print(f"\n\n{'#' * 75}")
print("#  KEY TAKEAWAYS -- Hybrid Search for RAG Interviews")
print(f"{'#' * 75}")
print("""
  1. DENSE (Vector) Search:
     - STRENGTH: Understands meaning. "money back" matches "refund".
     - WEAKNESS: Loses exact tokens. Phone numbers, IDs, codes get blurred
       into fuzzy vector representations.
     - WHEN TO USE ALONE: When queries are natural language and documents
       are prose (e.g., knowledge base articles, documentation).

  2. SPARSE (BM25) Search:
     - STRENGTH: Perfect exact-token matching. "0124-6173838" is found instantly.
     - WEAKNESS: Zero semantic understanding. "luggage" != "baggage".
     - WHEN TO USE ALONE: When queries contain codes, IDs, exact names,
       and the corpus uses consistent terminology.

  3. HYBRID Search (Dense + Sparse + RRF):
     - BEST OF BOTH: Semantic understanding + exact token matching.
     - RRF merges RANKS not scores, so no calibration needed.
     - k=60 constant makes fusion "democratic" -- agreement between
       retrievers matters more than dominance of one.
     - USED BY: Azure AI Search, Pinecone, Elasticsearch 8+, Weaviate, Qdrant.

  4. WHY NOT JUST USE HYBRID ALWAYS?
     - Extra latency: you run two retrievers instead of one.
     - Extra cost: maintaining both a vector index and an inverted index.
     - In practice, the accuracy gain is almost always worth it for RAG.

  5. INTERVIEW ONE-LINER:
     "Hybrid search combines dense retrieval (semantic understanding via
      embeddings) with sparse retrieval (exact token matching via BM25)
      using Reciprocal Rank Fusion, which merges ranked lists by converting
      ranks to scores as 1/(k+rank). This ensures the final results capture
      both meaning and exact matches -- critical for production RAG systems
      where queries mix natural language with codes, IDs, and proper nouns."
""")
