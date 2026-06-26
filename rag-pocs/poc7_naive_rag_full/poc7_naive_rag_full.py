"""
POC 7 -- Full Naive RAG Pipeline End-to-End (The Whiteboard Answer)
====================================================================
This is THE file you study before a RAG interview. It implements every stage
of a naive RAG pipeline from scratch, with a real LLM, real embeddings, and
real generation -- no simulation, no frameworks, no magic.

ARCHITECTURE (draw this on a whiteboard):

    +------------------+     +-----------+     +------------+     +----------+
    |  RAW DOCUMENTS   | --> | CHUNKING  | --> | EMBEDDING  | --> | INDEXING  |
    | (IndiGo policies)|     | (recursive|     | (nomic-    |     | (BM25 +  |
    |                  |     |  overlap)  |     |  embed)    |     |  vectors)|
    +------------------+     +-----------+     +------------+     +----------+
                                                                       |
    +------------------+     +-----------+     +------------+           |
    |   GENERATION     | <-- | GROUNDING | <-- |  HYBRID    | <--------+
    |  (llama3.2       |     | (prompt   |     | RETRIEVAL  |
    |   temperature=0) |     |  assembly)|     | (RRF fuse) |
    +------------------+     +-----------+     +------------+
                                                     ^
                                                     |
                                               +------------+
                                               |   QUERY    |
                                               | TRANSFORM  |
                                               | (rewrite)  |
                                               +------------+
                                                     ^
                                                     |
                                               +------------+
                                               | USER QUERY |
                                               +------------+

THE 9 STAGES:
    1. Ingestion       -- Load raw text (here: inline; production: PDF/API/DB)
    2. Chunking        -- Split into retrieval-sized pieces with overlap
    3. Embedding       -- Convert chunks to dense vectors (nomic-embed-text)
    4. Indexing         -- Build BM25 (sparse) + vector (dense) indexes
    5. Query Transform -- Rewrite vague queries for better retrieval
    6. Hybrid Retrieval -- BM25 + dense + RRF fusion
    7. Reranking       -- (Skipped here to save LLM calls; see POC 4)
    8. Grounding       -- Assemble prompt with context + strict rules
    9. Generation      -- LLM produces grounded, cited answer

WHY "NAIVE" RAG:
    This is called "naive" because it's the simplest correct pipeline:
    - No agentic loops (POC 16)
    - No iterative retrieval
    - No query routing
    - No reranking (we skip stage 7)
    But it's the foundation. Every advanced RAG technique is a modification
    of one of these 9 stages.

INTERVIEW CONTEXT:
    "Walk me through a RAG pipeline end-to-end."
    -> This file IS that walk-through. Each stage is labeled and explained.

Run:
    ollama pull llama3.2
    ollama pull nomic-embed-text
    python poc7_naive_rag_full.py
"""

import sys
import math
import re
sys.path.insert(0, "d:/AeroStream-Ops/rag-pocs")

import numpy as np
from collections import Counter
from ollama_utils import ollama_generate, ollama_embed, ollama_embed_batch, cosine_similarity


# =============================================================================
# STAGE 1: INGESTION
# =============================================================================
# In production: PDF parsing (PyMuPDF), web scraping, API calls, database dumps.
# Here: inline text simulating IndiGo's passenger policy document.
# KEY POINT: Garbage in = garbage out. If your source docs are noisy,
# duplicated, or outdated, no amount of fancy retrieval will save you.

print("=" * 80)
print("  STAGE 1: INGESTION")
print("=" * 80)

RAW_DOCUMENT = """
IndiGo Airlines -- Passenger Policies Document
Effective Date: January 2025

Section 1: Checked Baggage
Economy class passengers are permitted one piece of checked baggage weighing up to 15 kg.
Business class passengers are allowed up to 25 kg of checked baggage at no extra charge.
Excess baggage beyond the free allowance is charged at INR 500 per kg for domestic flights.
For international routes, excess baggage is charged at INR 750 per kg.
Pre-booking excess baggage online is 20% cheaper than paying at the airport counter.

Section 2: Cabin Baggage
Each passenger may carry one cabin bag not exceeding 7 kg and one personal item.
The cabin bag dimensions must not exceed 55 cm x 40 cm x 20 cm.
Liquids must be in containers of 100 ml or less, placed in a single transparent zip-lock bag.
Musical instruments may be carried in the cabin if they fit in the overhead bin or under the seat.

Section 3: Cancellation and Refunds
Passengers may cancel through the IndiGo website, mobile app, or customer care at 0124-6173838.
A full refund is provided if cancellation is made within 24 hours of booking for all fare types.
Flexi Plus fare bookings can be cancelled at any time with zero cancellation penalty.
Standard fare cancellations attract a penalty of INR 3,500 for domestic and INR 5,000 for international.
Refunds are processed to the original payment method within 7 to 10 business days.

Section 4: Flight Delays and Compensation
If a flight is delayed by more than 2 hours, IndiGo provides meal vouchers worth INR 350.
If a flight is delayed by more than 4 hours, passengers may request compensation of INR 10,000.
Alternatively, passengers may opt for free rebooking on the next available IndiGo flight.
Compensation is not applicable for delays caused by weather, air traffic control, or security threats.

Section 5: Pets and Service Animals
Pets are allowed in the cabin if they weigh under 8 kg including the carrier.
Only dogs and cats are permitted as cabin pets. Other animals must travel as cargo.
Service animals are permitted at no extra charge with valid documentation from a licensed professional.
Pet carriers must fit under the seat in front of the passenger.
"""

print(f"  Loaded raw document: {len(RAW_DOCUMENT)} characters")
print(f"  Sections: Baggage, Cabin, Cancellation, Delays, Pets")


# =============================================================================
# STAGE 2: CHUNKING
# =============================================================================
# WHY CHUNK: LLMs have limited context windows, and retrieval works better on
# focused passages than on entire documents. The chunk size is a tradeoff:
#   - Too small: Loses context, retrieves fragments
#   - Too large: Dilutes relevance, wastes tokens
#   - Sweet spot: 200-500 chars for FAQ-style, 500-1000 for long-form
#
# OVERLAP: We include overlap between chunks so that sentences split across
# boundaries still appear in at least one chunk. Without overlap, a sentence
# at a chunk boundary gets cut in half and becomes unretrievable.
#
# RECURSIVE SPLITTING: Try paragraph breaks first, then sentences, then words.
# This preserves natural document structure better than fixed-size windows.

print(f"\n{'=' * 80}")
print("  STAGE 2: CHUNKING (recursive, with overlap)")
print("=" * 80)


def recursive_chunk(text: str, max_size: int = 400, overlap: int = 50) -> list[dict]:
    """
    Recursive character-based chunking with overlap.

    Strategy: try splitting on paragraph breaks first (preserves sections),
    then sentence boundaries, then word boundaries as fallback.

    Returns list of {"id": str, "text": str, "metadata": dict}
    """
    separators = ["\n\n", "\n", ". ", " "]

    def _split(text: str, seps: list[str]) -> list[str]:
        if not seps or len(text) <= max_size:
            return [text]

        sep = seps[0]
        parts = text.split(sep)
        chunks = []
        current = ""

        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= max_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                # If this single part is too large, recurse with finer separator
                if len(part) > max_size:
                    chunks.extend(_split(part, seps[1:]))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current.strip())

        return [c for c in chunks if c]

    raw_chunks = _split(text.strip(), separators)

    # Add overlap: prepend last `overlap` chars of previous chunk
    # This ensures boundary sentences appear in both chunks
    result = []
    for i, chunk_text in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev_tail = raw_chunks[i - 1][-overlap:]
            chunk_text_with_overlap = prev_tail + " " + chunk_text
        else:
            chunk_text_with_overlap = chunk_text

        # Extract section metadata from chunk content
        section_match = re.search(r"Section \d+: [^\n]+", chunk_text_with_overlap)
        section_name = section_match.group(0) if section_match else "General"

        result.append({
            "id": f"chunk_{i}",
            "text": chunk_text_with_overlap,
            "metadata": {
                "source": "IndiGo Passenger Policies",
                "section": section_name,
                "char_count": len(chunk_text_with_overlap),
            },
        })

    return result


chunks = recursive_chunk(RAW_DOCUMENT)
print(f"  Created {len(chunks)} chunks (max_size=400, overlap=50)")
for c in chunks:
    print(f"    {c['id']}: {c['metadata']['char_count']} chars | {c['metadata']['section']}")
    print(f"      \"{c['text'][:70]}...\"")


# =============================================================================
# STAGE 3: EMBEDDING
# =============================================================================
# Convert each chunk's text into a dense vector using nomic-embed-text (768-dim).
# These vectors capture semantic meaning -- "baggage allowance" and "luggage limit"
# will have high cosine similarity even though they share no exact words.
#
# WHY THIS MATTERS: Dense retrieval finds semantically similar chunks even when
# the user's wording differs from the document's wording. This is the core
# advantage over keyword search (BM25) alone.

print(f"\n{'=' * 80}")
print("  STAGE 3: EMBEDDING (nomic-embed-text, 768 dimensions)")
print("=" * 80)

chunk_texts = [c["text"] for c in chunks]
chunk_vectors = ollama_embed_batch(chunk_texts)
print(f"  Embedded {chunk_vectors.shape[0]} chunks -> shape {chunk_vectors.shape}")
print(f"  Each chunk is now a {chunk_vectors.shape[1]}-dimensional vector")


# =============================================================================
# STAGE 4: INDEXING (BM25 sparse + vector dense)
# =============================================================================
# We build TWO indexes:
#   1. BM25 (sparse): Term-frequency-based scoring. Great for exact matches
#      like flight numbers, phone numbers, specific policy names.
#   2. Vector (dense): Cosine similarity on embeddings. Great for semantic
#      matches like "luggage limit" -> "baggage allowance".
#
# WHY BOTH: Neither alone is sufficient. BM25 misses synonyms ("refund" vs
# "money back"). Dense misses exact tokens ("6E-2142", "0124-6173838").
# Hybrid search combines both via Reciprocal Rank Fusion (RRF).

print(f"\n{'=' * 80}")
print("  STAGE 4: INDEXING (BM25 sparse + vector dense)")
print("=" * 80)


class BM25:
    """
    BM25 (Best Match 25) from scratch.

    The scoring formula for each term t in query Q against document D:
        score(t, D) = IDF(t) * (tf(t,D) * (k1 + 1)) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))

    Where:
        IDF(t)  = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
        tf(t,D) = term frequency of t in document D
        |D|     = length of document D in tokens
        avgdl   = average document length across the corpus
        k1      = term frequency saturation (default 1.5)
        b       = length normalization (default 0.75)

    k1 controls how much repeated terms boost the score (higher = more boost).
    b controls how much document length penalizes the score (1.0 = full normalization).
    """

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(docs)

        # Tokenize: lowercase, extract alphanumeric tokens
        self.doc_tokens = [re.findall(r'[a-z0-9]+', d.lower()) for d in docs]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avg_dl = sum(self.doc_lens) / len(self.doc_lens)

        # Term frequencies per document
        self.doc_tfs = [Counter(t) for t in self.doc_tokens]

        # Document frequency: how many docs contain each term
        self.df = Counter()
        for tf in self.doc_tfs:
            for term in tf:
                self.df[term] += 1

    def score(self, query: str) -> list[float]:
        """Score all documents against a query. Returns list of scores."""
        query_tokens = re.findall(r'[a-z0-9]+', query.lower())
        scores = []

        for i in range(self.n):
            doc_score = 0.0
            for term in query_tokens:
                tf = self.doc_tfs[i].get(term, 0)
                df = self.df.get(term, 0)

                # IDF: how rare is this term across the corpus
                idf = math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)

                # TF with saturation and length normalization
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avg_dl)

                doc_score += idf * numerator / denominator

            scores.append(doc_score)

        return scores


bm25_index = BM25(chunk_texts)
print(f"  BM25 index built: {bm25_index.n} documents, {len(bm25_index.df)} unique terms")
print(f"  Average document length: {bm25_index.avg_dl:.1f} tokens")
print(f"  Vector index: {chunk_vectors.shape[0]} vectors of dim {chunk_vectors.shape[1]}")


# =============================================================================
# STAGE 5: QUERY TRANSFORMATION
# =============================================================================
# Rewrite vague or conversational queries into forms that retrieve better.
# Example: "money back?" -> "IndiGo cancellation refund policy"
#
# We use the LLM itself to do this rewriting. This is optional but helps
# significantly with real user queries that are often vague or colloquial.

print(f"\n{'=' * 80}")
print("  STAGE 5: QUERY TRANSFORMATION (LLM-powered rewriting)")
print("=" * 80)


def transform_query(original_query: str) -> str:
    """
    Use the LLM to rewrite a vague query into a specific retrieval query.
    Returns the rewritten query, or the original if rewriting fails.
    """
    prompt = f"""Rewrite this user query to be more specific for searching an airline FAQ database.
Keep the same intent but use precise airline terminology.
Return ONLY the rewritten query, nothing else.

Original query: {original_query}"""

    rewritten = ollama_generate(prompt, temperature=0.0).strip().strip('"').strip("'")

    # Sanity check: if rewriting produced garbage, fall back to original
    if len(rewritten) < 3 or len(rewritten) > 200:
        return original_query

    return rewritten


# Demo the transform
demo_queries = ["money back?", "how much stuff can I bring?", "my flight is super late"]
for q in demo_queries:
    rewritten = transform_query(q)
    print(f"  \"{q}\" -> \"{rewritten}\"")


# =============================================================================
# STAGE 6: HYBRID RETRIEVAL (BM25 + Dense + RRF Fusion)
# =============================================================================
# Reciprocal Rank Fusion (RRF) combines rankings from multiple retrievers:
#   RRF_score(doc) = sum( 1 / (k + rank_i(doc)) ) for each retriever i
#
# Where k=60 is a constant that prevents top-ranked docs from dominating.
#
# WHY RRF WORKS: It doesn't care about raw scores (which are incomparable
# across BM25 and cosine similarity). It only uses RANKS, which are
# comparable. A doc ranked #1 by both retrievers gets a high fused score
# regardless of whether its BM25 score was 5.2 and its cosine was 0.87.

print(f"\n{'=' * 80}")
print("  STAGE 6: HYBRID RETRIEVAL (BM25 + Dense + RRF)")
print("=" * 80)


def hybrid_retrieve(query: str, top_k: int = 3, show_detail: bool = False) -> list[dict]:
    """
    Hybrid retrieval: BM25 (sparse) + cosine similarity (dense) + RRF fusion.

    Returns top_k chunks sorted by fused RRF score.
    """
    # Dense retrieval: embed query, compute cosine similarity with all chunks
    q_vec = ollama_embed(query)
    dense_scores = [(i, cosine_similarity(q_vec, cv)) for i, cv in enumerate(chunk_vectors)]
    dense_ranked = sorted(dense_scores, key=lambda x: x[1], reverse=True)

    # Sparse retrieval: BM25 score for all chunks
    bm25_scores = bm25_index.score(query)
    sparse_ranked = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)

    # RRF fusion: combine ranks from both retrievers
    k = 60  # standard RRF constant
    rrf_scores = {}
    for rank, (idx, score) in enumerate(dense_ranked, 1):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (k + rank)
    for rank, (idx, score) in enumerate(sparse_ranked, 1):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.0 / (k + rank)

    # Sort by fused score
    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    if show_detail:
        print(f"    Dense top-3:  {[(i, round(s,4)) for i,s in dense_ranked[:3]]}")
        print(f"    BM25 top-3:   {[(i, round(s,4)) for i,s in sparse_ranked[:3]]}")
        print(f"    RRF fused:    {[(i, round(s,6)) for i,s in fused]}")

    return [{
        "text": chunks[i]["text"],
        "metadata": chunks[i]["metadata"],
        "rrf_score": round(score, 6),
    } for i, score in fused]


# Demo hybrid retrieval
demo_q = "How much baggage can I check in?"
print(f"\n  Demo query: \"{demo_q}\"")
demo_results = hybrid_retrieve(demo_q, top_k=3, show_detail=True)
for i, r in enumerate(demo_results, 1):
    print(f"    [{i}] rrf={r['rrf_score']}  [{r['metadata']['section']}]")


# =============================================================================
# STAGE 7: RERANKING (Skipped)
# =============================================================================
# In a full pipeline, a cross-encoder reranker would score each (query, chunk)
# pair with a single model pass, producing more accurate relevance scores than
# either BM25 or cosine similarity alone.
#
# We skip it here to save LLM calls. See POC 4 for the reranking POC.
# In production, you'd use a dedicated reranker (e.g., Cohere Rerank, BGE
# reranker, or a cross-encoder like ms-marco-MiniLM).

print(f"\n{'=' * 80}")
print("  STAGE 7: RERANKING (skipped -- see POC 4 for dedicated reranking)")
print("  In production: cross-encoder reranker scores (query, chunk) pairs")
print("=" * 80)


# =============================================================================
# STAGE 8: GROUNDING (Prompt Assembly)
# =============================================================================
# This is where we construct the prompt that constrains the LLM to answer
# ONLY from the retrieved context. Without this, the LLM will hallucinate.
#
# The grounding prompt has three critical components:
# 1. System message with strict rules (answer only from context, cite sources)
# 2. Numbered context chunks with source metadata
# 3. User question with explicit "answer from context only" instruction
#
# See POC 6 for a deep dive into grounding patterns.

print(f"\n{'=' * 80}")
print("  STAGE 8: GROUNDING (prompt assembly with strict context rules)")
print("=" * 80)


def build_grounded_prompt(query: str, retrieved_chunks: list[dict]) -> tuple[str, str]:
    """
    Assemble a grounded prompt from query + retrieved chunks.

    Returns (system_message, user_message) for the LLM.
    """
    # Number each chunk and include source metadata for citations
    numbered_context_lines = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        meta = chunk["metadata"]
        numbered_context_lines.append(
            f"[{i}] (Source: {meta['source']}, {meta['section']})\n"
            f"    \"{chunk['text'][:350]}\""
        )
    context_block = "\n\n".join(numbered_context_lines)

    system_message = """You are IndiGo Airlines' customer support assistant.

STRICT RULES:
1. Answer ONLY from the numbered context chunks provided below.
2. Cite each fact as [Source: X, Section Y] using the metadata from the chunks.
3. If the context does not contain enough information to answer the question, say exactly: "I don't have enough information to answer that question."
4. Do NOT use your training data or general knowledge. Only the context matters.
5. Be concise and direct."""

    user_message = f"""Context:
{context_block}

Question: {query}

Answer with inline citations. If the answer is not in the context, say so."""

    return system_message, user_message


print("  Prompt template loaded. Rules: only-from-context, cite sources, refuse if insufficient.")


# =============================================================================
# STAGE 9: GENERATION (Real LLM via Ollama)
# =============================================================================
# The final stage: feed the grounded prompt to llama3.2 and get the answer.
# temperature=0 ensures deterministic, factual output.

print(f"\n{'=' * 80}")
print("  STAGE 9: GENERATION (llama3.2, temperature=0)")
print("=" * 80)


def generate_answer(query: str, retrieved_chunks: list[dict]) -> str:
    """Run the full generation stage: build prompt -> call LLM -> return answer."""
    system_msg, user_msg = build_grounded_prompt(query, retrieved_chunks)
    return ollama_generate(user_msg, system=system_msg, temperature=0.0)


print("  Generator ready. Using llama3.2 with temperature=0 for factual output.")


# =============================================================================
# FULL PIPELINE EXECUTION
# =============================================================================
# Now we run all 9 stages end-to-end on test queries.

test_queries = [
    {
        "query": "How much checked baggage can I take in economy class?",
        "note": "DIRECT MATCH -- answer clearly in one chunk (Section 1)",
    },
    {
        "query": "Can I cancel my Flexi Plus ticket for free?",
        "note": "MULTI-CHUNK -- needs cancellation + Flexi Plus info (Section 3)",
    },
    {
        "query": "What compensation do I get for a 5-hour flight delay?",
        "note": "INFERENCE -- 5 hours > 4 hours, so compensation applies (Section 4)",
    },
    {
        "query": "What is the WiFi password on IndiGo flights?",
        "note": "NOT IN CONTEXT -- should refuse. Tests grounding effectiveness.",
    },
]

print(f"\n{'=' * 80}")
print("  FULL PIPELINE EXECUTION -- 4 test queries through all 9 stages")
print("=" * 80)

for case in test_queries:
    query = case["query"]
    note = case["note"]

    print(f"\n{'=' * 80}")
    print(f"  QUERY: {query}")
    print(f"  NOTE:  {note}")

    # Stage 5: Query transformation
    transformed = transform_query(query)
    if transformed != query:
        print(f"  STAGE 5 - Transformed: \"{transformed}\"")
        retrieval_query = transformed
    else:
        print(f"  STAGE 5 - No transformation needed")
        retrieval_query = query

    # Stage 6: Hybrid retrieval
    top_chunks = hybrid_retrieve(retrieval_query, top_k=3, show_detail=True)
    print(f"  STAGE 6 - Retrieved {len(top_chunks)} chunks:")
    for i, c in enumerate(top_chunks, 1):
        print(f"    [{i}] rrf={c['rrf_score']}  [{c['metadata']['section']}]")
        print(f"        \"{c['text'][:80]}...\"")

    # Stage 7: Skipped (reranking)
    # Stage 8+9: Grounding + Generation
    answer = generate_answer(query, top_chunks)
    print(f"\n  ANSWER:")
    for line in answer.split("\n"):
        print(f"    {line}")


# =============================================================================
# THE DEBUGGING FRAME
# =============================================================================
# When the answer is wrong, you need to know: is it a RETRIEVAL problem or a
# GENERATION problem? This is the most important debugging skill in RAG.
#
#   Wrong answer?
#   |
#   +-- Check retrieved chunks: Do they contain the answer?
#       |
#       +-- YES, chunks are good -> GENERATION problem
#       |   Fix: Better grounding prompt, lower temperature, better model
#       |
#       +-- NO, chunks are bad -> RETRIEVAL problem
#           |
#           +-- Is the info in ANY chunk? (check all chunks)
#           |   |
#           |   +-- YES -> Retrieval scoring is wrong
#           |   |   Fix: Better embedding model, add BM25, tune RRF weights
#           |   |
#           |   +-- NO -> Chunking or ingestion problem
#           |       Fix: Smaller chunks, more overlap, better parsing

print(f"\n{'=' * 80}")
print("  THE DEBUGGING FRAME: \"Answer is wrong -- retrieval or generation?\"")
print("=" * 80)
print("""
  Step 1: Look at the retrieved chunks.
          Do they contain the information needed to answer?

  Step 2a: YES, chunks are relevant -> GENERATION PROBLEM
           The LLM had the right context but produced a wrong answer.
           Fixes: Stronger grounding prompt, temperature=0, better model,
                  fewer/more focused chunks.

  Step 2b: NO, chunks are irrelevant -> RETRIEVAL PROBLEM
           The LLM never had the right context to begin with.
           Now ask: Is the info in ANY chunk in the corpus?

  Step 3a: YES, info exists in corpus -> RANKING PROBLEM
           The right chunk exists but wasn't in the top-k.
           Fixes: Better embeddings, add BM25, tune RRF, reranker.

  Step 3b: NO, info not in corpus -> INGESTION/CHUNKING PROBLEM
           The info was lost during ingestion or chunking.
           Fixes: Better parsing, smaller chunks, more overlap,
                  include the missing source document.

  This is the FIRST thing you check in production. Without this frame,
  you'll waste days tuning the wrong stage.
""")


# =============================================================================
# PIPELINE INTROSPECTION: Show full prompt for one query
# =============================================================================

print(f"{'=' * 80}")
print("  PIPELINE INTROSPECTION: Full prompt anatomy for one query")
print("=" * 80)

intro_query = "How much checked baggage can I take?"
intro_chunks = hybrid_retrieve(intro_query, top_k=2)
sys_msg, usr_msg = build_grounded_prompt(intro_query, intro_chunks)

print(f"\n  Query: \"{intro_query}\"")
print(f"\n  SYSTEM MESSAGE (sent as system role):")
for line in sys_msg.split("\n"):
    print(f"    | {line}")
print(f"\n  USER MESSAGE (sent as user role):")
for line in usr_msg.split("\n"):
    print(f"    | {line}")


# =============================================================================
# KEY TAKEAWAYS
# =============================================================================

print(f"\n{'=' * 80}")
print("  KEY TAKEAWAYS")
print("=" * 80)
print("""
  1. THE 9 STAGES (memorize for interviews):
     Ingestion -> Chunking -> Embedding -> Indexing -> Query Transform
     -> Hybrid Retrieval -> Reranking -> Grounding -> Generation

  2. EVERY ADVANCED TECHNIQUE MAPS TO A STAGE:
     - Better chunking (semantic, agentic)      -> Stage 2
     - Better embeddings (fine-tuned, domain)    -> Stage 3
     - Better indexing (HNSW, PGVector, FAISS)   -> Stage 4
     - Query rewriting, HyDE, multi-query        -> Stage 5
     - Hybrid search, filtered retrieval         -> Stage 6
     - Cross-encoder reranking                   -> Stage 7
     - Grounding, citations, prompt engineering  -> Stage 8
     - Better models, constrained decoding       -> Stage 9

  3. HYBRID > PURE DENSE OR PURE SPARSE:
     BM25 catches exact matches (flight numbers, phone numbers).
     Dense catches semantic matches (synonyms, paraphrases).
     RRF fusion combines them without needing score calibration.

  4. GROUNDING IS NON-NEGOTIABLE:
     Without "answer only from context" in the system prompt, the LLM
     will hallucinate. Always test with a query NOT in context.

  5. THE DEBUGGING FRAME:
     Wrong answer? -> Check chunks -> Retrieval problem or Generation problem?
     This is the #1 debugging skill for RAG in production.

  6. THIS IS "NAIVE" RAG:
     No agents, no iterative retrieval, no routing, no memory.
     But it's the foundation. Every advanced RAG pattern modifies
     one of these 9 stages.

  INTERVIEW ONE-LINER:
  "Naive RAG is a 9-stage pipeline: ingest, chunk, embed, index,
  transform query, hybrid retrieve, rerank, ground, generate --
  and when the answer is wrong, I first check whether it's a
  retrieval problem or a generation problem."
""")

print("=" * 80)
print("  POWERED BY: Ollama llama3.2 (generation) + nomic-embed-text (embeddings)")
print("  Full pipeline: Ingest -> Chunk -> Embed -> Index -> Transform ->")
print("                 Hybrid Retrieve -> [Rerank] -> Ground -> Generate")
print("=" * 80)
